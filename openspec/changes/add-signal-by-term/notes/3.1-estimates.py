# EXP-0138 review (signal-3-1): independent recompute from the pulled artifacts (A = artifacts/: rows.jsonl, npz_sha256.txt, plan.json, local/scores) — hashes, D8 sums, Φ identity, realised exploration, and the per-seed E3 estimates of every set / term / rule / γ cell, saved as OUT/estimates.npz.
# Run: set OUT to a scratch folder (A already points at the pulled EXP-0138 artifacts), then from tokenomics/: ../.venv/bin/python <this file> [hash] (hash = also re-hash every npz); then run 3.1-detectable.py with its S = the same folder.
"""Independent recompute of EXP-0138 cells from rows.jsonl + score npz. Own E3, own splits/null, own hashing."""
from __future__ import annotations
import json, hashlib, math, collections, sys
from pathlib import Path
import numpy as np

A = Path("/srv/research/tokenomics/experiments/EXP-0138-m6-signal-terms/artifacts")
OUT = Path("/tmp/claude-1000/-srv-research-tokenomics/1955eb8b-2e8f-43de-a9f6-69e64cb09ce5/scratchpad/signal-3-1")
G = (0.5, 0.8, 0.95, 0.99)
rows = [json.loads(l) for l in open(A / "rows.jsonl")]
plan = json.loads((A / "plan.json").read_text())
W = plan["worlds"]

# --- hashes + D8 + phi identity, by own code
listed = {}
for l in open(A / "npz_sha256.txt"):
    h, p = l.split(); listed[p] = h
bad_hash, d8_units, d8_rd_max, phi_off, verify = 0, 0, 0.0, 0, len(sys.argv) > 1 and sys.argv[1] == "hash"
for r in rows:
    if listed.get(r["scores"]) != r["scores_sha256"]:
        bad_hash += 1
    if verify:
        h = hashlib.sha256((A / r["scores"]).read_bytes()).hexdigest()
        if h != r["scores_sha256"]:
            bad_hash += 1
    tm = r["terms"]; w = r["weights"]; us = r["unit_scale"]
    for t in range(r["cycles"]):
        if sum(r["producer_units"][t]) != tm["units"][t]: d8_units += 1
        d8_rd_max = max(d8_rd_max, abs(math.fsum(r["producer_rundown"][t]) - tm["rundown"][t]))
        phi = us*tm["units"][t] - w["lam"]*tm["rundown"][t] - w["mu"]*tm["starving"][t] - w["nu"]*tm["death"][t]
        if abs(phi - r["rewards"][t]) > 1e-9 * max(1, abs(phi)): phi_off += 1
print(f"hash mismatches {bad_hash} (files hashed: {verify}); listed {len(listed)}; D8 units cycles off {d8_units}; "
      f"rundown max |diff| {d8_rd_max:.2e}; phi identity off {phi_off}")
for s in "GR":
    rs = [r for r in rows if r["set"] == s]
    df = sum(r["dfrac"][0] for r in rs) / max(1, sum(r["dfrac"][1] for r in rs))
    per = [r["dfrac"][0] / r["dfrac"][1] for r in rs if r["dfrac"][1]]
    fl = sum(r["counts"]["gate_flips"][0] for r in rs) / sum(r["counts"]["gate_flips"][1] for r in rs)
    print(s, "dfrac", round(df, 5), "per-episode median", round(float(np.median(per)), 5) if per else None,
          "<0.01:", sum(p < 0.01 for p in per), "range", (round(min(per), 4), round(max(per), 4)) if per else None,
          "flip", round(fl, 5), "deaths", sum(r["dead"] for r in rs), "units/ep", np.mean([sum(r["terms"]["units"]) for r in rs]),
          "input_differs", sum(r["deployed_check"]["input_differs"] for r in rs), "decisions", sum(r["decisions"] for r in rs))

# --- streams
def streams(r):
    P = r["producers"]; n = r["cycles"]; w = r["weights"]; us = r["unit_scale"]; tm = r["terms"]
    team = {"units": us*np.array(tm["units"], float), "rundown": -w["lam"]*np.array(tm["rundown"], float),
            "starving": -w["mu"]*np.array(tm["starving"], float), "phi": np.array(r["rewards"], float)}
    pu = us*np.array(r["producer_units"], float); pr = -w["lam"]*np.array(r["producer_rundown"], float)
    out = {}
    for t, v in team.items():
        out[(t, "team")] = np.repeat(v[:, None], len(P), 1)
    wn = W[r["world"]]
    for t, part in (("units", pu), ("rundown", pr)):
        out[(t, "own")] = part.copy()
        for rule in ("k1", "k1i"):
            z = part.copy()
            for j, p in enumerate(P):
                for q in wn[rule][p]:
                    z[:, j] += part[:, P.index(q)]
            out[(rule and (t, rule))] = z
    return out

def rtg(z, g):
    o = np.zeros_like(z); acc = np.zeros(z.shape[1])
    for t in range(z.shape[0] - 1, -1, -1):
        acc = z[t] + g*acc; o[t] = acc
    return o

by = collections.defaultdict(list)
for r in rows: by[(r["set"], r["world"], r["episode"])].append(r)
CELLS = None
est = {"G": [], "R": []}
for key in sorted(by):
    sibs = sorted(by[key], key=lambda r: r["sibling"])
    assert len(sibs) == 4 and all(s["producers"] == sibs[0]["producers"] for s in sibs)
    st = [streams(r) for r in sibs]
    CELLS = sorted(st[0])
    acc = {}
    sc = []
    for r in sibs:
        z = np.load(A / r["scores"]); sc.append((z["cycle"].astype(int), np.array([r["producers"].index(a) for a in z["agent"]]), z["score"].astype(np.float64)))
    for c in CELLS:
        for g in G:
            R_ = [rtg(s[c], g) for s in st]
            tot = sum(R_)
            e = np.zeros(256)
            for i, (cy, ag, s) in enumerate(sc):
                adv = R_[i] - (tot - R_[i]) / 3.0
                e += adv[cy, ag] @ s
            acc[(c, g)] = e / 4.0
    est[key[0]].append(acc)
X = {s: {k: np.stack([a[k] for a in est[s]]) for k in est[s][0]} for s in est}
np.savez(OUT / "estimates.npz", **{f"{s}|{c[0]}|{c[1]}|{g}": X[s][(c, g)] for s in X for (c, g) in X[s]})
print("saved estimates", {s: len(est[s]) for s in est})
