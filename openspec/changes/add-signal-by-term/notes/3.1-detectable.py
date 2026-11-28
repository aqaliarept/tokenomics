# EXP-0138 review (signal-3-1): smallest units gradient detected at 80% power (48 per half, null q95 / q99) per set / rule / γ, and off-grid n80 for the gates' run-down cells (m6_power.detection's construction); output = the reviewer's power.out.
# Run: first 3.1-estimates.py (it writes estimates.npz to its OUT folder); then set S below to that folder and, from tokenomics/, ../.venv/bin/python <this file>.
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
from tokenomics.train import m6_power as pw
S = Path("/tmp/claude-1000/-srv-research-tokenomics/1955eb8b-2e8f-43de-a9f6-69e64cb09ce5/scratchpad/signal-3-1")
Z = np.load(S / "estimates.npz")

def power_q(x, mu, n, rng, q, draws=1000):
    """pw.detection's construction (centred residuals resampled as counts, μ along a random unit direction shared by
    both halves), thresholded at the null's quantile q instead of fixed 0.95; observed stat = single split (as detection)."""
    res = x - x.mean(0, keepdims=True); m, k = res.shape
    def halves(M):
        c1 = rng.multinomial(n, [1/m]*m, size=draws)/n; c2 = rng.multinomial(n, [1/m]*m, size=draws)/n
        return pw._cos_rows(c1@res + M, c2@res + M)
    thr = np.quantile(halves(np.zeros((draws, k))), q)
    u = rng.normal(size=(draws, k)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    return float((halves(mu*u) > thr).mean())

def min_mu(x, n, q, rng):
    rms = pw.noise_rms(x)
    for mult in np.geomspace(0.02, 5, 60):
        if power_q(x, mult*rms/math.sqrt(n)*math.sqrt(1), n, rng, q) >= 0.8:
            return mult*rms/math.sqrt(n)
    return None

rng = np.random.default_rng(7)
print("minimum detectable |mu| (80% power, 48 per half), single-split stat; units cells; and rundown team norm for scale")
for s in "GR":
    for rule in ("team", "own", "k1"):
        for g in ("0.5", "0.8", "0.95"):
            x = Z[f"{s}|units|{rule}|{g}"]
            m95, m99 = min_mu(x, 48, .95, rng), min_mu(x, 48, .99, rng)
            print(f"{s} units {rule:4s} g{g}: rms {pw.noise_rms(x):7.1f} rms/sqrt96 {pw.noise_rms(x)/math.sqrt(96):6.1f} "
                  f"min|mu| q95 {m95:7.1f} q99 {m99:7.1f}")
print("rundown team norms G:", [round(float(np.linalg.norm(Z[f'G|rundown|team|{g}'].mean(0))),1) for g in ("0.5","0.8","0.95","0.99")])
# fine grid n80 for G rundown at g0.5 (the local_credit discount): pw.detection with q95, n = 2..12 per half
for rule in ("team", "own", "k1", "k1i"):
    x = Z[f"G|rundown|{rule}|0.5"]; m = len(x); mu = x.mean(0)
    dn = math.sqrt(max(0, mu@mu - ((x-mu)**2).sum()/(m*(m-1))))
    pows = {n: round(pw.detection(x, dn, n, np.random.default_rng(100+n))[0], 3) for n in (2, 3, 4, 5, 6, 8, 10, 12)}
    first = next((n for n, p in pows.items() if p >= 0.8), None)
    print(f"G rundown {rule:4s} g0.5 dnorm {dn:.1f}: power {pows} -> fine n80 {first}")
for g in ("0.8", "0.95", "0.99"):
    for rule in ("team", "own", "k1"):
        x = Z[f"G|rundown|{rule}|{g}"]; m=len(x); mu=x.mean(0); dn = math.sqrt(max(0, mu@mu - ((x-mu)**2).sum()/(m*(m-1))))
        pows = {n: round(pw.detection(x, dn, n, np.random.default_rng(200+n))[0], 3) for n in (2, 3, 4, 6, 8, 12, 24, 48, 96)}
        first = next((n for n, p in pows.items() if p >= 0.8), None)
        print(f"G rundown {rule:4s} g{g} fine n80 {first} {pows}")
