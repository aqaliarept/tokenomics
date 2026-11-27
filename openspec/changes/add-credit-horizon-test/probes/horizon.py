"""Descriptive (unregistered) horizon analysis of EXP-0133 fork rows."""
from __future__ import annotations
import glob, json, sys
import numpy as np

root = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"{root}/segments/main__*.json")):
    for r in json.load(open(f))["rows"]:
        if r["kind"] == "single" and r["status"] == "ok":
            rows.append(r)
GROUP = {"restore": "gates", "upgrade": "gates", "expand": "gates", "accept_bit": "accept", "priority_swap": "accept",
         "routing": "routing", "fund_order": "other", "replenish": "other"}
print("main singles", len(rows), "with d2", sum("d2" in r for r in rows))
HS = [1, 2, 3, 5, 10, 20, 40, 100]

def cum(tr, h):
    return float(np.sum(tr[:h]))

# 1. per-cycle |Δ reward| by lag
maxlag = 60
acc = np.zeros(maxlag); cnt = np.zeros(maxlag)
for r in rows:
    tr = np.abs(np.asarray(r["d"]["reward_trace"], float))[:maxlag]
    acc[:len(tr)] += tr; cnt[:len(tr)] += 1
m = acc / np.maximum(cnt, 1)
print("\nmean |per-cycle Δreward| by lag after the fork:")
print("  lag 0-9  :", np.round(m[:10], 3))
print("  lag 10-19:", np.round(m[10:20], 3))
print("  lag 30-39:", np.round(m[30:40], 3))
print("  lag 50-59:", np.round(m[50:60], 3))

# 2. cross-future agreement by horizon
sf = [r for r in rows if "d2" in r and r.get("sf_changed_demand") is not False]
print("\nsecond-future singles with resampled demand:", len(sf))
print(" h | group   |  n  | RMS cumΔ(h) | corr(f1,f2) | sign agree (n both nonzero)")
for g in ("gates", "accept", "routing", "ALL"):
    sel = [r for r in sf if g == "ALL" or GROUP[r["cls"]] == g]
    for h in HS:
        a = np.array([cum(r["d"]["reward_trace"], h) for r in sel]); b = np.array([cum(r["d2"]["reward_trace"], h) for r in sel])
        nz = (np.abs(a) > 1e-9) & (np.abs(b) > 1e-9)
        c = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else float("nan")
        sa = float(np.mean(np.sign(a[nz]) == np.sign(b[nz]))) if nz.sum() else float("nan")
        print(f"{h:3d} | {g:7s} | {len(sel):4d} | {np.sqrt(np.mean(a**2)):9.3f} | {c:+.3f} | {sa:.3f} ({int(nz.sum())})")
# units, full horizon
a = np.array([r["d"]["units"] for r in sf]); b = np.array([r["d2"]["units"] for r in sf])
print("full-horizon Δunits corr f1,f2:", round(float(np.corrcoef(a, b)[0, 1]), 3))

# 3. predictability from local features by horizon (ridge, leave-one-world-out), all main singles, first future
def lowo(X, y, worlds, alpha):
    pred = np.zeros_like(y)
    for w in sorted(set(worlds)):
        te = worlds == w; tr = ~te
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = (X[tr] - mu) / sd; ym = y[tr].mean()
        beta = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (y[tr] - ym))
        pred[te] = ((X[te] - mu) / sd) @ beta + ym
    return pred
print("\nlocal-feature ridge, leave-one-world-out: held-out corr(pred, cumΔreward(h)); gain = mean realised cumΔ where pred>0 (± SE)")
for g in ("gates", "accept", "routing"):
    sel = [r for r in rows if GROUP[r["cls"]] == g and "features" in r]
    worlds = np.array([r["world"] + "|" + str(r["episode"]) for r in sel])
    X = np.array([r["features"]["local"] + [float(r["taken"])] for r in sel], float)
    for h in HS:
        y = np.array([cum(r["d"]["reward_trace"], h) for r in sel])
        best = None
        for alpha in (10.0, 100.0, 1000.0):
            p = lowo(X, y, worlds, alpha)
            c = np.corrcoef(p, y)[0, 1] if p.std() > 0 and y.std() > 0 else float("nan")
            pos = p > 0
            gain = y[pos].mean() if pos.any() else float("nan"); se = y[pos].std(ddof=1) / np.sqrt(pos.sum()) if pos.sum() > 1 else float("nan")
            if best is None or (c == c and c > best[0]): best = (c, alpha, gain, se, int(pos.sum()))
        print(f"  {g:7s} h={h:3d} n={len(sel)} corr={best[0]:+.3f} (alpha {best[1]:g}) gain={best[2]:+.3f} ± {best[3]:.3f} (n {best[4]}), mean y={y.mean():+.3f}")
