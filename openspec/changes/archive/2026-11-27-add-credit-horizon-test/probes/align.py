"""Descriptive (unregistered): (a) does a short-horizon-good change carry to the full horizon (fork rows)?
(b) is the full-horizon E3 estimate aligned with the short-horizon direction (recorded EXP-0130 / 0129 rows)?"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np

# ---------- (a) fork rows
root = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"{root}/segments/main__*.json")):
    for r in json.load(open(f))["rows"]:
        if r["kind"] == "single" and r["status"] == "ok" and r["cls"] in ("restore", "upgrade", "expand"):
            rows.append(r)
worlds = np.array([r["world"] + "|" + str(r["episode"]) for r in rows])
X = np.array([r["features"]["local"] + [float(r["taken"])] for r in rows], float)
def cum(r, h): return float(np.sum(r["d"]["reward_trace"][:h]))
def lowo(X, y, alpha=10.0):
    pred = np.zeros_like(y)
    for w in sorted(set(worlds)):
        te = worlds == w; tr = ~te
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = (X[tr] - mu) / sd; ym = y[tr].mean()
        pred[te] = ((X[te] - mu) / sd) @ np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (y[tr] - ym)) + ym
    return pred
units = np.array([r["d"]["units"] for r in rows]); full = np.array([r["d"]["reward"] for r in rows])
print(f"(a) gates, n={len(rows)}; all forks: mean full Δreward {full.mean():+.3f} ± {full.std(ddof=1)/np.sqrt(len(full)):.3f}, Δunits {units.mean():+.2f} ± {units.std(ddof=1)/np.sqrt(len(units)):.2f}")
for hs in (1, 2, 5):
    y = np.array([cum(r, hs) for r in rows]); p = lowo(X, y)
    thr = np.quantile(p, 0.75)
    for name, sel in (("pred>0", p > 0), ("pred<=0", p <= 0), ("top quarter", p >= thr)):
        line = f"  model h={hs} {name:11s} n={int(sel.sum()):4d}:"
        for H in (hs, 10, 20, 100):
            v = np.array([cum(r, H) for r in np.array(rows, dtype=object)[sel]])
            line += f" cumΔ({H})={v.mean():+.3f}±{v.std(ddof=1)/np.sqrt(len(v)):.3f}"
        u = units[sel]; line += f" | Δunits={u.mean():+.2f}±{u.std(ddof=1)/np.sqrt(len(u)):.2f}"
        print(line)
    # paired contrast pos vs neg on full horizon
    a, b = full[p > 0], full[p <= 0]
    print(f"    full-horizon contrast (pred>0 minus pred<=0): {a.mean()-b.mean():+.3f} ± {np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b)):.3f}")
# early vs later part
e = np.array([cum(r, 5) for r in rows]); late = full - e
print(f"  corr(cumΔ(5), later part) = {np.corrcoef(e, late)[0,1]:+.3f}; RMS early {np.sqrt((e**2).mean()):.3f}, RMS later {np.sqrt((late**2).mean()):.3f}")

# ---------- (b) recorded gradient rows
from tokenomics.train import m6_e5 as e5, m6_power as pw, m6_stage0 as s0, m6_stage0b as sb
def align(name, exp_dir, npz_dir):
    meta, _ = e5.load_rows(Path(exp_dir), Path(npz_dir))
    rs = [r for r in sb._load(meta).values() if r["size"] == 12]
    seeds = s0._by_seed(rs)
    xs = {g: pw.per_seed_estimates(seeds, "E3", g)["producer"].astype(np.float64) for g in (0.0, 0.5, 0.8, 0.9, 0.95, 0.99)}
    n = len(xs[0.0]); rng = np.random.default_rng(11)
    print(f"\n(b) {name}: cross-fitted projection of the long-horizon estimate on the short-horizon direction (mean over 2000 splits)")
    for gs in (0.0, 0.5, 0.8):
        for gl in (0.9, 0.95, 0.99):
            proj, cosv = [], []
            for _ in range(2000):
                p = rng.permutation(n); A, B = p[: n // 2], p[n // 2:]
                u = xs[gs][A].mean(0); u /= np.linalg.norm(u)
                mB = xs[gl][B].mean(0)
                proj.append(float(mB @ u)); cosv.append(float(mB @ u / np.linalg.norm(mB)))
            # per-seed projections on the full-sample short direction (leave-one-out) for an SE
            loo = []
            for i in range(n):
                idx = np.arange(n) != i; u = xs[gs][idx].mean(0); u /= np.linalg.norm(u); loo.append(float(xs[gl][i] @ u))
            loo = np.array(loo)
            print(f"  short γ={gs:.1f} → long γ={gl:.2f}: split proj {np.mean(proj):+8.1f} (cos {np.mean(cosv):+.3f}); leave-one-out proj {loo.mean():+8.1f} ± {loo.std(ddof=1)/np.sqrt(n):.1f} (t={loo.mean()/(loo.std(ddof=1)/np.sqrt(n)):+.2f})")
ex = Path(sys.argv[2])
align("EXP-0130 (F40)", ex / "EXP-0130-m6-power-f40-gates/artifacts", ex / "EXP-0130-m6-power-f40-gates/artifacts/local/npz")
align("EXP-0129 (control)", ex / "EXP-0129-m6-power-start/artifacts", ex / "EXP-0129-m6-power-start/artifacts/local/npz")
