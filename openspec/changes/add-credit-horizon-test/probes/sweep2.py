"""Descriptive (unregistered) discount sweep, both roles, more recorded runs."""
from __future__ import annotations
import sys, glob
from pathlib import Path
import numpy as np
from tokenomics.train import m6_e5 as e5, m6_power as pw, m6_stage0 as s0, m6_stage0b as sb

def sweep(name: str, exp_dir: str, npz_dir: str, sizes=(12,)) -> None:
    try:
        meta, _ = e5.load_rows(Path(exp_dir), Path(npz_dir))
        meta = [m for m in meta if Path(m["npz"]).exists()]
        rows = sb._load(meta)
    except Exception as exc:
        print(f"\n{name}: cannot load ({exc!r})"); return
    for size in sizes:
        rs = [r for r in rows.values() if r["size"] == size]
        if not rs: continue
        seeds = s0._by_seed(rs)
        print(f"\n{name}, {size} producers: {len(seeds)} seeds, {len(rs)} episodes   [ratio = |mean|²/(noise²/n); cos = mean split-half cosine; q95 = null; share = splits above null]")
        rng = np.random.default_rng(7)
        for role in ("producer", "orderer"):
            line = f"  {role:8s}"
            for gam in (0.0, 0.5, 0.8, 0.9, 0.99):
                x = pw.per_seed_estimates(seeds, "E3", gam)[role].astype(np.float64)
                n = len(x); m = x.mean(0); rms = pw.noise_rms(x) * np.sqrt(n / (n - 1))
                if rms == 0: line += f" | γ{gam:.2f}: no score"; continue
                ratio = float(m @ m) / (rms ** 2 / n)
                cos = []
                for _ in range(1000):
                    p = rng.permutation(n); a = x[p[: n // 2]].mean(0); b = x[p[n // 2:]].mean(0)
                    cos.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
                _, q95 = pw.detection(x, 0.0, n // 2, rng, 1000)
                line += f" | γ{gam:.2f}: ratio {ratio:5.2f} cos {np.mean(cos):+.2f} q95 {q95:.2f} share {np.mean(np.array(cos) > q95):.2f}"
            print(line)
ex = Path(sys.argv[1])
sweep("EXP-0130 F40 gates only", ex / "EXP-0130-m6-power-f40-gates/artifacts", ex / "EXP-0130-m6-power-f40-gates/artifacts/local/npz")
sweep("EXP-0129 EXP-0100 start gates only", ex / "EXP-0129-m6-power-start/artifacts", ex / "EXP-0129-m6-power-start/artifacts/local/npz")
sweep("EXP-0112 EXP-0100 start (tempered gates, orderer sampled)", ex / "EXP-0112-m6-stage0b/artifacts", ex / "EXP-0112-m6-stage0b/artifacts/local/npz", sizes=(12, 42))
for sub in ("power", "stage0c"):
    d = ex / "EXP-0127-m6-power-onpolicy/artifacts" / sub
    if (d / "episode_rows.jsonl").exists():
        sweep(f"EXP-0127 F40 all heads on-policy, λ/4 ({sub})", d, ex / "EXP-0127-m6-power-onpolicy/artifacts/local/power_npz")
