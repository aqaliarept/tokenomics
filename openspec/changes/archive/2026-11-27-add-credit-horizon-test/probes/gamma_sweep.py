"""Descriptive (unregistered) discount sweep of E3 on recorded EXP-0130 / EXP-0129 rows."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from tokenomics.train import m6_e5 as e5, m6_power as pw, m6_stage0 as s0, m6_stage0b as sb

def sweep(name: str, exp_dir: str, npz_dir: str) -> None:
    meta, _ = e5.load_rows(Path(exp_dir), Path(npz_dir))
    rows = sb._load(meta)
    rs = [r for r in rows.values() if r["size"] == 12]
    seeds = s0._by_seed(rs)
    print(f"\n{name}: {len(seeds)} seeds, {len(rs)} episodes")
    print(" gamma | noise RMS | |mean|  | ratio |mean|^2/(rms^2/n) | mu_hat | split-half cos (mean) | null q95 | share>q95 | n80 at mu_hat")
    rng = np.random.default_rng(7)
    for gam in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        x = pw.per_seed_estimates(seeds, "E3", gam)["producer"].astype(np.float64)
        n = len(x); m = x.mean(0); rms = pw.noise_rms(x) * np.sqrt(n / (n - 1))
        ratio = float(m @ m) / (rms ** 2 / n)
        mu_hat = float(np.sqrt(max(0.0, m @ m - rms ** 2 / n)))
        cos = []
        for _ in range(2000):
            p = rng.permutation(n); a = x[p[: n // 2]].mean(0); b = x[p[n // 2:]].mean(0)
            cos.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
        _, q95 = pw.detection(x, 0.0, n // 2, rng, 2000)
        n80, _pw = pw.n80(x, mu_hat, rng) if mu_hat > 0 else (None, {})
        print(f" {gam:5.2f} | {rms:9.1f} | {np.linalg.norm(m):7.1f} | {ratio:6.2f} | {mu_hat:7.1f} | {np.mean(cos):+.3f} | {q95:.3f} | {np.mean(np.array(cos) > q95):.2f} | {n80}")

root = Path(sys.argv[1])
sweep("EXP-0130 (F40 start)", str(root / "EXP-0130-m6-power-f40-gates/artifacts"), sys.argv[2])
sweep("EXP-0129 (EXP-0100 start, control)", str(root / "EXP-0129-m6-power-start/artifacts"), sys.argv[3])
