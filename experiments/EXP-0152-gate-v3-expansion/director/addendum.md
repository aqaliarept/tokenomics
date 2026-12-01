# Director's own read of EXP-0152 (2026-12-01)

From `artifacts/run/episodes.csv` (768 rows) with `read_0152.py` beside this file; its output is `read_0152.txt`.
Per world the better router of each arm (mean units over 2 episodes; MWW over its 5 replicates). The random
producer's comparison uses EXP-0151's rows (`random` × `makeable_split`, replicate 0, the same first episode).

| cell | worlds | units, forced over as is (pooled) | fill | orders in full | end capacity ratio | held stock | inside the keep band |
|---|---:|---:|---|---|---|---:|---|
| `ws_loaded` 12 calm | 8 | +15.8% | 0.843 → 0.919 | 0.82 → 0.92 | 0.725 → 0.702 | 2.2× | 8 → 3 |
| `ws_loaded` 12 shocked | 4 | +26.0% | 0.688 → 0.792 | 0.66 → 0.76 | 0.699 → 0.694 | 1.5× | 4 → 3 |
| `ws_loaded` 42 calm | 3 | +7.3% | 0.873 → 0.931 | 0.85 → 0.92 | 0.679 → 0.663 | 1.7× | 3 → 1 |
| `ws_loaded` 42 shocked | 2 | +5.7% | 0.867 → 0.912 | 0.78 → 0.87 | 0.717 → 0.706 | 3.4× | 1 → 0 |
| `ws_wide` 42 calm | 5 | +13.2% | 0.848 → 0.940 | 0.84 → 0.94 | 0.784 → 0.732 | 2.1× | 5 → 1 |
| `ws_wide` 42 shocked | 2 | +13.1% | 0.791 → 0.894 | 0.75 → 0.87 | 0.718 → 0.671 | 2.2× | 2 → 0 |
| `sparse_wide` 12 (guard) | 4 | −0.2% | 0.996 → 0.994 | 0.99 → 0.99 | 0.77 → 0.74 | 1.0× | none |
| `sparse_wide` 42 (guard) | 4 | +0.0% | 0.996 → 0.996 | 1.00 → 1.00 | 0.79 → 0.76 | 1.0× | none |

- **The expansion is confirmed as the lever on the hard worlds:** it leads on 23 of the 24 gate worlds (one loss,
  `ws_loaded`-12-shocked-02, −6.9%), with no death and more orders in full in every gate cell. On the standard
  worlds it changes nothing in units.
- **Its cost is small and real.** The end capacity ratio falls by 0.01 to 0.05 on average, also on the standard
  worlds where it buys nothing (an expansion every cycle competes with restoration). The superviser's "share of
  episodes below the v2 run-down line" jumps (for example 0.20 → 1.00) because both arms end close to that line
  (0.7516): the shift is a few hundredths, not a collapse. Held stock is 1.5 to 3.4 times higher on the hard worlds.
- **Two thirds of the present gate worlds stop being hard:** 23 of 24 are inside the keep band as is, 8 with the
  expansion; the other 16 rise above it.
- **The random producer is matched, not passed, on the wide worlds:** on the same first episode `random` ×
  `makeable_split` has 0.956 to 1.039 of the forced arm's units (ahead on 5 of 7 by 1 to 4%). On the loaded
  42-producer worlds it has 0.38 to 0.92.

Decisions taken from this: add-gate-v3 design.md, R10 rulings (final form).

## Why the end capacity ratio falls (partly checked, 2026-12-01)

From the same rows (`makeable_split` only), mean investment rejection rate, as is → forced: `sparse_wide` 12
0.0017 → 0.0325, `sparse_wide` 42 0.0026 → 0.0340, `ws_loaded` 12 0.0017 → 0.0093, `ws_loaded` 42 0.0030 → 0.0061,
`ws_wide` 42 0.0151 → 0.0376. On one standard world (`dev-sparse_wide-12-shocked-00`, first episode, local trace)
completed investments rise from 147 to 925 while units stay 540 → 538 and the end capacity ratio falls 0.745 →
0.699. So an expansion every cycle multiplies the investment orders about sixfold and more investment orders are
rejected. **Not separated:** whether the rejected ones are restorations. The reading "expansions crowd out
restoration" is supported, not diagnosed.
