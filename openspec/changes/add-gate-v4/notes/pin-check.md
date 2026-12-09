# Step 0: the pin check of tasks 1.1-1.6 (before any code)

## Method

`notes/pin_probe.py` imported every package module that defines `prereg_problems()` or `code_fingerprints()` (53)
and called each, with `inspect.getsource`, `Path.read_bytes` / `read_text` and `open` instrumented. Each object
whose source was hashed and each file read was recorded against the check that read it. Every check reported 0
problems at HEAD, with three exceptions:
- `m6_final_read` (v20) and `order_es` (M4 / M5) take arguments and were not called. Read statically, they pin
  inputs and checkpoints, not gate code.
- `m6_fund_budget_first_cap` (v36) is retired; its pin passes through `retired.json`, and it hashes
  `baselines.fit_investments`, which no longer exists.

The report is in `/srv/research/scratch/gate-v4/pin_probe.json` (outside git). Read-only: nothing was edited.

## Pinned items among the files the tasks touch

| file | pinned item | by (pre-registration) |
|---|---|---|
| `eval/gate_cli.py` | `_worker_init`, `_policies` (by function) | `plan_ceiling_read` → `rb_prereg_ceiling_v1` |
| `eval/runner.py` | `run_episode` | `rb_prereg_ceiling_v1` |
| `env/aec_env.py` | `TokenomicsAECEnv.reset`, `_accumulate_consumer_units`, `_orders_placed_for` | v38 (`m6_partial_delivery`) |
| `eval/routing_diagnostics.py` | whole file | v24 (`m6_credit_horizon`) |
| `eval/events/record.py` | whole file (+ `episode_tables`, `static_tables`) | v34, v35, v37, v38 |
| `domain/config.py` | `Configuration.__post_init__`, `validate`, `validate_fund_mechanism`, `validate_partial_delivery` | v33, v34, v35-v38 |
| `domain/system.py` | `System.__init__`, `start_ordering`, `complete_cycle`, the fund stages, ... | v33, v34, v32, v38 |
| `eval/baselines.py` | the planner functions, `ordering_even_split` / `ordering_proportional`, `planner_funding_budget` | v32-v38 |
| `train/rb_dagger_level.py`, `train/rb_dagger_42d.py` | whole file | their own `rb_prereg_*` |

**Not pinned by any check:** `eval/gate.py`, `eval/registry.py`, `eval/roster.py`, `eval/prescreen.py`,
`eval/contract.py`, `eval/joint_stack.py`, `eval/market_env.py`, `env/side_effects.py`, `eval/task_archive.py`,
`env/spaces.py`; in `gate_cli.py` everything but the two functions above (`RULE_COLUMNS`, `parse_subject`,
`build_jobs`, `_run_job`, the writers).

**A gap in the guard:** `tests/test_prereg_pins.py` collects `rb_*.py` modules only. `plan_ceiling_read.py`, whose
pre-registration pins `gate_cli._worker_init` / `_policies` and `runner.run_episode`, is outside it. An edit to
those two functions would pass the suite and fail only a later real run of the ceiling read.

## Files per task and the route

- **1.1 rule values.**
  - `eval/registry.py`: rule fields on the registry, `with_world_rules` gains keyword arguments that default to
    unset; in place.
  - `eval/gate_cli.py`: `RULE_COLUMNS`, `build_jobs`, `_run_job` (read back at reset), the spec; in place, all
    unpinned. A rule column is written only when the job carries it, so v1-v3 rows stay as they are.
  - `eval/prescreen.py`: lines 259 and 583 hard-code `V3_*`; parameterise them with the v3 values as defaults
    (`rb_worlds` imports the pre-screen for V).
  - `domain/config.py`: **no edit.** The three fields and their validators (`validate_fund_use`, the replenish /
    slots loaders) exist; the rule is applied by `dataclasses.replace` + the field validators, as
    `rb_dagger_level._NewRules` does.
  - `domain/system.py`: **no edit.** The env already builds the use-factor system from the configuration.
- **1.2 run-down measure.**
  - `eval/gate.py`: a working-capacity statistic beside `run_down_statistic`, chosen by `run_down_measure` in the
    parameter file, and the optional row columns; in place. With no field, v3 decides byte-identically (EXP-0157
    recompute MATCH as the test).
  - **Not** `env/aec_env.py` (`reset` pinned) and **not** new keys in `episode_stats`. Pinned drivers compare rows
    field by field, so a new stat key would break their neutrality. Working capacity at the end (the sum of the
    producers' current capacity) and the 20-cycle projection are read from `env.system` after the episode, in
    `_run_job`, and written only on rows of a set that records the rule values.
  - The projection reuses `rb_teacher_grid`'s helper by import.
  - The ADR is ADR-0077, with the glossary row.
- **1.3 roster v4.**
  - `eval/roster.py`: `build_roster_v4`, and the v4 wave-2 rule (H36 + the U members that set a baseline at 12 +
    U4); in place.
  - `gate_cli`: a `--member-waves v4` option.
  - **`mww_keyed` is not in `ORDERING_BASELINES`.** It is a keyed `DIAGNOSTIC_ROUTERS` entry in
    `routing_diagnostics` (pinned whole) and needs `set_draw_key` per job. `_policies` is pinned, so the route is a
    new module (`eval/gate_v4.py`) with a dispatcher called from `_run_job`. The dispatcher takes keyed members and
    `rebuilt` and falls back to the unchanged `_policies`.
  - `baselines.py` and `routing_diagnostics.py`: imported only.
- **1.4 registry v4 draft.** `eval/registry.py` (the draft writer from `worlds_v3.json`, a new hash) and
  `eval/prescreen.py` (v4 rules in, `r10` unchanged); in place. A v4 file, once written, is named literally in its
  module.
- **1.5 subject `rebuilt`.**
  - A new module `eval/gate_rebuilt.py`: env, policies, the checkpoint pin, events.
  - `rb_dagger_level.py` / `rb_dagger_42d.py` (pinned whole) and `eval/events/record.py` (pinned whole) are used by
    import and their API only.
  - `_worker_init` (pinned): a new initializer in the module that calls it unchanged and then loads the stack.
  - `runner.run_episode` (pinned): unchanged; the rebuilt stack plays through its own loop in the module if it
    needs one.
  - `gate_cli.parse_subject` and `_run_job` (unpinned) dispatch to the module.
- **1.6 reference rows and overlap.** `eval/gate.py` (an optional `reference` section and the with / without
  tables; the verdict untouched) and `gate_cli` (writer, recompute); in place.
- **Packaged v1-v3 files** (`eval/registry/*_v{1,2,3}.json`): no task edits them. Tests assert their hashes and an
  EXP-0157 recompute MATCH.

**The drift guard, proposed with 1.3** (the first task near the pinned functions): a test that calls
`plan_ceiling_read.prereg_problems()`, or `test_prereg_pins` widened to every module with a frozen pin, so an edit
to `_worker_init`, `_policies` or `run_episode` fails the suite.
