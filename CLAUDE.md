# CLAUDE.md

Caveman style here. Terse. Keep technical terms exact.

## Code navigation (HARD RULE)
**Always use the LSP tool** for code intelligence: go-to-definition, find-references, hover (types/docs), symbol search. Never use grep/find as a substitute for these. Load the tool first with `ToolSearch` query `select:LSP` if not yet in scope.

## What this is
Cooperative multi-agent **RL environment** for a tokenomics economy game. Agents learn to fulfil consumer demand by distributing tokens + managing production capacity. Python only. All work lives in `tokenomics/`.

## Map
```
tokenomics/tokenomics/
  domain/   pure sim logic (no RL, no IO, no logging)
  env/      PettingZoo AEC adapter: spaces, encode, decode, aec_env
  eval/     heuristic baselines + metrics harness (signal check)
  train/    scorer distillation, flat MLP actors + BC/DAgger, champion iteration (optional: needs torch)
  config/   phase1.json
docs/        ADRs (adr/), deep-research-report (6-phase curriculum), requirements
experiments/ empirical runs + results, one dir per experiment — see experiments/README.md
experiments/HISTORY.md  compacted record of all 49 experiments, grouped by arc
ARCHITECTURE.md  how training/eval/improvement fit together
Domain glossary  the "Domain Language" section at the bottom of THIS file — use these exact terms
```

## Commands (run from `tokenomics/`, venv at repo `.venv`)
```
../.venv/bin/pip install -e .          # install (torch extra: .[train])
../.venv/bin/python -m pytest -q       # tests (must stay green)
../.venv/bin/python -m tokenomics.eval.signal_check    # baseline table
```

Code for closed or rejected arcs — the PPO trainer, the curriculum game-master, the
marginal-value router, the graph (GNN) branch, the EXP-0043 surrogate — is removed from
this branch and preserved on branch `archive-1` (commit `7aeef1f`). Restore from there only
with a diagnosed reason to reopen that arc (see "Root cause before next strategy").

## Root cause before next strategy (HARD RULE)
An experiment failed or underperformed → do **NOT** propose or start the next strategy/axis/arc until the failure cause is **diagnosed with evidence** (trace, closure-by-split, ablation — not a hypothesis) and written down (the EXP `RESULT.md`, and an arc paragraph in `experiments/HISTORY.md` if it closes or opens a branch). When competing explanations demand different responses (e.g. distill-fidelity wall → fix training vs generalization gap → mine denser), run the **discriminating diagnostic first**; it decides the move. Every new-strategy proposal must name the diagnosed cause it addresses. **Check `docs/DIAGNOSTICS.md` first** — the registry of known problems → verification checks (plain-English problem statements, discriminating check, outcome branches); if the symptom matches an entry, run that check before inventing a new diagnostic. New cause diagnosed → add a registry entry. (Failure seen: EXP-0034 candidate captured ~15% of mined headroom; jumping to "mine more cells" without knowing WHY the harvest is low would have spent pods on the wrong fix.)

## Explain experiments simply (RULE)
When reporting an experiment/diagnostic result to the user, explain it in **plain English first**: what question was asked, what was measured, what the numbers mean, and what changes because of them. Full sentences; define any invented term (e.g. "harvest rate", "closure") the first time it is used; assume the reader did not watch the pipeline run. Compressed jargon summaries and metric tables belong in `RESULT.md`/`HISTORY.md` — the chat explanation must stand alone without them.

## File links in chat (RULE)
When referencing a file to the user, always give the **absolute path** (e.g. `/srv/research/tokenomics/openspec/changes/<name>/specs/<cap>/spec.md`, optionally `:line`). Never a path relative to the repo root, the package dir, or a change dir — the working directory shifts between `tokenomics/`, `tokenomics/tokenomics/` and the repo root, so relative links resolve wrong. Applies to tables and lists too. (Failure seen: spec files listed as `specs/project-mission/spec.md` — unclickable.)

## Approvals + blocking questions (RULE)
- **Experiments ≤ 40 vCPU-h auto-approved.** A pod run whose hard stop is ≤ 40 vCPU-h launches without asking; tell the user it started, report the result. Per-run limit only: still ask before a single run > 40 vCPU-h and before cumulative spend passes the milestone's authorized pod budget. Pushes, champion promotion, gate world / roster / registry / parameter changes stay human gates.
- **Blocking question → AskUserQuestion tool.** When work waits on the user's decision, ask with the tool (concrete options, recommended first), never a question buried at the end of a chat message. Non-blocking offers may stay as text. (Failure seen: "Shall I launch EXP-0051?" in plain text sat unanswered for hours.)

## Where training + experiments run (HARD RULE)
**All real training AND every experiment run on cloud infra (Runpod), never locally.** Wrap every real run with `run_pod_training.py` (see "Remote GPU training" / "Experiments" below — `--cpu` for CPU pods). "Real" = anything beyond a smoke check: `clone_fidelity` DAgger, scorer distillation, EXP-0042 bounded-rollout search, any multi-topology or multi-iter run.

**Experiments go to the cloud.** Any run that materializes an `EXP-NNNN` result — the full multi-seed / multi-task / multi-topology run that produces `summary.csv` + `artifacts/` (training, transfer matrices, replay suites, acceptance sweeps) — runs on Runpod, wrapped with `run_pod_training.py --pull` to bring the EXP dir back. The **only** things that stay local: stage-appropriate smoke checks (a replay of 1-2 archived tasks, a single-cell sanity check, a fast `--dry-run`) and **quick one-shot diagnostics/evals** (`signal_check`, `producer_trace`, a single-seed trace). Build/TDD the experiment driver locally against a tiny subset (`--dry-run`, 1–2 cells, ≤1 seed) to prove it runs, then launch the **full** run on the cloud. If unsure, it goes to the cloud.

**Classify by COMPUTE PROFILE + PURPOSE, not task count** (this is where the rule gets broken). "1-2 archived tasks" is necessary but NOT sufficient for local — a run stays local only if it is *also* fast AND throwaway. It goes to the **cloud** if ANY of these is true:
- it materializes a result you will base a **go/no-go decision** on (representability check, gate, acceptance read) — that's a verification run, not a diagnostic;
- it **trains/distills to convergence** (real `iters`/`epochs`, not a handful) or runs **full-horizon per-cycle search / rollouts** (`search_orderer_episode`, `mpc_search`, planner rollouts, deepcopy-per-candidate);
- it sweeps `eval_seeds > 1`, or spans **multiple tasks / topologies / seeds**;
- it would take more than ~1-2 min wall-clock.

A genuine local smoke has ALL knobs pinned tiny: `horizon ≤ ~12`, `iters ≤ ~5`, `eval_seeds ≤ 1`, 1-2 tasks, finishes in **seconds**. If any knob sits at a "real" value, it is the real run → cloud.

**Naming trap:** calling something a "smoke" — in your plan, a function name, a CLI flag — does NOT make it one. Check the profile against the list above, never the label you gave it. (Failure seen: a `run_representability_smoke` at `--iters 300 --eval-seeds 3 --horizon 100` over 2 tasks with per-cycle search — ~14 heavy search episodes, 18+ min — was run locally because it was *called* a smoke and touched only 2 tasks. Both wrong: it was a decision-gating verification run and belonged on the pod.)

## Parallel work (use the cores)
Inference here is batch-1 and rollouts are sequential Python, so extra cores do nothing for a
single run. Pin BLAS to 1 thread per worker and get throughput by fanning out **independent**
runs, one process per core. `eval.bounded_rollout_orderer --workers N` does this internally
(one `ProcessPoolExecutor` worker per paired episode, `torch.set_num_threads(1)` per worker). Watch the load average against `nproc`: a worker pool
whose children each spawn threads oversubscribes the box and can stall it outright
(DIAGNOSTICS 9).

## Experiments
A full experiment = a question + materialized configs + many runs + a result, kept as **one dir** under `experiments/`. **Read `experiments/README.md` first** — it owns the layout/convention (`spec.json`, `RESULT.md`, `summary.csv`, `configs/` tracked; `artifacts/` = checkpoints/logs via **git-lfs**), including which pinned artifacts must never be deleted. **Read `experiments/HISTORY.md`** for what has already been tried and why each closed branch closed — check it before proposing an arc that was already run. ADRs = design decisions; experiments = empirical results.

Point the driver's `--out-dir` at a fresh `EXP-NNNN-<title>/` so it emits the whole
experiments-dir layout directly (`configs/`, `artifacts/`, `spec.json`, `summary.csv`,
a `RESULT.md` skeleton). Then fill in `RESULT.md`'s Conclusions, add an index row to
`experiments/README.md`, and — if the result closes or opens an arc — a paragraph in
`experiments/HISTORY.md`.

**Off-box**: wrap the same command with the Runpod driver below — `--train` runs it on the
pod, `--pull` brings the EXP dir back:
```
python run_pod_training.py --pod-id <id> --cpu --python python3.12 \
  --train "-u -m <driver module> ... --out-dir /workspace/tokenomics/runs/exp" \
  --pull "/workspace/tokenomics/runs/exp:./experiments/EXP-NNNN-<title>"
```
`-u` keeps the driver's stdout unbuffered (per-cell logs already flush live to their files).

## Remote GPU training (Runpod)
`run_pod_training.py` (repo root) drives a full off-box run: **start pod → rsync code → venv+install → train (detached) → pull results → stop pod**. Pod stop runs in a `finally`, so the pod is stopped even on error / Ctrl-C (the whole point: don't pay for an idle pod). Needs `runpodctl` authed (`runpodctl doctor`), plus `ssh`+`rsync` locally.

### Concrete steps (do these in order)
1. **Get pod id**: `runpodctl pod list`. Note the id; a stopped pod restarts automatically (its `/workspace` volume persists across stop/start).
2. **Stage input checkpoints INTO the synced tree** (the gotcha). The driver rsyncs the **inner package dir** `tokenomics/` (the `pyproject.toml` root, so `pip install -e .` works) — **NOT** the repo root. So repo-root `experiments/EXP-*/artifacts/*.pt` do **not** reach the pod. Any ckpt a run READS must be copied under `tokenomics/` first, e.g. `mkdir -p tokenomics/_pod_ckpts && cp experiments/.../foo.pt tokenomics/_pod_ckpts/`, then reference it on the pod as `/workspace/tokenomics/_pod_ckpts/foo.pt`. Delete `_pod_ckpts/` after. (Runs that only WRITE a ckpt on the pod — smoke/train — don't need this.)
3. **Pick the profile**: GPU (default, `runpod/pytorch:*` image, reuses system CUDA torch) or **CPU** (`--cpu`, `runpod/base:*` image, installs the `[train]` CPU-torch extra). CPU-bound work (search bars, distillation, batch-1 rollout) → `--cpu`; GPU buys nothing there. **On a CPU/base pod add `--python python3.12`** — the base image's python3.8 has no `ensurepip` and venv creation fails.
4. **Choose pod paths**: write outputs under `/workspace/...` (e.g. `--out-dir /workspace/tokenomics/runs/exp0042`) and `--pull REMOTE:LOCAL` them back into a fresh `experiments/EXP-NNNN-*` dir.
5. **Launch** (detached by default — survives SSH drop / laptop sleep; the client auto-reconnects and finishes when the remote exit marker appears; Ctrl-C just detaches):
```
# CPU experiment reading staged inputs, writing an EXP dir, pulled back
python run_pod_training.py --pod-id <id> --cpu --python python3.12 --verify-source-commit \
  --train "-u -m tokenomics.eval.bounded_rollout_orderer \
    --archive   /workspace/tokenomics/_pod_inputs/gate_archive.jsonl \
    --prod-ckpt /workspace/tokenomics/_pod_ckpts/producer_candidate.pt \
    --workers 16 --source-commit {SOURCE_COMMIT} --out-dir /workspace/tokenomics/runs/exp0042" \
  --pull "/workspace/tokenomics/runs/exp0042:./experiments/EXP-NNNN-<title>"
# GPU smoke: default profile, prints the baseline table
python run_pod_training.py --pod-id <id> --train "-m tokenomics.eval.signal_check"
```
6. **Watch / reattach**: live progress mirrors to `train.live.log` (`tail -f`). If the client detaches, reconnect: `python run_pod_training.py --pod-id <id> --attach --remote-log /workspace/train.log --cpu`.
7. **After**: pod auto-stops (unless `--no-stop`); delete any staged `tokenomics/_pod_ckpts/`.

### Existing pod host stuck? Create a fresh pod (`--create-pod`)
When an existing pod's host keeps failing `pod start`, skip `--pod-id` and enrol a **fresh** pod, run, then **stop AND terminate** it (only a pod created by the run is ever removed — a `--pod-id` is only stopped):
```
python run_pod_training.py --create-pod --image <img-with-py3.11+torch+ssh> \
  --vcpu 16 --mem 32 --disk 30 \
  --train "-u -m tokenomics.eval.bounded_rollout_orderer ..." \
  --pull /workspace/tokenomics/runs/exp:./experiments/EXP-NNNN-title
```
- Spec flags default to a **16 vCPU / 32 GB / 30 GB CPU pod** (flavor `cpu5c`, the CPU-bound shape). Override `--cpu-flavor`, `--compute-type GPU --gpu-type ... --gpu-count N` for GPU; `--volume-size`/`--data-center`/`--network-volume-id`/`--community` as needed. `--clone-from <pod-id>` seeds the spec from an existing pod instead of the flags.
- **Create/clone go through the RunPod REST API, not `runpodctl`** — `runpodctl pod create` has no vCPU flag, so a CPU pod would come up at 2 vCPU. REST **v2** (`https://api.runpod.io/v2`; v1 `rest.runpod.io` retired 2026-11-15, host gone): `create_pod` POSTs `/v2/pods` with `cpu: {id: <flavor>, vcpuCount}` (power of two; memory derived from the flavor, cpu5c = 2 GB/vCPU, so `--mem` is informational), `ports` incl. `22/tcp` and `startSsh: true` (v2 has no port default); `--clone-from` reads the template via `GET /v2/pods/<id>` (only REST returns the flavor, `cpu.id`). CPU pods take no persistent volume in v2. API key from `RUNPOD_API_KEY` or `~/.runpod/config.toml` (never logged).
- **Pick the `--image` to skip installing Python/torch.** An image with python3.11+ **and** torch, run WITHOUT `--cpu` (default GPU profile → `--system-site-packages` venv reuses the image's Python+torch) means no `--python python3.12`/ensurepip workaround and no torch download. Image must ship SSH.
- `--keep-pod` = stop but don't terminate (inspect). Ctrl-C on a detached run leaves the created pod up (run continues) and prints the `runpodctl remove pod <id>` to clean up after `--attach`.

### Reference
- `--train "<args>"` = args handed to the pod's `.venv/bin/python` (default: `-m tokenomics.eval.signal_check`). `-u` = unbuffered stdout (live per-iter logs). `--pull REMOTE:LOCAL` (repeatable) rsyncs back before stopping.
- Pod addressed by **id** (existing) or created via `--create-pod`/`--clone-from`; ip/port resolved fresh each run via `runpodctl ssh info` (they change across restarts). Code lands at `/workspace/tokenomics`.
- Skips: `--no-stop` (leave pod up), `--no-sync` (code already on pod), `--no-install`, `--foreground` (legacy blocking stream). `--ssh-key` / `--ready-timeout` override defaults.

## Architecture rules
- **`domain/` stays pure.** No RL, no numpy, no IO, no logging. Just the simulation.
- **`env/` = RL adapter only.** All gym spaces, normalization, reward live here — never in domain.
- **Two shared policies (CTDE)**: one for all producing agents, one for all ordering agents.
- Details (obs/action shapes, reward design) live in ADRs — read `docs/adr/`, don't reinvent.

## Config
- Env built from `config/phase1.json`: `cycleEmission`, `processSheets`, `producerConfigs`, `consumers`.
- `TokenomicsAECEnv(config=None, horizon=100)` — `config=None` loads `phase1.json`. `horizon` = max cycles before truncation.
- Episode ends on **system death** (all producers at 0 capacity, → termination) OR **horizon** reached (→ truncation).
- Domain is **deterministic** (scripted consumers, no RNG). Same policy + same config → same episode. Seed only changes **stochastic** policies (random baseline, RL policy).

## Evaluation (`eval/`)
- **Baselines** = non-RL policies, white-box (read `env.system` directly). Producing: `noop`, `always_restore`, `always_both`, `restore_when_low`, `random`. Ordering: `even_split`, `proportional`, `random`. In `eval/baselines.py`.
- `run_episode(env, prod_policy, order_policy, seed)` → drives one episode, returns metrics from `env.episode_stats` + `capacity_trace`.
- `evaluate(prod, order, seeds, horizon)` → runs many seeds, averages (mean, std).
- `signal_check` → runs a matrix of (producing × ordering) combos → prints comparison table.
- **Metrics**: `cycles` (survival len), `dead%`, `cons✓` (consumer orders fulfilled = the goal), `return`, `capmin` (lowest capacity = collapse warning).
- **Why it exists**: prove env poses a learning problem — a sensible policy must clearly beat do-nothing. Strongest baseline = the bar RL must clear (see plan for target numbers).
- **Gate harness** (`eval/gate.py` pure arithmetic + verdict, `eval/gate_cli.py` driver; ARCHITECTURE.md §7.2). Inputs: world registry `eval/registry/worlds_v2.json` (`eval/registry.py`), roster `eval/registry/roster_v2.json` (`eval/roster.py`), side-effect params `eval/registry/side_effect_params_v2.json` (X, Y, q; content-hash version). Packaged default = EXP-0047 frozen v2 set (add-shocks-i-drift task 10.1): screened sparse-wide registry with `shocks-i` on the shocked worlds, 6-member roster (the five `entity_planner` members of v1 + `entity_planner/shock_reactive`, frozen, R=5), X 0.7516 / Y 0.7302, all three with `screened_on` = the draft hash; the drafts come from `build_worlds_v2()` / `build_roster_v2()`. The v1 set (EXP-0044 attempt-2: 5-member roster, X 0.7297 / Y 0.7681; drafts `build_worlds_v1()` / `build_roster_v1()`) stays packaged; select it by passing all three paths (`--registry .../worlds_v1.json --roster .../roster_v1.json --params .../side_effect_params_v1.json`). `--mode recompute` reads only the run's `spec.json`, never the defaults. Both packaged registries are screens: a screen needs a draft (`python -m tokenomics.eval.registry --write-draft --draft-version 2 --out <path>`, plus the draft roster `build_roster_v2().to_json()`). Report (cloud for real runs; `--split sealed` needs `--preregistration`):
  ```
  python -m tokenomics.eval.gate --mode report --subject portable --prod-ckpt P.pt --orderer-ckpt O.pt \
    --split development --workers 16 \
    --source-commit {SOURCE_COMMIT} --out-dir EXP-NNNN-title          # on the pod; locally: --verify-source-commit
  python -m tokenomics.eval.gate --mode recompute --out-dir EXP-NNNN-title   # rebuild verdict from episodes.csv, MATCH/MISMATCH vs verdict.json
  python -m tokenomics.eval.gate --mode screen --registry DRAFT_worlds.json --roster DRAFT_roster.json [--prune] --q 0.05 --workers 16 --source-commit {SOURCE_COMMIT} --out-dir EXP-NNNN-title
  ```
  Screen = roster only on development gate worlds; reserves run on demand (`--reserves on-demand`, default: later waves run only the reserves needed to replace zero-baseline worlds, fixed order; `eager` = all up front, same frozen files; `none` = dry runs only). Order: zero-baseline replacement → headroom per family×size (median argmax fill < registry `saturation_ceiling`; failure → exit 3, no `frozen/`) → optional pruning → X/Y = nearest-rank q-quantiles of the argmax member's run-down / fill rates. Writes candidate `frozen/{worlds,roster,side_effect_params}_v<n>.json` (tag `v<n>` from the input registry's name: `worlds-v2` → v2; params named `side-effect-params-v<n>`), `screening.json`, `headroom.csv`. From v2 on, all three frozen files (and `spec.json`) record `screened_on` = the draft registry's hash and the frozen roster is named `roster-v<n>`; v1 output is unchanged (no `screened_on`). A real report admits a v2+ set only when registry, roster and parameters carry the same `screened_on` (`gate_cli.version_set_problem`); a mixed set, e.g. registry v2 with roster v1 or with another screen's files, is refused naming the file (add-shocks-i-drift D8/D10).
  Probe (task 10.2, D10 retuning evidence; never an acceptance read): `--mode probe --scales 1.0,0.9 --families dense --members a/b,c/d --replicates 1 --episodes-per-world 3` → per-scale `scale-<s>/` runs (generator refs carry `capacity_scale`, omitted when 1.0) + `probe_headroom.csv` + `probe.json`. Families carry a recorded `capacity_scale` (neutral 1.0) that multiplies capacity, `restores`, `increases`.
  A real report needs a frozen roster, a screened registry, a 40-hex source commit and no filters. Anything else needs `--dry-run` (smoke; marked "not an acceptance read" in `spec.json`/`RESULT.md`): filters `--sizes --families --regimes --max-worlds --max-members --episodes-per-world --replicates`; `--subject baseline:<producing>/<ordering>` runs without checkpoints. Rerun on the same `--out-dir` resumes only if every pin (inputs, source tree+commit, job grid) matches. Writes `spec.json` (pins, provenance), `episodes.csv`, `worlds.csv`, `regimes.csv`, `verdict.json`, `resilience.csv`, `contract_failures.csv`, `RESULT.md`.
- **Contract failures** (`eval/contract.py`, add-shocks-i-drift D10): a job that raises, an observation or a policy action (checked before decode) outside its space (shape, dtype, bounds, NaN/inf), or an episode whose agents were not all latched terminated/truncated in the step loop (`runner.run_episode(monitor=...)`; never inferred from `cycles`) is a `job` row; a checkpoint that does not hash or load in the parent, or a digest mismatch, is a `run` row. Rows go to the append-only `contract_failures.csv` (header-only = 0 failures); the other jobs finish. Any row (also from an earlier session in the same `--out-dir`) or a missing episode row makes the run `invalid` in `spec.json` + `verdict.json`, never a verdict from partial rows; exit status 2, `--mode recompute` too. Death and low value are not contract failures.
- **Gate stats** (`episode_stats` keys): `consumer_ordered_units` / `consumer_fulfilled_units` (per consumer, orders placed in played cycles); `consumer_fill_rate` (fulfilled/ordered, None if ordered 0); `r_start` / `r_end` (mean current/max capacity ratio after reset / last played cycle; run-down check `r_end ≥ X·r_start`); `inversion_inverted_pairs` / `inversion_differing_pairs` / `inversion_rate` (completed order cheaper per unit than a rejected one, same cycle+product); `min_capacity_ratio` (min r over played cycles); `min_spare_fraction` (min 1 − accepted/capacity over producer-cycles); `investment_rejection_rate` / `consumer_rejection_rate`; `holding_units_per_cycle`; `demand_digest` (hash of the episode's demand schedule; must match across subjects); `shock_digest` / `shock_events` (hash and length of the episode's shock schedule; the digest must match across subjects, and a shock-free twin's schedule is empty); `consumer_fulfilled_units_trace` (consumer units completed per played cycle; resilience input).
- **Shocks in the gate** (add-shocks-i-drift D10; ARCHITECTURE.md §7.2). `episodes.csv` rows add `shock_digest`, `shock_events`, and on candidate + twin rows only `shock_schedule` (canonical JSON, hashes to the digest) and `fulfilled_trace`. A CSV without these four columns (v1 reports, EXP-0045) reads as shock-free. On a world whose config has shocks every candidate episode gets a **shock-free twin** row (subject `twin:candidate`; same seeds, demand digest must equal the shocked episode's); twin rows never enter the hindsight baseline or the verdict. `resilience.csv` (one row per candidate episode × shock: kind, producer, start/end, magnitude, recovery, `dip_units`, overlap) is written with the report and rebuilt + compared by `--mode recompute` (MATCH needs both verdict and resilience). Not an acceptance clause. `--regimes calm,shocked` = report/screen dry-run filter. Test-only profile `shocks-i-smoke` (`eval/shock_profiles.py`: `shocks-i` with onsets at cycles 2–8, for horizon-12 smokes) is refused without `--dry-run` (probe: always).
- **M2 exit driver** (`eval/shock_contract.py`, add-shocks-i-drift D11): `python -m tokenomics.eval.shock_contract --prod-ckpt P.pt --orderer-ckpt O.pt [--champion champion.json] --workers 8 --source-commit {SOURCE_COMMIT} --out-dir EXP-NNNN-title` runs the `portable` stack on registry v2 development shocked gate worlds (80 episodes) and the flat `champion.json` stack on `build_scale_config(t, depth=3)`, t = 6–9, with `shocks-i` applied (40 episodes), each episode with its shock-free twin, horizon 100, unretrained; writes `spec.json`, `episodes.csv` (gate row format), `resilience.csv`, `summary.csv`, `contract_failures.csv`, `RESULT.md`. The exit holds (exit 0) when `contract_failures.csv` has no rows and no row is missing; else exit 2. Deaths, units and resilience are reported, never gating. `--dry-run` allows `--stacks --sizes --worlds-per-size --episodes-per-world`, another `--horizon` and `--shock-profile shocks-i-smoke`. Locally use `--workers 1` (a torch import per spawned worker thrashes the small box).
- **Routing audit (EXP-0048)** (`eval/routing_audit.py`, add-m3-development-audit D2): `python -m tokenomics.eval.routing_audit --workers 16 --source-commit {SOURCE_COMMIT} --out-dir EXP-NNNN-title` runs `entity_planner` with every roster v2 router (its recorded contract; `random` R = 5 with the gate replicate seeds) and every `eval/routing_diagnostics.py` `DIAGNOSTIC_ROUTERS` entry (joint_stack; stochastic ones R = 5; never in `ORDERING_BASELINES`) on all registry v2 development world-episodes, routing tracer on; writes `spec.json`, `episodes.csv` (gate rows + `trace_*` columns), `routing_metrics.csv`, `edge.csv` (per-episode edge, per-cell recovered fraction, the 0.8 / 2-of-3-cells rule, the (f) whole/split 2×2, the (e) replicate check), `contract_failures.csv`, `RESULT.md`; exit 2 on contract failures or missing rows. `--dry-run` allows `--sizes --regimes --max-worlds` (per size × regime cell) `--episodes-per-world --routers --replicates --horizon --shock-profile shocks-i-smoke`.
- **Headroom atlas (EXP-0051 / EXP-0052)** (`eval/atlas.py`, add-m3-development-audit D12; DIAGNOSTICS 20): `--mode screen` plays the world-space sample (512 worlds at 12 after D12's reduction step 1, sizing.md §EXP-0051; 128 at 42; 1 episode, plus the 8 EXP-0050 anchors) with the blind arms and the reach arms through `routing_audit`'s job path, per world-episode bounds B2 / B_base and the input-output B_lp / B_lp_base (task 4.7; scipy via the `lp` extra, a real run refuses without it), provisional classes, the deterministic selection and the split (`worlds.csv`, `selection.csv`, `coverage.csv`, `anchors.csv`); needs `--exp0050-episodes` (EXP-0050's `episodes.csv`, staged under `tokenomics/` for the pod), `--prod-ckpt`, `--orderer-ckpt`. `--mode confirm --screen-dir <screen>` reruns the selection on fresh seeds with `portable` added, reclassifies with the pooled noise floor (task 5.3: median-based `mad_sigma` spreads; a fixed bar or reach arm that dies → collapse) and writes `deciding_check.csv` and `atlas_v2.json` (its own out dir only). `--mode reclassify --confirm-dir <confirm> --out-dir <derived>` classifies a recorded confirm's rows again under the current rules, offline, never writing the confirm dir (EXP-0052 → `reclassified/atlas_v2.json`, what PoC-A/C read). B2 below a played arm = run invalid (exit 2). `--dry-run` allows `--sizes --worlds-per-size --arms --replicates --horizon --shock-profile shocks-i-smoke`.
- **Teacher audit (EXP-0053)** (`eval/teacher_audit.py`, add-m3-development-audit D5): `python -m tokenomics.eval.teacher_audit --atlas <EXP-0052>/reclassified/atlas_v2.json --orderer-ckpt orderer_scorer.pt --workers N --source-commit {SOURCE_COMMIT} --out-dir EXP-NNNN-title` runs the pre-registered sample (atlas v2 train split, 12 producers, 6 hard + 6 open, patterns cyclic / iid / drift / burst / seasonal, the confirm's first episode seed) with arms `floor` (`round_robin`), `d2` (EXP-0042 search at depth 2 over `round_robin`; candidates = whole order to each eligible producer + the trained orderer's row; ADR-0056 posterior forks, one scenario on deterministic-future worlds) and the clairvoyant bound `ub` (shocked / stochastic-demand worlds only; hidden information), plus the blind and reach arms on the same world-episodes (digest pairing). `bounded_rollout_orderer` takes the scenario source / floor / candidate set as parameters (EXP-0042 defaults unchanged). Writes `spec.json`, `episodes.csv`, `ratios.csv`, `teacher_decisions.csv`, `contract_failures.csv`, `RESULT.md` (never an acceptance read). Refuses > 42 producers, non-train and hit / switch worlds. `--reduction step2` (real runs too) = D5 reduction step 2 with `ub` kept, the EXP-0053 sample (sizing.md §EXP-0053). `--dry-run` allows `--worlds --max-worlds --arms --baseline --replicates --horizon --shock-profile shocks-i-smoke --max-search-actions`. Teacher episodes run without the routing tracer: its hook is a closure that a fork's deepcopy shares with the live system; the search refuses a traced env (DIAGNOSTICS 22). **PoC-C (EXP-0054, D6)**: `--poc c --prod-ckpt producer_candidate.pt --orderer-ckpt orderer_scorer.pt [--reuse-t <EXP-0053 dir>]` runs the role-swap arms S (portable stack), A (portable producer + `d2`, rollouts with the portable producer), B (`entity_planner` + portable orderer), T (`entity_planner` + `d2`) on the shocked worlds of PoC-A's sample as run (step 2: 12-0060, 12-0111, 12-0344); a real run needs the registered checkpoint SHA-256s (EXP-0035 `8b51b77c…`, EXP-0012 `d25388bf…`). T reuses EXP-0053's rows only when `teacher_path_fingerprint` (every package `.py` whole, `teacher_audit.py` by its `TEACHER_PATH_DEFS` only) equals the registered `EXP0053_TEACHER_PATH` and the T-shaping pins match; else T is rerun and compared (`t_reproduction` in `spec.json`). Writes `attribution.csv` (`role_attribution`). `--dry-run` allows `--worlds --max-worlds --arms --horizon --shock-profile shocks-i-smoke --max-search-actions`. **DIAGNOSTICS 19 split check (EXP-0056, D13)**: `--poc split --orderer-ckpt orderer_scorer.pt --reference <EXP-0053 dir> --reference <EXP-0054 dir>` plays PoC-C's 3 shocked world-episodes with `entity_planner` and arms TR (trained orderer), TW (`trained_whole`: its scores, each order whole to the argmax), RS (`trained_split_rotating`: its split profile on `round_robin`'s receivers), RR (`round_robin`), RW (`random_whole`, R = 2), all traced plus `lead_receiver_change_share_*` (rotation over time) and `lead_concurrent_top_share_*` (spread across concurrent orders); the wrappers are `routing_diagnostics.TRAINED_WRAPPERS`, outside the roster and `DIAGNOSTIC_ROUTERS`. Writes `split_check.csv` (`split_world` / `split_reading`: f / f+b / b / joint / neither / no_gap), `manipulation.csv` (realized split / receiver measures per world and arm against TR's; reported, never gating) and `spec.json` `reproduction`; a reference digest mismatch invalidates the run. A real run needs the registered atlas and orderer SHA-256, the frozen roster, horizon 100, a 40-hex source commit, at least one `--reference` and no filters; `--dry-run` allows `--worlds --max-worlds --arms --horizon --shock-profile shocks-i-smoke`.
- **Deployed-path cost (PoC-B, EXP-0055)** (`eval/deployed_cost.py`, add-m3-development-audit D7): `python -m tokenomics.eval.deployed_cost --prod-ckpt producer_candidate.pt --orderer-ckpt orderer_scorer.pt --workers N --source-commit {SOURCE_COMMIT} --out-dir EXP-NNNN-title` times the portable stack under `joint_stack_env` on calm `sparse_wide` worlds in five exclusive stages (`obs`, `forward`, `decode`, `domain` = `start_ordering` + `complete_cycle`, `harness`; wrappers in the driver, never in `domain/`; the three policy-side stages also charged per role, producer / orderer) over 8 cells (P 12/24/42 at E 2; E 2/4/7/14 at P 42; k_c 1/2/4 at P 42, E 4), horizon 20, 3 world seeds, 3 repeats; writes `spec.json` (checkpoint pins, host incl. affinity / cgroup quota), `timings.csv`, `cells.csv`, `slopes.csv` (log-log OLS per axis × measure × stage; measures per decision pooled / per producer / per orderer decision and per cycle; a per-decision slope > 1.1 on the fanout / consumer axis = "Superlinear stage", per-cycle never flagged), `RESULT.md`. A real run needs the registered checkpoint SHA-256s (EXP-0035 `8b51b77c…`, EXP-0012 `d25388bf…`), the full grid and horizon 20. P > 42 is refused, no override. `--workers` ≤ usable vCPU − 2 (min 1). `--dry-run` allows `--cells P<p>-E<e>-k<k> --seeds --repeats --horizon`.
- **Decoder check (EXP-0057)** (`eval/decoder_check.py`, add-m4-orderer-redesign D3): `python -m tokenomics.eval.decoder_check --atlas <EXP-0052>/reclassified/atlas_v2.json --orderer-ckpt orderer_scorer.pt --exp0052-episodes <EXP-0052>/artifacts/episodes.csv --exp0056-episodes <EXP-0056>/artifacts/episodes.csv --workers N --source-commit {SOURCE_COMMIT} --out-dir EXP-NNNN-title` plays `entity_planner` with arms TR (trained orderer), TS (`trained_sampled_whole`, R = 2), MWWk (`mww_keyed`, R = 2), MWW (`makeable_weighted_whole`, R = 2, atlas seeds), TW (`trained_whole`), RR (`round_robin`) on `routing_audit`'s job path, tracer on, `set_draw_key` per job (a keyed job without a key is a contract failure), on the atlas v2 train worlds with ρ > 0.28, not `collapse` (23 at 12, 14 at 42), at the confirm's seeds (71 world-episodes, 639 jobs, run longest-first). Readings (12 producers only; the 42 table is reported): primary `no_gap` → `decoder` → `decoder_partial` → `not_decoder` (the licence), fidelity `faithful` → `mixed` → `fidelity_loss` → `beyond_target`, dispersion `history_differs` / `history_flat` (count 0 = undefined, skipped; `borderline` within ±0.02 of a line; producer-stream / vs-rest / unit-weighted alternatives reported); floors per comparison = max(atlas `noise_floor`, own 3·SE with ≥ 2 paired observations). Writes `spec.json`, `episodes.csv` (+ `arm`, score-fidelity cells), `decoder_check.csv`, `fidelity.csv`, `dispersion.csv`, `reading.json` (interpretation table, KL target, 1.2 prediction), `reproduction.csv` (TR / TW / RR vs EXP-0056, TR / RR / MWW vs EXP-0052), `routing_metrics.csv`, `contract_failures.csv`, `RESULT.md`; exit 2 on contract failures, missing rows, digest differences or a reproduction mismatch. A real run needs the registered atlas, EXP-0012 and both reference `episodes.csv` SHA-256s, horizon 100, a 40-hex source commit and no filters; resumes on the same `--out-dir`. `--dry-run` allows `--worlds --max-worlds --arms --horizon --shock-profile shocks-i-smoke` (references optional). Locally `--workers 1`.
- **uTWF arm compare (EXP-0067)** (`eval/decoder_check.py --mode arm-compare`, add-m4-orderer-redesign task 5.5): `python -m tokenomics.eval.decoder_check --mode arm-compare --arm utwf --atlas <EXP-0052>/reclassified/atlas_v2.json --orderer-ckpt orderer_scorer.pt --exp0057-episodes <EXP-0057>/artifacts/episodes.csv --workers N --source-commit {SOURCE_COMMIT} --out-dir EXP-NNNN-title` replays every EXP-0057 world-episode (23 + 14 worlds, 71 world-episodes) with uTWF (`routing_diagnostics.utwf`, a `DIAGNOSTIC_ROUTERS` entry, not in the roster: the unsplittable Tidal Water Filling of Goren / Vargaftik / Moses, DISC 2020, Definition 2 Eq. (29), from local information only: the agent's own order quantity a^(m), the product's static stream count M_p, the producers' `makeable_qty_now` as queues Q_n = max m − m_n; one keyed draw per agent and product with MWWk's key, its orders whole to the drawn producer; notes/5.5.md), R = 2, EXP-0057's draw keys, plus one RR replay per world-episode (213 jobs); RR, MWWk and TS are EXP-0057's recorded rows, never rerun. Reading (`reading.json`, 12 producers decide, 42 reported): `utwf_strongest` if uTWF − RR and uTWF − MWWk both have mean_w(diff) > mean_w(floor_w) (D3 floors, n = 1 rule) AND uTWF loses to RR beyond floor_w on ≤ 1/6 of the worlds, else `utwf_not_better`. Writes `spec.json`, `episodes.csv`, `compare.csv`, `neutrality.csv`, `routing_metrics.csv`, `reading.json`, `contract_failures.csv`, `RESULT.md`; exit 2 on contract failures, missing rows, digest differences (across arms or vs EXP-0057) or an RR row that differs from EXP-0057's (`exp0057_neutrality`). A real run needs the registered atlas, EXP-0012 SHA-256 (pinned only; no arm plays it) and EXP-0057 `episodes.csv` SHA-256, a frozen roster, horizon 100, a 40-hex source commit and no filters; resumes on the same `--out-dir`. `--dry-run` allows `--worlds --max-worlds --horizon --shock-profile shocks-i-smoke` (reference and orderer optional). The default `--mode check` is EXP-0057's driver, unchanged.
- **Split-need re-test (EXP-0066)** (`eval/split_need.py`, add-m4-orderer-redesign task 4.5; task 4.4's probe ported): `python -m tokenomics.eval.split_need --atlas <EXP-0052>/reclassified/atlas_v2.json --orderer-ckpt orderer_scorer.pt --exp0057-episodes <EXP-0057>/artifacts/episodes.csv --workers N --source-commit {SOURCE_COMMIT} --out-dir EXP-NNNN-title` replays every EXP-0057 world-episode (23 + 14 worlds, 71 world-episodes) with arms TS (`trained_sampled_whole`) and MWWk (`mww_keyed`), R = 2, on EXP-0057's job path and draw keys (284 jobs, longest-first), tracer plus a read-only observer (each producer's `produce` and `System.complete_cycle` wrapped in `eval/`, never in `domain/`). Each consumer / producer unit lost to `no_fit` goes to the class of its last `no_fit` bid at that bid's auction: choice-fixable (another declaring, non-outage producer's leftover holds the whole sub-order), split-needed (only the leftovers together, per type) or unfillable. Counts: **joint** = the yardstick (a cycle's `no_fit` bids claim the leftovers in price order); per-order L, price-insertion P and whole-sub-order `units` reported. Pre-registered reading (`reading.json`): deciding arm MWWk, TS reported; per size, pooled completion-corrected split-needed units (joint × the run's completed / accepted consumer bid units) / pooled filled consumer units; `split_needed` if ≥ 5% at 12 or at 42 (split design to the user before group 6), else `whole_suffices`. Writes `spec.json`, `episodes.csv` (gate rows + `trace_*` + `arm` + `sn_*`), `split_need.csv`, `split_need_worlds.csv` (per-world shares, never deciding), `neutrality.csv`, `reading.json`, `contract_failures.csv`, `RESULT.md`; exit 2 on contract failures, missing rows, digest differences, an observer row whose classes do not sum to the traced `no_fit` loss or whose auction replay disagrees (`split_need_consistency`), or a row that differs from its EXP-0057 row (`exp0057_neutrality`). A real run needs the registered atlas, EXP-0012 and EXP-0057 `episodes.csv` SHA-256s, horizon 100, a 40-hex source commit and no filters; resumes on the same `--out-dir`. `--dry-run` allows `--worlds --max-worlds --arms --horizon --shock-profile shocks-i-smoke` (reference optional). Locally `--workers 1`.
- **RL fork audit drivers (add-rl-fork-audit)**: three drivers, each pinned to its pre-registration in `train/registry/` (v21 / v22 / v23; `--mode freeze` rewrites the file from the code, then re-pin the SHA). A real run refuses without the pin, on any input or checkpoint hash mismatch, or without a 40-hex `--source-commit`; `--dry-run` output is marked "not a reading". Real runs go to the pod (tasks 3.1 / 5.1 / 7.1 / 8.1; exact commands and staging in the change's `notes/2.2.md`, `4.2.md`, `6.6.md`). Dry runs below run from `tokenomics/`; locally `--workers 1`.
  - Stage 0a `eval/rollout_target_reread.py --labels <EXP-0040 continuation_labels.csv> --source-commit {SOURCE_COMMIT} --out-dir D`: parity with EXP-0040's `metrics_by_task.csv` (1e-6, else `invalid`, exit 2), then cross-half regret → `reading.json` (`usable` / `not_usable`), `spec.json`, `parity_by_scope.csv`, `crosshalf_by_task.csv`, `crosshalf_by_seed.csv`, `k_curve.csv`. Dry run (first N rows; `git lfs pull --include "experiments/EXP-0040-rollout-target-stability/artifacts/*"` first): `../.venv/bin/python -m tokenomics.eval.rollout_target_reread --dry-run --max-rows 2000 --labels ../experiments/EXP-0040-rollout-target-stability/artifacts/continuation_labels.csv --out-dir /tmp/reread-dry`
  - Stage 0b `train/m6_e5.py --exp0130 A --exp0129 B [--npz-0130 --npz-0129] --source-commit {SOURCE_COMMIT} --out-dir D`: E3's n80 reproduced first (384 / 96, else `invalid`), then E5 (within-seed state control variate; ridge + random-feature model, cross-fitted by seed halves) → `reading.json` (`helps` / `partial` / `no_help`), `advantage_moments.json`, `spec.json`. Dry run (one seed's four siblings, in-sample; needs the local npz): `../.venv/bin/python -m tokenomics.train.m6_e5 --dry-run --exp0130 ../experiments/EXP-0130-m6-power-f40-gates/artifacts --out-dir /tmp/e5-dry` (`--dry-seed world|episode`).
  - Stage 1 `train/m6_fork_audit.py` (inputs `--training-dir` EXP-0058 `bar`, `--atlas` EXP-0052 reclassified v2, `--exp0110` its artifacts dir, `--turn-models` EXP-0126 `models.pt`, `--start-models` EXP-0110 `start_models.pt`): `--mode timing` (7.1: main and control each on their median-cost and slowest forkable world-episode by EXP-0130's recorded episode time, costs scaled to the arm's recorded mean, the larger taken; p42 on one world; v23 pins the picks → `timing.json` with the recorded inputs; exit 2 on an inexact null fork); `--mode size --timing T --billed-vcpu-h B --out-dir D` (sizing.md's rule, arithmetic only → `sizes.json`; refuses, exit 2, a timing with inexact null forks or off the registered picks; exit 3 below the 250 second-future floor); `--mode run --sizes sizes.json --advantage-moments M` (census → `plan.json` → `segments/`, resumable; `reading.json` with one reading per group `gates` / `accept_turn` / `routing` and `coordinated_only`, `fork_rows.jsonl`, `census_summary.json`, `spec.json`, `RESULT.md`; exit 2 = `invalid` on an inexact null fork, a missing row or a base mismatch); `--mode recompute --out-dir D` (MATCH 0 / MISMATCH 2). Every refusal exits 2. Dry-run filters `--arms --max-worlds --worlds --horizon --max-forks --max-coord --sf-classes --sf-share`: `../.venv/bin/python -m tokenomics.train.m6_fork_audit --mode run --dry-run --training-dir ../experiments/EXP-0058-es-gradient-probe/bar --atlas ../experiments/EXP-0052-headroom-atlas-confirm/reclassified/atlas_v2.json --exp0110 ../experiments/EXP-0110-m6-stage0/artifacts --turn-models ../experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt --start-models ../experiments/EXP-0110-m6-stage0/artifacts/start_models.pt --arms main --worlds 'ws-atlas-v1-12-0139|1722148477' --horizon 12 --max-forks 1 --max-coord 0 --sf-classes restore --sf-share 1.0 --out-dir /tmp/fork-audit-dry` (9 forks incl. one null fork and one second-future pair, ~20 s).
- **Credit-horizon direction test (add-credit-horizon-test)** (`train/m6_credit_horizon.py`; same five inputs as the fork audit's Stage 1): per role (gates, orderer) the E3 gradient at γ 0.5 / 0.8 / 0.99 + one random direction, KL-matched steps (+0.1, +0.3, −0.3), each played as a deployed arm against the base and a zero-step arm. Pinned to `train/registry/m6_prereg_v24.json` (`PREREG_V24_SHA256`; `--mode freeze` with the five input flags rewrites it from the code and prints the SHA, then re-pin; any change also voids `sizes.json`). A real run (timing, run) refuses (exit 2) when v24 misses its pin, when the code's document on v24's lists differs from the file, when the rebuilt world-episode lists differ from the frozen ones (evaluation list: a prefix), on any input / checkpoint hash mismatch, or without a 40-hex `--source-commit`. Real runs go to the pod (tasks 2.1 / 3.1; exact commands and staging in the change's `notes/1.5.md`). Modes: `--mode timing` (one gradient seed, three arms, one calibration per role → `timing.json`; exit 2 when a zero-step arm is not exact); `--mode size --timing T --billed-vcpu-h B --out-dir D` (sizing.md's rule, arithmetic only → `sizes.json`; exit 3 / `run: false` below the floors; refuses a timing whose zero steps were not exact, or a dry timing for a real size); `--mode run --sizes sizes.json` (`plan.json` → `grad/` npz → `directions.npz` → `calibration/` → `steps.json` → `eval_plan.json` → `segments/`, resumable; `eval_rows.jsonl`, `reading.json` with per role `aligned` / `myopic_trap` / `flat`, `horizon_matters`, the underpowered flag and Part A `reproducible` / `not_reproducible`, `spec.json`, `RESULT.md`; exit 2 = `invalid` on a zero-step arm that differs from the base or a missing / doubled row); `--mode recompute --out-dir D` (MATCH 0 / MISMATCH or invalid 2); `--mode preflight --out notes/preflight.md` (usable fresh world-episodes; exit 2 below 240). Dry-run filters (`--dry-run`, output marked "not a reading") `--horizon --grad-episodes --siblings --eval-episodes --zero-episodes --tempered-episodes --roles --directions --steps --kl-decisions --calibration-seeds`: `../.venv/bin/python -m tokenomics.train.m6_credit_horizon --mode run --dry-run --training-dir ../experiments/EXP-0058-es-gradient-probe/bar --atlas ../experiments/EXP-0052-headroom-atlas-confirm/reclassified/atlas_v2.json --exp0110 ../experiments/EXP-0110-m6-stage0/artifacts --turn-models ../experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt --start-models ../experiments/EXP-0110-m6-stage0/artifacts/start_models.pt --horizon 12 --grad-episodes 2 --siblings 2 --eval-episodes 2 --zero-episodes 1 --tempered-episodes 0 --directions g0.8 --steps +0.3 --calibration-seeds 1 --kl-decisions 100 --workers 1 --out-dir /tmp/credit-horizon-dry` (8 evaluation rows, both zero arms exact, ~50 s, ~0.7 GB). **Random-direction check (design.md D12, task 4.1)**: `--mode random-check --reference <EXP-0134 artifacts/run> --sizes S` (+ the five input flags) plays random gates directions k = 1..4 at + KL 0.1 / 0.3 on EXP-0134's 192 evaluation world-episodes (base re-played, must equal EXP-0134's rows, else `invalid` exit 2; zero step on 8; flip ON / OFF per gate type) → `reading.json` gain `perturbation_gain` / `no_general_gain` on the 4 new directions only (k = 0 and D = P(g0.5) − R reported, never deciding); pinned to `train/registry/m6_prereg_v25.json` (`PREREG_V25_SHA256`, links v24; `--mode random-check-freeze --reference R --timing T` rewrites it); `--mode random-check-size --timing <EXP-0134 timing.json> --billed-vcpu-h B --out-dir D` (no cut; exit 3 over the limit); `--mode recompute` reads a check directory too. Dry run (reference = a tiny dry v24 run; filters `--eval-episodes --zero-episodes --directions random1.. --steps`): command in the change's `notes/4.1.md`. **Fresh contrast (design.md D13, task 5.1)**: `--mode fresh-contrast --exp0134-run <EXP-0134 artifacts/run> --exp0135-run <EXP-0135 artifacts/run> --sizes S` (+ the five input flags) plays the base, g0.5 and random k = 0..4 at + KL 0.1 / 0.3 with the references' directions and ε (byte copies, never re-estimated or re-calibrated) and one zero step on 192 fresh world-episodes (stage `m6-credit-horizon-contrast`) → `reading.json` `gradient_beats_random` / `gradient_equals_random` / `gradient_below_random` on D = P(g0.5) − R5 (rank and side-effect clauses named); pinned to `train/registry/m6_prereg_v26.json` (`PREREG_V26_SHA256`, links v24 + v25; `--mode fresh-contrast-freeze` rewrites it); `--mode fresh-contrast-size --exp0134-run --exp0135-run --billed-vcpu-h B --out-dir D` (the references' measured costs, no cut, exit 3 over the limit); `--mode fresh-contrast-preflight --out F`; `--mode recompute` reads a contrast directory; dry run (references = the dry v24 run and dry check above; filters `--eval-episodes --zero-episodes --directions --steps`): command in the change's `notes/5.1.md`.
- **M6 independent read (add-m6-independent-read)** (`train/m6_indep_read.py`; inputs `--turn-models` EXP-0126 `models.pt`, `--start-models` EXP-0110 `start_models.pt`, `--ledger` the held-out ledger): F40 + v15 turn heads (`f40_v15`, deciding) against the bar `k5_rf5` + MWWk on fresh worlds (atlas name `m6-indep-v1`, pools 192 / 96 in draw order, targets 48 / 24, floors 36 / 16 at 12 / 42 producers, horizons 100 / 200; reported arms `f40_def`, `imit`). Two stages, never sharing a seed: `m6-indep-screen` (the bar only; selection only: ρ > 0.28, bar alive, bar fill < 0.95, in waves → `selection.json` + `selection_lock.json`) and `m6-indep-read` (every arm, the bar included; the only reading rows; a reading row of another stage = invalid). Pinned to `train/registry/m6_prereg_v27.json` (`PREREG_V27_SHA256`; `--mode freeze --turn-models T --start-models S` rewrites it from the code and prints the SHA, then re-pin, update the pending ledger entry's `prereg` and redo timing / size, both carry the pin). Editing a frozen constant, a fingerprinted function (`code_fingerprints`: jobs, draws + reserved set, load filter, sampling + seeds, selection, validity, size rule, reading), the reserved sources or a hashed input (side-effect params, registry v1 / v2) voids v27. A real timing or run refuses (exit 2) when v27 misses its pin or differs from the code, on a checkpoint hash mismatch, without a 40-hex `--source-commit`, or with a filter; a real size on a v27 problem, a dry timing or one not timed under the pin; run also without a real `sizes.json` sized under the pin, or unless the ledger (`experiments/m6_heldout_ledger.json`) holds exactly one pending `held-out/m6-indep-v1` entry with v27 and both checkpoint SHAs and none closed (one shot). On the pod pass `--ledger` the staged copy (the default repo-root path is not synced). Real runs go to the pod (tasks 2.1 / 3.1; staging, watchdog pulls and blind resume in the change's `notes/1.5.md`). Modes: `--mode timing` (timing worlds `m6-indep-v1-timing`, stage `m6-indep-timing`; every arm per size + the bar on a screening episode, offline load-filter counts → `timing.json`; exit 2 on a failed job, missing arm or digest difference); `--mode size --timing T --billed-vcpu-h B --out-dir D` (arithmetic only, cuts `imit@42` → `f40_def@42` → worlds@42 → `imit@12` → `sizes.json`; exit 3 / `run: false` when the read must not run); `--mode run --sizes sizes.json --ledger L` (`run.json` pins, `segments/screen_NNNN.jsonl` / `read_NNNN.jsonl`, `rows.live.jsonl`, resumable blind on the same `--out-dir`; `screen_rows.jsonl`, `episode_rows.jsonl`, `reading.json` with per size and arm `better` / `parity` / `short` (g vs the bar, floor 3 SE over worlds, guards deaths / run-down / starvation) and overall `confirmed` / `confirmed_12_only` / `confirmed_42_only` / `not_confirmed` from `f40_v15`, maps / reward terms / effects never deciding; `RESULT.md`; exit 2 invalid, 3 below a floor or `run: false`); `--mode recompute --out-dir D` (MATCH 0 / MISMATCH or invalid 2). Dry-run filters (`--dry-run`, stages salted `-dry`, output marked "not a reading") `--pools --targets --floors` (`12:4,42:3` form; `--pools` keys = sizes played) `--horizon --arms --episodes --shock-profile shocks-i-smoke`: `../.venv/bin/python -m tokenomics.train.m6_indep_read --mode run --dry-run --horizon 12 --pools 12:2 --targets 12:2 --floors 12:1 --episodes 1 --arms f40_v15 --shock-profile shocks-i-smoke --workers 1 --turn-models ../experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt --start-models ../experiments/EXP-0110-m6-stage0/artifacts/start_models.pt --out-dir /tmp/indep-read-dry` (1 world kept of 2, 4 reading rows, digests equal, reading `undefined` with one world; `--pools 12:4` keeps 2 and reads; ~15 s, ~0.7 GB).

## Conventions
- New design decision → write an ADR in `docs/adr/`.
- New baseline → add to the dicts in `eval/baselines.py` so `signal_check` picks it up.
- New domain term → add to the *Domain Language* section at the bottom of this file.
- New diagnosed failure cause / diagnostic tool → add an entry to `docs/DIAGNOSTICS.md` (problem in plain English + check + outcome branches).
- Empirical findings → write/update the relevant `experiments/EXP-NNNN-*` record and index.
- Roadmap or target changes → update the relevant design/plan document.
- **After every task done → update the record it belongs to.** An empirical finding updates
  the `experiments/EXP-NNNN-*/RESULT.md` and the `experiments/README.md` index row; a result
  that closes or opens an arc also gets a paragraph in `experiments/HISTORY.md`; a design
  decision gets an ADR. Non-negotiable: a completed task isn't done until the durable record
  reflects it. There is no running progress log — the experiment records are the log.

## Code style
- `from __future__ import annotations` top of every module.
- **Type annotations required.** Every function/method: annotate all params AND return (`-> None` for procedures). Callables get a type alias (e.g. `Policy`). No untyped `def`.
- Value types = `@dataclass`. Type aliases in `domain/common.py`.
- snake_case. Match surrounding code. No new deps without reason.
- Docstrings explain **why** + cite the ADR, not what. Keep short.

## Tests
- `pytest`, one file per layer (`test_domain_*`, `test_simplex`, `test_env_api`, `test_eval`, `test_mlp_actor`).
- torch tests guard with `pytest.importorskip("torch")`.
- `test_eval::test_signal_exists` = guardrail: a good policy must beat do-nothing. Keep it passing.
- Touch env? `pettingzoo.test.api_test` runs in `test_env_api`.


## Domain Language

### Actors

**Consumer:**
An external entity that receives tokens via emission and places orders for products. Not an agent — its behavior is part of the environment.
_Avoid_: Customer, user, player

**Producing Agent:**
An agent that owns capacity of one or more types and assembles products to fulfil orders. It declares the products it makes via an authoritative **`produces`** set (ADR-0028) — it must own every capacity type each listed product's recipe requires, but owning the capacity does not by itself make it eligible. To assemble a composite product it buys the required input products from other producing agents and applies its own capacity to the assembly. Decides each cycle what to produce, what inputs to buy, and whether to invest in new or expanded capacity. There is no designated producer for a product — the same product may be produced by multiple producing agents.
_Avoid_: Factory, producer, manufacturer

**Ordering Agent:**
An agent that, for each order it holds, splits the order's quantity (and the tokens backing it) across one or more eligible producing agents, handing each a sub-order it must fulfil as a whole. It never splits a product into its recipe components — that decomposition is the producing agent's job. A producing agent is eligible for a product when the product is in its **`produces`** set — an authored, authoritative list (ADR-0028), not derived from capacity ownership. Config validation guarantees a producer only lists products whose required capacity types it owns. Each consumer and each producing agent has a dedicated ordering agent.
_Avoid_: Distributor, allocator, broker

### Economy

**Token:**
A demand-estimation signal. Tokens carry no intrinsic value; they encode the relative priority of orders and drive auction allocation and cut-off prices. Not currency, not money — never accumulated as profit, only propagated and distributed. Tokens backing an order are burnt when that order is accepted: they signal demand, then leave circulation. Fresh tokens are emitted each cycle.
_Avoid_: Money, currency, coin, credit, value

**Emission:**
The system creates a fixed amount of tokens each cycle. Half goes equally to consumers (to back their orders as demand signal), half goes to the central investment fund.
_Avoid_: Minting, printing, generation

**Investment Fund:**
The half of each cycle's emission that funds all producer purchasing — buying input products for assembly and means of production for investment. Distributed to producers proportionally to their cut-off prices. The sole source of producer-to-producer token flow; producers never spend tokens of their own.
_Avoid_: Reserve, pool, treasury

### Production

**Capacity:**
Abstract units of a specific type that a producing agent can apply toward manufacturing. Capacity degrades each cycle and can be restored or expanded through investment.
_Avoid_: Power, resources, output

**Capacity Type:**
A named category of capacity (e.g., "capacity-1"). Different types are not interchangeable — each produces different components needed by process sheets.
_Avoid_: Resource type, skill

**Inventory:**
Stock of products a producing agent holds between cycles — inputs bought for future assembly and finished products awaiting delivery. Inventory enables pipelined production (assemble from stock while replenishing) and breaks circular recipe dependencies. Following the Theory of Constraints, carrying inventory is a liability: overproducing ahead of demand is discouraged — penalised as a negative training reward in the env layer (not via tokens, which carry no value). Total inventory is bounded by a limit on the number of product units held; that limit can be expanded by investment.
_Avoid_: Stock, warehouse

**Process Sheet:**
A recipe that defines, per unit of a product, how much capacity of each type is consumed to produce it and which input products (and how many) it consumes. Primal products list only capacity; composite products also list input products. Fixed and exogenous — does not change during simulation.
_Avoid_: Recipe, blueprint, technology card (технологическая карта)

**Product:**
The output of a completed order, delivered assembled as a whole. Defined by its process sheet. A **primal** product requires no input products (e.g. a natural resource) — only capacity to produce. A **composite** product requires other products as inputs, plus capacity to assemble them. Products are consumed by consumers (fulfilling demand) or by producing agents (as inputs, or for restoration/upgrade).
_Avoid_: Good, item, output

**Degradation:**
The automatic reduction of a producing agent's capacity each cycle, calculated as a percentage of max capacity. Creates ongoing pressure to invest in restoration.
_Avoid_: Decay, wear, depreciation

**Investment:**
A producing agent's purchase of a means-of-production product to improve its productive base, funded by the central investment fund. Three types: restoration (recover degraded capacity), upgrade (expand max capacity of an owned type), and inventory expansion (raise the inventory-unit limit). Creating a brand-new capacity type a producer did not own is out of scope for Phase 1.
_Avoid_: Capital expenditure, capex

**Restoration:**
An investment that recovers a producing agent's capacity toward its max capacity. Requires a specific product (which itself requires capacity from other producers).
_Avoid_: Repair, maintenance, recovery

**Upgrade:**
An investment that increases a producing agent's max capacity (and current capacity). Requires a specific product. Unlike restoration, permanently expands the ceiling.
_Avoid_: Expansion, improvement, enhancement

### Shocks

**Shock:**
An unannounced, scheduled disruption of the economy, with a kind, a target, a start cycle, a duration and a magnitude (ADR-0055). There are five kinds: capacity hit, producer outage, supply-link cut, demand surge and fund shock. Only the first two are implemented; a configuration scheduling any other kind is rejected at validation. The env draws an episode's shock schedule before the episode starts, from the world configuration and the episode seed only; the domain replays it and draws nothing. Agents never observe a shock in advance, only its consequences.
_Avoid_: Event, disaster, perturbation, noise

**Capacity Hit:**
A shock that removes floor(m·c) units of a target producer's current capacity c of one or more owned capacity types, at the start of its cycle (magnitude m in (0, 1)). Max capacity is unchanged, and the producer recovers through normal restoration. A hit never empties a positive capacity.
_Avoid_: Damage, capacity loss, degradation (degradation is the regular per-cycle decay)

**Producer Outage:**
A shock during which a target producing agent accepts no new bids and completes no production, including reserved production accepted before the outage, for its duration. Its capacity keeps degrading, and it keeps buying and receiving inputs and investments. It resumes in the cycle after the outage ends.
_Avoid_: Downtime, shutdown, failure (failure is a failed bid or reservation)

**Shock-free Twin:**
The same world configuration with its shocks removed, run with the same episode seed (ADR-0055). Demand, including demand drift, is identical because every demand and shock stream is drawn independently; equal demand digests confirm it. It is the baseline a shocked episode's resilience is measured against.
_Avoid_: Calm episode (a calm-regime world has different, cyclic demand), control run, baseline run

**Resilience:**
How much a policy loses to each shock and how fast it recovers, measured against the shock-free twin. Per shock: the unit dip (twin minus shocked consumer units from the shock's start until recovery) and the recovery time (cycles after the shock ends until fulfilled units over a fixed window are back within a fixed tolerance of the twin). A shock not recovered by the end of the episode, and every shock of an episode that ends in system death, is reported as unrecovered; rows whose span holds another active shock are flagged as overlapped. Resilience is a reported robustness property, not an acceptance clause or a side effect.
_Avoid_: Robustness score, recovery rate, shock penalty

### Exchange

**Bid:**
A producing agent's **internal** auction unit for a sub-order: the whole capacity bundle the sub-order requires (units of every capacity type in the recipe) and the tokens backing it. Its price is `tokens / (total capacity units summed across all required types)`. The ordering agent does **not** build bids — it routes a capacity-free sub-order (product + quantity + tokens, ADR-0029) and the producing agent expands it into a bid from its own process sheet.
_Avoid_: Offer, request, order line

**Cut-off Price:**
The lowest bid price (tokens per total-capacity-unit) among all bids accepted by a producing agent in a cycle. Used to prioritize investment fund distribution and signals market tightness.
_Avoid_: Market price, clearing price, minimum price

**Producer Turn:**
One of a producing agent's two extra decision points per cycle (ADR-0062, opt-in `producer_turns`). The **fund turn** (after the investment phase, before routing) scores the producer's own funding requests, and the fund's stage 2 fills them in score order. The **accept turn** (after the last ordering agent, before production) gives each routed bid an accept bit and a priority, and each carried reservation and pending claim a priority; the domain then runs every claim in one priority order. The domain keeps feasibility, TTL and token accounting. The default turn policies reproduce today's auction and funding order byte for byte.
_Avoid_: Phase, sub-step, auction step

**Auction:**
The mechanism by which a producing agent allocates its capacity to bids. Bids are sorted by price descending and accepted greedily from the highest down. Acceptance is atomic: a bid clears only if the producer has enough remaining capacity of every type the bundle requires.
_Avoid_: Exchange, marketplace, market

### Orders

**Order:**
A demand for a quantity of a product as a whole, backed by tokens. Capacity and input-product requirements scale with the quantity. Can be a consumer order (from a consumer) or an investment order (from a producing agent). Its remaining lifetime (TTL − cycles played; 0 = its last cycle) is visible to agents: the ordering agent sees it on its order rows, and the producer on every routed sub-order (ADR-0061).
_Avoid_: Request, demand, task

**Demand Drift:**
A seeded, slowly changing consumer demand schedule (ADR-0055). Between consecutive cycles at most floor(j·N) of the N randomized consumers change their order, where a change of product or of quantity counts as one changed order. The rest repeat their previous order. The env draws it before the episode starts, from the world configuration and the episode seed, on a stream of its own. Without drift, randomized consumers keep per-cycle independent sampling.
_Avoid_: Demand noise, demand walk, trend

**Demand Pattern:**
A seeded shape of the randomized consumers' demand, one per world (add-m3-development-audit D11): a burst (occasional orders multiplied 5-10x), a moving hit (rank-skewed product popularity whose top product moves periodically), seasonal waves (quantities scaled by a fixed periodic envelope) or a regime switch (a favoured half of the products swapped with its complement at seeded cycles). The env draws it before the episode on its own stream, from the world configuration and the episode seed; it replaces demand drift on those consumers. It is demand, not a shock: agents see it only through the orders, the demand digest covers it, and the shock-free twin keeps it. Not the M6 demand surge (an unannounced, targeted shock measured by resilience).
_Avoid_: Demand shock, surge, demand noise

**TTL (Time to Live):**
The maximum number of cycles an order can remain in progress before being rejected. Currently fixed at 2 cycles.
_Avoid_: Timeout, deadline, expiry

### Simulation

**Cycle:**
One discrete time step of the simulation. Within a cycle: tokens are emitted, orders are placed, producing agents decide on investments, ordering agents distribute tokens, production runs, orders complete or reject.
_Avoid_: Turn, tick, round, step

**Score:**
The per-cycle reward signal. Composed of: +10 per completed order, -1 per order still in progress, -5 per rejected order, minus a flat holding penalty per inventory unit held. The inventory penalty lives in the env layer (a training reward), not in the domain. Higher is better.
_Avoid_: Points, penalty, fitness

**Episode:**
A complete simulation run from initialization to termination. Ends after a fixed number of cycles (default 100) or on system death (some capacity type reaches zero across all producers).
_Avoid_: Game, session, run

**System Death:**
The irrecoverable state where some product becomes permanently unmakeable — no producer that **declares** it (`produces`) still holds every capacity type its recipe requires (ADR-0030). Because `produces` is authoritative, capacity is not interchangeable across owners: a type held by a producer that does not declare the product cannot supply it. Triggers immediate episode termination. Can cascade due to circular dependencies between producers.
_Avoid_: Collapse, failure, game over

**World Space:**
The set of worlds described as points on named axes: size (12 or 42 producers), choice (producers per product), capacity tightness, order size against capacity, producer heterogeneity, shocks and demand pattern (add-m3-development-audit D10, ADR-0057). A world is built from a world seed and one value per lever (consumer and quantity multipliers, capacity scale, heterogeneity spreads, shock rate, magnitude and duration, pattern kind and parameters), and is described by its measured coordinates (tightness ρ, order size σ, heterogeneity spreads, shock intensity, demand concentration and volatility), which depend on its draws. With every lever at its neutral value it is exactly an existing family world. Used to sample the headroom atlas; never the gate's registry.
_Avoid_: Scenario space, parameter grid, curriculum

**Headroom:**
How much better than the best simple rule a world allows, measured per world (add-m3-development-audit D12). A world has headroom when a reach arm (a better policy that is cheap to run) beats the atlas bar on average by more than the world's noise floor and is ahead of it in every episode and replicate (class *hard*), or when the ceiling C = max(min(B2, B_base), best played arm) leaves room (C − bar) / C ≥ 0.10 that no cheap arm reached (class *open*). A world where the bar fills ≥ 0.95 of consumer orders or reaches 0.97 of C has none (*saturated*). Everyone failing is not headroom.
_Avoid_: Gap, slack, potential, difficulty

**Atlas Bar:**
On one world, the largest mean consumer units among the blind and hand-written arms (the five deterministic roster v2 orderers, `random`, `round_robin`, `random_whole`, all with the `entity_planner` producer); the reference a reach arm must beat. Not the gate's hindsight baseline (the roster's argmax per world-episode, against which a candidate is accepted).
_Avoid_: Baseline, hindsight baseline, envelope, best rule

**Headroom Atlas:**
The classified sample of the world space (D12, ADR-0057): every screened world with its world record, atlas bar, best reach arm, bounds, noise floor and class (collapse, saturated, hard, open, flat), the selected hard and open worlds confirmed on fresh seeds, and their train / validation / held-out split. Frozen as `atlas_v1.json` in its EXP directory (EXP-0052 as run) and reclassified under task 5.3's floor and dead-arm rule as `reclassified/atlas_v2.json`; never part of a gate registry, roster or report.
_Avoid_: World registry, curriculum, benchmark

**Unresolved Label:**
A teacher decision whose shock posterior is too narrow to sample (ADR-0056, add-m3-development-audit D4): fewer than 16 particles that reproduce every observed consequence, and imply none that was not observed, were found within the 1,024-draw budget of its decision cycle. The teacher then acts as its floor policy (`round_robin` in PoC-A). The cycle's acceptance rate is logged either way. An unresolved label is a fallback, not a teacher label.
_Avoid_: Abstain, skipped label, no-op

**Clairvoyant Bound:**
The teacher's search run on the true future of the episode, with one scenario: the real pending shocks and the real future demand instead of posterior forks (add-m3-development-audit D5, arm `ub`). It reads hidden information, so it is only an upper reference for how much a lookahead search could reach on a world. It is listed apart from the teacher arms and marked as using hidden information, and it is never a label source, a training target or a promotion candidate. It runs only on worlds with shocks or stochastic demand; on a deterministic-future world it equals the teacher by construction.
_Avoid_: Oracle, upper bound (B2 / C are the ceiling bounds), perfect teacher

**Closure (role attribution):**
The fraction of the gap between the portable stack and the teacher stack that swapping one role to its reference closes (add-m3-development-audit D6, PoC-C). With the gap G = Σ (T − S) over the sampled worlds' mean consumer units, the orderer closure c_O = Σ (A − S) / G swaps the portable orderer for the teacher (`d2`), and the producer closure c_P = Σ (B − S) / G swaps the portable producer for `entity_planner`; the interaction T − A − B + S is reported. |c_O − c_P| < 0.15 is a tie and goes to the user; G ≤ 0 leaves the attribution undefined, and it is diagnosed. The producer reference is a hand-written producer, not a teacher, so c_P measures the portable producer's distance from the best hand-written producer.
_Avoid_: Contribution, credit, blame, harvest rate
