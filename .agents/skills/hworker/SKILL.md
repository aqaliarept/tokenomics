---
name: hworker
description: Run ephemeral Hetzner Cloud workers for CPU tokenomics tasks (training, evaluation, experiments). Replaces the Runpod CPU workflow. Workers boot from a pre-baked snapshot, join tailnet (no public inbound), get code via rsync, run the task, then are destroyed. Use when a run needs more compute than the research VM but doesn't need GPU.
allowed-tools: Bash(hworker-*:*), Bash(hcloud:*), Bash(ssh:*), Bash(rsync:*), Bash(tailscale:*)
---

# hworker — ephemeral Hetzner Cloud CPU workers

Equivalent to Runpod CPU pods, but on Hetzner Cloud with tailnet-only networking.

Live `hcloud --help` and `hworker-<verb> --help` are authoritative for exact flags. This skill covers workflow, decision rules, and gotchas.

## When to use

- CPU-bound tokenomics runs (scorer distillation, bounded-rollout search, deepcopy-per-candidate planning, batch-1 rollout)
- Anything CLAUDE.md flags as "goes to the cloud" (multi-seed / multi-task / multi-topology, train/distill to convergence, gate reads) **when GPU isn't needed**
- Any task that would block the research VM by holding RAM / CPU / disk

## When NOT to use

- **GPU workloads** — Hetzner Cloud has no GPU server types in the API. Use Runpod (top up) or Lambda / Vast.ai.
- **Persistent services** — these are ephemeral. Destroy when the run finishes.
- **Smoke checks / fast one-shot diagnostics** — run on the research VM. Spinning up a worker for a 30s test is wasteful.

## Prerequisites (already in place on the research VM)

- `hcloud` CLI with `HCLOUD_TOKEN` loaded from `~/hcloud.env`
- `research-worker` SSH key uploaded to Hetzner; private at `~/.ssh/hcloud_worker_ed25519`
- `worker-no-public` Hetzner firewall (zero inbound rules = all public inbound denied)
- `worker-base` snapshot (Ubuntu 24.04 arm64, Tailscale, uv/Python 3.12, tokenomics venv editable)
- `TS_AUTH_KEY` ephemeral reusable in `~/.config/hworker/tailscale.env`
- `hworker-*` helpers on `PATH` (`~/.local/bin/`)

Reinstall the helpers in a fresh clone/machine: `bash scripts/hworker/install.sh`.

## Workflow

### 1. Launch

```bash
hworker-create <name> [--type cax11] [--location hel1] [--snapshot ID]
```

Returns the tailnet IP and the SSH command. Defaults: `cax11` (ARM, 2 vCPU, 4 GB, 40 GB disk) in `hel1`. Pick a bigger type when memory or disk headroom matters:

| Type | vCPU | RAM | Disk | ~€/h | When to pick |
|---|---|---|---|---|---|
| `cax11` | 2 | 4 GB | 40 GB | 0.005 | Default — light runs, smoke |
| `cax21` | 4 | 8 GB | 80 GB | 0.010 | Comfortable disk headroom |
| `cax31` | 8 | 16 GB | 160 GB | 0.020 | Memory-heavy, bounded-rollout search |
| `cax41` | 16 | 32 GB | 320 GB | 0.040 | Max ARM — multi-cell parallel |

For x86 (if an ARM wheel is missing): `--type cpx21` etc.

### 2. Sync code

```bash
hworker-sync <name>
```

rsync `/srv/research/tokenomics/` → `root@worker:/opt/tokenomics/`. Preserves the worker's baked `.venv`. Fast after the first sync (delta only).

### 3. Run

Interactive:
```bash
hworker-ssh <name>
# then on the worker:
cd /opt/tokenomics
.venv/bin/python -m <driver> --out-dir /opt/tokenomics/runs/exp
```

Headless, survives SSH drop:
```bash
hworker-ssh <name> 'cd /opt/tokenomics && \
  nohup .venv/bin/python -u -m <driver> ... --out-dir /opt/tokenomics/runs/exp \
  > /var/log/task.log 2>&1 & disown'
```

Follow logs:
```bash
hworker-ssh <name> 'tail -f /var/log/task.log'
```

### 4. Pull results

```bash
IP=$(tailscale status | awk '/worker-<name>/ {print $1}')
rsync -a -e "ssh -i ~/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no" \
  "root@$IP:/opt/tokenomics/runs/exp/" \
  "./experiments/EXP-NNNN-<title>/"
```

### 5. Destroy

```bash
hworker-destroy <name>
```

Hetzner deletes the server; the Tailscale node auto-deregisters (ephemeral key). **Destroy immediately** — a forgotten `cax11` costs ~€3.6/month.

### List

```bash
hworker-list
```

## Tests before a worker (the suite ledger)

- Before creating any run's worker: `scripts/suite/prelaunch.sh` must pass (the ledger complete at HEAD). If it lists
  files, play them: `scripts/suite/suite.py run` on the VM (up to 120 recorded CPU-s, none `needs_content`) or
  `scripts/suite/small_worker.sh run` (small x86 worker), then commit `tokenomics/tests/suite_ledger.json`.
- A run's worker builds its venv from the shared lock (`scripts/env/install.sh`), installs git-lfs (`git lfs install
  --skip-smudge`), proves its tree byte-equal and runs `scripts/suite/worker_check.sh` instead of the full suite.
- The suite's small worker (`scripts/suite/small_worker.sh`) is x86 plain ubuntu-24.04 (ccx23, else cpx32), never
  the arm64 snapshot; its name and scratch dir are unique per call, its guard deletes by server ID.
- Tailscale keeps a deleted worker's name: a new worker with the same name comes up as `<name>-1`; use a fresh name
  (as `small_worker.sh` does) and skip `offline` lines.

## Rules

- **One worker per logical task.** Don't share. If a second run needs the same worker, you're reinventing persistent infra — spin up a second worker instead.
- **Destroy after pulling results.** Always. Idle workers waste money.
- **The snapshot has no git credentials.** Code must come via `hworker-sync`. The worker can't `git clone` the private tokenomics repo on its own.
- **Default `cax11` has 40 GB disk, ~80% already used by baked venv.** If torch+results combined exceed ~8 GB, upsize to `cax21` at launch time.
- **No internet ingress.** The firewall denies all inbound. Workers reach the internet outbound (`pip`, `apt`, HuggingFace) but no one reaches them except tailnet peers.
- **Snapshot is read-only shared state.** A `pip install` on a running worker only affects that worker. If a new dep is a project-level change, rebuild the snapshot (below). If it's a one-off, install into a per-worker overlay with `uv pip install --python .venv/bin/python <pkg>` and know it dies with the worker.
- **No long-running jobs without logging.** Always redirect to a file and know how to find the PID. A silently-crashed detached run with no log is unrecoverable.

## Troubleshooting

| Symptom | Likely cause | Check |
|---|---|---|
| `hworker-create` hangs > 3 min | Tailscale auth key expired or snapshot missing | `hcloud image list --type snapshot --selector role=worker-base`; renew key at Tailscale admin |
| Worker on tailnet but `hworker-ssh` prompts for password | Hetzner `--ssh-key` didn't inject (image issue) | Rebuild snapshot ensuring `authorized_keys` is removed before sanitize |
| `hworker-sync` fails with "no space left" | `cax11` disk full | Upsize at launch (`--type cax21`) or clean `/opt/tokenomics/runs/*` first |
| `import torch` fails on worker | ARM wheel missing or venv path wrong | Confirm `/opt/tokenomics/.venv/bin/python -c "import torch"`; if missing, snapshot is stale — rebuild |
| Tailnet node stuck in "offline" after destroy | Occasional Tailscale delay | Wait 2–3 min; auto-clears via ephemeral key |

## Rebuilding the snapshot

When `pyproject.toml` deps change, system packages change, or you need a fresh base:

1. `hworker-create seed` — fresh worker from current snapshot
2. On the worker, bring code + deps up to date:
   ```
   hworker-sync seed
   hworker-ssh seed 'cd /opt/tokenomics && uv pip install --python .venv/bin/python -e ./tokenomics[train,dev]'
   ```
3. Trigger sanitize + poweroff (script baked into the snapshot):
   ```
   hworker-ssh seed 'nohup /usr/local/bin/sanitize-for-snapshot > /tmp/sanitize.log 2>&1 & disown'
   ```
4. Wait for `hcloud server describe worker-seed -o json | jq .status` to return `"off"`.
5. Create the new snapshot and label it so `hworker-create` picks it up:
   ```
   hcloud server create-image worker-seed --type snapshot \
       --description "worker-base $(date -u +%Y-%m-%d)" --label role=worker-base
   ```
6. `hworker-destroy seed`

`hworker-create` auto-picks the newest snapshot labeled `role=worker-base`. Old snapshots stay until you delete them with `hcloud image delete <id>` — review with `hcloud image list --type snapshot --selector role=worker-base` and prune periodically (snapshot storage is billed).

## Decision rules (Hetzner vs Runpod vs research VM)

- **Runs on the research VM** (persistent, always on): interactive debugging, LSP work, agent threads, quick diagnostics, smoke checks.
- **Runs on an hworker** (ephemeral, CPU-only): any CLAUDE.md-cloud-eligible run that doesn't need GPU.
- **Runs on Runpod** (when topped up): anything needing a GPU.
- **Never do the run itself on the research VM** if it will block interactive work (long, memory-heavy, disk-heavy). Push to hworker.

## See also

- `scripts/hworker/` — canonical sources for the CLI helpers + cloud-init template
- `.agents/skills/runpodctl/SKILL.md` — Runpod workflow (GPU)
- `run_pod_training.py` (repo root) — Runpod-specific driver; a parallel Hetzner driver can be built on top of the `hworker-*` helpers if a single one-shot command becomes useful
- Hetzner Cloud docs: <https://docs.hetzner.cloud>
