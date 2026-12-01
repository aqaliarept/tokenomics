"""Screen and pilot timing probe (add-gate-v3 task 5.2, design D3 step 0 / waves 1-2).

Times the screen's own worker, `gate_cli.run_job`, on jobs built by `gate_cli.build_jobs` from
the Drafts registry v3 (`drafts/worlds_v3_draft.json`): one roster-member job per call, the
world's first registered episode, replicate 0 (a stochastic member's action seed is
`replicate_seed(world, episode, 0)`, as in the screen). Every line of the JSONL output records
the job, its wall seconds, the row's units / death, the load average and the free memory before
and after, and the process's peak RSS, so a reading taken while the shared box was busy can be
told apart.

Run from `/srv/research/tokenomics/tokenomics`, one command at a time:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 ../.venv/bin/python \\
        ../openspec/changes/add-gate-v3/probes/timing_screen_v3.py \\
        --world dev-ws_wide-42-calm-01 --members entity_planner/round_robin --horizon 100

`--guard-load` / `--guard-mem-mb` refuse to start a job while the 1-min load average is above
the bound or MemAvailable below it (the box is shared; design note in notes/5.2.md).

Under a registry fund rule (add-gate-v3 R1, task 14.2) every line records `fund_mechanism` (the
job's rule, None under today's), the host and the pool's concurrency, and the default output is
`timing_screen_v3_<rule>.jsonl`: lines of another rule never share a file with them, and
`extrapolate_screen_v3.load_timings` refuses a file holding another rule's lines. On a worker,
`--worlds gate` times every development gate world and `--members classes` the class set
(`CLASS_MEMBERS`), `--workers N` in a spawn pool (one job per process, the screen's own load),
42-producer region worlds first:

    OMP_NUM_THREADS=1 ../.venv/bin/python ../openspec/changes/add-gate-v3/probes/timing_screen_v3.py \\
        --worlds gate --members classes --workers 32 --guard-load 1000 --guard-mem-mb 0
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRAFT = HERE.parent / "drafts" / "worlds_v3_draft.json"
OUT = HERE / "timing_screen_v3.jsonl"
DEFAULT_MEMBERS = ("entity_planner/round_robin", "entity_planner/proportional",
                   "entity_planner/makeable_weighted_whole", "entity_planner/makeable_split",
                   "noop/even_split", "random/random")
# 14.2: one timed member per pricing class of the 110-member draft (extrapolate_screen_v3
# `class_member`): the three planning producers x {two whole, two splitting routers}, every other
# producer x its class router.
PLANNERS = ("entity_planner", "entity_planner_buyahead_k4", "entity_planner_buyahead_k5_rf5",
            "entity_planner_buyahead_k5_rf5_ex")  # + k5_rf5x (add-gate-v3 R10 ruling 1)
CLASS_MEMBERS = tuple(f"{p}/{o}" for p in PLANNERS for o in (
    "round_robin", "makeable_weighted_whole", "proportional", "makeable_split")) + (
    "noop/even_split", "random/random", "stock_aware/proportional",
    "obs_stock_aware/proportional", "always_restore/proportional", "always_both/proportional",
    "restore_when_low/proportional")


def out_for(rule: str | None, partial: str | None = None) -> Path:
    """Today's rules keep the 5.2 file; a registry fund rule gets a file of its own (14.2), and the partial-delivery
    rule a further one (14.3: `timing_screen_v3_<fund>_<delivery>.jsonl`, `all_or_nothing` when stripped)."""
    if rule is None and partial is None:
        return OUT
    if partial is None and rule is not None:
        return HERE / f"timing_screen_v3_{rule}.jsonl"
    return HERE / f"timing_screen_v3_{rule or 'cutoff'}_{partial}.jsonl"


def host() -> dict:
    import os
    import platform

    model = next((ln.split(":", 1)[1].strip() for ln in
                  Path("/proc/cpuinfo").read_text().splitlines() if ln.startswith("model name")),
                 None)
    return {"machine": platform.machine(), "cpus": os.cpu_count(), "cpu_model": model,
            "node": platform.node()}


def _timed(job: dict) -> tuple[float, dict, int]:
    """In a worker: (wall s, row, peak RSS MB) of one `run_job`."""
    from tokenomics.eval.gate_cli import run_job

    t0 = time.perf_counter()
    row = run_job(job)
    return (time.perf_counter() - t0, row,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)


def load1() -> float:
    return float(Path("/proc/loadavg").read_text().split()[0])


def mem_available_mb() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("no MemAvailable in /proc/meminfo")


def _line(e, pair: str, job: dict, episode: int, horizon: int, dt: float, row: dict, rss: int,
          l0: float, m0: int, tag: str, hostinfo: dict, workers: int) -> dict:
    from tokenomics.eval.roster import is_stochastic

    prod, order = pair.split("/")
    rec = (e.region or {}).get("record", {})
    lv = e.generator["params"].get("levers", {})
    failed = "units" not in row
    return {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tag": tag,
        "world": e.id, "family": e.family, "size": e.size, "regime": e.regime,
        "choice": lv.get("choice", f"fanout_{e.generator['params'].get('fanout')}"),
        "rho": rec.get("coordinates", {}).get("rho"),
        "load_kc_mq": (lv["k_c"] * lv["m_q"]) if lv else None,
        "member": pair, "stochastic": is_stochastic(prod, order),
        "contract": job["contract"], "horizon": horizon, "episode": episode,
        "replicate": 0, "seconds": round(dt, 4),
        "units": None if failed else float(row["units"]),
        # 15.5 (R9 ruling 18): the fill of the headroom check (fulfilled / ordered units)
        "ordered_units": None if failed or row.get("ordered_units") in (None, "") else float(row["ordered_units"]),
        "fulfilled_units": (None if failed or row.get("fulfilled_units") in (None, "")
                            else float(row["fulfilled_units"])),
        "dead": None if failed else row["dead"] == "true",
        "failure": row if failed else None,
        # 14.2: the rule the job ran under (the row's own column; None = today's rule)
        "fund_mechanism": job.get("fund_mechanism"),
        "row_fund_mechanism": None if failed else row.get("fund_mechanism"),
        # 14.3: the partial-delivery rule the job ran under (None = all-or-nothing) and the row's read-back
        "partial_delivery": job.get("partial_delivery"),
        "row_partial_delivery": None if failed else row.get("partial_delivery"),
        "host": hostinfo, "concurrency": workers,
        "load1_before": l0, "load1_after": load1(),
        "mem_available_mb_before": m0, "mem_available_mb_after": mem_available_mb(),
        "maxrss_mb": rss,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--world", help="one world id (5.2's form)")
    ap.add_argument("--worlds", help="comma-separated world ids, or 'gate' = every development "
                                     "gate world of the registry")
    ap.add_argument("--members", default=",".join(DEFAULT_MEMBERS),
                    help="comma-separated producing/ordering pairs, run in order; 'classes' = "
                         "CLASS_MEMBERS; 'roster' = every member of --roster (15.5, R9 ruling 18)")
    ap.add_argument("--roster", default=str(HERE.parent / "drafts" / "roster_v3_draft.json"),
                    help="--members roster: the roster whose members are played (default the draft)")
    ap.add_argument("--sizes", help="--worlds gate: keep these producer counts only (15.5: 42)")
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--episode-index", type=int, default=0)
    ap.add_argument("--registry", default=str(DRAFT))
    ap.add_argument("--delivery", choices=("registry", "all_or_nothing"), default="registry",
                    help="14.3: play the registry's partial-delivery rule, or strip it (all-or-nothing); the "
                         "fund mechanism is always the registry's")
    ap.add_argument("--out", help="default: timing_screen_v3.jsonl under today's rule, "
                                  "timing_screen_v3_<rule>.jsonl under a registry rule")
    ap.add_argument("--tag", default="", help="free label recorded on every line (e.g. rerun)")
    ap.add_argument("--workers", type=int, default=1, help="spawn pool size (1 = in process)")
    ap.add_argument("--guard-load", type=float, default=6.0)
    ap.add_argument("--guard-mem-mb", type=int, default=400)
    args = ap.parse_args(argv)
    if (args.world is None) == (args.worlds is None):
        ap.error("pass exactly one of --world / --worlds")

    from tokenomics.eval.gate_cli import _worker_init, build_jobs, pin_blas
    from tokenomics.eval.registry import DEVELOPMENT, load_registry
    from tokenomics.eval.roster import Roster, RosterMember, contract_for, is_stochastic

    reg = load_registry(args.registry)
    partial = reg.partial_delivery if args.delivery == "registry" else None
    if reg.partial_delivery is None and args.delivery != "registry":
        ap.error("--delivery all_or_nothing needs a registry that records a partial-delivery rule")
    out = Path(args.out) if args.out else out_for(
        reg.fund_mechanism, None if reg.partial_delivery is None else (partial or "all_or_nothing"))
    if args.worlds == "gate":
        worlds = list(reg.gate_worlds(DEVELOPMENT))
    else:
        worlds = [reg.entry(w) for w in (args.worlds or args.world).split(",")]
    if args.sizes:
        worlds = [e for e in worlds if e.size in {int(x) for x in args.sizes.split(",")}]
    if args.members == "classes":
        pairs = list(CLASS_MEMBERS)
    elif args.members == "roster":
        from tokenomics.eval.roster import load_roster

        pairs = list(load_roster(args.roster).member_ids)
    else:
        pairs = args.members.split(",")
    work = []  # (entry, pair, episode, job)
    for e in worlds:
        episode = e.episode_seeds[args.episode_index]
        for pair in pairs:
            prod, order = pair.split("/")
            roster = Roster(name="probe", replicates=5, members=(
                RosterMember(prod, order, contract_for(prod, order), is_stochastic(prod, order)),))
            job = next(j for j in build_jobs([e], roster, None)
                       if j["episode"] == episode and j["replicate"] == 0)
            if job.get("fund_mechanism") != reg.fund_mechanism:
                raise AssertionError(f"{e.id}: job rule {job.get('fund_mechanism')!r} != "
                                     f"registry {reg.fund_mechanism!r}")
            if partial is None:
                job.pop("partial_delivery", None)  # all-or-nothing: the job applies and checks no delivery rule
            elif job.get("partial_delivery") != partial:
                raise AssertionError(f"{e.id}: job delivery rule {job.get('partial_delivery')!r} != {partial!r}")
            work.append((e, pair, episode, job))
    hostinfo = host()
    failed_any = False

    def emit(e, pair, episode, job, dt, row, rss, l0, m0) -> None:
        nonlocal failed_any
        line = _line(e, pair, job, episode, args.horizon, dt, row, rss, l0, m0, args.tag,
                     hostinfo, args.workers)
        with out.open("a") as fh:
            fh.write(json.dumps(line, sort_keys=True) + "\n")
        print(f"[probe] {e.id} {pair} h{args.horizon}: {dt:.2f} s units {line['units']} "
              f"dead {line['dead']} rule {line['fund_mechanism']}/{line['partial_delivery']} load {l0}->"
              f"{line['load1_after']} mem {m0}->{line['mem_available_mb_after']} MB "
              f"rss {line['maxrss_mb']} MB", flush=True)
        failed_any = failed_any or line["failure"] is not None

    if args.workers <= 1:
        _worker_init(args.horizon, None, None)
        for e, pair, episode, job in work:
            l0, m0 = load1(), mem_available_mb()
            if l0 > args.guard_load or m0 < args.guard_mem_mb:
                print(f"[probe] refused {e.id} {pair}: load {l0} > {args.guard_load} or "
                      f"MemAvailable {m0} MB < {args.guard_mem_mb}", file=sys.stderr)
                return 3
            dt, row, rss = _timed(job)
            emit(e, pair, episode, job, dt, row, rss, l0, m0)
            if failed_any:
                return 2
        return 0
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    # the costliest first (42-producer region worlds, then 42, then 12), so the pool's tail is short
    work.sort(key=lambda w: (-w[0].size, w[0].family == "sparse_wide"))
    pin_blas()
    l0, m0 = load1(), mem_available_mb()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=_worker_init, initargs=(args.horizon, None, None)) as pool:
        futs = {pool.submit(_timed, w[3]): w for w in work}
        for fut in as_completed(futs):
            e, pair, episode, job = futs[fut]
            dt, row, rss = fut.result()
            emit(e, pair, episode, job, dt, row, rss, l0, m0)
    return 2 if failed_any else 0


if __name__ == "__main__":
    sys.exit(main())
