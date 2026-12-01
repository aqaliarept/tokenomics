"""The hindsight plan ceiling read (rebuild-learned-stack task 2.1 / 2.2; design.md D8.2, rulings 4-6).

On V's hard worlds at 12 producers (first V episode per world), the reference members (ruling 18: `k5_rf5x` x
`makeable_split` and x MWW; at 42 producers also `random` x `makeable_split`; replicate 0) are played with
`plan_ceiling.PlanObserver` attached, and the chain of five programs is solved on each play. R per world-episode is
the largest units of them; the chain of the member that sets R decides, the others' are reported. At 42 producers a few V worlds per hard family are read when the timing allows
(`--sizes 12,42`), reported only.

Reading per regime (pooled ratios sum C / sum R against the gate's margins 1.05 calm / 1.10 shocked):
`attainable` (C_buy reaches the margin in both regimes), `investment_needed` (C_all does, C_buy does not),
`out_of_reach` (C_all below the margin in a regime). `out_of_reach` is conclusive (every program relaxes the domain:
it can only raise a bound); `attainable` is a permission, not a promise (ruling 5). Worlds where the deciding member
died are kept and marked; the reading without them is reported beside it and a different label flagged (ruling 6).
Reported, never deciding: C_work (ruling 4), the chain's increments, per world, the other member's chain, sizes and
seconds.

Pre-registration `PREREG` (a file beside this module's registry dir, frozen by `--mode freeze`): the constants and the
code fingerprints below; a real run refuses a mismatch, a dry V list, a host that is not x86, a filter, and a missing
40-hex source commit. Modes: `timing`, `size`, `run`, `recompute`, `freeze`; every mode but `freeze` writes
`<mode>.exit` as its last act.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from . import plan_ceiling as pc

DRIVER = "tokenomics.eval.plan_ceiling_read"
FORMAT = "rb-plan-ceiling-v1"
MEMBERS = ("entity_planner_buyahead_k5_rf5_ex/makeable_split",
           "entity_planner_buyahead_k5_rf5_ex/makeable_weighted_whole")  # ruling 18: `k5_rf5x` (ADR-0071)
MEMBERS_42 = MEMBERS + ("random/makeable_split",)  # ruling 18: at 42 producers also the random producer


def members_for(size: int) -> tuple[str, ...]:
    return MEMBERS_42 if size == 42 else MEMBERS
MARGINS = {"calm": 1.05, "shocked": 1.10}
HORIZON = 100
SIZE_DECIDES = 12
WORLDS_AT_42 = 2  # per hard family and regime, when the timing allows (reported)
STAGE_SHARE = 15.0  # stage 2's vCPU-h (sizing.md)
STOP_FACTOR = 1.5
SETUP_S = 145
ATTAINABLE, INVESTMENT_NEEDED, OUT_OF_REACH = "attainable", "investment_needed", "out_of_reach"
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_ceiling_v1.json"
PREREG_SHA256 = "913160616b2f6a0a78628f9205d493bd7ac4661207dd8a843828ec432d4c74bd"  # rb_prereg_ceiling_v1.json


# --- jobs ---


def _entries(valid: Path, sizes: Sequence[int], max_worlds: int | None = None) -> list[Any]:
    from .registry import WorldEntry

    doc = json.loads(Path(valid).read_text())
    out = []
    for d in doc["worlds"]:
        if d["family"] == "sparse_wide" or d["size"] not in sizes:
            continue
        out.append(replace(WorldEntry.from_dict(d), fund_mechanism=d.get("fund_mechanism"),
                           partial_delivery=d.get("partial_delivery")))
    at42: dict[tuple[str, str], int] = {}
    keep = []
    for e in out:
        if e.size == 42:
            k = (e.family, e.regime)
            if at42.get(k, 0) >= WORLDS_AT_42:
                continue
            at42[k] = at42.get(k, 0) + 1
        keep.append(e)
    return keep[:max_worlds] if max_worlds else keep


def jobs(entries: Sequence[Any]) -> list[dict]:
    """One job per (world, member): the world's first V episode, replicate 0, through the gate's job builder."""
    from .gate_cli import build_jobs
    from .roster import Roster, RosterMember, contract_for, is_stochastic

    out = []
    for e in entries:
        roster = Roster(name="rb-ceiling", replicates=2, members=tuple(
            RosterMember(*m.split("/"), contract_for(*m.split("/")), is_stochastic(*m.split("/")))
            for m in members_for(e.size)))
        for j in build_jobs([e], roster, None):
            if j["replicate"] == 0 and j["episode"] == e.episode_seeds[0]:
                out.append(j | {"family": e.family})
    return out


def _init(horizon: int) -> None:
    from . import gate_cli as g

    g.pin_blas()
    g._worker_init(horizon, None, None)


def play_job(job: dict) -> dict:
    """Play one member with the observer and solve the chain on its play (others' units are joined later)."""
    from ..env import TokenomicsAECEnv
    from . import gate_cli as g
    from .joint_stack import joint_stack_env
    from .registry import with_world_rules
    from .runner import run_episode
    from .task_archive import REPRODUCERS

    t0 = time.perf_counter()
    horizon = g._W["horizon"]
    gen = job["generator"]
    cfg = with_world_rules(REPRODUCERS[gen["generator"]](job["world_seed"], **gen.get("params", {})),
                           job.get("fund_mechanism"), job.get("partial_delivery"))
    env = (joint_stack_env(cfg, horizon) if job["contract"] == g.JOINT_STACK
           else TokenomicsAECEnv(config=cfg, horizon=horizon))
    obs = pc.PlanObserver()
    obs.attach(env)
    prod, order = g._policies(job)
    run_episode(env, prod, order, seed=job["episode"], action_seed=job["action_seed"])
    st = env.episode_stats
    units = st["consumer_fulfilled_units"]
    units = float(sum(units.values()) if isinstance(units, dict) else units)
    play = obs.play()
    t1 = time.perf_counter()
    c = pc.chain(obs.world, play)
    problems = list(obs.problems) + c.problems
    if abs(play.delivered - units) > 1e-9:
        problems.append(f"observer R {play.delivered} != the episode's units {units}")
    name, digest = save_trace(Path(job["trace_dir"]), job["world"], job["subject"], obs)
    return {"trace": name, "trace_sha256": digest, "world": job["world"], "size": job["size"], "regime": job["regime"], "family": job["family"],
            "episode": job["episode"], "member": job["subject"], "units": units, "dead": bool(st["dead"]),
            "cycles": play.cycles, "demand_digest": st.get("demand_digest"), "shock_digest": st.get("shock_digest"),
            "bounds": {b: r.value for b, r in c.bounds.items()},
            "status": {b: r.status for b, r in c.bounds.items()},
            "sizes": {b: [r.variables, r.rows] for b, r in c.bounds.items()},
            "solve_seconds": {b: round(r.seconds, 3) for b, r in c.bounds.items()},
            "play_seconds": round(t1 - t0, 3), "problems": problems}


TRACE_FORMAT = "rb-plan-ceiling-trace-v1"
RECOMPUTE_SAMPLE = 2  # world-episodes per (size, regime) re-solved from their traces by `--mode recompute`
RECOMPUTE_SALT = "rb-plan-ceiling-recompute-v1"


def save_trace(directory: Path, world: str, member: str, obs: Any) -> tuple[str, str]:
    """The play's trace, gzip'd (mtime 0, so equal plays give equal bytes) as EXP-0140 kept its: the world and the play
    the programs read, plus the slack observer's own trace; returns (file name, sha256)."""
    import gzip

    directory.mkdir(parents=True, exist_ok=True)
    doc = {"format": TRACE_FORMAT, "world": pc.world_doc(obs.world), "play": pc.play_doc(obs.play()),
           "observer": obs.trace()}
    raw = gzip.compress(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode(), mtime=0)
    name = f"{world}__{member.replace('/', '__')}.json.gz"
    (directory / name).write_bytes(raw)
    return name, hashlib.sha256(raw).hexdigest()


def load_trace(path: Path) -> tuple[Any, Any]:
    import gzip

    doc = json.loads(gzip.decompress(Path(path).read_bytes()))
    return pc.world_from(doc["world"]), pc.play_from(doc["play"])


def recompute_sample(rows: Sequence[Mapping[str, Any]]) -> list[tuple[str, int]]:
    """RECOMPUTE_SAMPLE world-episodes per (size, regime), in sha256(salt | world | episode) order."""
    keys: dict[tuple[int, str], set[tuple[str, int]]] = {}
    for r in rows:
        keys.setdefault((int(r["size"]), r["regime"]), set()).add((r["world"], int(r["episode"])))
    out = []
    for _, ks in sorted(keys.items()):
        out += sorted(ks, key=lambda k: hashlib.sha256(f"{RECOMPUTE_SALT}|{k[0]}|{k[1]}".encode()).hexdigest()
                      )[:RECOMPUTE_SAMPLE]
    return out


def recompute_problems(out: Path, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Every row's trace by its sha256; the chain of the sampled world-episodes re-solved from their traces and equal to
    the recorded bounds within NEST_TOL x max(1, R)."""
    problems = []
    for r in rows:
        f = out / "traces" / r["trace"]
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != r["trace_sha256"]:
            problems.append(f"{r['trace']}: missing or not its recorded sha256")
    if problems:
        return problems
    sample = set(recompute_sample(rows))
    for r in rows:
        if (r["world"], int(r["episode"])) not in sample:
            continue
        world, play = load_trace(out / "traces" / r["trace"])
        c = pc.chain(world, play)
        eps = pc.NEST_TOL * max(1.0, float(r["units"]))
        for b, res in c.bounds.items():
            if res.value is None or abs(res.value - float(r["bounds"][b])) > eps:
                problems.append(f"{r['world']} {r['member']} {b}: re-solved {res.value} != recorded {r['bounds'][b]}")
        problems += [f"{r['world']} {r['member']}: {p}" for p in c.problems]
    return problems


# --- reading ---


def _label(ratios: Mapping[str, Mapping[str, float]]) -> str:
    regimes = [r for r in MARGINS if r in ratios]
    if any(ratios[r][pc.C_ALL] < MARGINS[r] for r in regimes):
        return OUT_OF_REACH
    if all(ratios[r][pc.C_BUY] >= MARGINS[r] for r in regimes):
        return ATTAINABLE
    return INVESTMENT_NEEDED


def reading(rows: Sequence[Mapping[str, Any]]) -> dict:
    """The reading from the rows alone (a recompute rebuilds it). Invalid on any problem or a digest difference."""
    invalid = [f"{r['world']} {r['member']}: {p}" for r in rows for p in r["problems"]]
    by_we: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for r in rows:
        by_we.setdefault((r["world"], r["episode"]), []).append(r)
    decided = []
    for (w, ep), rs in sorted(by_we.items()):
        if len(rs) != len(members_for(int(rs[0]["size"]))):
            invalid.append(f"{w}/{ep}: {len(rs)} member rows")
            continue
        if len({(r["demand_digest"], r["shock_digest"]) for r in rs}) != 1:
            invalid.append(f"{w}/{ep}: digests differ between the members")
        top = max(r["units"] for r in rs)
        best = min((r for r in rs if r["units"] == top), key=lambda r: r["member"])
        for u in (r["units"] for r in rs):  # C_all is not below either member (D8.2)
            if (best["bounds"][pc.C_ALL] or 0.0) + pc.NEST_TOL * max(1.0, u) < u:
                invalid.append(f"{w}/{ep}: C_all below a played member's {u}")
        decided.append(best)
    if invalid:
        return {"format": FORMAT, "status": "invalid", "invalid": invalid}
    out: dict[str, Any] = {"format": FORMAT, "status": "valid", "invalid": [],
                           "note": "every program relaxes the domain: out_of_reach is conclusive, attainable a "
                                   "permission, not a promise (ruling 5)", "sizes": {}}
    for size in sorted({r["size"] for r in decided}):
        mine = [r for r in decided if r["size"] == size]

        def pooled(rs: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
            res = {}
            for regime in MARGINS:
                sel = [r for r in rs if r["regime"] == regime]
                if not sel:
                    continue
                ref = sum(r["units"] for r in sel)
                res[regime] = {b: (sum(r["bounds"][b] for r in sel) / ref if ref else float("inf"))
                               for b in pc.BOUNDS} | {"worlds": len(sel), "R": ref}
            return res

        ratios = pooled(mine)
        alive = [r for r in mine if not r["dead"]]
        ratios_alive = pooled(alive)
        label = _label(ratios) if ratios else None
        label_alive = _label(ratios_alive) if ratios_alive else None
        increments = {regime: {"accept": v[pc.C_ACCEPT] - 1.0, "route": v[pc.C_ROUTE] - v[pc.C_ACCEPT],
                               "buy": v[pc.C_BUY] - v[pc.C_ROUTE], "invest": v[pc.C_ALL] - v[pc.C_BUY],
                               "work_reported": v[pc.C_WORK] - 1.0} for regime, v in ratios.items()}
        out["sizes"][str(size)] = {
            "deciding": size == SIZE_DECIDES, "reading": label, "ratios": ratios, "increments_over_R": increments,
            "deaths": sorted(r["world"] for r in mine if r["dead"]),
            "without_deaths": {"reading": label_alive, "ratios": ratios_alive,
                               "differs": label_alive != label}}
    out["reading"] = out["sizes"].get(str(SIZE_DECIDES), {}).get("reading")
    return out


# --- pre-registration ---


def code_fingerprints() -> dict[str, str]:
    from . import gate_cli as g
    from . import slack_trace as st
    from .runner import run_episode

    def src(fns: Sequence[Any]) -> str:
        return hashlib.sha256("".join(inspect.getsource(f) for f in fns).encode()).hexdigest()

    return {"programs": hashlib.sha256(Path(pc.__file__).read_bytes()).hexdigest(),
            "observer_base": src([st.SlackObserver]),
            "jobs": src([_entries, jobs, play_job, save_trace, g._policies, g._worker_init, run_episode]),
            "reading": src([_label, reading]), "recompute": src([load_trace, recompute_sample, recompute_problems]),
            "size_rule": src([size_plan])}


def document() -> dict:
    return {"format": "rb-prereg-ceiling-v1", "driver": DRIVER, "members": {"12": list(MEMBERS), "42": list(MEMBERS_42)}, "margins": MARGINS,
            "horizon": HORIZON, "size_decides": SIZE_DECIDES, "worlds_at_42": WORLDS_AT_42,
            "stage_share_vcpu_h": STAGE_SHARE, "stop_factor": STOP_FACTOR, "nest_tol": pc.NEST_TOL,
            "solver": pc.SOLVER, "bounds": list(pc.BOUNDS), "deciding_chain": list(pc.CHAIN),
            "labels": [ATTAINABLE, INVESTMENT_NEEDED, OUT_OF_REACH], "x86": True,
            "code_fingerprints": code_fingerprints()}


def prereg_problems() -> list[str]:
    if not PREREG.exists():
        return [f"{PREREG.name} is missing (run --mode freeze, then pin PREREG_SHA256)"]
    raw = PREREG.read_bytes()
    out = []
    if hashlib.sha256(raw).hexdigest() != PREREG_SHA256:
        out.append(f"{PREREG.name}: sha256 is not the pinned PREREG_SHA256")
    doc = json.loads(raw)
    want = document()
    out += [f"{PREREG.name}: {k} differs from the code" for k in sorted(set(doc) | set(want)) if doc.get(k) != want.get(k)]
    return out


def freeze() -> str:
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


# --- size ---


def size_plan(timing: Mapping[str, Any], jobs_by_size: Mapping[str, int], billed: float, workers: int) -> dict:
    """Arithmetic only: CPU-s = per size the timed seconds per job x its jobs; wall = max(CPU-s / workers, the longest
    timed job) + setup; estimate = wall x workers; runs if 1.5 x estimate fits stage 2's share less what it has
    billed; 42 is cut first (reported only), 12 never."""
    def est(sizes: Sequence[str]) -> tuple[float, float]:
        cpu = sum(timing["seconds_per_job"][s] * jobs_by_size[s] for s in sizes if s in jobs_by_size)
        longest = max((timing["longest_job"][s] for s in sizes if s in jobs_by_size), default=0.0)
        wall = max(cpu / workers, longest) + SETUP_S
        return cpu, wall * workers / 3600
    plan = sorted(jobs_by_size)
    cpu, e = est(plan)
    cuts = []
    if STOP_FACTOR * e > STAGE_SHARE - billed and "42" in plan:
        plan = [s for s in plan if s != "42"]
        cuts.append("42")
        cpu, e = est(plan)
    return {"plan": plan, "cuts": cuts, "cpu_s": cpu, "estimate_vcpu_h": e, "stop_vcpu_h": STOP_FACTOR * e,
            "run": STOP_FACTOR * e <= STAGE_SHARE - billed and str(SIZE_DECIDES) in plan, "workers": workers}


# --- driver ---


def _exit(out: Path | None, mode: str, code: int, error: str = "") -> None:
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{mode}.exit.tmp"
    tmp.write_text(json.dumps({"format": "rb-plan-ceiling-exit-v1", "exit_code": code, "error": error,
                               "host": platform.node(), "time": datetime.now(timezone.utc).isoformat()}) + "\n")
    tmp.replace(out / f"{mode}.exit")


def _run_jobs(js: Sequence[dict], workers: int, horizon: int, rows_path: Path) -> list[dict]:
    done = {(r["world"], r["member"]) for r in _read_rows(rows_path)}
    todo = [j | {"trace_dir": str(rows_path.parent / "traces")} for j in js if (j["world"], j["subject"]) not in done]
    todo.sort(key=lambda j: -j["size"])
    if workers <= 1:
        _init(horizon)
        for j in todo:
            _append(rows_path, play_job(j))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init,
                                 initargs=(horizon,)) as ex:
            for r in ex.map(play_job, todo):
                _append(rows_path, r)
    return _read_rows(rows_path)


def _append(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def _read_rows(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()] if path.exists() else []


def _real_checks(a: argparse.Namespace, valid: Path) -> None:
    if a.dry_run:
        return
    problems = prereg_problems()
    if problems:
        raise ValueError("; ".join(problems))
    if not a.source_commit or len(a.source_commit) != 40:
        raise ValueError("a real run needs a 40-hex --source-commit")
    if platform.machine() not in ("x86_64", "AMD64"):
        raise ValueError(f"a real run needs an x86 host, got {platform.machine()}")
    if json.loads(valid.read_text()).get("dry_run"):
        raise ValueError(f"{valid} is a dry run's V list")
    if a.horizon != HORIZON or a.max_worlds:
        raise ValueError("a real run plays horizon 100 and every world; filters need --dry-run")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("timing", "size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--valid", help="V's list (train.rb_worlds --mode valid)")
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--sizes", default="12")
    ap.add_argument("--timing")
    ap.add_argument("--billed-vcpu-h", type=float, default=0.0)
    ap.add_argument("--sizes-json")
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--max-worlds", type=int)
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    out = Path(a.out_dir) if a.out_dir else None
    try:
        if out is None:
            raise ValueError("--out-dir is required")
        out.mkdir(parents=True, exist_ok=True)
        rows_path = out / "rows.jsonl"
        if a.mode == "recompute":
            old = json.loads((out / "reading.json").read_text())
            rows = _read_rows(rows_path)
            new = reading(rows)
            if json.loads((out / "spec.json").read_text()).get("dry_run"):
                new["note_dry"] = "dry run: not a reading"
            problems = recompute_problems(out, rows)  # trace hashes + a seeded sample re-solved (2.1 review)
            same = json.dumps(new, sort_keys=True) == json.dumps(old, sort_keys=True)
            code = 0 if same and not problems else 2
            print("MATCH" if code == 0 else f"MISMATCH {problems[:3] if problems else 'reading differs'}")
            _exit(out, a.mode, code)
            return code
        valid = Path(a.valid)
        _real_checks(a, valid)
        sizes = [int(s) for s in a.sizes.split(",")]
        if a.mode == "size":
            timing = json.loads(Path(a.timing).read_text())
            counts: dict[str, int] = {}
            for j in jobs(_entries(valid, sizes)):
                counts[str(j["size"])] = counts.get(str(j["size"]), 0) + 1
            plan = size_plan(timing, counts, a.billed_vcpu_h, a.workers)
            (out / "sizes.json").write_text(json.dumps(plan | {
                "timing": timing, "counts": counts, "billed_vcpu_h": a.billed_vcpu_h,
                "prereg_sha256": PREREG_SHA256}, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            code = 0 if plan["run"] else 3
            _exit(out, a.mode, code)
            return code
        entries = _entries(valid, sizes, a.max_worlds)
        if a.mode == "timing":
            first: dict[int, Any] = {}
            for e in entries:
                first.setdefault(e.size, e)
            rows = _run_jobs(jobs(list(first.values())), a.workers, a.horizon, out / "timing_rows.jsonl")
            secs: dict[str, list[float]] = {}
            for r in rows:
                secs.setdefault(str(r["size"]), []).append(r["play_seconds"] + sum(r["solve_seconds"].values()))
            timing = {"seconds_per_job": {s: sum(v) / len(v) for s, v in secs.items()},
                      "longest_job": {s: max(v) for s, v in secs.items()}, "rows": len(rows),
                      "problems": [p for r in rows for p in r["problems"]]}
            (out / "timing.json").write_text(json.dumps(timing, indent=1, sort_keys=True) + "\n")
            code = 2 if timing["problems"] else 0
            _exit(out, a.mode, code)
            return code
        # run
        if not a.dry_run:
            plan = json.loads(Path(a.sizes_json).read_text())
            again = size_plan(plan["timing"], plan["counts"], plan["billed_vcpu_h"], plan["workers"])
            if plan.get("prereg_sha256") != PREREG_SHA256 or any(plan[k] != v for k, v in again.items()):
                raise ValueError("sizes.json was not sized under this pre-registration, or the size rule does not "
                                 "reproduce it")
            if not plan["run"]:
                _exit(out, a.mode, 3, "sizes.json says run: false")
                return 3
            entries = _entries(valid, [int(s) for s in plan["plan"]])
        spec = {"format": FORMAT, "driver": DRIVER, "dry_run": a.dry_run, "horizon": a.horizon,
                "valid": {"path": valid.name, "sha256": hashlib.sha256(valid.read_bytes()).hexdigest()},
                "source_commit": a.source_commit, "host": platform.machine(), "prereg_sha256": PREREG_SHA256,
                "worlds": [e.id for e in entries]}
        spec_path = out / "spec.json"
        if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
            raise ValueError(f"{out} holds a run with other pins; refusing to resume")
        spec_path.write_text(json.dumps(spec, indent=1, sort_keys=True) + "\n")
        rows = _run_jobs(jobs(entries), a.workers, a.horizon, rows_path)
        doc = reading(rows) | ({"note_dry": "dry run: not a reading"} if a.dry_run else {})
        (out / "reading.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"status": doc["status"], "reading": doc.get("reading")}))
        code = 0 if doc["status"] == "valid" else 2
        _exit(out, a.mode, code)
        return code
    except ValueError as exc:
        print(f"[plan_ceiling] refused: {exc}", file=sys.stderr)
        _exit(out, a.mode, 2, str(exc))
        return 2
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        _exit(out, a.mode, 1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
