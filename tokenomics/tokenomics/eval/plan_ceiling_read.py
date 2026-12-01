"""The hindsight plan ceiling read (rebuild-learned-stack task 2.1 / 2.2; design.md D8.2, rulings 4-6, 18, 20).

On V's hard worlds (standard worlds stay out, ruling 20) the reference members (ruling 18: `k5_rf5x` x
`makeable_split` and x MWW; at 42 producers also `random` x `makeable_split`; replicate 0) are played with
`plan_ceiling.PlanObserver` attached, one job per world-episode. The chain of five programs is solved on every
member's play at 12 producers and only on the play of the member that sets R at 42 (ruling 20). R per world-episode
is the largest units of the members; the chain of the member that sets R decides, the others' are reported. 42
producers are reported (2 `ws_loaded` calm, 2 `ws_wide` calm, 2 `ws_wide` shocked worlds), cut in ruling 20's order
when the estimate does not fit; 12 is never cut. The shocked regime at 12 comes from a panel of the gate's
development `ws_loaded` shocked worlds (`--mode panel-list`, 3 episodes each), read by this driver into its own
directory; `--mode reading` takes calm from V's read and shocked from the panel's.

Reading per regime (pooled ratios sum C / sum R against the gate's margins 1.05 calm / 1.10 shocked):
`attainable` (C_buy reaches the margin in both regimes), `investment_needed` (C_all does, C_buy does not),
`out_of_reach` (C_all below the margin in a regime). `out_of_reach` is conclusive (every program relaxes the domain:
it can only raise a bound); `attainable` is a permission, not a promise (ruling 5). Worlds where the deciding member
died are kept and marked; the reading without them is reported beside it and a different label flagged (ruling 6).
Reported, never deciding: C_work (ruling 4), the chain's increments, per world, the other member's chain, sizes and
seconds.

Rows are written as world-episodes complete, 12 producers first (ruling 20). The timing plays one world-episode per
hard family x size, measured (CPU and wall seconds, peak threads and memory, each program's rows / columns /
non-zeros), its rows kept as plan rows, then again under load for the load factor; the size rule prices each job by
its family and size and picks the dedicated type with the least billed vCPU-h.

Pre-registration `PREREG` (a file beside this module's registry dir, frozen by `--mode freeze`): the constants and the
code fingerprints below; a real run refuses a mismatch, a dry V list, a host that is not x86, a filter, and a missing
40-hex source commit. Modes: `timing`, `size`, `run`, `recompute`, `freeze`, `panel-list`, `reading`; every mode but
`freeze` and `panel-list` writes `<mode>.exit` as its last act.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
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
PREREG_SHA256 = "5e61b11b145d10e5811c5928b1b8cb3ac0979b3169a2d4fef574c3ed4abb11d6"  # rb_prereg_ceiling_v1.json


# --- jobs ---


def _entries(valid: Path, sizes: Sequence[int], max_worlds: int | None = None) -> list[Any]:
    from .registry import WorldEntry

    doc = json.loads(Path(valid).read_text())
    out = []
    for d in doc["worlds"]:
        if d["family"] == "sparse_wide" or d["size"] not in sizes:  # ruling 20: standard worlds stay out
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


def episodes_per_world(valid: Path) -> int:
    """V lists read each world's first episode; the panel list (ruling 20) carries `episodes_per_world` 3."""
    return int(json.loads(Path(valid).read_text()).get("episodes_per_world", 1))


def jobs(entries: Sequence[Any], episodes: int = 1) -> list[dict]:
    """One job per world-episode (ruling 20): every reference member of its size played (replicate 0, the world's first
    `episodes` episodes, through the gate's job builder); the chain solved for every member at 12 producers and only
    for the member that sets R at 42 (`chain`: "all" / "reference")."""
    from .gate_cli import build_jobs
    from .roster import Roster, RosterMember, contract_for, is_stochastic

    out = []
    for e in entries:
        roster = Roster(name="rb-ceiling", replicates=2, members=tuple(
            RosterMember(*m.split("/"), contract_for(*m.split("/")), is_stochastic(*m.split("/")))
            for m in members_for(e.size)))
        eps = list(e.episode_seeds[:episodes])
        played = [j for j in build_jobs([e], roster, None) if j["replicate"] == 0 and j["episode"] in eps]
        for ep in eps:
            out.append({"world": e.id, "episode": ep, "size": e.size, "regime": e.regime, "family": e.family,
                        "chain": "all" if e.size == SIZE_DECIDES else "reference",
                        "members": [j | {"family": e.family} for j in played if j["episode"] == ep]})
    return out


def run_order(js: Sequence[dict]) -> list[dict]:
    """Ruling 20: the 12-producer jobs first (they decide), then 42 with `ws_wide` (the longest) first; plan order
    within."""
    return sorted(js, key=lambda j: (j["size"] != SIZE_DECIDES, j["size"], j["family"] != "ws_wide"))


def _init(horizon: int) -> None:
    from . import gate_cli as g

    g.pin_blas()
    g._worker_init(horizon, None, None)


def _play(job: dict) -> tuple[Any, float, dict]:
    from ..env import TokenomicsAECEnv
    from . import gate_cli as g
    from .joint_stack import joint_stack_env
    from .registry import with_world_rules
    from .runner import run_episode
    from .task_archive import REPRODUCERS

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
    return obs, float(sum(units.values()) if isinstance(units, dict) else units), dict(st)


class _Meter:
    """A timing job's own measures (ruling 20): CPU seconds of the process, wall seconds, the peak thread count and
    the peak resident memory, polled from /proc/self/status (Linux) while the job runs."""

    def __init__(self) -> None:
        import threading

        self.peak_threads, self._stop = 0, False
        self.cpu0, self.wall0 = time.process_time(), time.perf_counter()
        self._t = threading.Thread(target=self._poll, daemon=True)
        self._t.start()

    @staticmethod
    def _status(key: str) -> int:
        try:
            with open("/proc/self/status") as fh:
                return int(next(ln for ln in fh if ln.startswith(key)).split()[1])
        except (OSError, StopIteration):
            return 0

    def _poll(self) -> None:
        while not self._stop:
            self.peak_threads = max(self.peak_threads, self._status("Threads:"))
            time.sleep(0.05)

    def done(self) -> dict:
        self._stop = True
        self._t.join()
        return {"cpu_s": round(time.process_time() - self.cpu0, 3), "wall_s": round(time.perf_counter() - self.wall0, 3),
                "peak_threads": self.peak_threads, "peak_rss_mb": self._status("VmHWM:") // 1024}


def play_world(job: dict) -> dict:
    """One world-episode: play every member, solve the chain where `job["chain"]` says, save the solved plays' traces;
    returns {"rows": one row per member, "measure": the timing measures or None}. A member whose chain is not solved
    (42 producers, not the member that sets R) has a row with its units and digests and `chain` False."""
    meter = _Meter() if job.get("measure") else None
    plays = []
    for mj in job["members"]:
        t0 = time.perf_counter()
        obs, units, st = _play(mj)
        plays.append((mj, obs, units, st, time.perf_counter() - t0))
    top = max(u for _, _, u, _, _ in plays)
    ref = min(mj["subject"] for mj, _, u, _, _ in plays if u == top)
    rows, lp = [], {}
    for mj, obs, units, st, play_s in plays:
        base = {"world": job["world"], "size": job["size"], "regime": job["regime"], "family": job["family"],
                "episode": job["episode"], "member": mj["subject"], "units": units, "dead": bool(st["dead"]),
                "demand_digest": st.get("demand_digest"), "shock_digest": st.get("shock_digest"),
                "play_seconds": round(play_s, 3)}
        play = obs.play()
        if job["chain"] == "all" or mj["subject"] == ref:
            c = pc.chain(obs.world, play)
            problems = list(obs.problems) + c.problems
            if abs(play.delivered - units) > 1e-9:
                problems.append(f"observer R {play.delivered} != the episode's units {units}")
            name, digest = save_trace(Path(job["trace_dir"]), job["world"], mj["subject"], obs, job["episode"])
            if meter is not None:
                lp[mj["subject"]] = program_sizes(obs.world, play)
            rows.append(base | {"chain": True, "trace": name, "trace_sha256": digest, "cycles": play.cycles,
                                "bounds": {b: r.value for b, r in c.bounds.items()},
                                "status": {b: r.status for b, r in c.bounds.items()},
                                "sizes": {b: [r.variables, r.rows] for b, r in c.bounds.items()},
                                "solve_seconds": {b: round(r.seconds, 3) for b, r in c.bounds.items()},
                                "problems": problems})
        else:
            problems = [] if abs(play.delivered - units) <= 1e-9 else [
                f"observer R {play.delivered} != the episode's units {units}"]
            rows.append(base | {"chain": False, "trace": None, "trace_sha256": None, "cycles": play.cycles,
                                "bounds": None, "status": None, "sizes": None, "solve_seconds": None,
                                "problems": list(obs.problems) + problems})
        del obs
    measure = None
    if meter is not None:
        measure = {"world": job["world"], "episode": job["episode"], "size": job["size"], "family": job["family"],
                   "regime": job["regime"], **meter.done(), "programs": lp}
    return {"rows": rows, "measure": measure}


def program_sizes(world: Any, play: Any) -> dict[str, list[int]]:
    """Rows, columns and non-zeros of every program on one play (ruling 20, timing only): each program is built again
    without solving."""
    out = {}
    for b in pc.BOUNDS:
        lp, _ = pc.build(world, play, b)
        out[b] = [len(lp.ub_rhs) + len(lp.eq_rhs), len(lp.cost), len(lp.ub) + len(lp.eq)]
        del lp
    return out


TRACE_FORMAT = "rb-plan-ceiling-trace-v1"
RECOMPUTE_SAMPLE = 2  # world-episodes per (size, regime) re-solved from their traces by `--mode recompute`
RECOMPUTE_SALT = "rb-plan-ceiling-recompute-v1"


def save_trace(directory: Path, world: str, member: str, obs: Any, episode: int) -> tuple[str, str]:
    """The play's trace, gzip'd (mtime 0, so equal plays give equal bytes) as EXP-0140 kept its: the world and the play
    the programs read, plus the slack observer's own trace; returns (file name, sha256)."""
    import gzip

    directory.mkdir(parents=True, exist_ok=True)
    doc = {"format": TRACE_FORMAT, "world": pc.world_doc(obs.world), "play": pc.play_doc(obs.play()),
           "observer": obs.trace()}
    raw = gzip.compress(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode(), mtime=0)
    name = f"{world}__{episode}__{member.replace('/', '__')}.json.gz"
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
    rows = [r for r in rows if r.get("trace")]  # ruling 20: at 42 only the member that sets R has a chain and a trace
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
        if not best.get("bounds"):
            invalid.append(f"{w}/{ep}: the member that sets R ({best['member']}) has no chain")
            continue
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
            "jobs": src([_entries, episodes_per_world, jobs, run_order, _play, play_world, save_trace, _run_jobs,
                         g._policies, g._worker_init, run_episode]),
            "timing": src([timing_run, _Meter, program_sizes, _comparable]),
            "reading": src([_label, reading, combined_reading]), "panel": src([panel_list]),
            "recompute": src([load_trace, recompute_sample, recompute_problems]),
            "size_rule": src([size_plan, cut_counts, plan_entries, job_key])}


# The first freeze (913160616b2f…) had no reading: its read stopped at its own stop (EXP-0156 attempt 1). Frozen again
# under ruling 20 (rows as jobs complete, 12 first; timing per hard family x size under load; per-family pricing and
# the cheapest dedicated type; 42 reported with the member that sets R; standard worlds out; the shocked panel).
REFROZEN = {"previous_sha256": "913160616b2f6a0a78628f9205d493bd7ac4661207dd8a843828ec432d4c74bd",
            "reason": "rebuild-learned-stack ruling 20 after EXP-0156 attempt 1 (stopped at its own stop; no reading)"}


def document() -> dict:
    return {"format": "rb-prereg-ceiling-v1", "driver": DRIVER, "members": {"12": list(MEMBERS), "42": list(MEMBERS_42)}, "margins": MARGINS,
            "horizon": HORIZON, "size_decides": SIZE_DECIDES, "worlds_at_42": WORLDS_AT_42,
            "stage_share_vcpu_h": STAGE_SHARE, "stop_factor": STOP_FACTOR, "nest_tol": pc.NEST_TOL,
            "solver": pc.SOLVER, "bounds": list(pc.BOUNDS), "deciding_chain": list(pc.CHAIN),
            "labels": [ATTAINABLE, INVESTMENT_NEEDED, OUT_OF_REACH], "x86": True,
            "ccx_types": CCX_TYPES, "ccx_ram_gb": CCX_RAM_GB, "ram_margin": RAM_MARGIN, "cut_order": list(CUT_ORDER), "setup_s": SETUP_S, "panel_episodes": PANEL_EPISODES,
            "panel": {"split": "development", "status": "gate", "family": "ws_loaded", "regime": "shocked"},
            "refrozen": REFROZEN, "code_fingerprints": code_fingerprints()}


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


CCX_TYPES = {"ccx13": 2, "ccx23": 4, "ccx33": 8, "ccx43": 16, "ccx53": 32, "ccx63": 48}  # dedicated x86 types, vCPU
CCX_RAM_GB = {"ccx13": 8, "ccx23": 16, "ccx33": 32, "ccx43": 64, "ccx53": 128, "ccx63": 192}
RAM_MARGIN = 0.85  # 2.2 review: parallel jobs' peak memory within 85% of the type's RAM
CUT_ORDER = ("42:ws_wide:one_per_regime", "42:ws_wide", "42")  # ruling 20; the 12-producer part is never cut


def job_key(size: int, family: str, regime: str) -> str:
    return f"{size}/{family}/{regime}"


def cut_counts(counts: Mapping[str, int], cuts: Sequence[str], per_world: int) -> dict[str, int]:
    """The job counts after ruling 20's cuts, in order: `ws_wide` at 42 down to one world per regime, `ws_wide` at 42
    whole, 42 whole."""
    out = dict(counts)
    for c in cuts:
        for k in list(out):
            size, fam, _ = k.split("/")
            if size != "42":
                continue
            if c == "42" or (c == "42:ws_wide" and fam == "ws_wide"):
                out.pop(k)
            elif c == "42:ws_wide:one_per_regime" and fam == "ws_wide":
                out[k] = min(out[k], per_world)
    return out


def size_plan(timing: Mapping[str, Any], counts: Mapping[str, int], billed: float, per_world: int = 1,
              max_vcpu: int | None = None) -> dict:
    """Arithmetic only (ruling 20): each job priced by its family and size (`timing["price_s"]["size/family"]`, the
    timed job's wall seconds alone), wall = max(longest job, sum of prices / workers) x the measured load factor +
    setup, billed = wall x vCPU / 3600 on each dedicated type, the type with the least billed vCPU-h chosen; runs if
    1.5 x estimate fits stage 2's share less what it has billed, else the cuts in order until it does; 12 is never
    cut. Memory bound (the superviser, 2026-12-01): on each type the workers are capped so that that many of the
    largest planned job's peak memory (`timing["jobs"][size/family]["peak_rss_mb"]`) fit RAM_MARGIN of its RAM; a type
    that fits no worker is skipped. The whole type is billed either way. `max_vcpu` (a real size: the timing's load
    width, 2.2 review) leaves out the types wider than the width the load factor was measured at."""
    factor = float(timing["load_factor"])
    price = timing["price_s"]
    rss = {k: float(m["peak_rss_mb"]) for k, m in timing["jobs"].items()}

    def best(cs: Mapping[str, int]) -> tuple[str, float, float, int]:
        fams = ["/".join(k.split("/")[:2]) for k, n in cs.items() if n]
        ps = [price["/".join(k.split("/")[:2])] for k, n in cs.items() for _ in range(n)]
        peak = max((rss[f] for f in fams), default=0.0)
        out = []
        for t, v in CCX_TYPES.items():
            if max_vcpu is not None and v > max_vcpu:
                continue
            w = min(v, int(CCX_RAM_GB[t] * 1024 * RAM_MARGIN // peak)) if peak else v
            if w < 1:
                continue
            wall = max(max(ps, default=0.0), sum(ps) / w) * factor + SETUP_S
            out.append((wall * v / 3600, t, wall, w))
        if not out:
            raise ValueError(f"no dedicated type holds one job of {peak:.0f} MB")
        e, t, wall, w = min(out)
        return t, e, wall, w

    cuts: list[str] = []
    cs = dict(counts)
    t, e, wall, w = best(cs)
    for c in CUT_ORDER:
        if STOP_FACTOR * e <= STAGE_SHARE - billed:
            break
        if not any(k.startswith("42/") for k in cs):
            break
        cuts.append(c)
        cs = cut_counts(counts, cuts, per_world)
        t, e, wall, w = best(cs)
    run = STOP_FACTOR * e <= STAGE_SHARE - billed and any(k.startswith(f"{SIZE_DECIDES}/") for k in cs)
    return {"counts": dict(sorted(cs.items())), "cuts": cuts, "type": t, "vcpu": CCX_TYPES[t], "workers": w,
            "max_vcpu": max_vcpu, "wall_s": round(wall, 1), "estimate_vcpu_h": e, "stop_vcpu_h": STOP_FACTOR * e,
            "stop_s": round(STOP_FACTOR * wall), "run": run}


def plan_entries(entries: Sequence[Any], cuts: Sequence[str]) -> list[Any]:
    """The planned worlds after the cuts (`cut_counts`'s order, on worlds)."""
    out, seen = [], set()
    for e in entries:
        if e.size == 42:
            if "42" in cuts or ("42:ws_wide" in cuts and e.family == "ws_wide"):
                continue
            if "42:ws_wide:one_per_regime" in cuts and e.family == "ws_wide":
                if (e.family, e.regime) in seen:
                    continue
                seen.add((e.family, e.regime))
        out.append(e)
    return out


# --- driver ---


def _exit(out: Path | None, mode: str, code: int, error: str = "") -> None:
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{mode}.exit.tmp"
    tmp.write_text(json.dumps({"format": "rb-plan-ceiling-exit-v1", "exit_code": code, "error": error,
                               "host": platform.node(), "time": datetime.now(timezone.utc).isoformat()}) + "\n")
    tmp.replace(out / f"{mode}.exit")


def _complete(rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    """The rows of the world-episodes that hold a row of every member of their size (2.2 review): a world-episode with
    fewer, from a kill between writes, is incomplete and dropped, so it is played again."""
    by: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for r in rows:
        by.setdefault((r["world"], int(r["episode"])), []).append(r)
    return [dict(r) for rs in by.values()
            if sorted(r["member"] for r in rs) == sorted(members_for(int(rs[0]["size"]))) for r in rs]


def _done(rows: Sequence[Mapping[str, Any]]) -> set[tuple[str, int]]:
    return {(r["world"], int(r["episode"])) for r in _complete(rows)}


def _keep_complete(path: Path) -> None:
    """Rewrite `path` with the complete world-episodes only (atomically), before a resume plays the rest."""
    rows = _read_rows(path)
    keep = _complete(rows)
    if len(keep) != len(rows) or (path.exists() and path.read_text() and not path.read_text().endswith("\n")):
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in keep))
        tmp.replace(path)


def _run_jobs(js: Sequence[dict], workers: int, horizon: int, rows_path: Path) -> list[dict]:
    """Ruling 20: the jobs run 12 producers first and each world-episode's rows are written as soon as it completes
    (`as_completed`), so a stop loses only the jobs still running."""
    from concurrent.futures import as_completed

    _keep_complete(rows_path)
    done = _done(_read_rows(rows_path))
    todo = [j | {"trace_dir": str(rows_path.parent / "traces")} for j in run_order(js)
            if (j["world"], j["episode"]) not in done]
    if workers <= 1:
        _init(horizon)
        for j in todo:
            _append_rows(rows_path, play_world(j)["rows"])
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init,
                                 initargs=(horizon,)) as ex:
            for f in as_completed([ex.submit(play_world, j) for j in todo]):
                _append_rows(rows_path, f.result()["rows"])
    return _read_rows(rows_path)


def _comparable(r: Mapping[str, Any]) -> dict:
    return {k: v for k, v in r.items() if k not in ("play_seconds", "solve_seconds")}


def timing_run(entries: Sequence[Any], episodes: int, workers: int, load_workers: int, horizon: int,
               out: Path) -> dict:
    """Ruling 20's timing. Pass A: one world-episode per hard family x size (the first in plan order), side by side,
    one process each, measured (CPU and wall seconds, peak threads and memory, every program's rows / columns /
    non-zeros); its rows are plan rows, written to `rows.jsonl`. Pass B (load): the same jobs again while
    `load_workers` - (their count) other processes play copies of the 12-producer timing job; the load factor is the
    largest pass-B wall over pass-A wall, and pass B's rows must equal pass A's. `load_workers` 0 skips pass B
    (factor 1, recorded as not measured)."""
    from concurrent.futures import FIRST_COMPLETED, wait

    first: dict[tuple[int, str], Any] = {}
    for e in entries:
        first.setdefault((e.size, e.family), e)
    timed = run_order([j for j in jobs(list(first.values()), episodes) if j["episode"] == first[(j["size"], j["family"])].episode_seeds[0]])
    traces = str(out / "traces")
    a_jobs = [j | {"trace_dir": traces, "measure": True} for j in timed]
    measures, rows_a = {}, {}
    with ProcessPoolExecutor(len(a_jobs), mp_context=get_context("spawn"), initializer=_init, initargs=(horizon,),
                             max_tasks_per_child=1) as ex:
        for j, res in zip(a_jobs, ex.map(play_world, a_jobs)):
            k = f"{j['size']}/{j['family']}"
            measures[k], rows_a[k] = res["measure"], res["rows"]
            _append_rows(out / "rows.jsonl", res["rows"])
    loaded, problems = {}, []
    if load_workers > len(a_jobs):
        filler_dir = out / "timing_filler_traces"
        filler = next(j for j in a_jobs if j["size"] == SIZE_DECIDES) | {"trace_dir": str(filler_dir), "measure": False}
        b_jobs = [j | {"trace_dir": str(filler_dir)} for j in a_jobs]
        fills = 0
        with ProcessPoolExecutor(load_workers, mp_context=get_context("spawn"), initializer=_init,
                                 initargs=(horizon,), max_tasks_per_child=1) as ex:
            pending = {ex.submit(play_world, j): f"{j['size']}/{j['family']}" for j in b_jobs}
            fill = {ex.submit(play_world, filler) for _ in range(load_workers - len(b_jobs))}
            fills += len(fill)
            while pending:
                ready, _ = wait(set(pending) | fill, return_when=FIRST_COMPLETED)
                for f in ready:
                    if f in pending:
                        k = pending.pop(f)
                        res = f.result()
                        loaded[k] = res["measure"]
                        if [_comparable(r) for r in res["rows"]] != [_comparable(r) for r in rows_a[k]]:
                            problems.append(f"{k}: pass B rows differ from pass A's")
                    else:
                        fill.discard(f)
                        if [_comparable(r) for r in f.result()["rows"]] != [_comparable(r) for r in rows_a[
                                f"{SIZE_DECIDES}/{filler['family']}"]]:
                            problems.append("a filler copy's rows differ from the 12-producer timing rows")
                        if pending:
                            fill.add(ex.submit(play_world, filler))
                            fills += 1
            for f in fill:
                f.cancel()
        import shutil

        shutil.rmtree(filler_dir, ignore_errors=True)
    factor = (max(loaded[k]["wall_s"] / measures[k]["wall_s"] for k in loaded) if loaded else 1.0)
    return {"format": FORMAT + "-timing", "jobs": measures, "loaded": loaded, "load_workers": load_workers,
            "load_factor": factor, "load_measured": bool(loaded),
            "price_s": {k: m["wall_s"] for k, m in measures.items()},
            "problems": problems + [p for rs in rows_a.values() for r in rs for p in r["problems"]],
            "host": host_facts()}


def host_facts() -> dict:
    """The host a timing or run plays on: vCPU, CPU model and the server type the launcher passes (`SERVER_TYPE`)."""
    return {"nproc": os.cpu_count(), "cpu": _cpu_model(), "server_type": os.environ.get("SERVER_TYPE")}


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            return next(ln.split(":", 1)[1].strip() for ln in fh if ln.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def _append(path: Path, row: Mapping[str, Any]) -> None:
    _append_rows(path, [row])


def _append_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """A world-episode's rows in one write, flushed and synced (2.2 review: a kill never leaves part of them)."""
    with path.open("a") as fh:
        fh.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        fh.flush()
        os.fsync(fh.fileno())


def _read_rows(path: Path) -> list[dict]:
    """The rows; a last line that does not parse (a write cut by a kill) is dropped."""
    if not path.exists():
        return []
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    out = []
    for i, ln in enumerate(lines):
        try:
            out.append(json.loads(ln))
        except ValueError:
            if i == len(lines) - 1:
                break
            raise
    return out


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


PANEL_EPISODES = 3  # ruling 20: the panel reads each world's first 3 registry episode seeds
PANEL_FORMAT = "rb-ceiling-panel-v1"


def panel_list(registry_path: Path) -> dict:
    """Ruling 20's shocked panel as a V-format list: every development gate world of `ws_loaded` shocked in the frozen
    v3 registry (4 at 12 producers, 1 at 42), the registry's world rules copied into each entry, `episodes_per_world`
    3. No sealed world is listed."""
    from .registry import load_registry

    reg = load_registry(registry_path)
    worlds = []
    for e in reg.entries:
        if (e.split, e.status, e.family, e.regime) != ("development", "gate", "ws_loaded", "shocked"):
            continue
        worlds.append(e.to_dict() | {"fund_mechanism": reg.fund_mechanism, "partial_delivery": reg.partial_delivery})
    if not worlds:
        raise ValueError(f"{registry_path}: no development gate world of ws_loaded shocked")
    return {"format": PANEL_FORMAT, "dry_run": False, "episodes_per_world": PANEL_EPISODES,
            "registry": {"name": reg.name, "version": reg.version,
                         "sha256": hashlib.sha256(Path(registry_path).read_bytes()).hexdigest()},
            "worlds": worlds}


def combined_reading(v_rows: Sequence[Mapping[str, Any]], panel_rows: Sequence[Mapping[str, Any]],
                     sources: Mapping[str, str]) -> dict:
    """Stage 2's reading (ruling 20): the calm ratios from V's read, the shocked ratios from the panel's, each read's
    rows checked as `reading` checks them; both sources named, and how many worlds the shocked regime rests on."""
    calm = [r for r in v_rows if r["regime"] == "calm"]
    shocked = [r for r in panel_rows if r["regime"] == "shocked"]
    doc = reading([*calm, *shocked])
    doc["sources"] = dict(sources) | {"note": "V's own shocked rows (ws_wide at 42) stay in V's reading.json only; "
                                                  "the shocked regime here is the panel's"}
    doc["rests_on"] = {str(size): {regime: len({r["world"] for r in rows if r["size"] == size})
                                   for regime, rows in (("calm", calm), ("shocked", shocked))}
                       for size in sorted({r["size"] for r in [*calm, *shocked]})}
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("timing", "size", "run", "recompute", "freeze", "panel-list", "reading"),
                    required=True)
    ap.add_argument("--valid", help="V's list (train.rb_worlds --mode valid) or the panel list (--mode panel-list)")
    ap.add_argument("--registry", help="panel-list: the frozen v3 registry")
    ap.add_argument("--out", help="panel-list: the list file to write")
    ap.add_argument("--v-dir", help="reading: V's read directory")
    ap.add_argument("--panel-dir", help="reading: the panel's read directory")
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--load-workers", type=int, help="timing: processes in the load pass (default --workers; 0 skips)")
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
    if a.mode == "panel-list":
        doc = panel_list(Path(a.registry))
        Path(a.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        print(f"{a.out}: {len(doc['worlds'])} worlds x {doc['episodes_per_world']} episodes")
        return 0
    out = Path(a.out_dir) if a.out_dir else None
    try:
        if out is None:
            raise ValueError("--out-dir is required")
        out.mkdir(parents=True, exist_ok=True)
        rows_path = out / "rows.jsonl"
        if a.mode == "reading":
            vd, pd = Path(a.v_dir), Path(a.panel_dir)
            for d in (vd, pd):
                if json.loads((d / "reading.json").read_text()).get("status") != "valid":
                    raise ValueError(f"{d}: its own reading is not valid")
            doc = combined_reading(_read_rows(vd / "rows.jsonl"), _read_rows(pd / "rows.jsonl"),
                                   {"calm": str(vd), "shocked": str(pd)})
            (out / "reading.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
            print(json.dumps({"status": doc["status"], "reading": doc.get("reading"), "rests_on": doc.get("rests_on")}))
            code = 0 if doc["status"] == "valid" else 2
            _exit(out, a.mode, code)
            return code
        if a.mode == "recompute":
            old = json.loads((out / "reading.json").read_text())
            spec = json.loads((out / "spec.json").read_text())
            rows = [r for r in _read_rows(rows_path) if r["world"] in set(spec["worlds"])]  # timing rows of cut worlds
            new = reading(rows)
            if spec.get("dry_run"):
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
        per_world = episodes_per_world(valid)
        if a.mode == "size":
            timing = json.loads(Path(a.timing).read_text())
            counts: dict[str, int] = {}
            for j in jobs(_entries(valid, sizes), per_world):
                k = job_key(j["size"], j["family"], j["regime"])
                counts[k] = counts.get(k, 0) + 1
            max_vcpu = None
            if not a.dry_run:
                if not timing.get("load_measured"):
                    raise ValueError("a real size needs a measured load factor (load_measured: false)")
                if not str((timing.get("host") or {}).get("server_type") or "").startswith("ccx"):
                    raise ValueError(f"the timing host is not a dedicated ccx: {timing.get('host')}")
                max_vcpu = int(timing["load_workers"])
            plan = size_plan(timing, counts, a.billed_vcpu_h, per_world, max_vcpu)
            (out / "sizes.json").write_text(json.dumps(plan | {
                "timing": timing, "all_counts": counts, "billed_vcpu_h": a.billed_vcpu_h, "per_world": per_world,
                "prereg_sha256": PREREG_SHA256}, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            code = 0 if plan["run"] else 3
            _exit(out, a.mode, code)
            return code
        entries = _entries(valid, sizes, a.max_worlds)
        if a.mode == "timing":
            lw0 = a.workers if a.load_workers is None else a.load_workers
            if lw0 > (os.cpu_count() or 1):
                raise ValueError(f"--load-workers {lw0} > this host's {os.cpu_count()} vCPU")
            if _read_rows(rows_path):
                raise ValueError(f"{rows_path} already holds rows: the timing writes its rows there first")
            lw = a.workers if a.load_workers is None else a.load_workers
            timing = timing_run(entries, per_world, a.workers, lw, a.horizon, out) | {
                "prereg_sha256": PREREG_SHA256, "source_commit": a.source_commit}
            (out / "timing.json").write_text(json.dumps(timing, indent=1, sort_keys=True) + "\n")
            print(json.dumps({"price_s": timing["price_s"], "load_factor": timing["load_factor"],
                              "problems": timing["problems"]}))
            code = 2 if timing["problems"] else 0
            _exit(out, a.mode, code)
            return code
        # run
        workers = a.workers
        if not a.dry_run:
            plan = json.loads(Path(a.sizes_json).read_text())
            again = size_plan(plan["timing"], plan["all_counts"], plan["billed_vcpu_h"], plan["per_world"],
                              plan["max_vcpu"])
            if plan.get("prereg_sha256") != PREREG_SHA256 or any(plan[k] != v for k, v in again.items()):
                raise ValueError("sizes.json was not sized under this pre-registration, or the size rule does not "
                                 "reproduce it")
            if not plan["run"]:
                _exit(out, a.mode, 3, "sizes.json says run: false")
                return 3
            if (os.cpu_count() or 0) < plan["workers"]:
                raise ValueError(f"sizes.json chose {plan['type']} ({plan['workers']} vCPU); this host has "
                                 f"{os.cpu_count()}")
            workers = plan["workers"]
            entries = plan_entries(entries, plan["cuts"])
            got: dict[str, int] = {}
            for j in jobs(entries, per_world):
                k = job_key(j["size"], j["family"], j["regime"])
                got[k] = got.get(k, 0) + 1
            if got != plan["counts"]:
                raise ValueError(f"the run's jobs {got} differ from sizes.json's counts {plan['counts']}")
            tcpu = plan["timing"]["host"]["cpu"]
            if _cpu_model() != tcpu:
                raise ValueError(f"this host's CPU ({_cpu_model()}) is not the timing host's ({tcpu})")
        spec = {"format": FORMAT, "driver": DRIVER, "dry_run": a.dry_run, "horizon": a.horizon,
                "valid": {"path": valid.name, "sha256": hashlib.sha256(valid.read_bytes()).hexdigest()},
                "episodes_per_world": per_world, "source_commit": a.source_commit, "host": platform.machine(),
                "host_facts": host_facts(),
                "timing_host": (json.loads(Path(a.sizes_json).read_text())["timing"]["host"] if a.sizes_json else None),
                "prereg_sha256": PREREG_SHA256, "worlds": [e.id for e in entries]}
        spec_path = out / "spec.json"
        if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
            raise ValueError(f"{out} holds a run with other pins; refusing to resume")
        spec_path.write_text(json.dumps(spec, indent=1, sort_keys=True) + "\n")
        planned = {(j["world"], j["episode"]) for j in jobs(entries, per_world)}
        rows = [r for r in _run_jobs(jobs(entries, per_world), workers, a.horizon, rows_path)
                if (r["world"], int(r["episode"])) in planned]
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
