"""The teacher read (rebuild-learned-stack task 3.2; design.md D8.3 as revised by rulings 22-24, 26, 28, 29;
notes/3.2.md).

The forecast planner (`rb_teacher`, EXP-0159's chosen combination, read from its pinned `choice.json`) plays as a stack
against the reference R on every world-episode EXP-0156 attempt 3 solved, and nothing else, so every row has its C_buy
and C_all: V at 12 producers (16 calm `ws_loaded` worlds, first episode; deciding), the panel at 12 (the gate's 4
development shocked `ws_loaded` worlds, first 3 episodes; deciding), V at 42 (6 world-episodes) and the panel at 42
(1 world x 3), both reported; the teacher's arms at 42 play under the accept turn's raised slots (`ACCEPT_SLOTS`,
rebuild rulings 44 / 45), R at 42 on the plain env as in EXP-0156, 12 on today's slots. Replicate 0, horizon 100, V's world rules. Nothing about the planner is chosen on these
worlds (ruling 22(b)): its rule, H and weight come from EXP-0159's grid on T-hard (ruling 24).

Arms: `rb_teacher` (deciding), `rb_teacher_visible`, `rb_teacher_kbuy`, `rb_teacher_future` (hidden information,
listed apart, never a label source). The reference: EXP-0156's members exactly (`plan_ceiling_read.members_for`),
replayed through the ceiling's job path (`plan_ceiling_read.jobs` + `_play`, no chain solved); R per world-episode =
the largest member units, the member that sets R the smallest id among ties. Every replayed member row must equal its
EXP-0156 row in units, deaths and digests, and every teacher row's digests must equal its world-episode's reference
digests, else the read is `invalid` (exit 2).

Readings (12 producers decide; the world is the unit, ruling 26): per cell (calm = V-12, shocked = panel-12) the
teacher's units minus R per world (a panel world = the mean of its 3 episodes), d = the mean over worlds, SE over
worlds; `teacher_ahead` (d > 3 SE, deaths not worse), `teacher_short` (d < -3 SE or deaths worse), `teacher_level`.
The read: `teacher_ahead` when both cells read it, `teacher_short` when either does, else `teacher_level`; `undefined`
when a cell has fewer than 2 worlds. `licence`: `teacher_ahead` / `secondary_rule` (ruling 26) / `none`. Everything
else (ceiling shares, margin counts, the gate's guards against R's member, the gate's hindsight baseline on the panel,
what `k5_rf5x`'s gates leave, the distance split, per-arm numbers, per-world tables) is reported, never deciding.

Modes `timing`, `size`, `run`, `recompute`, `freeze`; every mode but `freeze` writes `<mode>.exit` as its last act.
Pre-registration `PREREG` (`rb_prereg_teacher_v1`), frozen only after ruling 29's checks (never by this module's
tests).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import platform
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean, median
from typing import Any

from . import plan_ceiling_read as pcr

DRIVER = "tokenomics.eval.rb_teacher_read"
FORMAT = "rb-teacher-read-v1"
HORIZON = 100
REPLICATE = 0
SIZE_DECIDES = 12
FLOOR_SE = 3.0
MARGINS = dict(pcr.MARGINS)  # EXP-0156's margins: units >= 1.05 x R calm, >= 1.10 x R shocked (reported counts)
GUARD_MARGIN = 0.95  # the gate's run-down, worst-fill and full-order margins (ADR-0072, R8), reported beside them
BASELINE_LINE = 1.10  # panel worlds at >= 1.10 x the gate's hindsight baseline (ruling 26), counted
UNFUNDED_LINE = 0.05  # ruling 9: unfunded planned input units above 5% of planned input units at 12 -> the director
BLOCK = 10  # cycles per budget-share block (rulings 4-10)
DECIDING = "rb_teacher"
ARMS = ("rb_teacher", "rb_teacher_visible", "rb_teacher_kbuy", "rb_teacher_future")
ARM_MODES = {"rb_teacher": "forecast", "rb_teacher_visible": "visible", "rb_teacher_kbuy": "kbuy",
             "rb_teacher_future": "future"}
HIDDEN_INFORMATION = ("rb_teacher_future",)  # listed apart, never a label source (ruling 23's addition)
SECONDARY = {"panel_worlds": 4, "panel_world_episodes_min": 10, "panel_world_episodes": 12}  # ruling 26
AHEAD, LEVEL, SHORT, UNDEFINED = "teacher_ahead", "teacher_level", "teacher_short", "undefined"
LICENCES = ("teacher_ahead", "secondary_rule", "none")
CELLS = ("calm", "shocked", "v_shocked")  # calm = V's calm rows, shocked = the panel, v_shocked = V's shocked (42 only)
STOP_FACTOR = 1.5
SETUP_S = 145
LONG_42_S = 1200  # sizing.md: a 42-producer episode timed above 20 minutes cuts 42
CUT_ORDER = ("42:rb_teacher_visible", "42:rb_teacher_kbuy", "42:rb_teacher_future", "42")  # only on cost; 12 never
# Rebuild rulings 44 / 45: at 42 producers the accept turn's 64 slots cripple a stack under producer turns, so the
# teacher's arms at 42 play under `accept_slots` with the slot timing play's counts (EXP-0161: the largest lists bids
# 433, reservations 49, pending 11; 2 x, a power of two, floors 128 / 96 / 96). R at 42 is EXP-0156's members on the
# plain env (no accept turn), unchanged. At 12 the slots stay today's 64 / 48 / 48 (the largest list there 60), so the
# neutrality against EXP-0156 holds; 12 decides, 42 is reported.
ACCEPT_SLOTS = {42: (1024, 128, 96)}
ACCEPT_SLOTS_SOURCE = ("experiments/EXP-0161-rb-upgrade-cap-check/artifacts/slots/slots.json",
                       "ecd4f3aeaeb89384ac232edb12d7ad6dbfe36d43cd8699c4af1508b6a77799d4")  # ADR-0075
TIMING_FIELDS = ("seconds", "measure", "solve")  # left out when a filler is compared with its timed job
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_teacher_v1.json"
PREREG_SHA256 = "7e4b8116cc3c8edc6f4773db4e8b13fa0946cf221513b4ef0a88f54ed1819944"  # frozen for rulings 39 / 41; refrozen for rulings 44 / 45 / 47 (the teacher's arms at 42 under `accept_slots`, a 42 cell past them marked; 274187a6 and 489a2304 never ran)

REPO = Path(__file__).resolve().parents[3]
_E156 = "experiments/EXP-0156-rb-v-ceiling"
INPUTS = {  # path under the repository, sha256 (records that never change)
    "v_list": (f"{_E156}/artifacts/v_select/valid_worlds.json",
               "59ff4926af938002a13e01f76d5677e74f64a8fe6ee65725f5c3cb24a6372d54"),
    "panel_list": (f"{_E156}/panel/panel_list.json",
                   "469c8e13ebf53137e248355dd035a4cdf58d61c6e7238899d7408ed295992f36"),
    "v_rows": (f"{_E156}/artifacts/attempt-3/run/v/rows.jsonl",
               "a05d319b9f893015448656fd01022894f53248f1b008327c6a61df8fe25b0d5b"),
    "panel_rows": (f"{_E156}/artifacts/attempt-3/run/panel/rows.jsonl",
                   "6008a6ce3eb1ac4a1044a9e7972eef53c05f6f8c683d8278ce1f3f84083c192c"),
    "gate_episodes": ("experiments/EXP-0154-gate-v3-screen/artifacts/screen/episodes.csv",
                      "252bbeced9a87b12d6d2362a4d71f5e57cb0f3e934597e0c4965d6acf47113d7"),
}
# EXP-0159's choice, pinned by the pre-registration when it freezes: attempt 4, the grid under `headroom` (rulings 37,
# 39, 41: `forecast|mean|5|0.5`, R with the uncapped members)
CHOICE = "experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-4/teacher/grid/choice.json"
PARTS = (("V", "v_list", "v_rows"), ("panel", "panel_list", "panel_rows"))


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_path(name: str, root: Path = REPO) -> Path:
    return root / (CHOICE if name == "choice" else INPUTS[name][0])


def input_problems(root: Path = REPO, names: Sequence[str] = tuple(INPUTS)) -> list[str]:
    out = []
    for n in names:
        p = input_path(n, root)
        if not p.exists():
            out.append(f"{n}: {p} is missing")
        elif _sha(p) != INPUTS[n][1]:
            out.append(f"{n}: {p} is not the pinned sha256 {INPUTS[n][1][:12]}")
    return out


def combination(root: Path = REPO) -> str:
    """EXP-0159's chosen combination (`forecast|<rule>|<H>|<w>`), read from its `choice.json`."""
    chosen = json.loads(input_path("choice", root).read_text())["chosen"]
    if not chosen or len(chosen.split("|")) != 4 or not chosen.startswith("forecast|"):
        raise ValueError(f"{CHOICE}: no forecast combination chosen ({chosen!r})")
    return str(chosen)


# --- sample ---


def _read(path: Path) -> list[dict]:
    """The rows; a last line that does not parse (a write cut by a kill) is dropped, a bad line before it raises."""
    if not Path(path).exists():
        return []
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    out = []
    for i, ln in enumerate(lines):
        try:
            out.append(json.loads(ln))
        except ValueError:
            if i == len(lines) - 1:
                break
            raise
    return out


def r_member(rows: Sequence[Mapping[str, Any]], key: str = "member") -> Mapping[str, Any]:
    """The row that sets R: the largest units, ties to the smallest member id (`plan_ceiling_read.play_world`)."""
    top = max(float(r["units"]) for r in rows)
    return min((r for r in rows if float(r["units"]) == top), key=lambda r: r[key])


def ceiling_rows(root: Path = REPO) -> dict[str, dict[str, dict]]:
    """EXP-0156 attempt 3's rows by world-episode (`world|episode`) and member."""
    out: dict[str, dict[str, dict]] = {}
    for _, _, rows_name in PARTS:
        for r in _read(input_path(rows_name, root)):
            out.setdefault(f"{r['world']}|{r['episode']}", {})[r["member"]] = r
    return out


def _solved(rows: Mapping[str, Mapping[str, Any]], size: int) -> bool:
    """A world-episode EXP-0156 solved: every member's row, the member that sets R with its chain, every bound
    optimal and no problem."""
    if sorted(rows) != sorted(pcr.members_for(size)):
        return False
    best = r_member(list(rows.values()))
    return bool(best.get("chain")) and bool(best.get("status")) and \
        all(s == "optimal" for s in best["status"].values()) and not any(r["problems"] for r in rows.values())


def sample(root: Path = REPO) -> list[dict]:
    """Every world-episode EXP-0156 attempt 3 solved, in list order (V, then the panel): part, size, world, episode,
    regime, family, the world entry and the reference members' gate jobs (`plan_ceiling_read.jobs`, replicate 0)."""
    ceil = ceiling_rows(root)
    out = []
    for part, list_name, _ in PARTS:
        lst = input_path(list_name, root)
        entries = pcr._entries(lst, (12, 42))
        by_id = {e.id: e for e in entries}
        for wj in pcr.jobs(entries, pcr.episodes_per_world(lst)):
            key = f"{wj['world']}|{wj['episode']}"
            if key not in ceil or not _solved(ceil[key], wj["size"]):
                continue
            e = by_id[wj["world"]]
            out.append({"part": part, "size": wj["size"], "world": wj["world"], "episode": int(wj["episode"]),
                        "regime": wj["regime"], "family": wj["family"],
                        "entry": e.to_dict() | {"fund_mechanism": e.fund_mechanism,
                                                "partial_delivery": e.partial_delivery},
                        "members": wj["members"]})
    return out


def sample_list(s: Sequence[Mapping[str, Any]]) -> list[list]:
    return [[x["part"], x["size"], x["world"], x["episode"], x["regime"]] for x in s]


def select(s: Sequence[dict], worlds: Mapping[str, int] | None = None, episodes: int | None = None) -> list[dict]:
    """Dry-run filters: `worlds` {size or `<part>-<size>`: n} keeps the first n worlds per key in sample order (sizes
    not named are not played); `episodes` the first n episodes of each world."""
    out, seen, per = [], {}, {}
    for x in s:
        k = next((k for k in (f"{x['part']}-{x['size']}", str(x["size"])) if worlds is None or k in worlds), None)
        if k is None:
            continue
        ws = seen.setdefault(k, [])
        if x["world"] not in ws:
            if worlds is not None and len(ws) >= worlds[k]:
                continue
            ws.append(x["world"])
        n = per.get(x["world"], 0)
        if episodes is not None and n >= episodes:
            continue
        per[x["world"]] = n + 1
        out.append(x)
    return out


# --- jobs ---


def make_teacher(arm: str, combo: str) -> Any:
    """The arm's planner: the chosen rule, H and w in every mode (`visible` plans t ... t + TTL, as the grid's), gamma
    the grid's (`rb_teacher_grid.GAMMA`)."""
    from .rb_teacher import Teacher
    from .rb_teacher_grid import GAMMA

    _, rule, h, w = combo.split("|")
    mode = ARM_MODES[arm]
    return Teacher(mode=mode, rule=rule, horizon=None if mode == "visible" else int(h), w_forecast=float(w),
                   gamma=GAMMA)


TWIN = "twin:" + DECIDING  # the deciding arm played without any probe, one world-episode per cell
BOUND = "headroom"  # rebuild ruling 37 (ADR-0074): the read plays under the `headroom` replenishment bound, every job


def uncapped(mj: Mapping[str, Any]) -> dict[str, Any] | None:
    """Ruling 37 step 2: the uncapped member (`k5_rf5x_nocap`) beside a `k5_rf5x` member's gate job; None for another
    producer (the `random` producer at 42 keeps its meaning, ADR-0074)."""
    from .baselines import K5_RF5X, K5_RF5X_NOCAP

    if mj["producing"] != K5_RF5X:
        return None
    return dict(mj) | {"producing": K5_RF5X_NOCAP, "subject": f"{K5_RF5X_NOCAP}/{mj['ordering']}"}


def read_members(size: int) -> tuple[str, ...]:
    """The read's reference members: EXP-0156's (checked against its rows) and the uncapped member beside each `k5_rf5x`
    member (ruling 37); R = the largest of all per world-episode."""
    from .baselines import K5_RF5X, K5_RF5X_NOCAP

    caps = pcr.members_for(size)
    return caps + tuple(f"{K5_RF5X_NOCAP}/{m.split('/', 1)[1]}" for m in caps if m.split("/", 1)[0] == K5_RF5X)


def jobs_for(s: Sequence[Mapping[str, Any]], horizon: int, combo: str, arms: Sequence[str] = ARMS) -> list[dict]:
    """Per world-episode one job per teacher arm and one per reference member (members are always played); and, on
    the first world-episode of each (size, cell), the deciding arm once more without any probe (the twin: its row
    must equal the probed row, so the probes change no play)."""
    out = []
    twinned: set[tuple[int, str]] = set()
    for x in s:
        meta = {k: x[k] for k in ("part", "size", "world", "episode", "regime", "family")} | {
            "replicate": REPLICATE, "horizon": horizon}
        slots = {"slots": list(ACCEPT_SLOTS[x["size"]])} if x["size"] in ACCEPT_SLOTS else {}
        for arm in arms:
            out.append(meta | {"job_id": f"{arm}|{x['world']}|{x['episode']}", "kind": "teacher", "arm": arm,
                               "entry": x["entry"], "combo": combo, "bound": BOUND} | slots)
        for mj in list(x["members"]) + [u for u in map(uncapped, x["members"]) if u is not None]:
            out.append(meta | {"job_id": f"ref:{mj['subject']}|{x['world']}|{x['episode']}", "kind": "member",
                               "arm": f"ref:{mj['subject']}", "member": mj, "bound": BOUND})
        cell = (int(x["size"]), cell_of(x["part"], x["regime"]))
        if DECIDING in arms and cell not in twinned:
            twinned.add(cell)
            out.append(meta | {"job_id": f"{TWIN}|{x['world']}|{x['episode']}", "kind": "twin", "arm": TWIN,
                               "entry": x["entry"], "combo": combo, "bound": BOUND} | slots)
    return out


def class_of(job: Mapping[str, Any]) -> str:
    """A job's price class: size, part and arm (notes/3.2.md §5: one timed world-episode per (size, part))."""
    return f"{job['size']}/{job['part']}/{DECIDING if job['arm'] == TWIN else job['arm']}"  # a twin costs its arm


def plan_doc(js: Sequence[Mapping[str, Any]]) -> list[dict]:
    """The plan as run.json keeps it (what the readings need of each job)."""
    keys = ("job_id", "kind", "arm", "part", "size", "world", "episode", "regime", "family")
    return [{k: j[k] for k in keys} for j in js]


class Probe:
    """Read-only measures taken from the policies' calls (an observer in this module; `domain/` and `rb_teacher.py`
    untouched): at a cycle's first producer turn each producer's budget (set at the start of the cycle under a
    budget-first mechanism) summed by chain level (`fund_trace.producer_roles`); at its first ordering call the fund
    step's grants (`last_budget_grants`): the asks placed and those granted 0, which expire unfunded (ruling 9)."""

    def __init__(self) -> None:
        self.budgets: dict[int, dict[str, int] | None] = {}
        self.grants: dict[int, dict[str, int] | None] = {}
        self._roles: dict[str, str] | None = None
        self.max_bids = 0  # ruling 39: the largest bid list a producer held when its production started
        self.past_slots = 0  # and the bids past the accept turn's slots (the env's), summed over producer-cycles
        self.claims_past = 0  # ruling 44: carried reservations and pending claims past their slots, likewise
        self._wrapped: int | None = None

    def producing(self, base: Callable[[Any, str], Any]) -> Callable[[Any, str], Any]:
        def p(env: Any, agent: str) -> Any:
            self._budget(env.system)
            self._bids(env.system, env.spec_)
            return base(env, agent)
        return p

    def _bids(self, system: Any, spec: Any = None) -> None:
        """Wraps each producer's `produce` once per system (the first producing call of the episode comes before any
        production) to read its bid list at entry: the cycle's routed bids on the plain auction and under producer
        turns alike (`ProducingAgent.bids` is cleared only inside `produce`). Read-only."""
        if self._wrapped == id(system):
            return
        self._wrapped = id(system)
        from ..env.producer_turns import DEFAULT_SLOTS, accept_slots

        k_bid, k_res, k_pend = accept_slots(spec) if spec is not None else DEFAULT_SLOTS

        for prod in system.producing_agents.values():
            inner = prod.produce

            def produce(*args: Any, _inner: Any = inner, _p: Any = prod, **kwargs: Any) -> Any:
                n = len(_p.bids)
                self.max_bids = max(self.max_bids, n)
                self.past_slots += max(0, n - k_bid)
                self.claims_past += max(0, len(_p.reservations) - k_res) + max(0, len(_p.pending) - k_pend)
                return _inner(*args, **kwargs)

            prod.produce = produce

    def ordering(self, base: Callable[[Any, str], Any]) -> Callable[[Any, str], Any]:
        def o(env: Any, agent: str) -> Any:
            self._grant(env.system)
            return base(env, agent)
        return o

    def _budget(self, system: Any) -> None:
        t = int(system.cycle_counter)
        if t in self.budgets:
            return
        if not hasattr(system, "producer_budgets"):
            self.budgets[t] = None
            return
        if self._roles is None:
            from .fund_trace import producer_roles

            self._roles = {str(k): v for k, v in producer_roles(system).items()}
        acc: dict[str, int] = {}
        for pid, b in system.producer_budgets().items():
            role = self._roles[str(pid)]
            acc[role] = acc.get(role, 0) + int(b)
        self.budgets[t] = acc

    def _grant(self, system: Any) -> None:
        t = int(system.cycle_counter)
        if t in self.grants:
            return
        g = getattr(system, "last_budget_grants", None)
        if g is None:
            self.grants[t] = None
            return
        acc = {"input_asks": 0, "input_units": 0, "input_unfunded_asks": 0, "input_unfunded_units": 0,
               "investment_asks": 0, "investment_unfunded_asks": 0, "unknown": 0}
        for oid, tokens in g.items():
            o = system.orders.get(oid)
            if o is None:
                acc["unknown"] += 1
                continue
            k = "input" if o.kind() == "replenishment" else "investment" if o.kind() == "investment" else None
            if k is None:
                acc["unknown"] += 1
                continue
            acc[f"{k}_asks"] += 1
            if k == "input":
                acc["input_units"] += int(o.quantity)
            if int(tokens) == 0:
                acc[f"{k}_unfunded_asks"] += 1
                if k == "input":
                    acc["input_unfunded_units"] += int(o.quantity)
        self.grants[t] = acc

    def summary(self) -> dict[str, Any]:
        blocks: dict[str, dict[str, int]] = {}
        for t, b in sorted(self.budgets.items()):
            if b is None:
                continue
            k = str((t - 1) // BLOCK)
            for role, v in b.items():
                blocks.setdefault(k, {})[role] = blocks.setdefault(k, {}).get(role, 0) + v
        asks: dict[str, int] = {}
        for a in self.grants.values():
            for k, v in (a or {}).items():
                asks[k] = asks.get(k, 0) + v
        return {"budget_blocks": blocks if any(b is not None for b in self.budgets.values()) else None,
                "budget_cycles": sum(b is not None for b in self.budgets.values()),
                "asks": asks if any(a is not None for a in self.grants.values()) else None,
                "grant_cycles": sum(a is not None for a in self.grants.values()),
                "max_bid_list": int(self.max_bids), "bids_past_slots": int(self.past_slots),
                "claims_past_slots": int(self.claims_past)}


def _row(job: Mapping[str, Any], st: Mapping[str, Any], units: float, seconds: float,
         probe: Probe, capacity: Any) -> dict[str, Any]:
    from .gate import row_from_stats, row_to_dict, with_order_counts

    gr = row_to_dict(with_order_counts(row_from_stats(job["world"], job["size"], job["regime"], job["episode"],
                                                      job["arm"], REPLICATE, st), st))
    return {k: job[k] for k in ("job_id", "kind", "arm", "part", "size", "world", "episode", "regime", "family")} | {
        "units": float(units), "dead": bool(st["dead"]), "demand_digest": st.get("demand_digest"),
        "shock_digest": st.get("shock_digest"), "gate_row": gr, "probe": probe.summary(),
        # ruling 31.3: capacity both ways (r_end in gate_row; r0_end, absolute capacity, investments applied,
        # restoration accept delay), reported, never deciding
        "capacity": capacity.cells(),
        "seconds": round(seconds, 3)} | {k: st[k] for k in ("replenish_edge_asks", "replenish_edge_units") if k in st}


@contextmanager
def _probed_policies(probe: Probe, capacity: Any) -> Iterator[None]:
    """The gate's `_policies` wrapped for one member job so the probe sees its calls (restored in a `finally`);
    `plan_ceiling_read._play` itself is unchanged and looks the function up at call time."""
    from . import gate_cli as g

    orig = g._policies

    def wrapped(job: Any) -> tuple[Any, Any]:
        p, o = orig(job)
        return capacity.wrap(probe.producing(p)), probe.ordering(o)

    g._policies = wrapped
    try:
        yield
    finally:
        g._policies = orig


@contextmanager
def _bounded_world_rules(bound: str | None) -> Iterator[None]:
    """`registry.with_world_rules` wrapped so the world the ceiling's job path builds carries the replenishment bound
    (ADR-0074; restored in a `finally`); `plan_ceiling_read._play` itself is unchanged and looks the function up at
    call time."""
    from dataclasses import replace

    from . import registry as reg

    orig = reg.with_world_rules

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        cfg = orig(*args, **kwargs)
        return replace(cfg, replenish_bound=bound) if bound else cfg

    reg.with_world_rules = wrapped
    try:
        yield
    finally:
        reg.with_world_rules = orig


def _play_member(job: Mapping[str, Any]) -> dict[str, Any]:
    """A reference member through the ceiling's job path (`plan_ceiling_read._play`), no chain solved, under the
    job's replenishment bound."""
    from .rb_teacher_grid import CapacityProbe

    pcr._init(int(job["horizon"]))
    probe, capacity = Probe(), CapacityProbe()
    t0 = time.perf_counter()
    with _probed_policies(probe, capacity), _bounded_world_rules(job.get("bound")):
        obs, units, st = pcr._play(job["member"])
    del obs
    return _row(job, st, units, time.perf_counter() - t0, probe, capacity)


def _play_teacher(job: Mapping[str, Any]) -> dict[str, Any]:
    """A teacher arm on the teacher's env (`rb_imitation.make_env`: producer turns, the market view, the draw key),
    the fund turn at its default, as `rb_teacher_grid.play` plays it."""
    from ..env.producer_turns import default_fund_policy
    from ..train import rb_imitation as ri
    from .gate_cli import pin_blas
    from .runner import run_episode

    pin_blas()
    from .rb_teacher_grid import CapacityProbe, _env_for

    env = _env_for(job)  # `rb_imitation.make_env` under the job's replenishment bound

    teacher = make_teacher(job["arm"], job["combo"])
    probe, capacity = Probe(), CapacityProbe()
    capacity.attach(env)
    t0 = time.perf_counter()
    run_episode(env, probe.producing(teacher.producing), probe.ordering(teacher.ordering), seed=int(job["episode"]),
                action_seed=None, fund_policy=default_fund_policy, accept_policy=teacher.accept)
    secs = time.perf_counter() - t0
    st = env.episode_stats
    u = st["consumer_fulfilled_units"]
    row = _row(job, st, float(sum(u.values()) if isinstance(u, dict) else u), secs, probe, capacity)
    solves = teacher.solves
    row |= {"declines": dict(teacher.declines), "beyond_k": int(getattr(env, "turn_beyond_k", 0) or 0),
            "solve_cycles": len(solves),
            "unsolved": [[int(s["cycle"]), str(s["status"])[:300]] for s in solves if s["status"] != "optimal"],
            "solve": {"total_s": round(sum(s["seconds"] for s in solves), 3),
                      "max_s": round(max((s["seconds"] for s in solves), default=0.0), 3),
                      "max_vars": max((s["variables"] for s in solves), default=0)}}
    return row


def _play_twin(job: Mapping[str, Any]) -> dict[str, Any]:
    """The deciding arm on the teacher's env with no probe attached (neither `Probe` nor `CapacityProbe`)."""
    from ..env.producer_turns import default_fund_policy
    from ..train import rb_imitation as ri
    from .gate import row_from_stats, row_to_dict, with_order_counts
    from .gate_cli import pin_blas
    from .runner import run_episode

    pin_blas()
    from .rb_teacher_grid import _env_for

    env = _env_for(job)
    teacher = make_teacher(DECIDING, job["combo"])
    t0 = time.perf_counter()
    run_episode(env, teacher.producing, teacher.ordering, seed=int(job["episode"]), action_seed=None,
                fund_policy=default_fund_policy, accept_policy=teacher.accept)
    st = env.episode_stats
    u = st["consumer_fulfilled_units"]
    gr = row_to_dict(with_order_counts(row_from_stats(job["world"], job["size"], job["regime"], job["episode"],
                                                      DECIDING, REPLICATE, st), st))
    return {k: job[k] for k in ("job_id", "kind", "arm", "part", "size", "world", "episode", "regime", "family")} | {
        "units": float(sum(u.values()) if isinstance(u, dict) else u), "dead": bool(st["dead"]),
        "demand_digest": st.get("demand_digest"), "shock_digest": st.get("shock_digest"), "gate_row": gr,
        "seconds": round(time.perf_counter() - t0, 3)}


TWIN_FIELDS = ("units", "dead", "demand_digest", "shock_digest", "gate_row")


def play(job: dict) -> dict[str, Any]:
    """One job's row (a teacher arm, a reference member or the twin); a timing job also carries its measures."""
    meter = pcr._Meter() if job.get("measure") else None
    row = (_play_teacher(job) if job["kind"] == "teacher" else _play_twin(job) if job["kind"] == "twin"
           else _play_member(job))
    if meter is not None:
        row["measure"] = meter.done()
    return row


# --- the readings ---


def cell_of(part: str, regime: str) -> str:
    return "shocked" if part == "panel" else "calm" if regime == "calm" else "v_shocked"


def _se(v: Sequence[float]) -> float | None:
    n = len(v)
    if n < 2:
        return None
    m = fmean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n)


def cell_reading(we: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One cell from its world-episodes ({world, episode, t, r, t_dead, r_dead}): per world the mean of (t - r) over
    its episodes; d = the mean over worlds, SE over worlds (ruling 26); deaths worse when the teacher's death share
    over the cell's world-episodes exceeds R's."""
    by: dict[str, list[Mapping[str, Any]]] = {}
    for x in we:
        by.setdefault(x["world"], []).append(x)
    dw = {w: fmean(float(x["t"]) - float(x["r"]) for x in xs) for w, xs in sorted(by.items())}
    n = len(dw)
    t_share = sum(bool(x["t_dead"]) for x in we) / len(we) if we else None
    r_share = sum(bool(x["r_dead"]) for x in we) / len(we) if we else None
    worse = bool(we) and t_share > r_share  # type: ignore[operator]
    d = fmean(dw.values()) if dw else None
    se = _se(list(dw.values()))
    if n < 2:
        label = UNDEFINED
    elif worse or d < -FLOOR_SE * se:  # type: ignore[operator]
        label = SHORT
    elif d > FLOOR_SE * se:  # type: ignore[operator]
        label = AHEAD
    else:
        label = LEVEL
    return {"label": label, "worlds": n, "world_episodes": len(we), "d": d, "se": se,
            "floor": FLOOR_SE * se if se is not None else None, "teacher_death_share": t_share,
            "r_death_share": r_share, "deaths_worse": worse, "per_world": dw,
            "worlds_ahead": sum(v > 0 for v in dw.values()),
            "world_episodes_ahead": sum(float(x["t"]) > float(x["r"]) for x in we)}


def combine(calm: Mapping[str, Any], shocked: Mapping[str, Any]) -> dict[str, Any]:
    """The read over the two 12-producer cells and the licence for stage 3b (ruling 26's secondary rule)."""
    labels = (calm["label"], shocked["label"])
    if UNDEFINED in labels:
        read = UNDEFINED
    elif labels == (AHEAD, AHEAD):
        read = AHEAD
    elif SHORT in labels:
        read = SHORT
    else:
        read = LEVEL
    rule = {"applies": labels == (AHEAD, LEVEL), "panel_worlds": shocked["worlds"],
            "panel_worlds_ahead": shocked["worlds_ahead"], "panel_world_episodes": shocked["world_episodes"],
            "panel_world_episodes_ahead": shocked["world_episodes_ahead"],
            "deaths_not_worse": not shocked["deaths_worse"], "needs": SECONDARY}
    rule["holds"] = bool(rule["applies"] and shocked["worlds"] >= SECONDARY["panel_worlds"]
                         and shocked["worlds_ahead"] == shocked["worlds"]
                         and shocked["world_episodes_ahead"] >= SECONDARY["panel_world_episodes_min"]
                         and rule["deaths_not_worse"])
    licence = "teacher_ahead" if read == AHEAD else "secondary_rule" if rule["holds"] else "none"
    return {"reading": read, "licence": licence, "secondary_rule": rule}


def _episode_row(r: Mapping[str, Any], subject: str) -> Any:
    from .gate import row_from_dict

    return replace(row_from_dict(r["gate_row"]), subject=subject, units=float(r["units"]))


def _roster(size: int) -> Any:
    from .roster import Roster, RosterMember, contract_for, is_stochastic

    return Roster(name="rb-teacher-read", replicates=2, members=tuple(
        RosterMember(*m.split("/"), contract_for(*m.split("/")), is_stochastic(*m.split("/")))
        for m in pcr.members_for(size)))


def _full_share(r: Mapping[str, Any]) -> float | None:
    g = r["gate_row"]
    placed = g.get("orders_placed")
    return int(g["orders_full"]) / int(placed) if placed not in (None, "", "0") else None


def _num(g: Mapping[str, Any], k: str) -> float | None:
    v = g.get(k)
    return None if v in (None, "") else float(v)


def _mean(v: Sequence[float | None]) -> float | None:
    x = [a for a in v if a is not None]
    return fmean(x) if x else None


def _median(v: Sequence[float | None]) -> float | None:
    x = [a for a in v if a is not None]
    return median(x) if x else None


def _arm_stats(rs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per arm (or R's member), pooled over a cell's world-episodes."""
    from .gate import worst_fill_statistic

    if not rs:
        return {"world_episodes": 0}
    out: dict[str, Any] = {
        "world_episodes": len(rs), "units_mean": fmean(float(r["units"]) for r in rs),
        "full_order_share_mean": _mean([_full_share(r) for r in rs]),
        "deaths": sum(bool(r["dead"]) for r in rs), "death_share": sum(bool(r["dead"]) for r in rs) / len(rs),
        "r_start_mean": _mean([_num(r["gate_row"], "r_start") for r in rs]),
        "r_end_mean": _mean([_num(r["gate_row"], "r_end") for r in rs]),
        "r0_end_mean": _mean([r.get("capacity", {}).get("r0_end") for r in rs]),  # ruling 31.3, reported
        "cap_end_mean": _mean([r.get("capacity", {}).get("cap_end") for r in rs]),
        "cap_max_end_mean": _mean([r.get("capacity", {}).get("cap_max_end") for r in rs]),
        "worst_fill_mean": _mean([worst_fill_statistic([_episode_row(r, "x")]) for r in rs]),
        "held_mean": _mean([_num(r["gate_row"], "holding_units_per_cycle") for r in rs]),
        "consumer_rejection_mean": _mean([_num(r["gate_row"], "consumer_rejection_rate") for r in rs]),
        "investment_rejection_mean": _mean([_num(r["gate_row"], "investment_rejection_rate") for r in rs]),
        # ruling 39, reported: the largest bid list at a producer's production and the bids past the accept turn's
        # slots (K_BID; under producer turns the env's `turn_beyond_k` counts the bids and claims it did not encode)
        "bid_lists": {"max_bid_list": max(int(r["probe"].get("max_bid_list", 0)) for r in rs),
                      "bids_past_slots": sum(int(r["probe"].get("bids_past_slots", 0)) for r in rs),
                      "claims_past_slots": sum(int(r["probe"].get("claims_past_slots", 0)) for r in rs),
                      "world_episodes_past_slots": sum(int(r["probe"].get("bids_past_slots", 0)) > 0 for r in rs)}}
    if any("replenish_edge_asks" in r for r in rs):  # ADR-0074's watch: 0 expected, any other count named
        out["edge"] = {"asks": sum(int(r.get("replenish_edge_asks") or 0) for r in rs),
                       "units": sum(int(r.get("replenish_edge_units") or 0) for r in rs),
                       "world_episodes": sorted(f"{r['world']}|{r['episode']}" for r in rs
                                                if r.get("replenish_edge_asks"))}
    if all(r["kind"] == "teacher" for r in rs):
        cyc = sum(int(r["solve_cycles"]) for r in rs)
        msgs: dict[str, int] = {}
        for r in rs:
            for _, m in r["unsolved"]:
                msgs[m] = msgs.get(m, 0) + 1
        out |= {"declines": {k: sum(int(r["declines"].get(k, 0)) for r in rs) for k in ("later", "never")},
                "beyond_k": sum(int(r["beyond_k"]) for r in rs),
                "solve_s_per_cycle": (sum(float(r["solve"]["total_s"]) for r in rs) / cyc) if cyc else None,
                "solve_s_max": max(float(r["solve"]["max_s"]) for r in rs),
                "unsolved_cycles": sum(len(r["unsolved"]) for r in rs), "unsolved_messages": msgs}
    asks: dict[str, int] = {}
    measured = [r for r in rs if r["probe"]["asks"] is not None]
    for r in measured:
        for k, v in r["probe"]["asks"].items():
            asks[k] = asks.get(k, 0) + int(v)
    share = asks["input_unfunded_units"] / asks["input_units"] if asks.get("input_units") else None
    out["unfunded_asks"] = ({"not_measured": "no budget grants in these episodes"} if not measured else
                            asks | {"unfunded_input_unit_share": share, "line": UNFUNDED_LINE,
                                    "over_line": share is not None and share > UNFUNDED_LINE})
    blocks: dict[str, dict[str, int]] = {}
    for r in rs:
        for b, roles in (r["probe"]["budget_blocks"] or {}).items():
            for role, v in roles.items():
                blocks.setdefault(b, {})[role] = blocks.setdefault(b, {}).get(role, 0) + int(v)
    out["budget_shares_by_block"] = (
        {"not_measured": "no budget-first mechanism in these episodes"} if not blocks else
        {f"{int(b) * BLOCK + 1}-{int(b) * BLOCK + BLOCK}": {role: v / sum(roles.values()) if sum(roles.values())
                                                            else None for role, v in sorted(roles.items())}
         for b, roles in sorted(blocks.items(), key=lambda kv: int(kv[0]))})
    return out


def _end_ratios(arm: str, wk: Sequence[str], we_info: Mapping[str, Mapping[str, Any]]) -> dict[str, float | None]:
    """Ruling 34.3 (reported, never deciding the read): per world, the mean over its episodes of the arm's working
    capacity at the end (`capacity.cap_end`, absolute units) over the R member's on the same world-episode, and of its
    r_end over the R member's; None when a value is missing (a ratio over 0 is 1, as `gate.paired_world` reads it).
    Ruling 35: the first is the gate's run-down reading (the user's decision), r_end's ratio is reported."""

    def ratio(x: float | None, y: float | None) -> float | None:
        if x is None or y is None:
            return None
        return 1.0 if y == 0 else x / y

    out: dict[str, float | None] = {}
    for name, get in (("cap_end_ratio", lambda r: r.get("capacity", {}).get("cap_end")),
                      ("r_end_ratio", lambda r: _num(r["gate_row"], "r_end"))):
        v = [ratio(get(we_info[k]["arms"][arm]), get(we_info[k]["members"][we_info[k]["r_member"]])) for k in wk]
        out[name] = fmean(v) if v and all(x is not None for x in v) else None  # type: ignore[arg-type]
    return out


def _capped_mean(v: Sequence[float | None]) -> dict[str, Any]:
    """The equal-weight mean over worlds of min(1, ratio), beside the paired guard's margin 0.95 (ruling 34.3)."""
    x = [min(1.0, a) for a in v if a is not None]
    m = fmean(x) if x else None
    return {"capped_mean": m, "margin": GUARD_MARGIN, "worlds": len(x),
            "worlds_below_margin": sum(1 for a in v if a is not None and a < GUARD_MARGIN)}


def _guards(eps_rows: Mapping[str, Mapping[int, Sequence[Any]]], size: int) -> dict[str, Any]:
    """The gate's guards as the gate reads them (ruling 26), the teacher (subject `candidate`) against the member that
    sets each world-episode's hindsight baseline (= R): `gate.paired_world`'s run-down and worst-fill ratios and the
    full-order ratio (`gate._full_order_shares`), per world; the cell = the equal-weight mean over worlds; each beside
    its margin 0.95. Reported."""
    from .gate import _full_order_shares, paired_world

    roster = _roster(size)
    per_world, rd, wf, fo = {}, [], [], []
    for w, eps in sorted(eps_rows.items()):
        episodes = sorted(eps)
        pw = paired_world(eps, episodes, roster)
        _, _, full = _full_order_shares(eps, episodes, roster)
        per_world[w] = {"run_down_ratio": pw.run_down_ratio, "worst_fill_ratio": pw.worst_fill_ratio,
                        "full_order_ratio": full, "run_down_unmeasurable": list(pw.unmeasurable)}
        for v, acc in ((pw.run_down_ratio, rd), (pw.worst_fill_ratio, wf), (full, fo)):
            if v is not None:
                acc.append(v)

    def entry(v: list[float]) -> dict[str, Any]:
        m = fmean(v) if v else None
        return {"ratio": m, "margin": GUARD_MARGIN, "below_margin": m is not None and m < GUARD_MARGIN,
                "worlds": len(v)}

    return {"run_down": entry(rd), "worst_fill": entry(wf), "full_orders": entry(fo), "per_world": per_world}


def _we_size(v: Mapping[str, Any]) -> int:
    return int(next(iter(v["members"].values()))["size"])


def _we_cell(v: Mapping[str, Any]) -> str:
    r = next(iter(v["members"].values()))
    return cell_of(r["part"], r["regime"])


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]],
            ceiling: Mapping[str, Mapping[str, Mapping[str, Any]]], gate_best: Mapping[str, Mapping[str, Any]],
            horizon: int) -> dict[str, Any]:
    """The reading from the rows alone (a recompute rebuilds it). `ceiling` = EXP-0156's rows by world-episode and
    member (neutrality, bounds); `gate_best` = the roster's best replicate-mean units per panel world-episode
    (EXP-0154). Invalid on a missing or doubled row, a neutrality difference (horizon 100 only: EXP-0156 played 100),
    a digest difference or a missing ceiling bound (horizon 100)."""
    planned = {j["job_id"]: j for j in plan}
    seen: dict[str, Mapping[str, Any]] = {}
    invalid: list[str] = []
    doubled = 0
    for r in rows:
        if r["job_id"] not in planned:
            continue
        if r["job_id"] in seen:
            doubled += 1
        seen[r["job_id"]] = r
    missing = sorted(set(planned) - set(seen))
    if missing:
        invalid.append(f"{len(missing)} planned jobs without a row, e.g. {missing[0]}")
    if doubled:
        invalid.append(f"{doubled} doubled rows")
    by_we: dict[str, dict[str, Mapping[str, Any]]] = {}
    twins: dict[str, Mapping[str, Any]] = {}
    for r in seen.values():
        if r["arm"] == TWIN:
            twins[f"{r['world']}|{r['episode']}"] = r
            continue
        by_we.setdefault(f"{r['world']}|{r['episode']}", {})[r["arm"]] = r
    twin_check = {"rows": len(twins), "differences": []}
    for key, tw in sorted(twins.items()):  # the probes change no play: the twin equals the probed deciding row
        pr = by_we.get(key, {}).get(DECIDING)
        diff = ["missing probed row"] if pr is None else [
            f for f in TWIN_FIELDS if (tw[f] if f != "gate_row" else {k: v for k, v in tw[f].items() if k != "subject"})
            != (pr[f] if f != "gate_row" else {k: v for k, v in pr[f].items() if k != "subject"})]
        if diff:
            twin_check["differences"].append(f"{key} twin: {diff}")
    check_neutral = horizon == HORIZON
    neutral = {"checked": check_neutral, "rows": 0, "differences": []}
    if not check_neutral:  # EXP-0156's bounds and EXP-0154's baseline describe horizon 100: neither is read
        neutral["note"] = f"not checked: horizon {horizon} != {HORIZON} (EXP-0156 played {HORIZON})"
        gate_best = {}
    we_info: dict[str, dict[str, Any]] = {}
    for key, arms in sorted(by_we.items()):
        members = {a[4:]: r for a, r in arms.items() if a.startswith("ref:")}
        size = next(iter(arms.values()))["size"]
        if sorted(members) != sorted(read_members(size)):
            invalid.append(f"{key}: {len(members)} member rows")
            continue
        digests = {(r["demand_digest"], r["shock_digest"]) for r in members.values()}
        if len(digests) != 1:
            invalid.append(f"{key}: the members' digests differ")
            continue
        ref_d = next(iter(digests))
        for a, r in arms.items():
            if not a.startswith("ref:") and (r["demand_digest"], r["shock_digest"]) != ref_d:
                invalid.append(f"{key} {a}: digests differ from the reference's")
        c = ceiling.get(key, {})
        if check_neutral:
            for m, r in members.items():
                if m not in pcr.members_for(size):  # the uncapped members have no EXP-0156 row (ruling 37)
                    continue
                neutral["rows"] += 1
                e = c.get(m)
                diff = [f for f in ("units", "dead", "demand_digest", "shock_digest")
                        if e is None or (float(r[f]) != float(e[f]) if f == "units" else r[f] != e[f])]
                if diff:
                    neutral["differences"].append(f"{key} {m}: {diff}")
        best = r_member([dict(r, member=m) for m, r in members.items()])
        rm = best["member"]
        # the ceiling's bounds are EXP-0156's, solved on the capped member that set R there (ruling 37: an uncapped
        # member may set R now; the bounds stay the capped one's)
        cm = r_member([dict(r, member=m) for m, r in members.items() if m in pcr.members_for(size)])["member"]
        # off the registered horizon the bounds (EXP-0156's, horizon 100) do not describe the play: none are read
        bounds = (c.get(cm) or {}).get("bounds") if check_neutral and (c.get(cm) or {}).get("chain") else None
        if bounds is None and check_neutral:
            invalid.append(f"{key}: the capped member that sets R there ({cm}) has no ceiling bounds")
        we_info[key] = {"R": float(best["units"]), "r_member": rm, "r_dead": bool(best["dead"]), "bounds": bounds,
                        "members": members, "arms": {a: r for a, r in arms.items() if not a.startswith("ref:")}}
    invalid += neutral["differences"] + twin_check["differences"]
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid,
                           "neutrality": neutral, "twin": twin_check, "unplanned_rows": sum(r["job_id"] not in planned for r in rows)}
    if invalid:
        return doc
    arm_list = [a for a in ARMS if any(j["arm"] == a for j in plan)]
    cells: dict[str, dict[str, Any]] = {}
    reported: dict[str, Any] = {}
    for size in sorted({j["size"] for j in plan}):
        for cell in CELLS:
            keys = [k for k, v in we_info.items() if _we_size(v) == size and _we_cell(v) == cell]
            if not keys:
                continue
            ck = f"{size}/{cell}"
            regime = "calm" if cell == "calm" else "shocked"
            cells[ck] = {}
            rep: dict[str, Any] = {"world_episodes": len(keys), "worlds": len({k.split("|")[0] for k in keys}),
                                   "R": _arm_stats([we_info[k]["members"][we_info[k]["r_member"]] for k in keys]),
                                   "r_members": {m: sum(we_info[k]["r_member"] == m for k in keys)
                                                 for m in sorted({we_info[k]["r_member"] for k in keys})},
                                   "arms": {}}
            for arm in arm_list:
                ks = [k for k in keys if arm in we_info[k]["arms"]]
                we = [{"world": k.split("|")[0], "episode": k.split("|")[1], "t": we_info[k]["arms"][arm]["units"],
                       "r": we_info[k]["R"], "t_dead": we_info[k]["arms"][arm]["dead"],
                       "r_dead": we_info[k]["r_dead"]} for k in ks]
                cells[ck][arm] = cell_reading(we)
                rep["arms"][arm] = _reported(arm, ks, we_info, regime, size, cell, gate_best)
            if size in ACCEPT_SLOTS:  # ruling 47: a 42 cell whose bid list passed the raised slots is marked, no ratio
                over = sorted({k for k in keys for r in we_info[k]["arms"].values()
                               if int((r.get("probe") or {}).get("max_bid_list", 0)) > ACCEPT_SLOTS[size][0]})
                rep["slots_exceeded"] = {"slots": list(ACCEPT_SLOTS[size]), "world_episodes": over}
                if over:
                    rep["ratios_not_quoted"] = "a bid list passed the raised slots (rebuild ruling 47)"
                    for a in rep["arms"].values():
                        for w in a["per_world"].values():
                            for f in ("ratio_to_R", "share_of_room_buy", "share_of_room_all", "ratio_to_gate_baseline"):
                                w[f] = None
                        for f in ("share_of_room_buy_median", "share_of_room_all_median"):
                            a[f] = None
            reported[ck] = rep
    doc["cells"] = cells
    dec = {c: cells.get(f"{SIZE_DECIDES}/{c}", {}).get(DECIDING) for c in ("calm", "shocked")}
    empty = cell_reading([])
    doc |= combine(dec["calm"] or empty, dec["shocked"] or empty)
    doc["deciding"] = {"size": SIZE_DECIDES, "arm": DECIDING, "cells": {"calm": "V-12", "shocked": "panel-12"}}
    doc["hidden_information"] = list(HIDDEN_INFORMATION)
    doc["reported"] = reported
    doc["note"] = ("the teacher is a measured reference, never a candidate; only teacher_ahead (or the secondary rule) "
                   "licenses stage 3b, and the launch is the director's (ruling 26); rb_teacher_future reads hidden "
                   "information and is never a label source")
    return doc


def _reported(arm: str, keys: Sequence[str], we_info: Mapping[str, Mapping[str, Any]], regime: str, size: int,
              cell: str, gate_best: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Every reported number of one arm on one cell (notes/3.2.md §4), with its per-world table."""
    from .gate import CANDIDATE

    ks = [k for k in keys if arm in we_info[k]["arms"]]
    worlds: dict[str, list[str]] = {}
    for k in ks:
        worlds.setdefault(k.split("|")[0], []).append(k)
    table, eps_rows = {}, {}
    for w, wk in sorted(worlds.items()):
        t = fmean(float(we_info[k]["arms"][arm]["units"]) for k in wk)
        r = fmean(we_info[k]["R"] for k in wk)
        cb = [we_info[k]["bounds"]["C_buy"] for k in wk if we_info[k]["bounds"]]
        ca = [we_info[k]["bounds"]["C_all"] for k in wk if we_info[k]["bounds"]]
        c_buy = fmean(cb) if len(cb) == len(wk) else None
        c_all = fmean(ca) if len(ca) == len(wk) else None
        fut = [float(we_info[k]["arms"]["rb_teacher_future"]["units"]) for k in wk
               if "rb_teacher_future" in we_info[k]["arms"]]
        future = fmean(fut) if len(fut) == len(wk) else None
        gb = [gate_best.get(k, {}).get("units") for k in wk]
        base = fmean(gb) if gb and all(v is not None for v in gb) else None  # type: ignore[arg-type]
        end = _end_ratios(arm, wk, we_info)
        table[w] = {
            "episodes": len(wk), "teacher": t, "R": r, "d": t - r, "ratio_to_R": t / r if r else None,
            "C_buy": c_buy, "C_all": c_all,
            "share_of_room_buy": (t - r) / (c_buy - r) if c_buy is not None and c_buy > r else None,
            "share_of_room_all": (t - r) / (c_all - r) if c_all is not None and c_all > r else None,
            "margin": MARGINS[regime], "reaches_margin": bool(r) and t >= MARGINS[regime] * r,
            "gates_leave_over_R": (c_all - c_buy) / r if c_all is not None and c_buy is not None and r else None,
            "future_minus_teacher": future - t if future is not None else None,
            "c_buy_minus_future": c_buy - future if future is not None and c_buy is not None else None,
            "gate_baseline": base, "ratio_to_gate_baseline": t / base if base else None, **end,
            "per_episode": {k.split("|")[1]: {"teacher": float(we_info[k]["arms"][arm]["units"]), "R": we_info[k]["R"],
                                              "r_member": we_info[k]["r_member"],
                                              "gate_baseline": gate_best.get(k, {}).get("units")} for k in wk}}
        eps_rows[w] = {int(k.split("|")[1]): [_episode_row(we_info[k]["arms"][arm], CANDIDATE)] +
                       [_episode_row(r_, m) for m, r_ in we_info[k]["members"].items()] for k in wk}
    tv = list(table.values())
    out = {"cell": cell, "hidden_information": arm in HIDDEN_INFORMATION, "worlds": len(table),
           "stats": _arm_stats([we_info[k]["arms"][arm] for k in ks]),
           "share_of_room_note": "ruling 39: EXP-0156's bounds hold the capped member's capacity path (C_buy) and "
                                 "were solved on the capped member's play; under `headroom` R and the teacher can "
                                 "exceed them, so a share above 1 is not an error",
           "share_of_room_buy_median": _median([x["share_of_room_buy"] for x in tv]),
           "share_of_room_all_median": _median([x["share_of_room_all"] for x in tv]),
           "margin_count": {"margin": MARGINS[regime], "worlds_reaching": sum(x["reaches_margin"] for x in tv),
                            "worlds": len(tv)},
           "gates_leave_over_R_median": _median([x["gates_leave_over_R"] for x in tv]),
           "future_minus_teacher_mean": _mean([x["future_minus_teacher"] for x in tv]),
           "c_buy_minus_future_mean": _mean([x["c_buy_minus_future"] for x in tv]),
           "guards": _guards(eps_rows, size),
           # ruling 34.3, reported (never deciding the read): the capped mean over worlds of the teacher's end capacity
           # over R's member's; ruling 35 (the user's decision): the working capacity ratio is the gate's run-down
           # reading, r_end's (current / max) a reported value beside it
           "end_capacity": {k: _capped_mean([x[f] for x in tv]) | {"role": role} for k, f, role in
                            (("working_capacity", "cap_end_ratio", "gate_run_down_reading"),
                             ("r_end", "r_end_ratio", "reported"))},
           "per_world": table}
    if cell == "shocked":
        out["gate_baseline"] = {"line": BASELINE_LINE, "worlds_at_line": sum(
            x["ratio_to_gate_baseline"] is not None and x["ratio_to_gate_baseline"] >= BASELINE_LINE for x in tv),
            "worlds": len(tv), "note": "R is at or below the gate's hindsight baseline, so the ratio to R flatters"}
    if size == SIZE_DECIDES and out["stats"].get("unfunded_asks", {}).get("over_line"):
        out["to_director"] = "planned input units expiring unfunded above 5% (ruling 9)"
    return out


def gate_best(path: Path, keys: set[tuple[str, int]]) -> dict[str, dict[str, Any]]:
    """The gate's hindsight baseline per world-episode from EXP-0154's `episodes.csv`: the roster's best
    replicate-mean units (ties to the smallest member id); candidate and twin rows left out."""
    if not keys:
        return {}
    csv.field_size_limit(sys.maxsize)
    acc: dict[tuple[str, int], dict[str, list[float]]] = {}
    with Path(path).open(newline="") as fh:
        for r in csv.DictReader(fh):
            k = (r["world"], int(r["episode"]))
            if k not in keys or r["subject"] == "candidate" or r["subject"].startswith("twin:"):
                continue
            acc.setdefault(k, {}).setdefault(r["subject"], []).append(float(r["units"]))
    out = {}
    for (w, ep), subs in sorted(acc.items()):
        means = {s: fmean(v) for s, v in subs.items()}
        top = max(means.values())
        out[f"{w}|{ep}"] = {"units": top, "subject": min(s for s, v in means.items() if v == top),
                            "members": len(means)}
    return out


def reading_inputs(plan: Sequence[Mapping[str, Any]], root: Path = REPO) -> tuple[dict, dict]:
    """(ceiling rows, gate baseline) the reading needs, from the pinned inputs."""
    panel = {(j["world"], int(j["episode"])) for j in plan if j["part"] == "panel"}
    return ceiling_rows(root), gate_best(input_path("gate_episodes", root), panel)


# --- pre-registration ---


def _src(fns: Sequence[Any]) -> str:
    return hashlib.sha256("".join(inspect.getsource(f) for f in fns).encode()).hexdigest()


def code_fingerprints() -> dict[str, str]:
    from ..train import rb_imitation as ri
    from . import rb_teacher

    return {"planner": _sha(Path(rb_teacher.__file__)),
            "jobs": _src([ceiling_rows, _solved, sample, select, make_teacher, jobs_for, Probe, _row, uncapped,
                          read_members, _bounded_world_rules,
                          _probed_policies, _play_member, _play_teacher, play, pcr._entries, pcr.episodes_per_world,
                          pcr.jobs, pcr._play, pcr._init, ri.make_env, ri._entry, ri._job]),
            "readings": _src([r_member, cell_of, _we_size, _we_cell, _se, cell_reading, combine, _episode_row,
                              _roster, _full_share,
                              _arm_stats, _end_ratios, _capped_mean, _guards, reading, _reported, gate_best,
                              reading_inputs]),
            "size_rule": _src([class_of, counts_of, cut_counts, size_plan]),
            "timing": _src([timing_run]),
            "runner": _src([run, _run_pool, _append_row, _heal, _read])}


def document(root: Path = REPO) -> dict[str, Any]:
    from .rb_teacher_grid import GAMMA

    s = sample(root)
    lst = sample_list(s)
    return {"format": "rb-prereg-teacher-v1", "driver": DRIVER, "horizon": HORIZON, "replicate": REPLICATE,
            "size_decides": SIZE_DECIDES,
            "inputs": {k: {"path": p, "sha256": h} for k, (p, h) in INPUTS.items()},
            "sample": {"world_episodes": lst, "sha256": hashlib.sha256(json.dumps(lst).encode()).hexdigest(),
                       "rule": "every world-episode EXP-0156 attempt 3 solved (ruling 22): V and the panel, 12 and 42",
                       "parts": {"V-12": "deciding (calm)", "panel-12": "deciding (shocked)", "V-42": "reported",
                                 "panel-42": "reported"}},
            "accept_slots": {"teacher_arms": {str(k): list(v) for k, v in ACCEPT_SLOTS.items()}, "12": "64 / 48 / 48 "
                             "(today's; neutrality against EXP-0156)",
                             "source": {"path": ACCEPT_SLOTS_SOURCE[0], "sha256": ACCEPT_SLOTS_SOURCE[1]},
                             "rule": "rebuild rulings 44 / 45: the teacher's arms at 42 under the slot timing play's "
                             "counts; R at 42 on the plain env, unchanged"},
            "choice": {"path": CHOICE, "sha256": _sha(input_path("choice", root)), "combination": combination(root),
                       "gamma": GAMMA,
                       "chosen_on": "EXP-0159 attempt 4's grid on T-hard under `headroom` (ruling 24; rulings 29 and "
                                    "34's tie rule, choice.json rule_version r34; rulings 37, 39, 41); nothing about "
                                    "the planner is chosen on V or the panel (ruling 22(b))"},
            "arms": {a: ARM_MODES[a] for a in ARMS}, "deciding_arm": DECIDING,
            "hidden_information": list(HIDDEN_INFORMATION),
            "reference": {"members": {"12": list(pcr.members_for(12)), "42": list(pcr.members_for(42))},
                          "R": "the largest member units per world-episode; the member that sets R = the smallest "
                               "id among ties", "neutrality": ["units", "dead", "demand_digest", "shock_digest"],
                          "departure_from_notes": "notes/3.2.md section 2 names k5_rf5x x makeable_split and x MWWk; the "
                          "reference is EXP-0156's members exactly (MWW, unkeyed, at 12; plus random x makeable_split at "
                          "42), so every replayed row can equal its EXP-0156 row (accepted by the superviser, 2026-12-02)",
                          "uncapped": {"members": {"12": list(read_members(12)), "42": list(read_members(42))},
                                       "rule": "ruling 37: every job under the `headroom` replenishment bound (ADR-0074); "
                                       "R = the largest of the capped members (checked against EXP-0156's rows) and "
                                       "the uncapped members (k5_rf5x_nocap) beside them per world-episode; the ceiling's bounds stay "
                                       "those of the capped member that sets R among the capped"},
                          "replenish_bound": BOUND},
            "margins": MARGINS, "guard_margin": GUARD_MARGIN, "baseline_line": BASELINE_LINE,
            "unfunded_line": UNFUNDED_LINE, "block": BLOCK,
            "unfunded_measure": "a read-only probe of the fund step's grants (`last_budget_grants`): the input and "
                                "investment asks placed in a cycle and those granted 0, which expire unfunded. Ruling 9 "
                                "names planned asks; only placed asks can expire (the plan's later asks are never placed), "
                                "so the measure counts placed asks (the superviser, 2026-12-02)",
            "readings": {"floor_se": FLOOR_SE, "unit": "world (a panel world = the mean of its 3 episodes)",
                         "ahead": "d > 3 SE over worlds and the teacher's death share <= R's",
                         "short": "d < -3 SE or deaths worse", "level": "otherwise",
                         "undefined": "a cell with fewer than 2 worlds",
                         "read": "teacher_ahead when both 12 cells read it; teacher_short when either does; else "
                                 "teacher_level", "licences": list(LICENCES), "secondary_rule": SECONDARY},
            "size_rule": {"timing": "one world-episode per (size, part), every arm and R's members, under load; idle "
                                    "slots play copies of the 12-producer rb_teacher timing job, each equal to it",
                          "price": "per class (size, part, arm) the largest measured wall",
                          "wall": "max(CPU / W, longest job) + setup", "billed": "wall x vCPU, the cheapest "
                          "dedicated ccx type within the load width and memory", "setup_s": SETUP_S,
                          "stop_factor": STOP_FACTOR, "runs_if": "stop <= allowance - billed",
                          "allowance": "a launch argument (--allowance-vcpu-h), recorded in sizes.json / run.json "
                                       "(ruling 28)", "cut_order": list(CUT_ORDER), "long_42_s": LONG_42_S,
                          "floor": "12 producers never cut", "ccx_types": pcr.CCX_TYPES,
                          "ccx_ram_gb": pcr.CCX_RAM_GB, "ram_margin": pcr.RAM_MARGIN},
            "rules": ["spend_cutoff", "by_part", "ttl 2", "producer_turns (teacher arms)",
                      "market_view (teacher arms)"],
            "x86": True, "code_fingerprints": code_fingerprints()}


def prereg_problems(root: Path = REPO) -> list[str]:
    if not PREREG_SHA256:
        return [f"{PREREG.name} is not pinned (PREREG_SHA256 empty; frozen after ruling 29's checks)"]
    if not PREREG.exists():
        return [f"{PREREG.name} is missing (run --mode freeze, then pin PREREG_SHA256)"]
    raw = PREREG.read_bytes()
    out = [] if hashlib.sha256(raw).hexdigest() == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(raw), document(root)
    return out + [f"{PREREG.name}: {k} differs from the code" for k in sorted(set(doc) | set(want))
                  if doc.get(k) != want.get(k)]


def freeze() -> str:
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


# --- size ---


def counts_of(js: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for j in js:
        out[class_of(j)] = out.get(class_of(j), 0) + 1
    return dict(sorted(out.items()))


def cut_counts(counts: Mapping[str, int], cuts: Sequence[str]) -> dict[str, int]:
    """The counts after the cuts: `42:<arm>` drops that arm's 42-producer classes, `42` every 42-producer class."""
    out = dict(counts)
    for c in cuts:
        for k in list(out):
            size, _, arm = k.split("/", 2)
            if size == "42" and (c == "42" or c == f"42:{arm}"):
                out.pop(k)
    return out


def size_plan(timing: Mapping[str, Any], counts: Mapping[str, int], billed: float, max_vcpu: int | None = None, *,
              allowance: float) -> dict[str, Any]:
    """Arithmetic only (notes/3.2.md §5, ruling 28's form): each job at its class's price (the largest measured wall
    under load); on each dedicated type W = its vCPU capped so W x the largest planned job's peak memory fits
    RAM_MARGIN of its RAM; wall = max(CPU / W, longest job) + setup; billed = wall x vCPU; the type with the least
    billed vCPU-h, within `max_vcpu` (the timing's load width). Runs if 1.5 x estimate fits `allowance` (a launch
    argument) less what is billed. A 42-producer class timed above 20 minutes cuts 42 first; then, only on cost, the
    cuts in `CUT_ORDER`. 12 producers are never cut."""
    price, rss = timing["price_s"], timing["rss_mb"]
    missing = sorted(k for k, n in counts.items() if n and k not in price)
    if missing:
        raise ValueError(f"the timing priced no job of class {missing[0]} (and {len(missing) - 1} more)")

    def best(cs: Mapping[str, int]) -> tuple[str | None, float, float, int, float]:
        ps = [float(price[k]) for k, n in cs.items() for _ in range(n)]
        peak = max((float(rss.get(k, 0.0)) for k, n in cs.items() if n), default=0.0)
        cpu = sum(ps)
        out = []
        for t, v in pcr.CCX_TYPES.items():
            if max_vcpu is not None and v > max_vcpu:
                continue
            w = min(v, int(pcr.CCX_RAM_GB[t] * 1024 * pcr.RAM_MARGIN // peak)) if peak else v
            if w < 1:
                continue
            wall = max(cpu / w, max(ps, default=0.0)) + SETUP_S
            out.append((wall * v / 3600, t, wall, w))
        if not out:
            return None, float("inf"), float("inf"), 0, cpu
        e, t, wall, w = min(out)
        return t, e, wall, w, cpu

    cuts: list[str] = []
    long42 = sorted(k for k, n in counts.items() if n and k.startswith("42/") and float(price[k]) > LONG_42_S)
    if long42:
        cuts.append("42")
    cs = cut_counts(counts, cuts)
    t, e, wall, w, cpu = best(cs)
    room = allowance - billed
    for c in CUT_ORDER:
        if t is not None and STOP_FACTOR * e <= room:
            break
        if "42" in cuts or not any(k.startswith("42/") for k in cs):
            break
        cuts.append(c)
        cs = cut_counts(counts, cuts)
        t, e, wall, w, cpu = best(cs)
    held = t is not None
    runs = held and STOP_FACTOR * e <= room
    reason = None if runs else ("no dedicated type within the width holds the largest job" if not held else
                                f"stop {STOP_FACTOR * e:.3f} vCPU-h > room {room:.3f} = allowance {allowance} - "
                                f"billed {billed}")
    return {"counts": dict(sorted(cs.items())), "cuts": cuts, "long_42": long42, "cpu_s": cpu, "type": t,
            "vcpu": pcr.CCX_TYPES[t] if held else None, "workers": w, "max_vcpu": max_vcpu,
            "wall_s": round(wall, 1) if held else None, "estimate_vcpu_h": e if held else None,
            "stop_vcpu_h": STOP_FACTOR * e if held else None, "stop_s": round(STOP_FACTOR * wall) if held else None,
            "allowance_vcpu_h": allowance, "billed_vcpu_h": billed, "room_vcpu_h": room, "run": runs,
            "reason": reason, "prereg_sha256": PREREG_SHA256}


# --- runner ---


def _heal(path: Path) -> None:
    """A line cut by a kill is truncated away (to the last newline) before the next append."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb+") as fh:
        fh.seek(-1, 2)
        if fh.read(1) == b"\n":
            return
        fh.seek(0)
        fh.truncate(fh.read().rfind(b"\n") + 1)
        fh.flush()
        os.fsync(fh.fileno())


def _append_row(path: Path, row: Mapping[str, Any]) -> None:
    _heal(path)
    with path.open("a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _run_pool(js: Sequence[dict], workers: int, rows_path: Path) -> None:
    """Rows written as jobs complete (`as_completed`), 12 producers first; jobs with a row are not played again."""
    from concurrent.futures import as_completed

    done = {r["job_id"] for r in _read(rows_path)}
    todo = sorted((j for j in js if j["job_id"] not in done), key=lambda j: j["size"])
    if workers <= 1:
        for j in todo:
            _append_row(rows_path, play(j))
        return
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        for f in as_completed([ex.submit(play, j) for j in todo]):
            _append_row(rows_path, f.result())


def _comparable(r: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if k not in TIMING_FIELDS}


def timing_run(s: Sequence[Mapping[str, Any]], horizon: int, combo: str, arms: Sequence[str], workers: int,
               out: Path) -> dict[str, Any]:
    """One world-episode per (size, part) (the first in sample order), every arm and R's members, under load: while
    timed jobs remain, idle slots play copies of the 12-producer `rb_teacher` timing job; every filler must equal its
    timed play (timing fields aside). Price per class = the largest measured wall. The timed rows are plan rows,
    written to `rows.jsonl`."""
    from concurrent.futures import FIRST_COMPLETED, wait

    first: dict[tuple[int, str], Mapping[str, Any]] = {}
    for x in s:
        first.setdefault((x["size"], x["part"]), x)
    timed = sorted((j | {"measure": True} for j in jobs_for(list(first.values()), horizon, combo, arms)),
                   key=lambda j: j["size"])
    filler = next((j for j in timed if j["size"] == SIZE_DECIDES and j["arm"] == DECIDING), None)
    done: list[tuple[dict, dict]] = []
    extra: list[dict] = []
    if workers <= 1 or filler is None:
        done = [(j, play(j)) for j in timed]
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), max_tasks_per_child=1) as ex:
            pending = {ex.submit(play, j): j for j in timed}
            fill = {ex.submit(play, filler) for _ in range(max(0, workers - len(timed)))}
            while pending:
                ready, _ = wait(set(pending) | fill, return_when=FIRST_COMPLETED)
                for f in ready:
                    if f in pending:
                        done.append((pending.pop(f), f.result()))
                    else:
                        fill.discard(f)
                        extra.append(f.result())
                        if pending and len(pending) + len(fill) < workers:
                            fill.add(ex.submit(play, filler))
            for f in fill:
                f.cancel()
            extra += [f.result() for f in fill if not f.cancelled()]
    problems = []
    if filler is not None and extra:
        ref = next(res for j, res in done if j["job_id"] == filler["job_id"])
        problems += [f"a filler copy of {filler['job_id']} differs from its timed play" for res in extra
                     if _comparable(res) != _comparable(ref)]
    price: dict[str, float] = {}
    rss: dict[str, float] = {}
    cpu: dict[str, float] = {}
    for j, res in done:
        k, m = class_of(j), res["measure"]
        price[k] = max(price.get(k, 0.0), float(m["wall_s"]))
        rss[k] = max(rss.get(k, 0.0), float(m["peak_rss_mb"]))
        cpu[k] = max(cpu.get(k, 0.0), float(m["cpu_s"]))
        _append_row(out / "rows.jsonl", {k2: v for k2, v in res.items() if k2 != "measure"})
    return {"format": FORMAT + "-timing", "price_s": dict(sorted(price.items())), "rss_mb": dict(sorted(rss.items())),
            "cpu_s": dict(sorted(cpu.items())), "fillers": len(extra), "problems": problems,
            "timed": sorted(j["job_id"] for j, _ in done), "load_workers": workers, "load_measured": workers > 1,
            "horizon": horizon, "combo": combo, "host": pcr.host_facts()}


def run(out: Path, js: Sequence[dict], workers: int, horizon: int, dry_run: bool, pins: Mapping[str, Any],
        root: Path = REPO, log: Callable[[str], None] = print) -> int:
    """Play every planned job (resumable when every pin in `run.json` matches), then the reading."""
    out.mkdir(parents=True, exist_ok=True)
    pins = json.loads(json.dumps(dict(pins)))
    rj = out / "run.json"
    plan = plan_doc(js)
    doc = {"format": FORMAT, "pins": pins, "plan": plan}
    if rj.exists():
        old = json.loads(rj.read_text())
        if old.get("pins") != pins or old.get("plan") != plan:
            diff = sorted(k for k in set(old.get("pins", {})) | set(pins) if old["pins"].get(k) != pins.get(k))
            raise ValueError(f"{out} holds a run with other pins ({diff or 'the plan'}); refusing to resume")
    else:
        tmp = rj.with_name("run.json.tmp")
        tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        tmp.replace(rj)
    rows_path = out / "rows.jsonl"
    _run_pool(js, workers, rows_path)
    ceiling, gb = reading_inputs(plan, root)
    rd = reading(_read(rows_path), plan, ceiling, gb, horizon) | ({"note_dry": "dry run: not a reading"}
                                                                   if dry_run else {})
    (out / "reading.json").write_text(json.dumps(rd, indent=1, sort_keys=True) + "\n")
    log(json.dumps({k: rd.get(k) for k in ("status", "reading", "licence", "invalid")})[:2000])
    return 0 if rd["status"] == "valid" else 2


def recompute(out: Path, root: Path = REPO) -> int:
    """`reading.json` rebuilt from the rows, the plan in `run.json` and the pinned inputs: MATCH 0 / MISMATCH 2."""
    rj = json.loads((out / "run.json").read_text())
    problems = [f"{n}: sha256 differs from run.json's" for n, h in rj["pins"]["inputs"].items()
                if _sha(input_path(n, root)) != h]
    ceiling, gb = reading_inputs(rj["plan"], root)
    old = json.loads((out / "reading.json").read_text())
    new = reading(_read(out / "rows.jsonl"), rj["plan"], ceiling, gb, rj["pins"]["horizon"]) | (
        {"note_dry": old["note_dry"]} if "note_dry" in old else {})
    same = json.dumps(new, sort_keys=True) == json.dumps(old, sort_keys=True)
    print("MATCH" if same and not problems else f"MISMATCH {problems[:3] if problems else 'reading differs'}")
    return 0 if same and not problems else 2


def _exit(out: Path | None, mode: str, code: int, error: str = "") -> None:
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{mode}.exit.tmp"
    tmp.write_text(json.dumps({"format": FORMAT + "-exit", "exit_code": code, "error": error, "host": platform.node(),
                               "time": datetime.now(timezone.utc).isoformat()}) + "\n")
    tmp.replace(out / f"{mode}.exit")


def _parse_worlds(text: str | None) -> dict[str, int] | None:
    if not text:
        return None
    return {k: int(n) for k, n in (x.split(":") for x in text.split(","))}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("timing", "size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1, help="timing / dry run: processes (a real run: sizes.json's)")
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", help="dry run: first n worlds per size or part, e.g. 12:2 or V-12:1,panel-12:1")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--arms", help="dry run: teacher arms, comma-separated (the members always play)")
    ap.add_argument("--episodes", type=int, help="dry run: the first n episodes of each world")
    ap.add_argument("--timing", help="size: timing.json (default <out-dir>/timing.json)")
    ap.add_argument("--billed-vcpu-h", type=float, default=0.0)
    ap.add_argument("--allowance-vcpu-h", type=float, help="size: the vCPU-h the stop must fit less what is billed "
                    "(ruling 28); required, never defaulted")
    ap.add_argument("--sizes", help="run: the sizes.json of --mode size (required for a real run)")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    out = Path(a.out_dir) if a.out_dir else None
    try:
        if out is None:
            raise ValueError("--out-dir is required")
        out.mkdir(parents=True, exist_ok=True)
        stale = out / f"{a.mode}.exit"
        if stale.exists():
            stale.unlink()
        if a.mode == "recompute":
            code = recompute(out)
            _exit(out, a.mode, code)
            return code
        if a.mode == "size" and a.allowance_vcpu_h is None:
            raise ValueError("size needs --allowance-vcpu-h (ruling 28: never defaulted)")
        filters = {"worlds": a.worlds, "horizon": a.horizon, "arms": a.arms, "episodes": a.episodes}
        if not a.dry_run and a.mode in ("timing", "run"):
            problems = prereg_problems() + input_problems()
            if a.worlds or a.arms or a.episodes or a.horizon != HORIZON:
                problems.append("a filter needs --dry-run")
            if not a.source_commit or len(a.source_commit) != 40:
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                raise ValueError("; ".join(problems))
        problems = input_problems(names=[n for n in INPUTS if n != "gate_episodes"])
        if problems:
            raise ValueError("; ".join(problems))
        arms = tuple(a.arms.split(",")) if a.arms else ARMS
        if any(x not in ARMS for x in arms):
            raise ValueError(f"unknown arm in {arms}; arms are {ARMS}")
        combo = combination()
        s = select(sample(), _parse_worlds(a.worlds), a.episodes)
        if not s:
            raise ValueError("the filters leave no world-episode")
        js = jobs_for(s, a.horizon, combo, arms)
        if a.mode == "timing":
            if a.workers > (os.cpu_count() or 1):
                raise ValueError(f"--workers {a.workers} > this host's {os.cpu_count()} vCPU")
            if _read(out / "rows.jsonl"):
                raise ValueError(f"{out}/rows.jsonl already holds rows: the timing writes its plan rows there first")
            doc = timing_run(s, a.horizon, combo, arms, a.workers, out) | {
                "prereg_sha256": PREREG_SHA256, "source_commit": a.source_commit, "dry_run": a.dry_run,
                "filters": filters}
            (out / "timing.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
            print(json.dumps({"price_s": doc["price_s"], "rss_mb": doc["rss_mb"], "problems": doc["problems"]}))
            code = 2 if doc["problems"] else 0
            _exit(out, a.mode, code, "; ".join(doc["problems"]))
            return code
        if a.mode == "size":
            tp = Path(a.timing) if a.timing else out / "timing.json"
            timing = json.loads(tp.read_text())
            max_vcpu = None
            if not a.dry_run:
                if timing.get("dry_run") or timing.get("prereg_sha256") != PREREG_SHA256 or not PREREG_SHA256:
                    raise ValueError("a real size needs a real timing under the pinned pre-registration")
                if not timing.get("load_measured"):
                    raise ValueError("a real size needs a timing measured under load (load_measured: false)")
                if not str((timing.get("host") or {}).get("server_type") or "").startswith("ccx"):
                    raise ValueError(f"the timing host is not a dedicated ccx: {timing.get('host')}")
                max_vcpu = int(timing["load_workers"])
            plan = size_plan(timing, counts_of(js), a.billed_vcpu_h, max_vcpu, allowance=a.allowance_vcpu_h)
            (out / "sizes.json").write_text(json.dumps(plan | {"all_counts": counts_of(js), "timing": timing},
                                                       indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            code = 0 if plan["run"] else 3
            _exit(out, a.mode, code, plan["reason"] or "")
            return code
        if a.mode != "run":
            raise ValueError(f"unknown mode {a.mode}")
        workers = a.workers
        pins: dict[str, Any] = {"prereg_sha256": PREREG_SHA256, "source_commit": a.source_commit,
                                "dry_run": a.dry_run, "horizon": a.horizon, "filters": filters, "combo": combo,
                                "inputs": {n: _sha(input_path(n)) for n in (*INPUTS, "choice")
                                           if n != "gate_episodes" or any(j["part"] == "panel" for j in js)},
                                "host_arch": platform.machine()}
        if not a.dry_run:
            if not a.sizes:
                raise ValueError("a real run needs --sizes (the sizes.json of --mode size)")
            sz = json.loads(Path(a.sizes).read_text())
            again = size_plan(sz["timing"], sz["all_counts"], sz["billed_vcpu_h"], sz["max_vcpu"],
                              allowance=sz["allowance_vcpu_h"])
            if sz.get("prereg_sha256") != PREREG_SHA256 or any(sz.get(k) != v for k, v in again.items()):
                raise ValueError(f"{a.sizes}: not sized under this pre-registration, or the size rule does not "
                                 "reproduce its plan")
            if sz["all_counts"] != counts_of(js):
                raise ValueError(f"{a.sizes}: its job counts are not this run's")
            if not sz["run"]:
                _exit(out, a.mode, 3, f"sizes.json says run: false ({sz['reason']})")
                return 3
            if pcr._cpu_model() != sz["timing"]["host"]["cpu"]:
                raise ValueError(f"this host's CPU ({pcr._cpu_model()}) is not the timing host's "
                                 f"({sz['timing']['host']['cpu']})")
            if (os.cpu_count() or 0) < sz["workers"]:
                raise ValueError(f"sizes.json chose {sz['type']} ({sz['workers']} workers); this host has "
                                 f"{os.cpu_count()} vCPU")
            workers = int(sz["workers"])
            js = [j for j in js if class_of(j) in sz["counts"]]
            pins |= {"sizes_sha256": _sha(Path(a.sizes)), "allowance_vcpu_h": sz["allowance_vcpu_h"],
                     "cuts": sz["cuts"], "host_facts": pcr.host_facts() | {"timing_host": sz["timing"]["host"]}}
        code = run(out, js, workers, a.horizon, a.dry_run, pins)
        _exit(out, a.mode, code, "" if code == 0 else "reading invalid")
        return code
    except ValueError as exc:
        print(f"[rb_teacher_read] refused: {exc}", file=sys.stderr)
        _exit(out, a.mode, 2, str(exc))
        return 2
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        _exit(out, a.mode, 1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
