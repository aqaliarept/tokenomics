"""RETIRED (v36, ADR-0068, adopt-budget-first-fund D1.2): the planner cap this driver pins was removed;
real runs and recomputes refuse at HEAD (`train/retired.py`). EXP-0145 reproduces at its run commit 417ecd40.

The stop's diagnosis (add-budget-first-fund-diagnostic, design.md D9, task 3.1): is the bar's planner cap, not the
budget-first mechanism, the cause of EXP-0144's `stop`?

Under a mechanism the bar's planner caps its asks at budget ÷ the configured cost per unit and drops an investment
that no longer fits (`eval/baselines.planner_funding_budget` / `fit_investments`, ADR-0066 D1.3 and ruling 6). This
driver plays the bar (`k5_rf5`) under each mechanism with the planner **uncapped**, as under today's rule: for the
job's duration `planner_funding_budget` returns the whole fund and `fit_investments` returns the command as planned
(`_uncapped`, a per-job swap of the two module attributes the policies read at call time, restored in a `finally`;
nothing any pre-registration pins is edited). Every row records, read during the job, how often each version was
called (`bf_cap_off_calls` / `bf_cap_on_calls`) and the cap state it proves (`bf_cap`: `off` in a reading job, `on` in
a capped reference replay).

Everything else is EXP-0144's, by import from the v35 driver (`m6_fund_budget_first`, unedited): EXP-0139's selection
at TTL 2, the world-episodes, replicates and draw keys, the mechanisms (`_mechanised`), the recording and the
mechanism identities (`budget_first_identities.sql`), the recording cut (`cut_reason` / `write_cut`), the event tables.
The bar only; 12 producers decide (48 worlds × 2 episodes × replicates 0 / 1 per mechanism), 42 reported (24 × 2 ×
replicate 0). Twins on the first 4 kept worlds per size (replicate 0).

References, by hash: EXP-0144's capped-bar rows under the same mechanism, EXP-0143's rows under `cutoff` and
`cutoff_spill`. Two capped-bar jobs (one per size, `spend_cutoff`) are replayed first with the cap on and must equal
their EXP-0144 rows (`--mode references`, reused by `--mode run` when the pins are equal).

Readings (D9; the bar at 12, `spend_cutoff` decides, `spend_receipts` reported; EXP-0143's rules unchanged): (1) cap
effect = uncapped − capped (`gains` / `level` / `loses`); (2) uncapped against today's rule (`lever` / `minor` / `none`
/ `harmful`, guards against `cutoff`); (3) uncapped against the spill (`above_patch` / `matches_patch` /
`below_patch`). Verdict `cap_is_cause` / `cap_partial` / `cap_not_cause`.

DIAGNOSTIC ONLY: the worlds were read before; nothing here feeds a policy, a gate world, a registry, a roster or a
champion.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import socket
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

from . import m6_fund_budget_first as bf
from . import m6_fund_rule as fr
from . import m6_indep_read as ir
from . import retired as rt
from . import m6_slack_read as sr
from . import m6_supply_ttl as st
from . import m6_ttl_read as tr

CHANGE = bf.CHANGE
TASK = "3.1 (design.md D9)"
TTL_FIELD, MECH_FIELD, KIND_FIELD = bf.TTL_FIELD, bf.MECH_FIELD, bf.KIND_FIELD
READ_KIND, REF_KIND = bf.READ_KIND, bf.REF_KIND
SPEND_CUTOFF, SPEND_RECEIPTS, MECHANISMS = bf.SPEND_CUTOFF, bf.SPEND_RECEIPTS, bf.MECHANISMS
DECIDING_MECHANISM = SPEND_CUTOFF
CUTOFF, SPILL, REF_RULES = bf.CUTOFF, bf.SPILL, bf.REF_RULES
K5 = bf.K5
ARMS = (K5,)  # D9: the bar only
SIZES, DECIDING_SIZE = bf.SIZES, bf.DECIDING_SIZE
KEPT, HORIZONS, REPLICATES_AT = dict(bf.KEPT), dict(bf.HORIZONS), dict(bf.REPLICATES_AT)
TWIN_WORLDS, TWIN_REPLICATE = 4, 0  # D9: twins on the first 4 kept worlds per size
CAP_FIELD, ROLE_FIELD = "bf_cap", "bf_role"
BUDGET_OFF, FIT_OFF, BUDGET_ON, FIT_ON = "budget_off", "fit_off", "budget_on", "fit_on"
CALL_NAMES = (BUDGET_OFF, FIT_OFF, BUDGET_ON, FIT_ON)
CALL_FIELDS = {n: f"bf_cap_{n}_calls" for n in CALL_NAMES}
CAPPED_PREFIX = "capped:"  # MECH_FIELD of a capped reference replay: "capped:spend_cutoff"
OFF, ON = "off", "on"
REF_SALT = "m6-fund-budget-first-cap-reference-v1"
EXP0144_ROWS_SHA256 = "4ac034ba28f7c91277dfe9287b1e87b75dcb658c726ff8cfb03925aa01738cc9"
EXP0144_READING_SHA256 = "fe84adb3702a77b6b392e7fe6311d162ec1aa8397769b2cdca71d32f318e97ea"
EXP0143_ROWS_SHA256 = bf.EXP0143_ROWS_SHA256
SELECTION_FILE, LOCK_FILE, ROWS = bf.SELECTION_FILE, bf.LOCK_FILE, "episode_rows.jsonl"
EXP0144_REFS, LOCAL_REFS = "exp0144", "local"
RUN_FILE, ROWS_FILE, LIVE_FILE, READING_FILE = ir.RUN_FILE, ir.ROWS_FILE, ir.LIVE_FILE, ir.READING_FILE
CUT_FILE, MANIFEST_FILE, DATASET_DIR = bf.CUT_FILE, bf.MANIFEST_FILE, bf.DATASET_DIR
EVENT_SEGMENT, PLAIN_SEGMENT = bf.EVENT_SEGMENT, bf.PLAIN_SEGMENT
REFS_FILE = "references.json"
RUN_FORMAT, READING_FORMAT, EXIT_FORMAT, REFS_FORMAT = (
    "m6-fund-budget-first-cap-run-v1", "m6-fund-budget-first-cap-reading-v1", "m6-fund-budget-first-cap-exit-v1",
    "m6-fund-budget-first-cap-references-v1")
INVALID, INVALID_EXIT, ERROR_EXIT = ir.INVALID, ir.INVALID_EXIT, 1
UNDEFINED, NOT_PLAYED = ir.UNDEFINED, ir.NOT_PLAYED
PREREG_V36_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v36.json"
PREREG_V36_SHA256: str | None = "59ae57ca0757bd6743839e8e83d37c971704a08a01b333e010818e7e0e4527bc"
PREREG_FORMAT = "m6-prereg-v36"
GAINS, LEVEL, LOSES = fr.GAINS, fr.LEVEL, fr.LOSES
LEVER, HARMFUL = fr.LEVER, fr.HARMFUL
MATCHES_PATCH, ABOVE_PATCH, BELOW_PATCH = bf.MATCHES_PATCH, bf.ABOVE_PATCH, bf.BELOW_PATCH
CAP_IS_CAUSE, CAP_PARTIAL, CAP_NOT_CAUSE = "cap_is_cause", "cap_partial", "cap_not_cause"
STOP_VCPU_H = 6.0  # sizing.md: the run's stop, billed from its start (enforced by the watchdog)
ESTIMATE_VCPU_H = 2.0

Key = tuple[str, str, str, str, str, str]
JobFn = Callable[[Mapping[str, Any]], dict[str, str]]

DIAGNOSTIC = ("Diagnostic only: the worlds were read by EXP-0139 to EXP-0144; the verdict names the cause of EXP-0144's "
              "stop, it adopts nothing (design.md D9).")
READING_RULE = (
    "design.md D9, the bar k5_rf5 at 12 producers; spend_cutoff decides, spend_receipts reported; EXP-0143's rules "
    "unchanged (m6_fund_rule.paired_units / guard_check / spill_reading; paired per world, floor 3 SE over worlds). "
    "(1) Cap effect = uncapped - capped (EXP-0144's rows of the same mechanism): gains / level / loses. (2) Uncapped "
    "against today's rule (EXP-0143's cutoff rows): lever / minor / none / harmful, guards against cutoff. (3) Uncapped "
    "against the spill (EXP-0143's cutoff_spill rows): above_patch / matches_patch / below_patch, guards named. "
    "Verdict: cap_is_cause when (1) gains, (3) is matches_patch or above_patch and no guard is worse than under cutoff; "
    "cap_partial when (1) gains but (3) is below_patch or a guard is worse; cap_not_cause when (1) is level or loses; "
    "undefined when a reading is undefined or not played.")
LEADS = {
    CAP_IS_CAUSE: "H1 holds: the stop is the planner rule's, not the mechanism's. The director brings the adoption "
                  "record to the user with the rule 'a budget prices a producer's orders; a configured cost never caps "
                  "a quantity', and the budget and price signals of add-producer-market-observations go ahead.",
    CAP_PARTIAL: "The cap explains part of it: the remaining gap or guard is diagnosed from the events (the split "
                 "across producers, producers at a small budget).",
    CAP_NOT_CAUSE: "H2 is the suspect (the split across producers starves the intermediate level): the events of both "
                   "runs say where the intermediate level loses its inputs.",
    UNDEFINED: "undefined: no branch.",
}
D8 = ("The uncapped planner asks without regard to its budget, as the learned stack does: its asks can exceed the "
      "budget, and those orders carry less than their cost.",
      "The stacks were built under today's rule; the worlds were read before; every reading is diagnostic.",
      "A cap that helps or hurts here says nothing of what a learned allocation of the budget reaches.")


# --- the cap switch (D9) ---

@contextlib.contextmanager
def _capped(cap: str) -> Iterator[dict[str, int]]:
    """The planner's budget for the job: `off` swaps `eval.baselines.planner_funding_budget` for the whole fund and
    `fit_investments` for the identity (the planner as under today's rule); `on` wraps both originals. Each of the four
    is counted on its own during the job (the row's proof); the module attributes are restored in a `finally`. Under
    `off` an original is unreachable through the module: only a reference captured before the swap could call it, and
    no planner holds one (the four planner closures look both names up at call time)."""
    from ..eval import baselines as bl

    if cap not in (OFF, ON):
        raise ValueError(f"unknown cap state {cap!r}")
    budget, fit = bl.planner_funding_budget, bl.fit_investments
    calls = dict.fromkeys(CALL_NAMES, 0)

    def budget_off(system: Any, pid: str) -> Any:
        calls[BUDGET_OFF] += 1
        return system.investment_fund

    def fit_off(system: Any, pid: str, cmd: Any, mechanics: Any) -> Any:
        calls[FIT_OFF] += 1
        return cmd

    def budget_on(system: Any, pid: str) -> Any:
        calls[BUDGET_ON] += 1
        return budget(system, pid)

    def fit_on(system: Any, pid: str, cmd: Any, mechanics: Any) -> Any:
        calls[FIT_ON] += 1
        return fit(system, pid, cmd, mechanics)

    bl.planner_funding_budget, bl.fit_investments = (budget_off, fit_off) if cap == OFF else (budget_on, fit_on)
    try:
        yield calls
    finally:
        bl.planner_funding_budget, bl.fit_investments = budget, fit


def cap_seen(calls: Mapping[str, int]) -> str:
    """The cap state a job proves: `off` when both replacements were called and neither original, `on` when both
    originals were called and neither replacement; anything else (one function only, a mix, no call) is `invalid`."""
    off, on = (calls[BUDGET_OFF], calls[FIT_OFF]), (calls[BUDGET_ON], calls[FIT_ON])
    if all(off) and not any(on):
        return OFF
    if all(on) and not any(off):
        return ON
    return "invalid"


def play_cap_job(job: Mapping[str, Any]) -> dict[str, str]:
    """One job through the v35 driver's `play_budget_job` (its mechanism, recording, twin and reference paths) inside
    the job's cap state. A capped reference replay (`bf_role` reference, `capped:<mechanism>`) plays as a reading job
    of that mechanism with the cap on, unrecorded; a rule reference (a local dry run) plays as the v35 driver's."""
    role, cap = str(job[ROLE_FIELD]), str(job[CAP_FIELD])
    inner = dict(job)
    if role == "capped":
        inner.update({MECH_FIELD: str(job[MECH_FIELD])[len(CAPPED_PREFIX):], KIND_FIELD: READ_KIND})
    inner = {k: v for k, v in inner.items() if k not in (ROLE_FIELD, CAP_FIELD)}
    with _capped(cap) as calls:
        row = bf.play_budget_job(inner)
    return {**row, MECH_FIELD: str(job[MECH_FIELD]), KIND_FIELD: str(job[KIND_FIELD]), ROLE_FIELD: role,
            CAP_FIELD: cap_seen(calls), **{CALL_FIELDS[n]: str(calls[n]) for n in CALL_NAMES}}


# --- the jobs ---


def key(r: Mapping[str, Any]) -> Key:
    return bf.key(r)


def read_jobs(doc: Mapping[str, Any], selection_path: str | Path, horizons: Mapping[int, int], *, record: bool = True,
              worlds: Mapping[int, int] | None = None, episodes: int | None = None,
              replicates: Sequence[int] | None = None, mechanisms: Sequence[str] | None = None
              ) -> list[dict[str, Any]]:
    """The bar's reading jobs (EXP-0144's, by the v35 driver's `read_jobs`), cap off, twins on the first 4 kept
    worlds per size at replicate 0."""
    reads = bf.read_jobs(doc, selection_path, horizons, "", "", record=record, worlds=worlds, episodes=episodes,
                         replicates=replicates, arms=list(ARMS), mechanisms=mechanisms)
    index = {str(e["id"]): i for s in SIZES for i, e in enumerate(ir.kept_entries(doc, s))}
    for j in reads:
        j["bf_twin"] = bool(record and index[str(j["world"])] < TWIN_WORLDS and int(j["replicate"]) == TWIN_REPLICATE)
        j.update({ROLE_FIELD: "read", CAP_FIELD: OFF})
    return reads


def reference_jobs(reads: Sequence[Mapping[str, Any]], local: bool = False) -> list[dict[str, Any]]:
    """D9's replays: per size one `spend_cutoff` reading world-episode (sha256(salt | key) order) replayed with the cap
    on, to equal its EXP-0144 row. `local` (a dry run off the registered horizon, where EXP-0144 and EXP-0143 have no
    rows): the capped replay of every reading job and the v35 driver's local rule references."""
    out: list[dict[str, Any]] = []
    picks: list[Mapping[str, Any]] = []
    if local:
        picks = list(reads)
    else:
        for s in SIZES:
            cand = [j for j in reads if int(j["size"]) == s and j[MECH_FIELD] == SPEND_CUTOFF]
            if cand:
                picks.append(min(cand, key=lambda j: hashlib.sha256("|".join([REF_SALT, *key(j)]).encode()).hexdigest()))
    for j in picks:
        out.append({**{k: v for k, v in j.items() if not k.startswith(("bf_", "es_"))}, TTL_FIELD: j[TTL_FIELD],
                    MECH_FIELD: CAPPED_PREFIX + str(j[MECH_FIELD]), KIND_FIELD: REF_KIND, ROLE_FIELD: "capped",
                    CAP_FIELD: ON, "bf_twin": False, "bf_record": False})
    if local:
        for j in bf.reference_jobs(list(reads), local=True):
            out.append({**j, ROLE_FIELD: "rule", CAP_FIELD: ON})
    return out


# --- references by hash ---


def input_problems(exp0144: str | Path, exp0143: str | Path) -> list[str]:
    d, e = Path(exp0144), Path(exp0143)
    want = ((d / SELECTION_FILE, sr.SELECTION_SHA256), (d / LOCK_FILE, sr.LOCK_SHA256), (d / ROWS, EXP0144_ROWS_SHA256),
            (d / READING_FILE, EXP0144_READING_SHA256), (e / ROWS, EXP0143_ROWS_SHA256))
    return [f"{p}: SHA-256 {sr._sha(p)} differs from the registered {h[:12]}…" for p, h in want if sr._sha(p) != h]


def load_capped(path: str | Path, keys: set[Key] | None = None, sha256: str | None = EXP0144_ROWS_SHA256,
                full: set[Key] | frozenset[Key] = frozenset()) -> dict[Key, dict[str, Any]]:
    """EXP-0144's capped-bar reading rows by key (world, episode, replicate, arm, TTL, mechanism), streamed, slimmed
    but for the `full` keys (the rows a capped replay is compared with field by field)."""
    p = Path(path)
    if sha256 is not None and sr._sha(p) != sha256:
        raise ValueError(f"{p}: SHA-256 differs from the registered {sha256[:12]}…")
    out: dict[Key, dict[str, Any]] = {}
    with p.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get(KIND_FIELD) != READ_KIND or r.get("arm") != K5:
                continue
            k = key(r)
            if keys is None or k in keys or k in full:
                out[k] = r if k in full else bf.slim(r)
    return out


def local_references(path: Path) -> tuple[dict[Key, dict[str, Any]], dict[tuple[str, ...], dict[str, Any]], None]:
    """A dry run off the registered horizon: the run's capped replays (keyed as the reading job they replay) and rule
    replays stand in for EXP-0144's and EXP-0143's rows."""
    capped: dict[Key, dict[str, Any]] = {}
    rules: dict[tuple[str, ...], dict[str, Any]] = {}
    for r in bf.iter_rows(path):
        if ir.is_failure(r):
            continue
        if r.get(ROLE_FIELD) == "capped":
            mech = str(r[MECH_FIELD]).removeprefix(CAPPED_PREFIX)
            capped[(*key(r)[:5], mech)] = {**bf.slim(r), MECH_FIELD: mech}
        elif r.get(ROLE_FIELD) == "rule":
            rule = str(r[bf.RULE_FIELD])
            rules[bf.ref_key(r, rule)] = {**bf.slim(r), "fd_rule": rule}
    return capped, rules, None


# --- validity (D9 as D4), streamed ---


class Reducer:
    def __init__(self, jobs: Sequence[Mapping[str, Any]], capped: Mapping[Key, Mapping[str, Any]],
                 rules: Mapping[tuple[str, ...], Mapping[str, Any]], events: bool, local: bool) -> None:
        self.jobs = {key(j): j for j in jobs}
        self.capped, self.rules, self.events, self.local = capped, rules, events, local
        self.seen: set[Key] = set()
        self.problems_: dict[str, list[str]] = {n: [] for n in (
            "failed jobs", "duplicate rows", "rows that are not jobs of this read", "rows of another horizon",
            "rows whose cap state is not their job's", "plays under another mechanism or rule than their job",
            "capped replays that differ from EXP-0144's rows", "rows whose digests differ from their references",
            "twins that differ from their recorded play")}
        self.lacking: set[str] = set()
        self.rows: list[dict[str, Any]] = []

    def _p(self, name: str, text: str) -> None:
        self.problems_[name].append(text)

    def add(self, r: Mapping[str, Any]) -> None:
        k = key(r)
        if k in self.seen:
            return self._p("duplicate rows", str(k))
        self.seen.add(k)
        job = self.jobs.get(k)
        if job is None:
            return self._p("rows that are not jobs of this read", str(k))
        if ir.is_failure(r):
            return self._p("failed jobs", f"{k}: {r.get('check')} ({r.get('error_type')}) {str(r.get('message'))[:160]}")
        if str(r.get("horizon")) != str(job["horizon"]):
            self._p("rows of another horizon", str(k))
        self.lacking.update(f for f in tr.ROW_FIELDS if r.get(f) in (None, ""))
        role = str(job[ROLE_FIELD])
        if role != "rule" and r.get(CAP_FIELD) != job[CAP_FIELD]:
            self._p("rows whose cap state is not their job's", f"{k}: {r.get(CAP_FIELD)!r}, its job {job[CAP_FIELD]!r}")
        if role == "rule":
            rule = str(job[bf.RULE_FIELD])
            if r.get(bf.RULE_IN_FORCE) != fr.expected_in_force(rule) or r.get(bf.MECH_IN_FORCE) != bf.UNSET:
                self._p("plays under another mechanism or rule than their job", str(k))
            return
        mech = str(job[MECH_FIELD]).removeprefix(CAPPED_PREFIX)
        if r.get(bf.MECH_IN_FORCE) != mech:
            self._p("plays under another mechanism or rule than their job", f"{k}: {r.get(bf.MECH_IN_FORCE)!r}")
        if job["bf_twin"] and r.get(bf.TWIN_MECH_IN_FORCE) != mech:
            self._p("plays under another mechanism or rule than their job",
                    f"{k}: its twin ran under {r.get(bf.TWIN_MECH_IN_FORCE)!r}")
        if role == "capped":
            if not self.local:
                ref = self.capped.get((*k[:5], mech))
                d = ["(no EXP-0144 row)"] if ref is None else bf.row_diff(r, ref)
                if d:
                    self._p("capped replays that differ from EXP-0144's rows", f"{k} in {d[:5]}")
            return
        refs = [("capped", self.capped.get(k))] + [(rule, self.rules.get(bf.ref_key(r, rule))) for rule in REF_RULES]
        for name, ref in refs:
            if ref is None:
                self._p("rows whose digests differ from their references", f"{k}: no {name} reference row")
            elif (ref.get("demand_digest"), ref.get("shock_digest")) != (r.get("demand_digest"), r.get("shock_digest")):
                self._p("rows whose digests differ from their references", f"{k}: differ from the {name} row")
        if self.events and job["bf_twin"]:
            for p in bf.twin_problems(r):
                self._p("twins that differ from their recorded play", p)
        self.rows.append(bf.slim(r))

    def problems(self) -> list[str]:
        p = [f"{len(v)} {n}, e.g. {v[:2]}" for n, v in self.problems_.items() if v]
        missing = sorted(set(self.jobs) - self.seen)
        if missing:
            p.append(f"{len(missing)} jobs have no row, e.g. {missing[:2]}")
        if self.lacking:
            p.append(f"rows lack registered fields {sorted(self.lacking)[:5]}")
        return p


def reduce_rows(rows: Iterator[Mapping[str, Any]] | Sequence[Mapping[str, Any]], jobs: Sequence[Mapping[str, Any]],
                capped: Mapping[Key, Mapping[str, Any]], rules: Mapping[tuple[str, ...], Mapping[str, Any]],
                events: bool, local: bool = False) -> Reducer:
    red = Reducer(jobs, capped, rules, events, local)
    for r in rows:
        red.add(r)
    return red


# --- readings (D9) ---


def verdict(effect: str, today: Mapping[str, Any], patch: str) -> dict[str, Any]:
    """D9's verdict from the cap effect's label, the uncapped reading against today's rule (with its guards) and
    against the spill."""
    worse = list(today.get("guards", {}).get("worse", []))
    if effect in (LEVEL, LOSES):  # D9: reading 1 alone decides this branch
        v = CAP_NOT_CAUSE
    elif UNDEFINED in (effect, today.get("reading"), patch) or NOT_PLAYED in (effect, today.get("reading"), patch):
        v = UNDEFINED
    elif patch in (MATCHES_PATCH, ABOVE_PATCH) and not worse:
        v = CAP_IS_CAUSE
    else:
        v = CAP_PARTIAL
    return {"verdict": v, "leads_to": LEADS[v], "guards_worse_than_cutoff": worse, "proposal_only": True}


def mechanism_cell(uncapped: Sequence[Mapping[str, Any]], capped: Sequence[Mapping[str, Any]],
                   cutoff: Sequence[Mapping[str, Any]], spill: Sequence[Mapping[str, Any]], decides: bool
                   ) -> dict[str, Any]:
    if not uncapped:
        return {"status": NOT_PLAYED}
    eff = fr.paired_units(capped, uncapped) if capped else None
    m = bf.mechanism_reading(uncapped, cutoff, spill, K5)
    effect = {"reading": NOT_PLAYED} if eff is None else {**bf._prize(eff), "difference": "uncapped - capped"}
    out = {"status": "read", "decides": decides, "cap_effect": effect, "against_today": m["against_today"],
           "against_patch": m["against_patch"]}
    out.update(verdict(effect["reading"], m["against_today"], m["against_patch"].get("reading", NOT_PLAYED)))
    return out


def build_readings(rows: Sequence[Mapping[str, Any]], capped: Sequence[Mapping[str, Any]],
                   refs: Sequence[Mapping[str, Any]], size_of: Mapping[str, int]) -> dict[str, Any]:
    readings: dict[str, Any] = {}
    for s in SIZES:
        cells = {}
        for m in MECHANISMS:
            un = bf._cell(rows, size_of, s, K5, MECH_FIELD, m)
            ca = bf._cell(capped, size_of, s, K5, MECH_FIELD, m)
            cu = bf._cell(refs, size_of, s, K5, "fd_rule", CUTOFF)
            sp = bf._cell(refs, size_of, s, K5, "fd_rule", SPILL)
            cells[m] = mechanism_cell(un, ca, cu, sp, s == DECIDING_SIZE and m == DECIDING_MECHANISM)
        readings[str(s)] = cells
    deciding = readings[str(DECIDING_SIZE)][DECIDING_MECHANISM]
    v = deciding.get("verdict", UNDEFINED) if deciding.get("status") == "read" else UNDEFINED
    return {"verdict": v, "leads_to": LEADS[v], "readings": readings}


def reported_tables(rows: Sequence[Mapping[str, Any]], capped: Sequence[Mapping[str, Any]],
                    refs: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]],
                    tables: Mapping[int, Any] | None, exp0144_reading: Mapping[str, Any] | None,
                    events_note: str | None) -> dict[str, Any]:
    """D9's reported tables, never deciding: asks past the budget (share and size, by level), asks and grants by level
    and kind beside EXP-0144's capped bar, lost units by reason and side effects for uncapped, capped, cutoff and spill,
    `spend_receipts`, 42 producers."""
    from . import m6_fund_confirm as fc

    size_of = {w: int(m["size"]) for w, m in meta.items()}
    out: dict[str, Any] = {}
    for s in SIZES:
        if not any(size_of.get(str(r["world"])) == s for r in rows):
            continue
        t: dict[str, Any] = {}
        for m in MECHANISMS:
            un = bf._cell(rows, size_of, s, K5, MECH_FIELD, m)
            if not un:
                continue
            ca = bf._cell(capped, size_of, s, K5, MECH_FIELD, m)
            cell: dict[str, Any] = {"uncapped": {"side_effects": st.side_effects(un), "lost_units": fc.loss_reasons(un)},
                                    "capped (EXP-0144)": {"side_effects": st.side_effects(ca),
                                                          "lost_units": fc.loss_reasons(ca)} if ca else NOT_PLAYED}
            if tables is None:
                cell["uncapped"]["events"] = {"dropped": events_note or "no dataset"}
            else:
                cell["uncapped"]["events"] = bf.event_tables(tables, [int(x["es_episode_id"]) for x in un
                                                                      if x.get("es_episode_id") not in (None, "")])
            cap_events = (((exp0144_reading or {}).get("reported") or {}).get(str(s), {}).get("cells", {})
                          .get(f"{K5}:{m}", {}).get("events"))
            cell["capped (EXP-0144)_events"] = cap_events if cap_events is not None else NOT_PLAYED
            t[m] = cell
        for rule in REF_RULES:
            r = bf._cell(refs, size_of, s, K5, "fd_rule", rule)
            if r:
                t[f"{rule} (EXP-0143)"] = {"side_effects": st.side_effects(r), "lost_units": fc.loss_reasons(r)}
        out[str(s)] = t
    return out


def reading_doc(pins: Mapping[str, Any], cut: Mapping[str, Any] | None, problems: Sequence[str],
                rows: Sequence[Mapping[str, Any]], capped: Sequence[Mapping[str, Any]],
                refs: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]],
                tables: Mapping[int, Any] | None, exp0144_reading: Mapping[str, Any] | None,
                store_doc: Mapping[str, Any]) -> dict[str, Any]:
    events = cut is None
    note = None if events else f"recording cut (D3): {list(cut.get('reasons', []))[:3]}; checks D4.3 and D4.5 dropped"
    doc: dict[str, Any] = {
        "format": READING_FORMAT, "change": CHANGE, "task": TASK, "dry_run": bool(pins.get("dry_run")),
        "note": "dry run: not a reading" if pins.get("dry_run") else None, "diagnostic": True,
        "diagnostic_note": DIAGNOSTIC, "events": events, "events_note": note,
        "recording_cut": None if cut is None else {k: v for k, v in cut.items() if k != "at"},
        "deciding": {"arm": K5, "mechanism": DECIDING_MECHANISM, "size": DECIDING_SIZE}, "rule": READING_RULE,
        "cautions": list(D8), "references": pins.get("references"), "rows": len(rows), "invalid": list(problems),
        "dataset": pins.get("dataset"), "manifest_sha256": store_doc.get("manifest_sha256")}
    if problems:
        return {**doc, "status": INVALID, "verdict": INVALID}
    size_of = {w: int(m["size"]) for w, m in meta.items()}
    return {**doc, "status": "valid", **build_readings(rows, capped, refs, size_of),
            "reported": reported_tables(rows, capped, refs, meta, tables, exp0144_reading, note),
            "store": {k: v for k, v in store_doc.items() if k != "manifest_sha256"}}


RESULT_MARKER = ("<!-- m6_fund_budget_first_cap skeleton: the driver rewrites this file while this line is here; "
                 "delete the line once you edit it -->")


def result_skeleton(reading: Mapping[str, Any]) -> str:
    L = [RESULT_MARKER, "# EXP-NNNN: is the planner's cap the cause of EXP-0144's stop? (design.md D9)", ""]
    if reading.get("dry_run"):
        L += ["**Dry run: not a reading.**", ""]
    L += ["## Question", "", "Under the budget-first mechanisms the bar's planner caps its asks at budget ÷ configured "
          "cost and drops investments that no longer fit. Played uncapped (as under today's rule), does the bar recover "
          "what EXP-0144 lost against the spill rule?", "", "## Cautions", "", *[f"- {c}" for c in D8], "",
          "## Result (plain English)", "", "TODO (task 3.2).", ""]
    if reading.get("status") == INVALID:
        return "\n".join(L + ["## Verdict", "", "**invalid**: no reading.", "", *[f"- {p}" for p in reading["invalid"]],
                              ""])
    L += ["## Verdict (the bar, spend_cutoff, 12 producers)", "", f"**{reading['verdict']}**: {reading['leads_to']}", "",
          reading["rule"], "", "| size | mechanism | cap effect (mean, floor) | vs cutoff | vs spill | guards worse | "
          "verdict |", "|---:|---|---|---|---|---|---|"]
    for s in SIZES:
        for m in MECHANISMS:
            x = reading["readings"][str(s)][m]
            if x.get("status") != "read":
                L.append(f"| {s} | {m} | {x.get('status')} | – | – | – | – |")
                continue
            e = x["cap_effect"]
            L.append(f"| {s} | {m} | {e.get('reading')} ({ir._fmt(e.get('mean'), 1)}, {ir._fmt(e.get('floor'), 1)}) | "
                     f"{x['against_today'].get('reading')} | {x['against_patch'].get('reading')} | "
                     f"{', '.join(x['guards_worse_than_cutoff']) or 'none'} | {x['verdict']} |")
    L += ["", "## Conclusions", "", "TODO (task 3.2).", ""]
    return "\n".join(L)


def _write_result(out: Path, doc: Mapping[str, Any]) -> None:
    path = out / "RESULT.md"
    if not path.exists() or RESULT_MARKER in path.read_text().splitlines()[:1]:
        ir._write_atomic(path, result_skeleton(doc))


# --- refusals, pins ---


RETIRED_VERSION = "v36"  # ADR-0068 retired v36 (adopt-budget-first-fund D1.2); registry/retired.json


RETIRED_FALLBACK = ("pre-registration v36 is retired (ADR-0068): the code it pins was removed at HEAD. EXP-0145 stays "
                    "reproducible at its run commit 417ecd4076251878b1f40c63b9046dcbc8f47783; check out "
                    "417ecd4076251878b1f40c63b9046dcbc8f47783 to reproduce it")


def retired_refusal() -> NoReturn:
    """Every mode refuses at HEAD, dry runs included, whether or not `retired.json` is present and well formed: the
    cap this ablation switches off no longer exists (a dry run would fail at `bl.fit_investments`)."""
    raise ValueError(rt.refusal(RETIRED_VERSION) if rt.record(RETIRED_VERSION) is not None else RETIRED_FALLBACK)


def prereg_problems() -> list[str]:
    """v36 is retired (ADR-0068): its pin check passes only through its retirement record."""
    retired = rt.pin_problems(RETIRED_VERSION, PREREG_V36_PATH, PREREG_V36_SHA256, __name__)
    if retired is not None:
        return retired
    try:
        return _live_prereg_problems()
    except Exception as exc:  # noqa: BLE001 - the pinned code is gone (fit_investments deleted)
        return [f"v36 cannot be checked against the code: {type(exc).__name__}: {exc}"]


def _live_prereg_problems() -> list[str]:
    if not PREREG_V36_SHA256:
        return ["no pinned m6_prereg_v36.json (task 3.1: freeze and pin it)"]
    if sr._sha(PREREG_V36_PATH) != PREREG_V36_SHA256:
        return ["m6_prereg_v36.json does not match its pinned SHA-256"]
    doc = json.loads(PREREG_V36_PATH.read_text())
    if doc.get("format") != PREREG_FORMAT:
        return [f"m6_prereg_v36.json is not a {PREREG_FORMAT} document"]
    diff = ir.prereg_diff(doc, json.loads(json.dumps(registered_prereg_v36())))
    return [f"the v36 pre-registration differs from the code in {diff}"] if diff else []


def earlier_pin_problems() -> list[str]:
    """v35 (the driver this one imports) and, through it, v33 / v32 / v29."""
    return [f"v35: {x}" for x in bf.prereg_problems()] + bf.earlier_pin_problems()


def real_problems(exp0144: str | Path, exp0143: str | Path, source_commit: str, filters: Mapping[str, Any]
                  ) -> list[str]:
    p = (prereg_problems() + earlier_pin_problems() + input_problems(exp0144, exp0143) + ir.commit_problems(source_commit)
         + fr.arch_problems() + bf.engine_problems())
    set_ = sorted(k for k, v in filters.items() if v is not None)
    return p + ([f"a filter is set ({set_})"] if set_ else [])


def job_fingerprint() -> str:
    return ir._sources([_capped, cap_seen, play_cap_job, read_jobs, reference_jobs]) + ":" + bf.job_fingerprint()


def common_pins(dry_run: bool, source_commit: str, job_fn: JobFn, refs_from: str, filters: Mapping[str, Any]
                ) -> dict[str, Any]:
    return {"dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V36_SHA256,
            "job_fingerprint": job_fingerprint() if job_fn is play_cap_job else f"injected:{job_fn.__name__}",
            "host_arch": sr.host_arch(), "references": refs_from,
            "inputs_sha256": {"EXP-0144 " + ROWS: EXP0144_ROWS_SHA256, "EXP-0144 " + READING_FILE: EXP0144_READING_SHA256,
                              "EXP-0143 " + ROWS: EXP0143_ROWS_SHA256, SELECTION_FILE: sr.SELECTION_SHA256,
                              LOCK_FILE: sr.LOCK_SHA256}, "filters": dict(filters)}


REF_PIN_KEYS = ("dry_run", "source_commit", "prereg", "job_fingerprint", "host_arch", "references", "inputs_sha256",
                "filters")


def _plan(exp0144: str | Path, worlds: Mapping[int, int] | None, horizon: int | None
          ) -> tuple[dict[str, Any], dict[int, int], str]:
    doc = sr.load_selection(Path(exp0144) / SELECTION_FILE)
    horizons = {s: horizon for s in SIZES} if horizon is not None else dict(HORIZONS)
    played = tuple(sorted(worlds)) if worlds is not None else SIZES
    refs_from = LOCAL_REFS if any(horizons[s] != HORIZONS[s] for s in played) else EXP0144_REFS
    return doc, horizons, refs_from


def _guard_inputs(dry_run: bool, exp0144: str | Path, exp0143: str | Path, source_commit: str,
                  filters: Mapping[str, Any], dataset: str | None, need_dataset: bool) -> None:
    if not dry_run:
        p = real_problems(exp0144, exp0143, source_commit, filters)
        if need_dataset and not dataset:
            p.append("a real run needs --dataset (its name keys the episode ids)")
        ir.refuse(p)
    elif input_problems(exp0144, exp0143):
        raise ValueError("; ".join(input_problems(exp0144, exp0143)))


def run_references(out_dir: str | Path, *, exp0144: str | Path, exp0143: str | Path, workers: int = 1,
                   source_commit: str = "", dry_run: bool = False, worlds: Mapping[int, int] | None = None,
                   horizon: int | None = None, episodes: int | None = None, replicates: Sequence[int] | None = None,
                   mechanisms: Sequence[str] | None = None, events: bool | None = None, job_fn: JobFn = play_cap_job,
                   log: Callable[[str], None] = print) -> int:
    """`--mode references`: D9's capped replays alone and first; exit 0 when each equals its EXP-0144 row, 2 when not
    (or on a failure); `references.json` holds the rows and the pins `run` reuses them under."""
    retired_refusal()
    filters = bf._filters(worlds=worlds, horizon=horizon, episodes=episodes, replicates=replicates,
                          mechanisms=mechanisms, events=events)
    _guard_inputs(dry_run, exp0144, exp0143, source_commit, filters, None, False)
    workers = bf.usable_workers(workers)
    doc, horizons, refs_from = _plan(exp0144, worlds, horizon)
    pins = json.loads(json.dumps(common_pins(dry_run, source_commit, job_fn, refs_from, filters)))
    reads = read_jobs(doc, Path(exp0144) / SELECTION_FILE, horizons, worlds=worlds, episodes=episodes,
                      replicates=replicates, mechanisms=mechanisms)
    jobs = reference_jobs(reads, refs_from == LOCAL_REFS)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with ir.WorkerPool(job_fn, workers) as pool:
        rows = pool.stream(jobs, None, 0, stamp=True)
    want = {(*key(r)[:5], str(r[MECH_FIELD]).removeprefix(CAPPED_PREFIX)) for r in rows
            if r.get(ROLE_FIELD) == "capped"}
    capped = {} if refs_from == LOCAL_REFS else load_capped(Path(exp0144) / ROWS, set(), full=want)
    results = []
    for r in rows:
        k = key(r)
        if ir.is_failure(r):
            results.append({"key": list(k), "failed": True, "diff": None})
            continue
        if r.get(ROLE_FIELD) != "capped" or refs_from == LOCAL_REFS:
            results.append({"key": list(k), "failed": False, "diff": [], "cap": r.get(CAP_FIELD)})
            continue
        ref = capped.get((*k[:5], str(r[MECH_FIELD]).removeprefix(CAPPED_PREFIX)))
        d = ["(no EXP-0144 row)"] if ref is None else bf.row_diff(r, ref)
        if r.get(CAP_FIELD) != ON:
            d = [*d, f"(cap {r.get(CAP_FIELD)!r}, not on)"]
        results.append({"key": list(k), "failed": False, "diff": d, "cap": r.get(CAP_FIELD)})
    equal = all(not x["failed"] and not x["diff"] for x in results)
    ir._write_atomic(out / REFS_FILE, json.dumps({"format": REFS_FORMAT, "pins": pins, "workers": workers,
                                                  "host": socket.gethostname(), "equal": equal, "results": results,
                                                  "rows": sorted(rows, key=key)}, indent=1, sort_keys=True) + "\n")
    log(f"[budget_first_cap] references: {len(rows)} replays, {'equal' if equal else 'DIFFERENT'}")
    return 0 if equal else INVALID_EXIT


def reuse_references(out: Path, pins: Mapping[str, Any], jobs: Sequence[Mapping[str, Any]]) -> int:
    path = out / REFS_FILE
    if not path.exists():
        return 0
    doc = json.loads(path.read_text())
    if doc.get("format") != REFS_FORMAT or any(doc["pins"].get(k) != pins.get(k) for k in REF_PIN_KEYS):
        return 0
    want = {key(j) for j in jobs if j[KIND_FIELD] == REF_KIND}
    rows = list(doc["rows"])
    if {key(r) for r in rows} != want or len(rows) != len(want) or want & {key(r) for r in bf._saved_rows(out)}:
        return 0
    ir.save_segment(out, PLAIN_SEGMENT, rows)
    return len(rows)


def run(out_dir: str | Path, *, exp0144: str | Path, exp0143: str | Path, workers: int = 1, source_commit: str = "",
        dry_run: bool = False, dataset: str | None = None, upload: str | None = None,
        worlds: Mapping[int, int] | None = None, horizon: int | None = None, episodes: int | None = None,
        replicates: Sequence[int] | None = None, mechanisms: Sequence[str] | None = None, events: bool | None = None,
        job_fn: JobFn = play_cap_job, segment_rows: int = 0, log: Callable[[str], None] = print) -> int:
    """The ablation end to end, resumable blind: references and twins first, the recording cut after every phase as
    the v35 driver's, the rest, the dataset and its manifest, validity, readings. Exit 0 valid, 2 invalid."""
    retired_refusal()
    filters = bf._filters(worlds=worlds, horizon=horizon, episodes=episodes, replicates=replicates,
                          mechanisms=mechanisms, events=events)
    out = Path(out_dir)
    _guard_inputs(dry_run, exp0144, exp0143, source_commit, filters, dataset, True)
    doc, horizons, refs_from = _plan(exp0144, worlds, horizon)
    dataset = dataset or out.name
    up = bf.resolve_upload(upload, dry_run)
    workers = bf.usable_workers(workers)
    pins = json.loads(json.dumps({**common_pins(dry_run, source_commit, job_fn, refs_from, filters),
                                  "format": RUN_FORMAT, "dataset": dataset, "upload": up}))
    run_path = out / RUN_FILE
    if run_path.exists():
        bad = ir.resume_problems({k: v for k, v in json.loads(run_path.read_text()).items() if k != "workers"}, pins)
        if bad:
            raise ValueError("; ".join(bad))
        log(f"[budget_first_cap] resume in {out}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        ir._write_atomic(run_path, json.dumps({**pins, "started": time.time(), "workers": workers}, indent=1,
                                              sort_keys=True) + "\n")
    for name in (SELECTION_FILE, LOCK_FILE):
        (out / name).write_bytes((Path(exp0144) / name).read_bytes())
    if events is False and not (out / CUT_FILE).exists():
        bf.write_cut(out, ["dry run: --no-events"], None)
    kw = dict(worlds=worlds, episodes=episodes, replicates=replicates, mechanisms=mechanisms)

    def jobs_now() -> list[dict[str, Any]]:
        reads = read_jobs(doc, out / SELECTION_FILE, horizons, record=not (out / CUT_FILE).exists(), **kw)
        return bf.with_ids(reads + reference_jobs(reads, refs_from == LOCAL_REFS), out, dataset)

    con, upload_root = None, None
    if not (out / CUT_FILE).exists():
        from ..eval.events import store

        con = store.connect()
        if up == "bucket":
            upload_root = f"{store.create_secret(con, store.read_env())}/{dataset}"
        elif up is not None:
            upload_root = up if up.startswith("/") else f"{store.create_secret(con, store.read_env())}/{up}"
        orphan = bf.orphan_rows(out)
        if orphan:
            from . import m6_event_slice as es

            es.close_segment(out, orphan, con, upload_root, log)
    reused = reuse_references(out, pins, jobs_now())
    if reused:
        log(f"[budget_first_cap] reusing {reused} reference replays from {REFS_FILE} (pins equal)")

    def on_rows(rs: list[dict[str, str]]) -> None:
        ir.save_segment(out, PLAIN_SEGMENT, [r for r in rs if r.get("bf_record") != "true"])
        recd = [r for r in rs if r.get("bf_record") == "true"]
        ir.save_segment(out, EVENT_SEGMENT, recd)
        good = [r for r in recd if not ir.is_failure(r)]
        if good and con is not None:
            from . import m6_event_slice as es

            es.close_segment(out, good, con, upload_root, log)

    every = segment_rows or max(8, 4 * max(1, workers))
    with ir.WorkerPool(job_fn, workers, out / LIVE_FILE) as pool:
        phases, i = ["first", "rest"], 0
        while i < len(phases):
            phase = phases[i]
            i += 1
            jobs = jobs_now()
            saved = bf._saved_rows(out)
            keys = [key(r) for r in saved]
            if len(set(keys)) != len(keys) or set(keys) - {key(j) for j in jobs}:
                raise ValueError("resume: saved rows are doubled or not jobs of this read")
            done = set(keys)
            first = [j for j in jobs if j["bf_twin"] or j[KIND_FIELD] == REF_KIND]
            todo = [j for j in (first if phase == "first" else jobs) if key(j) not in done]
            log(f"[budget_first_cap] {phase}: {len(jobs)} jobs; {len(done)} saved, {len(todo)} to play")
            pool.stream(todo, on_rows, every, stamp=True)
            if not (out / CUT_FILE).exists():
                reasons = bf.cut_reason(bf._saved_rows(out))
                if reasons:
                    bf.write_cut(out, reasons, upload_root)
                    con = None
                    log(f"[budget_first_cap] recording cut (D3) after the {phase} phase: {reasons[:2]}")
                    if phase == "rest":
                        phases.append("rest")
    jobs = jobs_now()
    ir._write_atomic(out / ROWS_FILE, ir._jsonl(sorted(bf._saved_rows(out), key=key)))
    if con is not None and any(j["bf_record"] for j in jobs):
        from . import m6_event_slice as es

        es.finish_dataset(out, con, source_commit, upload_root, dataset)
    return _finish(out, jobs, exp0144, exp0143, log)


def evaluate(out: Path, jobs: Sequence[Mapping[str, Any]], exp0144: str | Path, exp0143: str | Path,
             dataset_dir: Path | str | None) -> tuple[list[str], Reducer, list[dict[str, Any]],
                                                       list[dict[str, Any]], dict[int, Any] | None, dict[str, Any],
                                                       dict[str, Any] | None]:
    from ..eval.events import store

    events = not (out / CUT_FILE).exists()
    pins = json.loads((out / RUN_FILE).read_text())
    local = pins.get("references") == LOCAL_REFS
    reads = [j for j in jobs if j[KIND_FIELD] == READ_KIND]
    if local:  # the run's own replays stand in for EXP-0144's and EXP-0143's rows (a dry run off the horizon)
        capped, rules, exp0144_reading = local_references(out / ROWS_FILE)
    else:
        replayed = {(*key(j)[:5], str(j[MECH_FIELD]).removeprefix(CAPPED_PREFIX)) for j in jobs
                    if j.get(ROLE_FIELD) == "capped"}
        capped = load_capped(Path(exp0144) / ROWS, {key(j) for j in reads}, EXP0144_ROWS_SHA256, full=replayed)
        rules = bf.load_references(Path(exp0143) / ROWS, {bf.ref_key(j, r) for j in reads for r in REF_RULES},
                                   EXP0143_ROWS_SHA256)
        exp0144_reading = json.loads((Path(exp0144) / READING_FILE).read_text())
    red = reduce_rows(bf.iter_rows(out / ROWS_FILE), jobs, capped, rules, events, local)
    problems = red.problems()
    read_keys = {key(j) for j in reads}
    capped_rows = [r for k, r in capped.items() if k in read_keys]
    refs = [r for k, r in rules.items() if k in {bf.ref_key(j, rule) for j in reads for rule in REF_RULES}]
    tables: dict[int, Any] | None = None
    store_doc: dict[str, Any] = {}
    recorded = {int(j["es_episode_id"]): j for j in reads if j["bf_record"]}
    if events and recorded:
        if not (out / MANIFEST_FILE).exists():
            problems.append("no manifest.json: the dataset was not finished")
        else:
            manifest = json.loads((out / MANIFEST_FILE).read_text())
            con = store.connect()
            try:
                dp, tables = bf.dataset_checks(con, dataset_dir or out / DATASET_DIR, manifest, recorded)
            except Exception as exc:  # noqa: BLE001 - an unreadable dataset is a problem of the run
                dp, tables = [f"dataset checks failed: {type(exc).__name__}: {str(exc)[:200]}"], None
            problems += dp
            store_doc = {**bf.store_report(red.rows, manifest), "manifest_sha256": store.manifest_sha256(manifest)}
    else:
        store_doc = bf.store_report(red.rows, None)
    return problems, red, capped_rows, refs, tables, store_doc, exp0144_reading


def _finish(out: Path, jobs: Sequence[Mapping[str, Any]], exp0144: str | Path, exp0143: str | Path,
            log: Callable[[str], None], dataset_dir: Path | str | None = None) -> int:
    pins = json.loads((out / RUN_FILE).read_text())
    cut = json.loads((out / CUT_FILE).read_text()) if (out / CUT_FILE).exists() else None
    problems, red, capped, refs, tables, store_doc, r44 = evaluate(out, jobs, exp0144, exp0143, dataset_dir)
    meta = sr.world_meta(sr.load_selection(out / SELECTION_FILE))
    rd = ir._canon_json(reading_doc(pins, cut, problems, red.rows, capped, refs, meta, tables, r44, store_doc))
    ir._write_atomic(out / READING_FILE, json.dumps(rd, indent=1, sort_keys=True) + "\n")
    _write_result(out, rd)
    if problems:
        log(f"[budget_first_cap] invalid: {list(problems)[:3]}")
        return INVALID_EXIT
    log(f"[budget_first_cap] valid: {len(red.rows)} rows, verdict {rd['verdict']}")
    return 0


def recompute(out_dir: str | Path, *, exp0144: str | Path, exp0143: str | Path, dataset_dir: str | Path | None = None,
              log: Callable[[str], None] = print) -> int:
    retired_refusal()
    out = Path(out_dir)
    recorded = json.loads((out / READING_FILE).read_text())
    pins = json.loads((out / RUN_FILE).read_text())
    cut = json.loads((out / CUT_FILE).read_text()) if (out / CUT_FILE).exists() else None
    try:
        if not pins.get("dry_run"):
            bad = input_problems(exp0144, exp0143)
            if bad:
                raise ValueError("; ".join(bad))
        doc = sr.load_selection(out / SELECTION_FILE)
        f = dict(pins.get("filters") or {})
        horizons = {s: int(f["horizon"]) for s in SIZES} if f.get("horizon") else dict(HORIZONS)
        reads = read_jobs(doc, out / SELECTION_FILE, horizons, record=cut is None,
                          worlds={int(s): int(n) for s, n in f["worlds"]} if f.get("worlds") else None,
                          episodes=f.get("episodes"), replicates=f.get("replicates"), mechanisms=f.get("mechanisms"))
        jobs = bf.with_ids(reads + reference_jobs(reads, pins.get("references") == LOCAL_REFS), out,
                           str(pins["dataset"]))
        problems, red, capped, refs, tables, store_doc, r44 = evaluate(out, jobs, exp0144, exp0143, dataset_dir)
        rows, meta = red.rows, sr.world_meta(doc)
    except (ValueError, OSError, KeyError) as exc:
        problems, rows, capped, refs, tables, store_doc, r44, meta = [f"recompute: {exc}"], [], [], [], None, {}, None, {}
    rebuilt = ir._canon_json(reading_doc(pins, cut, problems, rows, capped, refs, meta, tables, r44, store_doc))
    if recorded.get("status") == INVALID or rebuilt.get("status") == INVALID:
        log(f"[budget_first_cap] recompute: invalid (recorded {recorded.get('invalid')}, rebuilt {rebuilt.get('invalid')})")
        return INVALID_EXIT
    diff = sorted(k for k in set(rebuilt) | set(recorded) if rebuilt.get(k) != recorded.get(k))
    if diff:
        log(f"[budget_first_cap] recompute: MISMATCH in {diff}")
        return INVALID_EXIT
    log(f"[budget_first_cap] recompute: MATCH (verdict {rebuilt['verdict']})")
    return 0


# --- the pre-registration (v36) ---


def driver_fingerprint() -> str:
    lines = [x for x in Path(__file__).read_text().splitlines() if not x.startswith("PREREG_V36_SHA256")]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def planner_fingerprint() -> str:
    """The planner code the uncapped bar runs that v35 does not fingerprint: the bar's policy and its helpers in
    `eval/baselines.py` (`fit_investments` included; `planner_funding_budget` is v35's) and `domain/producer_planner.py`
    whole."""
    from ..domain import producer_planner as pp
    from ..eval import baselines as bl

    return ir._sources([bl.fit_investments, bl.producing_entity_planner_buyahead_rf, bl.plan_reservations_first,
                        bl.blocked_shortfall, bl.over_sustainable_max, bl.over_sustainable_max_exact,
                        bl.buyahead_view, bl._with_inbound, bl._action_from_producing_command]) + ":" + bf._files(
                            Path(pp.__file__))


def code_fingerprints() -> dict[str, str]:
    src = ir._sources
    return {"driver": driver_fingerprint(), "jobs": job_fingerprint(),
            "cap": src([_capped, cap_seen, play_cap_job]) + ":" + planner_fingerprint(),
            "validity": src([Reducer, reduce_rows, input_problems, load_capped, real_problems, prereg_problems,
                             earlier_pin_problems, run_references, reuse_references, run, evaluate, recompute]),
            "readings": src([verdict, mechanism_cell, build_readings, bf.mechanism_reading, bf.patch_reading,
                             fr.paired_units, fr.guard_check, fr.spill_reading, fr.prize_label]),
            "reported": src([reported_tables, result_skeleton]),
            "v35_driver": bf.driver_fingerprint(), "mechanism": bf.mechanism_fingerprint()}


def registered_prereg_v36() -> dict[str, Any]:
    return {
        "format": PREREG_FORMAT, "change": CHANGE, "task": "3.1 (frozen before any data; task 3.2 runs under it)",
        "diagnostic": DIAGNOSTIC, "question": "design.md D9: is the bar's planner cap (D1.3 + ruling 6), not the "
                                              "mechanism, the cause of EXP-0144's stop?",
        "inputs_sha256": {"EXP-0144 artifacts/run/" + ROWS: EXP0144_ROWS_SHA256,
                          "EXP-0144 artifacts/run/" + READING_FILE: EXP0144_READING_SHA256,
                          "EXP-0143 artifacts/run/" + ROWS: EXP0143_ROWS_SHA256,
                          "EXP-0139 " + SELECTION_FILE: sr.SELECTION_SHA256, "EXP-0139 " + LOCK_FILE: sr.LOCK_SHA256},
        "sample": {"arm": K5, "kept": {str(s): n for s, n in KEPT.items()}, "deciding_size": DECIDING_SIZE,
                   "replicates": {str(s): list(v) for s, v in REPLICATES_AT.items()},
                   "horizons": {str(s): h for s, h in HORIZONS.items()}, "ttl": bf.TTL,
                   "jobs": "EXP-0144's bar jobs (m6_fund_budget_first.read_jobs, arms k5_rf5), both mechanisms, the "
                           "same world-episodes, replicates and draw keys; no seed drawn"},
        "mechanisms": {"values": list(MECHANISMS), "deciding": DECIDING_MECHANISM, "adr": "ADR-0066"},
        "cap": {"off": "eval.baselines.planner_funding_budget -> the whole fund; eval.baselines.fit_investments -> the "
                       "command as planned (per-job swap of the module attributes, restored in a finally)",
                "proof": "every row: bf_cap from the calls counted during the job (off in a reading job, on in a "
                         "capped replay)"},
        "references": {"capped": "EXP-0144's k5_rf5 reading rows of the same mechanism",
                       "rules": "EXP-0143's k5_rf5 rows under cutoff and cutoff_spill",
                       "replays": f"per size the first spend_cutoff world-episode in sha256(salt|key) order, salt "
                                  f"{REF_SALT}, replayed with the cap on, equal to its EXP-0144 row (2 jobs)"},
        "twins": {"worlds_per_size": TWIN_WORLDS, "replicate": TWIN_REPLICATE, "played_first": True,
                  "cut": "as v35 (D3): a twin difference or a recording failure cuts recording; D4.3 / D4.5 dropped"},
        "identities": list(bf.IDENTITIES),
        "reading": {"rule": READING_RULE, "floor_se": fr.FLOOR_SE, "lever_line": fr.LEVER_LINE,
                    "death_share_rise": fr.DEATH_SHARE_RISE, "guards": list(fr.GUARDS),
                    "verdicts": [CAP_IS_CAUSE, CAP_PARTIAL, CAP_NOT_CAUSE], "leads_to": dict(LEADS)},
        "cautions": list(D8),
        "stop": {"estimate_vcpu_h": ESTIMATE_VCPU_H, "stop_billed_vcpu_h": STOP_VCPU_H,
                 "rule": "sizing.md: stop counted from the run's start, enforced by the watchdog"},
        "host": {"arch": list(sr.X86), "engine": "duckdb 1.5.6"},
        "earlier_pins": {"v35": bf.PREREG_V35_SHA256, "v33": fr.PREREG_V33_SHA256, "v29": tr.PREREG_V29_SHA256},
        "code_fingerprints": code_fingerprints(),
    }


def freeze(exp0144: str | Path, exp0143: str | Path, path: Path | None = None) -> str:
    retired_refusal()
    p = input_problems(exp0144, exp0143)
    if p:
        raise ValueError("cannot freeze v36: " + "; ".join(p))
    target = PREREG_V36_PATH if path is None else Path(path)
    target.write_text(json.dumps(registered_prereg_v36(), indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return str(sr._sha(target))


# --- exit marker, CLI ---


def write_exit_marker(out_dir: str | Path, mode: str, code: int, error: str | None = None) -> Path:
    path = Path(out_dir) / f"{mode}.exit"
    path.parent.mkdir(parents=True, exist_ok=True)
    ir._write_atomic(path, json.dumps({"format": EXIT_FORMAT, "mode": mode, "exit_code": int(code), "error": error,
                                       "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                       "unix": time.time(), "host": socket.gethostname(), "pid": os.getpid()},
                                      sort_keys=True) + "\n")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    args = list(sys.argv[1:] if argv is None else argv)
    pre_mode, pre_out = bf._prescan(args)
    marked = pre_mode in ("references", "run", "recompute") and bool(pre_out)
    if marked:
        (Path(str(pre_out)) / f"{pre_mode}.exit").unlink(missing_ok=True)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("freeze", "references", "run", "recompute"), required=True)
    ap.add_argument("--exp0144", help="EXP-0144's artifacts/run directory")
    ap.add_argument("--exp0143", help="EXP-0143's artifacts/run directory")
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=0, help="0 = every usable vCPU (never pinned)")
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dataset")
    ap.add_argument("--upload")
    ap.add_argument("--dataset-dir")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds")
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--replicates")
    ap.add_argument("--mechanisms")
    ap.add_argument("--no-events", action="store_true")
    ap.add_argument("--segment-rows", type=int, default=0)

    def fail(msg: str) -> NoReturn:
        if marked:
            write_exit_marker(str(pre_out), str(pre_mode), INVALID_EXIT, f"argument error: {msg}")
        ap.error(msg)

    try:
        a = ap.parse_args(args)
    except SystemExit:
        if marked:
            write_exit_marker(str(pre_out), str(pre_mode), INVALID_EXIT, "argument error")
        raise
    if a.mode != "freeze" and not a.out_dir:
        fail(f"--mode {a.mode} needs --out-dir")
    if not a.exp0144 or not a.exp0143:
        fail("--exp0144 and --exp0143 are needed")
    try:
        worlds = ir._sizes_arg(a.worlds)
    except ValueError as exc:
        fail(f"--worlds: {exc}")
    mechs = [x for x in a.mechanisms.split(",") if x] if a.mechanisms else None
    if mechs and set(mechs) - set(MECHANISMS):
        fail(f"--mechanisms: unknown {sorted(set(mechs) - set(MECHANISMS))}")
    reps = [int(x) for x in a.replicates.split(",")] if a.replicates else None
    common = dict(worlds=worlds, horizon=a.horizon, episodes=a.episodes, replicates=reps, mechanisms=mechs,
                  events=False if a.no_events else None)
    code, error = ERROR_EXIT, None
    try:
        if a.mode == "freeze":
            if a.dry_run:
                raise ValueError("--mode freeze writes the registered v36; it has no dry run")
            sha = freeze(a.exp0144, a.exp0143)
            print(f"[budget_first_cap] froze {PREREG_V36_PATH.name}: sha256 {sha} (pin it in PREREG_V36_SHA256)")
            code = 0
        elif a.mode == "references":
            code = run_references(a.out_dir, exp0144=a.exp0144, exp0143=a.exp0143, workers=a.workers,
                                  source_commit=a.source_commit, dry_run=a.dry_run, **common)
        elif a.mode == "recompute":
            code = recompute(a.out_dir, exp0144=a.exp0144, exp0143=a.exp0143, dataset_dir=a.dataset_dir)
        else:
            code = run(a.out_dir, exp0144=a.exp0144, exp0143=a.exp0143, workers=a.workers,
                       source_commit=a.source_commit, dry_run=a.dry_run, dataset=a.dataset, upload=a.upload,
                       segment_rows=a.segment_rows, **common)
    except ValueError as exc:
        print(f"[budget_first_cap] refused: {exc}", file=sys.stderr)
        code, error = INVALID_EXIT, f"refused: {exc}"
    except BaseException as exc:  # noqa: BLE001 - the marker must still appear; re-raised below
        error = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
        if a.out_dir and a.mode != "freeze":
            write_exit_marker(a.out_dir, a.mode, ERROR_EXIT if not isinstance(exc, SystemExit) else
                              int(exc.code or 0), error)
        raise
    if a.out_dir and a.mode != "freeze":
        write_exit_marker(a.out_dir, a.mode, code, error)
    return code


if __name__ == "__main__":
    sys.exit(main())
