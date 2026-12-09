"""EXP-0175: the stock-net accept rule at 12 (rebuild ruling 77, item 3): play only, events recorded. Before the students
learn the accept turn from the stock-net rule (EXP-0174's), does the rule cost the 12-producer student anything? `s2`
(EXP-0169 amendment 2's student, the best at 12) plays V at 12 (EXP-0166's 28 world-episodes, `rb_dagger_level.v12_jobs`)
with the rule as its accept turn, against `s2`'s recorded rows on the same world-episodes.

**Arms**, each `s2` through amendment 2's own-state heads with the `acc:exp` decode, on amendment 2's own play path
(`rb_dagger_level_amend.play_labelled`, labels off, exactly as `s2`'s V-12 rows were played), the only change the accept
policy (the path's decode policies wrapped for the job, restored after):
- `own`: unchanged (the default accept turn), the neutrality check, on one world-episode (`OWN_WORLD_EPISODES`); its row
  must equal `s2`'s recorded row (units, death), else the run is `invalid`;
- `stocknet`: the stock-net rule (`eval/stock_net_accept.py`, unchanged; EXP-0174's arm) on all 28; its declines per
  accept turn recorded in the driver table `accept_rule`.

**The reading (pre-stated, ruling 77):** **`accept_at_12`** when `stocknet` is not `short` against `s2`'s recorded rows
by the 3 SE floor (paired per world, `rb_dagger.paired`) in either cell (V calm, the shocked panel) and no `stocknet` play
dies; else **`accept_at_42_only`**: the accept head is taught at 42 only and the question goes back to the director.
Validity (a miss = `invalid`, exit 2): one row per planned play; digests equal to `s2`'s recorded row; the `own` row
equal to `s2`'s; every row's episode in the dataset; the dataset verifies; `accept_rule_by_tier.sql` and
`accept_parallel_by_tier.sql` equal to the rows cell by cell; EXP-0169 amendment 2's dataset verifies against its committed manifest; the shortest play
replayed exact.

**The dataset's `arm` column** reads `s2:acc:exp` for both arms (amendment 1's play path names the episode by the
student and decode); the driver and any query split the arms by episode id (`es_episode_id` in the rows) or by
`episodes.job_key` (the play key, `<arm>:s2:acc:exp|<world>|<episode>`), never by `arm`.

**Reported, never deciding:** per cell the paired units and guards against `s2` (`rb_dagger.paired`); per world-episode
units against `s2`'s and R's; orders delivered in full; the declines by supplier tier (`accept_rule`); the bids per
producer-cycle and the turns with more bids than the accept slots at 12 (bids beyond the slots are declined by the
domain under either arm); the accepted-then-failed bids the rule leaves (`failed_ttl_inputs.sql` on this dataset) against
`s2`'s on EXP-0169 amendment 2's dataset; **the head's parallel stock input** (`eval/stock_net_parallel.py`, the
superviser's settlement of ruling 77's composition question): per supplier tier the share of default-accepted composite
bids on which the per-bid decision from the default-ordered net stock differs from the rule's (above 0.05 in any tier
goes to the superviser before round C is frozen); recorded per accept turn in the driver table `accept_parallel`
(schema version 4) and checked: `accept_parallel_by_tier.sql` equal to the rows cell by cell, else `invalid`.

**Size (DIAGNOSTICS 61):** each play at 1.5 x `s2`'s measured seconds on that world-episode (EXP-0169 amendment 2's
rows) + the recording at 12, a `stocknet` play also x the rule's measured overhead at 42 (`RULE_OVERHEAD`; not measured
at 12); guard = 1.5 x estimate inside `ALLOWANCE` (RB-2, ruling 77's step allowance of 10.0).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import platform
import sys
import time
import traceback
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import rb_accept42_probe as E
from . import rb_teacher_read as tr

DRIVER = "tokenomics.eval.rb_accept12_probe"
FORMAT = "rb-accept12-probe-v1"
REPO = tr.REPO
DATASET = "EXP-0175-accept12"
ARMS = ("own", "stocknet")
OWN_WORLD_EPISODES: tuple[str, ...] = ("rb-v-ws_loaded-12-calm-020|451129306",)
DECODE = "acc:exp"
AMEND2 = "experiments/EXP-0169-rb-dagger-level/artifacts/amend2"
STUDENT = f"{AMEND2}/read/models/s2.pt"
STUDENT_V12 = f"{AMEND2}/read/plays/v12_s2.jsonl"  # s2's recorded V-12 rows: the reference, the neutrality and prices
AMEND2_MANIFEST = f"{AMEND2}/events/manifest.json"
AMEND2_DATASET = Path("/srv/research/event-data/EXP-0169-rb-dagger-level/amend2/events/dataset")  # outside git
PARALLEL_LINE = 0.05  # the superviser's: a tier above it goes back before round C is frozen (reported here)
RULE_OVERHEAD = E.RULE_OVERHEAD
ALLOWANCE = 0.6  # item 3's share of ruling 77's 10.0 (RB-2): estimate about 0.34, guard about 0.51 (the superviser)
SETUP_S = E.SETUP_S
STOP_FACTOR = E.STOP_FACTOR
TYPES = {"ccx13": 2, "ccx23": 4}
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_accept12_v1.json"
PREREG_SHA256 = "f92165af60fe86692e1cd6fe368225cea01e19528ee0b586f647c50aa01753d2"


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _key(x: Mapping[str, Any]) -> str:
    return f"{x['world']}|{int(x['episode'])}"


def jobs(horizon: int = tr.HORIZON) -> list[dict]:
    from ..train import rb_dagger_level as L

    out = []
    for j in L.v12_jobs(None, horizon):
        for arm in ARMS:
            if arm == "own" and _key(j) not in OWN_WORLD_EPISODES:
                continue
            out.append(dict(j) | {"job_id": f"{arm}|{_key(j)}", "arm": arm})
    return out


class MeasuredStockNet:
    """`StockNetAccept` (its rows unchanged, for `accept_rule`) plus, per accept turn, the parallel input's decision
    against the rule's (`stock_net_parallel`), and the env it was last called on (the tiers after the play)."""

    def __init__(self) -> None:
        from .stock_net_accept import StockNetAccept

        self.rule = StockNetAccept()
        self.parallel: list[dict[str, int]] = []
        self.env: Any = None

    @property
    def rows(self) -> list[dict[str, Any]]:
        return self.rule.rows

    def __call__(self, env: Any, agent: str) -> np.ndarray:
        from .stock_net_accept import stock_net_decision
        from .stock_net_parallel import default_composites, parallel_declines

        self.env = env
        pid = env._role[agent][1]
        pa = env.system.producing_agents[pid]
        _d, declined = stock_net_decision(pa)
        par = parallel_declines(pa)
        self.parallel.append({"cycle": int(env.system.cycle_counter), "producer": pid, "composites": default_composites(pa), "rule": len(declined),
                              "parallel": len(par), "differ": len(set(par) ^ set(declined))})
        return self.rule(env, agent)


@contextlib.contextmanager
def _accept_replaced(policy: Any) -> Iterator[None]:
    """Amendment 1's decode policies with `policy` as the accept turn, for one job (the module attribute restored)."""
    from ..train import rb_dagger_level_amend as A

    orig = A.decode_policies

    def wrapped(dec: Any, intent: list) -> Any:
        build = orig(dec, intent)

        def f(*a: Any) -> Any:
            prod, order, _accept = build(*a)
            return prod, order, policy

        return f

    A.decode_policies = wrapped  # type: ignore[assignment]
    try:
        yield
    finally:
        A.decode_policies = orig  # type: ignore[assignment]


def play_job(args: tuple[dict, str, str]) -> dict[str, Any]:
    """One `s2` play on amendment 2's path (labels off), `stocknet` with the rule as the accept turn; the rule's declines
    written to the job's work directory as the driver table `accept_rule`."""
    from ..train import rb_dagger_level_amend as A
    from ..train import rb_dagger_level_amend2 as A2
    from .events import driver_tables, store
    from .fund_trace import producer_roles

    job, out, models = args
    arm = job["arm"]
    rule = MeasuredStockNet() if arm == "stocknet" else None
    with A2.own_state_heads(), (_accept_replaced(rule) if rule is not None else contextlib.nullcontext()):
        A.DATASET = DATASET  # inside: `own_state_heads` sets amendment 2's name on entry and restores on exit
        row = A.play_labelled((job, models, DECODE, out, arm, False))
    by_tier: dict[str, dict[str, int]] = {}
    parallel: dict[str, dict[str, int]] = {}
    bids = {"turns": 0, "max": 0, "over_slots": 0}
    if rule is not None:
        from ..env.producer_turns import accept_slots

        roles = {str(k): v for k, v in producer_roles(rule.env.system).items()}
        k_bid = accept_slots(rule.env.spec_)[0]
        for x in rule.rows:
            t = by_tier.setdefault(roles.get(x["producer"], "unknown"),
                                   {"default_accepted": 0, "declined": 0, "declined_units": 0})
            for k in t:
                t[k] += int(x[k])
            bids["turns"] += 1
            bids["max"] = max(bids["max"], int(x["bids"]))
            bids["over_slots"] += int(x["bids"]) > k_bid
        bids["slots"] = int(k_bid)
        for x in rule.parallel:
            t = parallel.setdefault(roles.get(x["producer"], "unknown"),
                                    {"composites": 0, "rule": 0, "parallel": 0, "differ": 0})
            for k in t:
                t[k] += int(x[k])
        if rule.rows:
            w = store.SegmentWriter(Path(row["es_work"]))
            driver_tables.write(w, int(row["es_episode_id"]), {
                "accept_rule": [dict(x, seq=i) for i, x in enumerate(rule.rows)],
                "accept_parallel": [dict(x, seq=i) for i, x in enumerate(rule.parallel)]})
            w.close()
    return dict(row) | {"job_id": job["job_id"], "arm": arm, "declines_by_tier": by_tier,
                        "parallel_by_tier": parallel, "bids": bids}


# --- the reading ---


def _s2_rows() -> dict[str, dict[str, Any]]:
    return {_key(r): r for r in tr._read(REPO / STUDENT_V12)}


def parallel_reading(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    tiers: dict[str, dict[str, int]] = {}
    for r in rows:
        for t, v in (r.get("parallel_by_tier") or {}).items():
            c = tiers.setdefault(t, {"composites": 0, "rule": 0, "parallel": 0, "differ": 0})
            for k in c:
                c[k] += int(v[k])
    share = {t: (v["differ"] / v["composites"] if v["composites"] else None) for t, v in tiers.items()}
    above = sorted(t for t, s in share.items() if s is not None and s > PARALLEL_LINE)
    return {"by_tier": tiers, "differ_share": share, "line": PARALLEL_LINE, "above_line": above}


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], dry: bool = False,
            s2: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    from ..train import rb_dagger_42 as DM
    from ..train import rb_dagger_level as L

    s2 = s2 if s2 is not None else _s2_rows()
    by_id = {r["job_id"]: r for r in rows}
    invalid = [f"{j['job_id']}: no row" for j in plan if j["job_id"] not in by_id]
    for r in rows:
        ref = s2.get(_key(r))
        if not dry and (ref is None or (ref["demand_digest"], ref["shock_digest"]) !=
                        (r["demand_digest"], r["shock_digest"])):
            invalid.append(f"{r['job_id']}: digests differ from s2's recorded row (or none)")
        if not dry and r["arm"] == "own" and (ref is None or (float(ref["units"]), bool(ref["dead"])) !=
                                              (float(r["units"]), bool(r["dead"]))):
            invalid.append(f"{r['job_id']}: own differs from s2's recorded row")
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid}
    if invalid:
        return doc
    sn = {_key(r): r for r in rows if r["arm"] == "stocknet"}
    ref = {k: v for k, v in s2.items() if k in sn}
    v12 = DM.v12_reading(sn, ref)
    deaths = sorted(k for k, r in sn.items() if r["dead"])
    R = L.r_rows(L.references()["members"]) if not dry else {}
    per = {k: {"units": r["units"], "of_s2": r["units"] / ref[k]["units"] if ref[k]["units"] else None,
               "of_R": r["units"] / R[k]["units"] if k in R and R[k]["units"] else None, "dead": bool(r["dead"]),
               "full_share": float(r["gate_row"]["orders_full"]) / max(1.0, float(r["gate_row"]["orders_placed"])),
               "s2_full_share": float(ref[k]["gate_row"]["orders_full"]) /
               max(1.0, float(ref[k]["gate_row"]["orders_placed"])),
               "declines_by_tier": r.get("declines_by_tier"), "bids": r.get("bids")} for k, r in sorted(sn.items())}
    ok = v12["reading"] == "no_regression" and not deaths
    return doc | {"reading": "accept_at_12" if ok else "accept_at_42_only",
                  "deciding": {"cells": v12["cells"], "short_cells": v12["short_cells"], "deaths": deaths,
                               "floor": "3 SE over worlds, paired (rb_dagger.paired)"},
                  "per_world_episode": per, "parallel_input": parallel_reading(list(sn.values())),
                  "bids": {"max": max((int((r.get("bids") or {}).get("max", 0)) for r in sn.values()), default=0),
                           "turns_over_slots": sum(int((r.get("bids") or {}).get("over_slots", 0))
                                                   for r in sn.values()),
                           "turns": sum(int((r.get("bids") or {}).get("turns", 0)) for r in sn.values())},
                  "note": "play only; the stock-net rule a diagnostic and the accept head's teacher, never in a "
                          "student (ruling 77)"}


def _arm_of(rows: Sequence[Mapping[str, Any]]) -> dict[int, str]:
    """This run's arm per episode id: amendment 1's play path names both arms' episodes `s2:acc:exp` in the dataset."""
    return {int(r["es_episode_id"]): str(r["arm"]) for r in rows}


def declines_check(con: Any, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """`accept_rule_by_tier.sql` against each `stocknet` row's `declines_by_tier`, cell by cell, keyed by episode id;
    an `own` episode holds no `accept_rule` row."""
    arm = _arm_of(rows)
    q = E._query(con, "accept_rule_by_tier.sql")
    out = [f"accept_rule on an {arm.get(int(r['episode_id']))} episode {r['episode_id']}" for r in q
           if arm.get(int(r["episode_id"])) != "stocknet"]
    by_q = {(int(r["episode_id"]), r["tier"]): r for r in q if arm.get(int(r["episode_id"])) == "stocknet"}
    by_py = {(int(r["es_episode_id"]), t): v for r in rows if r["arm"] == "stocknet"
             for t, v in (r["declines_by_tier"] or {}).items()}
    out += [f"accept_rule {k}: in the rows only" for k in sorted(set(by_py) - set(by_q))] + \
        [f"accept_rule {k}: in the dataset only" for k in sorted(set(by_q) - set(by_py))]
    for k in sorted(set(by_q) & set(by_py)):
        for c in ("default_accepted", "declined", "declined_units"):
            if int(by_q[k][c]) != int(by_py[k][c]):
                out.append(f"accept_rule {k} {c}: query {by_q[k][c]} != row {by_py[k][c]}")
    return out


def parallel_check(con: Any, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """`accept_parallel_by_tier.sql` against each `stocknet` row's `parallel_by_tier`, cell by cell, keyed by episode
    id (the reported shares are the rows'; this makes them the dataset's)."""
    arm = _arm_of(rows)
    q = E._query(con, "accept_parallel_by_tier.sql")
    out = [f"accept_parallel on an {arm.get(int(r['episode_id']))} episode {r['episode_id']}" for r in q
           if arm.get(int(r["episode_id"])) != "stocknet"]
    by_q = {(int(r["episode_id"]), r["tier"]): r for r in q if arm.get(int(r["episode_id"])) == "stocknet"}
    by_py = {(int(r["es_episode_id"]), t): v for r in rows if r["arm"] == "stocknet"
             for t, v in (r["parallel_by_tier"] or {}).items()}
    out += [f"accept_parallel {k}: in the rows only" for k in sorted(set(by_py) - set(by_q))] + \
        [f"accept_parallel {k}: in the dataset only" for k in sorted(set(by_q) - set(by_py))]
    for k in sorted(set(by_q) & set(by_py)):
        for c in ("composites", "rule", "parallel", "differ"):
            if int(by_q[k][c]) != int(by_py[k][c]):
                out.append(f"accept_parallel {k} {c}: query {by_q[k][c]} != row {by_py[k][c]}")
    return out


def failed_ttl(con: Any, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """`failed_ttl_inputs.sql` summed per this run's arm (by episode id), supplier tier and class."""
    arm = _arm_of(rows)
    out: dict[str, Any] = {}
    for r in E._query(con, "failed_ttl_inputs.sql"):
        a = arm.get(int(r["episode_id"]))
        if a is None:
            continue
        c = out.setdefault(a, {}).setdefault(f"{r['supplier_tier']}|{r['order_kind']}", {})
        x = c.setdefault(r["class"], {"bids": 0, "units": 0, "held_all": 0})
        for k in x:
            x[k] += int(r[k] or 0)
    return out


def amend2_failed_ttl(dataset: Path, keys: set[str]) -> tuple[dict[str, Any], list[str]]:
    """`s2`'s accepted-then-failed bids on V-12, from amendment 2's dataset after verifying it against its committed
    manifest (a miss is returned and makes the run `invalid`)."""
    from .events import store

    if not dataset.exists():
        return {}, [f"amendment 2's dataset is missing: {dataset}"]
    con = store.connect()
    con.execute("SET threads = 1; SET memory_limit = '1GB'")
    problems = [f"amendment 2 dataset: {x}" for x in store.verify(con, dataset, json.loads(
        (REPO / AMEND2_MANIFEST).read_text()))]
    if problems:
        return {}, problems
    store.attach_views(con, str(dataset))
    return E.failed_ttl(con, keys, f"s2:{DECODE}"), []


# --- size ---


def price(job: Mapping[str, Any], s2: Mapping[str, Mapping[str, Any]] | None = None) -> float:
    """`s2`'s measured seconds on the world-episode (amendment 2's V-12 row) + the recording at 12."""
    from ..train import rb_dagger_level as L

    s2 = s2 if s2 is not None else _s2_rows()
    if _key(job) not in s2:
        raise ValueError(f"no measured seconds for {_key(job)}")
    return float(s2[_key(job)]["seconds"]) + L.RECORD_S


def size_plan(js: Sequence[Mapping[str, Any]], type_: str = "ccx13") -> dict[str, Any]:
    w = TYPES[type_]
    s2 = _s2_rows()
    cs = [STOP_FACTOR * price(j, s2) * (RULE_OVERHEAD if j["arm"] == "stocknet" else 1.0) for j in js]
    work = max(sum(cs) / w, max(cs)) + 60.0
    est = (work + SETUP_S) * w / 3600
    guard = STOP_FACTOR * est
    return {"run": guard <= ALLOWANCE, "type": type_, "workers": w, "plays": len(cs), "cpu_s": round(sum(cs), 1),
            "longest_s": round(max(cs), 1), "work_s": round(work, 1), "estimate_vcpu_h": round(est, 3),
            "guard_vcpu_h": round(guard, 3), "stop_s": int(STOP_FACTOR * work), "allowance": ALLOWANCE,
            "priced_on": STUDENT_V12,
            "rule": "DIAGNOSTICS 61: each play at 1.5 x its measured seconds + the recording; guard = 1.5 x estimate"}


# --- run ---


def run(out: Path, js: Sequence[dict], workers: int, source_commit: str, dry: bool, models: str,
        amend2_dataset: Path = AMEND2_DATASET) -> int:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from .events import driver_tables, replay, store
    from .events import rb_record as rr

    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({"ids": [j["job_id"] for j in js], "horizon": int(js[0]["horizon"])})
                                   + "\n")
    rows_path = out / "rows.jsonl"
    done = {r["job_id"] for r in tr._read(rows_path)}
    s2 = _s2_rows()
    todo = sorted([j for j in js if j["job_id"] not in done], key=lambda j: -price(j, s2))
    ev = out / "events"
    ev.mkdir(parents=True, exist_ok=True)
    if workers <= 1:
        for j in todo:
            tr._append_row(rows_path, play_job((j, str(ev), models)))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            for f in as_completed([ex.submit(play_job, (j, str(ev), models)) for j in todo]):
                tr._append_row(rows_path, f.result())
    rows = tr._read(rows_path)
    segs = rr.Segments(ev, DATASET)
    pend = [(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows if Path(r["es_work"]).exists()]
    if pend:
        segs.close(pend)
    man = segs.finish(source_commit)
    con = store.connect()
    problems = [f"dataset: {x}" for x in store.verify(con, ev / "dataset", man)]
    store.attach_views(con, str(ev / "dataset"))
    have = {int(x[0]) for x in con.execute("SELECT episode_id FROM episodes").fetchall()}
    problems += [f"{r['job_id']}: episode not in the dataset" for r in rows if int(r["es_episode_id"]) not in have]
    short = min(rows, key=lambda r: float(r.get("seconds") or 0.0))
    eid = int(short["es_episode_id"])
    tables = replay.load_tables(con, eid)
    replayed, row = replay.replay_episode(tables)
    bad = replay.compare_rows({t: store.read_table(con, t, eid) for t in replay.ev.TABLES}, replayed)
    diff = replay.compare_episode_row(tables["episodes"][0]["row"], row)
    if bad or diff:
        problems.append(f"the replay of {short['job_id']} differs")
    driver_tables.attach_views(con, str(ev / "dataset"))
    problems += declines_check(con, rows) + parallel_check(con, rows)
    keys = {_key(j) for j in js}
    ft_s2, p2 = amend2_failed_ttl(amend2_dataset, keys)
    problems += p2
    doc = reading(rows, js, dry)
    doc["failed_ttl"] = {"this_run": failed_ttl(con, rows), "s2_amend2": ft_s2,
                         "query": "eval/events/analyses/failed_ttl_inputs.sql"}
    doc["declines_query"] = "eval/events/analyses/accept_rule_by_tier.sql (checked equal to the rows)"
    doc["parallel_query"] = "eval/events/analyses/accept_parallel_by_tier.sql (checked equal to the rows)"
    if problems:
        doc |= {"status": "invalid", "invalid": list(doc.get("invalid") or []) + problems}
    doc |= {"dry_run": dry, "source_commit": source_commit,
            "events": {"manifest_sha256": store.manifest_sha256(man), "verify": "MATCH" if not problems else problems,
                       "replay": {"job_id": short["job_id"], "exact": not bad and not diff}}}
    (out / "reading.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    return 0 if doc["status"] == "valid" else 2


def recompute(out: Path) -> int:
    old = json.loads((out / "reading.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    js = [j for j in jobs(int(plan["horizon"])) if j["job_id"] in set(plan["ids"])]
    new = reading(tr._read(out / "rows.jsonl"), js, bool(old.get("dry_run")))
    keys = ("reading", "deciding", "per_world_episode", "parallel_input", "bids")
    diff = [k for k in keys if json.dumps(new.get(k), sort_keys=True, default=str) !=
            json.dumps(old.get(k), sort_keys=True, default=str)]
    print("MATCH" if not diff else f"MISMATCH {diff}")
    return 0 if not diff else 2


# --- pre-registration ---


def document() -> dict[str, Any]:
    from ..train import rb_dagger_level_amend2 as A2
    from . import stock_net_accept, stock_net_parallel

    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    return json.loads(json.dumps({
        "format": "rb-prereg-accept12-v1", "driver": DRIVER, "ruling": "rebuild ruling 77, item 3 (the director)",
        "method": __doc__, "arms": list(ARMS), "own_world_episodes": list(OWN_WORLD_EPISODES), "decode": DECODE,
        "dataset": DATASET, "allowance_vcpu_h": ALLOWANCE, "parallel_line": PARALLEL_LINE,
        "inputs": {p: _sha(REPO / p) for p in (STUDENT, STUDENT_V12, AMEND2_MANIFEST)},
        "pins": {"rb_dagger_level_amend2": A2.PREREG_SHA256, "rb_accept42_probe": E.PREREG_SHA256},
        "module_sha256": {"stock_net_accept": _sha(Path(stock_net_accept.__file__)),
                          "stock_net_parallel": _sha(Path(stock_net_parallel.__file__)),
                          "rb_accept42_probe": _sha(Path(E.__file__)),
                          "driver_schema_v4": _sha(Path(stock_net_accept.__file__).parent / "events" /
                                                   "driver_schema_v4.sql"),
                          "accept_parallel_by_tier": _sha(Path(stock_net_accept.__file__).parent / "events" /
                                                          "analyses" / "accept_parallel_by_tier.sql")},
        "x86": True, "source_sha256": hashlib.sha256(body.encode()).hexdigest()}))


def prereg_problems() -> list[str]:
    if not PREREG_SHA256 or not PREREG.exists():
        return [f"{PREREG.name} is not pinned"]
    raw = PREREG.read_bytes()
    out = [] if hashlib.sha256(raw).hexdigest() == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(raw), document()
    return out + [f"{PREREG.name}: {k} differs" for k in sorted(set(doc) | set(want)) if doc.get(k) != want.get(k)]


def freeze() -> str:
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx13", choices=tuple(TYPES))
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--models", default=str(REPO / STUDENT), help="the student (dry runs may name another)")
    ap.add_argument("--amend2-dataset", default=str(AMEND2_DATASET), help="amendment 2's dataset (outside git)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=tr.HORIZON)
    ap.add_argument("--plays", type=int, help="dry run: the first n plays")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        print("[accept12] refused: --out-dir is required", file=sys.stderr)
        return 2
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stale = out / f"{a.mode}.exit"
    if stale.exists():
        stale.unlink()

    def exit_(code: int, err: str = "") -> int:
        tmp = out / f"{a.mode}.exit.tmp"
        tmp.write_text(json.dumps({"format": FORMAT + "-exit", "exit_code": code, "error": err, "host": platform.node(),
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        tmp.replace(out / f"{a.mode}.exit")
        return code

    try:
        if a.mode == "recompute":
            return exit_(recompute(out))
        js = jobs(a.horizon)
        js = js[:a.plays] if a.plays else js
        if not a.dry_run:
            problems = prereg_problems() + E.prereg_problems()
            if a.plays is not None or a.horizon != tr.HORIZON or Path(a.models) != REPO / STUDENT:
                problems.append("a filter or another student needs --dry-run")
            if a.mode == "run" and len(a.source_commit) != 40:
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                raise ValueError("; ".join(problems))
        if a.mode == "size":
            plan = size_plan(js, a.type) | {"prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run}
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            return exit_(0 if plan["run"] else 3)
        sizes = json.loads((out / "sizes.json").read_text()) if (out / "sizes.json").exists() else {}
        if not a.dry_run and (sizes.get("prereg_sha256") != PREREG_SHA256 or not sizes.get("run")):
            raise ValueError("no real sizes.json under the pinned pre-registration that says run")
        return exit_(run(out, js, a.workers, a.source_commit, a.dry_run, a.models, Path(a.amend2_dataset)))
    except ValueError as exc:
        print(f"[accept12] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
