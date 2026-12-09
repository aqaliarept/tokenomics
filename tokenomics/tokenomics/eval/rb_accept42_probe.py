"""EXP-0174: the accept arm at 42 (rebuild ruling 75, step 2): play only, events recorded. Does the best student at 42,
`s3` reach R at 42 producers when its suppliers stop accepting composite orders they hold no inputs for?

**Arms** on EXP-0170's nine 42-producer world-episodes (`rb_transfer42_read.jobs`: the same jobs, world rules and accept
slots), each playing `s3` (EXP-0172's student; ruling 76: round B's `s4` did not pass its gate) through amendment 2's
own-state heads with the `acc:exp` decode:
- `own`: unchanged (the default accept turn), the neutrality check, on one world-episode (`OWN_WORLD_EPISODES`); its row
  must equal EXP-0172's recorded V-42 row of `s3` (units, death), else the run is `invalid`;
- `stocknet`: the accept turn as the default decision except that a composite bid the default accepts is declined when
  its input need exceeds the supplier's stock net of the inputs promised to its carried reservations, its pending claims
  and the bids it accepted before it this turn (`eval/stock_net_accept.py`); priorities, routing, buying and investment
  as `s3` decides them. Conservative by rule, in three ways: a claim still waiting for inputs nets its full need; a
  reservation that fails at its lifetime this cycle is still netted (the default's `_new_work_budget` releases its
  capacity); capacity a decline frees is not offered to bids the default rejected (the rule only turns accepts into
  declines). Netting the pending claims and the bids accepted earlier this turn extends the ruling's "held
  reservations". A diagnostic rule: it enters no student. Each producer-cycle's declines are recorded in the
  driver table `accept_rule`.

**The reading (pre-stated):** **`acceptance`** when `stocknet` reaches at least `LINE` (0.95) of R's units on at least
`MIN_WORLD_EPISODES` (7) of the 9 world-episodes (R = EXP-0166's best member per world-episode, as EXP-0170 / 0171),
else **`not_acceptance`**. What follows (ruling 75, as the director ruled on the answers): `acceptance` -> the next
build is a stock-aware variant of the labeller's off-plan acceptance, read on V-12 against the labeller's recorded rows,
with the off-plan share recorded in that round's driver (the director's follow-on tranche); `not_acceptance` -> nothing
more is built and the arm's tables go to the director. Validity (a miss = `invalid`, exit 2): one row per planned play,
the `own` row equal to EXP-0172's, digests equal to the present teacher's row (EXP-0166), every row's episode in the
dataset, the dataset verifies, the shortest play replayed exact.

**Reported, never deciding:** per world-episode units against R, `s3` own (EXP-0172), the labeller and the base stack
(EXP-0170); orders delivered in full (the episode statistics' `orders_full` / `orders_placed`, partial delivery's
counts); deaths; the declines by supplier tier (`accept_rule`: bids declined by the rule
and their units, against the default's accepted bids; query `accept_rule_by_tier.sql`); the accepted-then-failed bids
the rule leaves, against `s3`'s (EXP-0172) through `failed_ttl_inputs.sql` on this dataset and on EXP-0172's (verified
against its committed manifest first; a miss = `invalid`). The declines by tier are checked: `accept_rule_by_tier.sql`
on the run's dataset equals every row's `declines_by_tier` cell by cell, else `invalid`.

**Size (DIAGNOSTICS 61):** each play at 1.5 x `s3`'s measured seconds on that world-episode in EXP-0172 + the recording
at 42, a `stocknet` play also x the rule's measured overhead (`RULE_OVERHEAD`); guard = 1.5 x estimate inside
`ALLOWANCE`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import rb_receipts_v_read as rv
from . import rb_teacher_read as tr
from . import rb_transfer42_read as T

DRIVER = "tokenomics.eval.rb_accept42_probe"
FORMAT = "rb-accept42-probe-v1"
REPO = tr.REPO
DATASET = "EXP-0174-accept42"
ARMS = ("own", "stocknet")
OWN_WORLD_EPISODES: tuple[str, ...] = ("rb-v-ws_loaded-42-calm-004|1654544087",)
LINE = 0.95
MIN_WORLD_EPISODES = 7
DECODE = "acc:exp"
EXP0172 = "experiments/EXP-0172-rb-dagger42/artifacts/resume/read"
STUDENT = f"{EXP0172}/models/s3.pt"  # ruling 76: s3 (round B's s4 did not pass its gate)
STUDENT_V42 = f"{EXP0172}/v42_rows.jsonl"  # s3's recorded V-42 rows: the neutrality reference and the prices
EXP0172_MANIFEST = "experiments/EXP-0172-rb-dagger42/artifacts/resume/events/manifest.json"
EXP0172_DATASET = Path("/srv/research/event-data/EXP-0172-rb-dagger42/resume/read/events/dataset")  # outside git
EXP0170_ROWS = T.EXP0170_ROWS if hasattr(T, "EXP0170_ROWS") else \
    "experiments/EXP-0170-rb-transfer42/artifacts/run/read/rows.jsonl"
RULE_OVERHEAD = 9.8 / 9.1  # the stock-net rule's measured cost: a 42-producer play at horizon 15, stocknet / own
ALLOWANCE = 1.4  # rebuild ruling 75 (step 2: estimate 0.9, guard 1.4); booked to stage 5 (the superviser)
SETUP_S = T.SETUP_S
STOP_FACTOR = T.STOP_FACTOR
TYPES = T.TYPES
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_accept42_v1.json"
PREREG_SHA256 = "b1ee3b0962311a23feb76a3b7b0a7e77d16a9e437a10342ef92cf1d56eb6804f"


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jobs(horizon: int = tr.HORIZON) -> list[dict]:
    out = []
    for j in T.jobs(horizon):
        if j["stack"] != "s2":  # the nine world-episodes once
            continue
        k = rv._key(j)
        for arm in ARMS:
            if arm == "own" and k not in OWN_WORLD_EPISODES:
                continue
            out.append(j | {"job_id": f"{arm}|{k}", "arm": arm, "stack": arm, "kind": "accept42"})
    return out


def play_job(args: tuple[dict, str, str]) -> dict[str, Any]:
    """One `s3` play under amendment 2's own-state heads and `acc:exp`, recorded with its intent; `stocknet` replaces
    the default accept turn by the stock-net rule and records its declines (`accept_rule`)."""
    import torch

    from ..env.producer_turns import default_accept_policy, default_fund_policy
    from ..train import rb_dagger_level as L
    from ..train import rb_dagger_level_amend as A
    from ..train import rb_dagger_level_amend2 as A2
    from ..train import rb_student as st
    from . import rb_teacher_grid as gr
    from .events import rb_record as rr
    from .events import record as erec
    from .fund_trace import producer_roles
    from .runner import run_episode
    from .stock_net_accept import StockNetAccept

    job, out, models = args
    arm = job["arm"]
    torch.set_num_threads(1)
    envs: list[Any] = []
    intent: list[dict[str, Any]] = []
    rule = StockNetAccept()
    with A2.own_state_heads(), rr.recorded(envs):
        env = L.env_for(job)
        sp, so = A2.load_level(models)
        edge, clip = st.EdgeCount(), st.ClipCount()
        prod, order, _accept = A.decode_policies(A.ToggleDecode(DECODE), intent)(sp, so, edge, clip)
        seq = [0]

        def p(e: Any, agent: str) -> Any:
            a_ = prod(e, agent)
            intent[-1]["seq"] = seq[0]
            seq[0] += 1
            return a_

        probe, capacity = tr.Probe(), gr.CapacityProbe()
        capacity.attach(env)
        t0 = time.perf_counter()
        run_episode(env, probe.producing(p), probe.ordering(order), seed=int(job["episode"]), action_seed=None,
                    fund_policy=default_fund_policy, accept_policy=rule if arm == "stocknet" else default_accept_policy)
        stats = env.episode_stats
        u = stats["consumer_fulfilled_units"]
        row = tr._row(job | {"job_id": job["job_id"], "kind": "accept42", "arm": arm, "family": job.get("family")},
                      stats, float(sum(u.values()) if isinstance(u, dict) else u), time.perf_counter() - t0, probe,
                      capacity)
        roles = {str(k): v for k, v in producer_roles(env.system).items()}
    by_tier: dict[str, dict[str, int]] = {}
    for x in rule.rows:
        t = by_tier.setdefault(roles.get(x["producer"], "unknown"), {"default_accepted": 0, "declined": 0,
                                                                       "declined_units": 0})
        for k in t:
            t[k] += int(x[k])
    eid = erec.episode_id(DATASET, job["job_id"])
    work = Path(out) / "event_work" / str(eid)
    accept_rows = [dict(x, seq=i) for i, x in enumerate(rule.rows)]
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=DATASET, job_key=job["job_id"], arm=arm, world=job["world"],
                                          world_seed=int(job["entry"]["world_seed"]), seed=int(job["episode"]),
                                          horizon=int(job["horizon"]), seconds=float(row.get("seconds") or 0.0)),
                 {"decision_intent": intent} | ({"accept_rule": accept_rows} if accept_rows else {}))
    return dict(row) | {"job_id": job["job_id"], "arm": arm, "declines_by_tier": by_tier,
                        "es_episode_id": str(eid), "es_work": str(work)}


# --- the events (the events-first rule) ---


def _query(con: Any, name: str) -> list[dict[str, Any]]:
    from .events import store

    sql = (Path(store.__file__).parent / "analyses" / name).read_text().rstrip().rstrip(";")
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def declines_check(con: Any, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """`accept_rule_by_tier.sql` on the run's dataset against each `stocknet` row's `declines_by_tier`, cell by cell
    (the same tier rule: the highest recipe level a producer declares)."""
    by_q = {(f"{r['world']}|{int(r['episode'])}", r["tier"]): r for r in _query(con, "accept_rule_by_tier.sql")
            if r["arm"] == "stocknet"}
    by_py = {(rv._key(r), t): v for r in rows if r["arm"] == "stocknet"
             for t, v in (r["declines_by_tier"] or {}).items()}
    out = [f"accept_rule {k}: in the rows only" for k in sorted(set(by_py) - set(by_q))] + \
        [f"accept_rule {k}: in the dataset only" for k in sorted(set(by_q) - set(by_py))]
    for k in sorted(set(by_q) & set(by_py)):
        for c in ("default_accepted", "declined", "declined_units"):
            if int(by_q[k][c]) != int(by_py[k][c]):
                out.append(f"accept_rule {k} {c}: query {by_q[k][c]} != row {by_py[k][c]}")
    return out


def failed_ttl(con: Any, keys: set[str], arm: str | None = None) -> dict[str, Any]:
    """`failed_ttl_inputs.sql` summed per arm, supplier tier and class over the world-episodes `keys`."""
    out: dict[str, Any] = {}
    for r in _query(con, "failed_ttl_inputs.sql"):
        if f"{r['world']}|{int(r['episode'])}" not in keys or (arm is not None and r["arm"] != arm):
            continue
        c = out.setdefault(r["arm"], {}).setdefault(f"{r['supplier_tier']}|{r['order_kind']}", {})
        x = c.setdefault(r["class"], {"bids": 0, "units": 0, "held_all": 0})
        for k in x:
            x[k] += int(r[k] or 0)
    return out


def exp0172_failed_ttl(dataset: Path, keys: set[str]) -> tuple[dict[str, Any], list[str]]:
    """`s3`'s accepted-then-failed bids on the same world-episodes, from EXP-0172's dataset after verifying it against
    its committed manifest (a miss is returned and makes the run `invalid`)."""
    from .events import store

    if not dataset.exists():
        return {}, [f"EXP-0172's dataset is missing: {dataset}"]
    con = store.connect()
    con.execute("SET threads = 1; SET memory_limit = '1GB'")
    problems = [f"EXP-0172 dataset: {x}" for x in store.verify(con, dataset, json.loads(
        (REPO / EXP0172_MANIFEST).read_text()))]
    if problems:
        return {}, problems
    store.attach_views(con, str(dataset))
    return failed_ttl(con, keys, "s3:acc:exp"), []


# --- the reading ---


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], dry: bool = False,
            own_ref: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    refs = T.references()
    own_ref = own_ref if own_ref is not None else {rv._key(r): r for r in tr._read(REPO / STUDENT_V42)
                                                   if r.get("models", "s3") == "s3"}
    by_id = {r["job_id"]: r for r in rows}
    invalid = [f"{j['job_id']}: no row" for j in plan if j["job_id"] not in by_id]
    for r in rows:
        if not dry:
            ref = refs["present"].get(rv._key(r))
            if ref is None or (ref["demand_digest"], ref["shock_digest"]) != (r["demand_digest"], r["shock_digest"]):
                invalid.append(f"{r['job_id']}: digests differ from the present teacher's row (or none)")
            if r["arm"] == "own":
                e = own_ref.get(rv._key(r))
                if e is None or (float(e["units"]), bool(e["dead"])) != (float(r["units"]), bool(r["dead"])):
                    invalid.append(f"{r['job_id']}: own differs from EXP-0172's s3 row")
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid}
    if invalid:
        return doc
    base70 = {rv._key(r): r for r in tr._read(REPO / EXP0170_ROWS) if r["stack"] == "base"}
    per: dict[str, Any] = {}
    for r in rows:
        k = rv._key(r)
        R, lab, own = refs["R"][k], refs["labeller"].get(k), own_ref.get(k)
        g = r["gate_row"]
        per.setdefault(k, {})[r["arm"]] = {
            "units": r["units"], "of_R": r["units"] / R["units"], "dead": bool(r["dead"]),
            "of_s3_own": r["units"] / own["units"] if own else None,
            "of_labeller": r["units"] / lab["units"] if lab else None,
            "of_base": r["units"] / base70[k]["units"] if k in base70 else None,
            "full_share": float(g["orders_full"]) / max(1.0, float(g["orders_placed"])),
            "declines_by_tier": r.get("declines_by_tier")}
    xs = [v["stocknet"]["of_R"] for v in per.values() if "stocknet" in v]
    n_at = sum(x >= LINE for x in xs)
    return doc | {"reading": "acceptance" if n_at >= MIN_WORLD_EPISODES and len(xs) == 9 else "not_acceptance",
                  "deciding": {"line": LINE, "at_line": n_at, "of": len(xs), "needed": MIN_WORLD_EPISODES,
                               "of_R": sorted(round(x, 3) for x in xs)},
                  "deaths": sorted(k for k, v in per.items() if v.get("stocknet", {}).get("dead")),
                  "per_world_episode": per,
                  "note": "play only; the stock-net rule a diagnostic, never a candidate policy (ruling 75)"}


# --- size ---


def price(job: Mapping[str, Any]) -> float:
    """`s3`'s measured seconds on the world-episode (EXP-0172) + the recording at 42."""
    ref = {rv._key(r): r for r in tr._read(REPO / STUDENT_V42) if r.get("models", "s3") == "s3"}
    if rv._key(job) not in ref:
        raise ValueError(f"no measured seconds for {rv._key(job)}")
    return float(ref[rv._key(job)]["seconds"]) + T.RECORD_42_S


def size_plan(js: Sequence[Mapping[str, Any]], type_: str = "ccx23") -> dict[str, Any]:
    w = TYPES[type_]
    cs = [STOP_FACTOR * price(j) * (RULE_OVERHEAD if j["arm"] == "stocknet" else 1.0) for j in js]
    work = max(sum(cs) / w, max(cs)) + 60.0
    est = (work + SETUP_S) * w / 3600
    guard = STOP_FACTOR * est
    return {"run": guard <= ALLOWANCE, "type": type_, "workers": w, "plays": len(cs), "cpu_s": round(sum(cs), 1),
            "longest_s": round(max(cs), 1), "work_s": round(work, 1), "estimate_vcpu_h": round(est, 3),
            "guard_vcpu_h": round(guard, 3), "stop_s": int(STOP_FACTOR * work), "allowance": ALLOWANCE,
            "priced_on": STUDENT_V42,
            "rule": "DIAGNOSTICS 61: each play at 1.5 x its measured seconds + the recording; guard = 1.5 x estimate"}


# --- run ---


def run(out: Path, js: Sequence[dict], workers: int, source_commit: str, dry: bool, models: str,
        exp0172_dataset: Path = EXP0172_DATASET) -> int:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from .events import rb_record as rr
    from .events import replay, store

    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({"ids": [j["job_id"] for j in js], "horizon": int(js[0]["horizon"])})
                                   + "\n")
    rows_path = out / "rows.jsonl"
    done = {r["job_id"] for r in tr._read(rows_path)}
    todo = sorted([j for j in js if j["job_id"] not in done], key=lambda j: -price(j))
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
    from .events import driver_tables

    driver_tables.attach_views(con, str(ev / "dataset"))
    problems += declines_check(con, rows)
    keys = {rv._key(j) for j in js}
    ft_s3, p3 = exp0172_failed_ttl(exp0172_dataset, keys)
    problems += p3
    doc = reading(rows, js, dry)
    doc["failed_ttl"] = {"this_run": failed_ttl(con, keys), "s3_exp0172": ft_s3,
                         "query": "eval/events/analyses/failed_ttl_inputs.sql"}
    doc["declines_query"] = "eval/events/analyses/accept_rule_by_tier.sql (checked equal to the rows)"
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
    keys = ("reading", "deciding", "per_world_episode", "deaths")
    diff = [k for k in keys if json.dumps(new.get(k), sort_keys=True, default=str) !=
            json.dumps(old.get(k), sort_keys=True, default=str)]
    print("MATCH" if not diff else f"MISMATCH {diff}")
    return 0 if not diff else 2


# --- pre-registration ---


def document() -> dict[str, Any]:
    from ..train import rb_dagger_42 as Dm
    from ..train import rb_dagger_level_amend2 as A2
    from . import stock_net_accept

    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    return json.loads(json.dumps({
        "format": "rb-prereg-accept42-v1", "driver": DRIVER,
        "ruling": "rebuild rulings 75 (step 2) and 76 (s3; the director)",
        "method": __doc__, "arms": list(ARMS), "own_world_episodes": list(OWN_WORLD_EPISODES), "line": LINE,
        "min_world_episodes": MIN_WORLD_EPISODES, "decode": DECODE, "dataset": DATASET, "allowance_vcpu_h": ALLOWANCE,
        "inputs": {p: _sha(REPO / p) for p in (STUDENT, STUDENT_V42, EXP0170_ROWS, T.EXP0166_ROWS, T.EXP0166_42_ROWS)},
        "pins": {"rb_transfer42_read": T.PREREG_SHA256, "rb_dagger_level_amend2": A2.PREREG_SHA256,
                 "rb_dagger_42_v2": Dm.PREREG_SHA256},
        "module_sha256": {"stock_net_accept": _sha(Path(stock_net_accept.__file__)),
                          "rb_transfer42_read": _sha(Path(T.__file__))},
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
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--models", default=str(REPO / STUDENT), help="the student (dry runs may name another)")
    ap.add_argument("--exp0172-dataset", default=str(EXP0172_DATASET), help="EXP-0172's dataset (outside git)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=tr.HORIZON)
    ap.add_argument("--plays", type=int, help="dry run: the first n plays")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        print("[accept42] refused: --out-dir is required", file=sys.stderr)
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
            problems = prereg_problems() + T.prereg_problems()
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
        return exit_(run(out, js, a.workers, a.source_commit, a.dry_run, a.models, Path(a.exp0172_dataset)))
    except ValueError as exc:
        print(f"[accept42] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
