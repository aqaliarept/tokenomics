"""EXP-0177: the orderer swap at 42 (rebuild ruling 78, the director's call), play only, events recorded. Is what keeps
`s5` (EXP-0176's candidate) under the line at 42 where its orders are sent? `s5` plays EXP-0170's nine 42-producer
world-episodes (`rb_transfer42_read.jobs`, accept slots 1,024 / 128 / 96) with its level and toggle heads and its
learned accept head (`rb_accept_head.StudentAccept`) as they are and **only its orderer swapped**, on amendment 1's
play path (`rb_dagger_level_amend.play_labelled`, labels off, as EXP-0176's reads; the decode policies' orderer and
accept turn replaced for the job, restored after).

**Arms:**
- `own`: `s5` unchanged, the neutrality check on one world-episode (`OWN_WORLD_EPISODES`); its row must equal
  EXP-0176's `s5` V-42 row (units, death), else the run is `invalid`;
- `base_orderer`: the base stack's orderer, as `rb_dagger.base_stack()` resolves it: the learned `RbOrdererNet` of
  EXP-0158 attempt 5 (`models_rb_imit_split.pt`, pinned by `rb_dagger.BASE_MODELS_SHA256`), decoded `split`
  (`rb_dagger.BASE_DECODE`) by `rb_imitation.policies`; an imitation-learned split router;
- `makeable_split`: the hand-written reference router (`rotation_routers.ordering_makeable_split`), the router of most
  of R's members: each order split over its eligible producers in proportion to their makeable units.
**The director's caution:** both orderers were built for heavy-buying stacks (the base stack, the hand-written
planners), and `s5` buys lean; a swap that does not help does not show routing is not the cause.

**The pre-stated reading, per arm** (ruling 78 as the director called it): **`routing`** when the arm reaches 0.95 of R
on at least 7 of the 9 with no death (the line, `rb_dagger_42.v42_reading`) **and** both `ws_wide` calm world-episodes
(calm-001, calm-005) rise against `s5`'s own EXP-0176 rows (**rise**: the arm's units strictly above `s5`'s on the same
world-episode, one play each (replicate 0), no floor); **`partly`** when both rise and the line is not met;
**`not_routing`** otherwise. A death is named beside the label (`deaths`; a death fails the line, so an arm with
both rises and a death reads `partly`, the rule as stated). Validity (a miss = `invalid`, exit 2): one row per planned play; digests equal to EXP-0176's
`s5` rows; `own` equal to EXP-0176's row (units, death, the full-order fields, the head's declines and composites);
the stock tables' head counts per arm and world-episode equal to the rows' (and `s5`'s own on EXP-0176 to its rows);
every row's episode in the dataset; the dataset verifies; the head's declines
in the rows equal `accept_head_by_episode.sql`; EXP-0176's dataset verifies against its committed manifest; the
shortest play replayed exact.

**Reported, never deciding:** per arm and world-episode the units and the full-order share against R and against `s5`
(EXP-0176); per tier the head's declines and the stock held per supplier, against `s5`'s own play
(`stock_and_head_by_tier.sql` on this dataset and on EXP-0176's), with the units beside them: does a gain come with
lower stock, or only from sending orders to whoever holds stock.

**The dataset's `arm`** reads `s5:acc:exp` for every arm (amendment 1's path names the student and decode): split by
`episodes.job_key` (`<arm>:s5:acc:exp|<world>|<episode>`) or episode id.

**Size (DIAGNOSTICS 61):** each play at 1.5 x `s5`'s measured seconds on that world-episode (EXP-0176's V-42 rows) x
the arm's measured orderer overhead (`OVERHEAD`: one horizon-15 sample on calm-004, rounded up) + the recording at
42; guard = 1.5 x estimate inside
`ALLOWANCE` (1.5 of ruling 77's step).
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

from . import rb_teacher_read as tr
from . import rb_transfer42_read as T

DRIVER = "tokenomics.eval.rb_orderer_swap42"
FORMAT = "rb-orderer-swap42-v1"
REPO = tr.REPO
DATASET = "EXP-0177-orderer-swap42"
ARMS = ("own", "base_orderer", "makeable_split")
OWN_WORLD_EPISODES: tuple[str, ...] = ("rb-v-ws_loaded-42-calm-004|1654544087",)
CALM_WIDE = ("rb-v-ws_wide-42-calm-001|953654830", "rb-v-ws_wide-42-calm-005|1791322632")
DECODE = "acc:exp"
EXP0176 = "experiments/EXP-0176-rb-dagger42c/artifacts/run"
S5 = f"{EXP0176}/read/models/s5.pt"
S5_HEAD = f"{EXP0176}/read/models/s5_accept.pt"
S5_V42 = f"{EXP0176}/read/v42_rows.jsonl"
EXP0176_MANIFEST = f"{EXP0176}/events/manifest.json"
EXP0176_DATASET = Path("/srv/research/event-data/EXP-0176-rb-dagger42c/run/read/events/dataset")  # outside git
# measured on the VM at horizon 15 on calm-004 (play seconds over own's 10.71): base_orderer 0.98, makeable_split 0.63;
# priced rounded up: 1.0 and 0.7
OVERHEAD = {"own": 1.0, "base_orderer": 1.0, "makeable_split": 0.7}
ALLOWANCE = 1.5  # ruling 78: 1.5 of ruling 77's step (4.862 left)
SETUP_S = T.SETUP_S
STOP_FACTOR = T.STOP_FACTOR
TYPES = {"ccx13": 2, "ccx23": 4}
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_orderer_swap42_v1.json"
PREREG_SHA256 = "f86ee58f512936c3199abfd22d90d76dbe9b95ab4d19979a8624a922843dac70"


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _key(x: Mapping[str, Any]) -> str:
    return f"{x['world']}|{int(x['episode'])}"


def jobs(horizon: int = tr.HORIZON) -> list[dict]:
    out = []
    for j in T.jobs(horizon):
        if j["stack"] != "s2":  # the nine world-episodes once
            continue
        for arm in ARMS:
            if arm == "own" and _key(j) not in OWN_WORLD_EPISODES:
                continue
            out.append(dict(j) | {"job_id": f"{arm}|{_key(j)}", "arm": arm, "kind": "swap42"})
    return out


def orderer(arm: str) -> Any:
    """The arm's ordering policy, or None for `own` (s5's own orderer)."""
    if arm == "own":
        return None
    if arm == "base_orderer":
        from ..train import rb_dagger as dg

        _p, o, _a = dg.base_stack()
        return o
    if arm == "makeable_split":
        from .rotation_routers import ordering_makeable_split

        return ordering_makeable_split
    raise ValueError(f"unknown arm {arm}")


@contextlib.contextmanager
def _replaced(order: Any, accept: Any) -> Iterator[None]:
    """Amendment 1's decode policies with `accept` as the accept turn and, when given, `order` as the orderer (the
    level and toggle decode kept), for one job (the module attribute restored)."""
    from ..train import rb_dagger_level_amend as A

    orig = A.decode_policies

    def wrapped(dec: Any, intent: list) -> Any:
        build = orig(dec, intent)

        def f(*a: Any) -> Any:
            prod, own_order, _default = build(*a)
            return prod, (own_order if order is None else order), accept

        return f

    A.decode_policies = wrapped  # type: ignore[assignment]
    try:
        yield
    finally:
        A.decode_policies = orig  # type: ignore[assignment]


def play_job(args: tuple[dict, str, str, str]) -> dict[str, Any]:
    """One `s5` play with its accept head and the arm's orderer; the head's declines in `accept_head`."""
    from ..train import rb_accept_head as H
    from ..train import rb_dagger_level_amend as A
    from ..train import rb_dagger_level_amend2 as A2
    from .events import driver_tables, store

    job, out, models, head_path = args
    pol = H.StudentAccept(H.load_head(head_path))
    order = orderer(job["arm"])
    with A2.own_state_heads(), _replaced(order, pol):
        A.DATASET = DATASET  # inside: `own_state_heads` sets amendment 2's name on entry
        row = A.play_labelled((job, models, DECODE, out, job["arm"], False))
    if pol.rows:
        w = store.SegmentWriter(Path(row["es_work"]))
        driver_tables.write(w, int(row["es_episode_id"]), {"accept_head": [dict(r, seq=i)
                                                                           for i, r in enumerate(pol.rows)]})
        w.close()
    return dict(row) | {"job_id": job["job_id"], "arm": job["arm"],
                        "head_declines": int(sum(r["declined"] for r in pol.rows)),
                        "head_composites": int(sum(r["composites"] for r in pol.rows))}


# --- the reading ---


def _s5_rows() -> dict[str, dict[str, Any]]:
    return {_key(r): r for r in tr._read(REPO / S5_V42)}


def _own_fields(r: Mapping[str, Any]) -> tuple:
    """The fields `own` must reproduce: units, death, the full-order counts, the head's declines and composites."""
    g = r.get("gate_row") or {}
    return (float(r["units"]), bool(r["dead"]), str(g.get("orders_full")), str(g.get("orders_placed")),
            int(r.get("head_declines", -1)), int(r.get("head_composites", -1)))


def head_problems(tables: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
                  s5: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Per arm and world-episode the stock tables' head counts summed over the tiers against the rows' (and `s5`'s own
    on EXP-0176 against its rows)."""
    out = []
    want = {(r["arm"], _key(r)): r for r in rows} | {("s5_exp0176", k): r for k, r in s5.items()}
    for arm, per in tables.items():
        for k, tiers in per.items():
            r = want.get((arm, k))
            if r is None:
                out.append(f"stock tables {arm} {k}: no row")
                continue
            got = (sum(t["head_declined"] for t in tiers.values()), sum(t["head_composites"] for t in tiers.values()))
            if got != (int(r.get("head_declines", -1)), int(r.get("head_composites", -1))):
                out.append(f"stock tables {arm} {k}: head {got} != row "
                           f"{(r.get('head_declines'), r.get('head_composites'))}")
    return out


def arm_reading(rows: Mapping[str, Mapping[str, Any]], s5: Mapping[str, Mapping[str, Any]],
                refs: Mapping[str, Any], n: int = 9) -> dict[str, Any]:
    """`routing` / `partly` / `not_routing` for one arm (module docstring)."""
    from ..train import rb_dagger_42 as D

    line = D.v42_reading(rows, refs, n)
    rise = {k: (float(rows[k]["units"]) > float(s5[k]["units"])) if k in rows and k in s5 else None for k in CALM_WIDE}
    both = all(v is True for v in rise.values())
    holds = line["reading"] == "holds_at_42"
    label = "routing" if holds and both else "partly" if both else "not_routing"
    return {"reading": label, "line": line, "calm_wide_rise": rise, "deaths": sorted(line.get("deaths") or [])}


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], dry: bool = False,
            s5: Mapping[str, Mapping[str, Any]] | None = None, refs: Mapping[str, Any] | None = None
            ) -> dict[str, Any]:
    from ..train import rb_dagger_42 as D

    s5 = s5 if s5 is not None else _s5_rows()
    by_id = {r["job_id"]: r for r in rows}
    invalid = [f"{j['job_id']}: no row" for j in plan if j["job_id"] not in by_id]
    for r in rows:
        ref = s5.get(_key(r))
        if not dry and (ref is None or (ref["demand_digest"], ref["shock_digest"]) !=
                        (r["demand_digest"], r["shock_digest"])):
            invalid.append(f"{r['job_id']}: digests differ from s5's EXP-0176 row (or none)")
        if not dry and r["arm"] == "own" and (ref is None or _own_fields(ref) != _own_fields(r)):
            invalid.append(f"{r['job_id']}: own differs from s5's EXP-0176 row")
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid}
    if invalid:
        return doc
    refs = refs if refs is not None else D.v42_refs()
    arms: dict[str, Any] = {}
    for arm in ARMS[1:]:
        ar = {_key(r): r for r in rows if r["arm"] == arm}
        if not ar:
            continue
        rd = arm_reading(ar, s5, refs, 9 if not dry else len(ar))
        per = {}
        for k, r in sorted(ar.items()):
            R, own = refs["R"].get(k), s5.get(k)
            fs, fr, fo = tr._full_share(r), tr._full_share(R) if R else None, tr._full_share(own) if own else None
            per[k] = {"units": r["units"], "of_R": r["units"] / R["units"] if R else None,
                      "of_s5": r["units"] / own["units"] if own else None, "dead": bool(r["dead"]),
                      "full_share": fs, "full_ratio_to_R": fs / fr if fs is not None and fr else None,
                      "full_ratio_to_s5": fs / fo if fs is not None and fo else None,
                      "head_declines": r.get("head_declines"), "head_composites": r.get("head_composites")}
        arms[arm] = rd | {"per_world_episode": per}
    return doc | {"arms": arms, "caution": "both orderers were built for heavy-buying stacks; s5 buys lean (the "
                                           "director)"}


def stock_tables(con: Any, rows: Sequence[Mapping[str, Any]], con176: Any | None) -> dict[str, Any]:
    """`stock_and_head_by_tier.sql` per arm and tier on this dataset (keyed by episode id) and `s5`'s own play on
    EXP-0176's (its V-42 plays), with the units beside them."""
    from .rb_record_read78 import query

    arm_of = {int(r["es_episode_id"]): r["arm"] for r in rows}
    out: dict[str, Any] = {}
    for r in query(con, "stock_and_head_by_tier.sql"):
        a = arm_of.get(int(r["episode_id"]))
        if a is None:
            continue
        out.setdefault(a, {}).setdefault(_key(r), {})[r["tier"]] = {
            "stock_mean": float(r["stock_mean"]), "head_composites": int(r["head_composites"]),
            "head_declined": int(r["head_declined"])}
    if con176 is not None:
        keys = {_key(r) for r in rows}
        for r in query(con176, "stock_and_head_by_tier.sql"):
            if str(r["job_key"]).startswith("v42:") and _key(r) in keys:
                out.setdefault("s5_exp0176", {}).setdefault(_key(r), {})[r["tier"]] = {
                    "stock_mean": float(r["stock_mean"]), "head_composites": int(r["head_composites"]),
                    "head_declined": int(r["head_declined"])}
    return out


# --- size ---


def price(job: Mapping[str, Any], s5: Mapping[str, Mapping[str, Any]] | None = None) -> float:
    s5 = s5 if s5 is not None else _s5_rows()
    if _key(job) not in s5:
        raise ValueError(f"no measured seconds for {_key(job)}")
    return float(s5[_key(job)]["seconds"]) * OVERHEAD[job["arm"]] + T.RECORD_42_S


def size_plan(js: Sequence[Mapping[str, Any]], type_: str = "ccx13") -> dict[str, Any]:
    w = TYPES[type_]
    s5 = _s5_rows()
    cs = [STOP_FACTOR * price(j, s5) for j in js]
    work = max(sum(cs) / w, max(cs)) + 60.0
    est = (work + SETUP_S) * w / 3600
    guard = STOP_FACTOR * est
    return {"run": guard <= ALLOWANCE, "type": type_, "workers": w, "plays": len(cs), "cpu_s": round(sum(cs), 1),
            "longest_s": round(max(cs), 1), "work_s": round(work, 1), "estimate_vcpu_h": round(est, 3),
            "guard_vcpu_h": round(guard, 3), "stop_s": int(STOP_FACTOR * work), "allowance": ALLOWANCE,
            "overhead": dict(OVERHEAD), "priced_on": S5_V42,
            "rule": "DIAGNOSTICS 61: each play at 1.5 x its measured seconds + the recording; guard = 1.5 x estimate"}


# --- run ---


def run(out: Path, js: Sequence[dict], workers: int, source_commit: str, dry: bool, models: str, head: str,
        exp0176_dataset: Path = EXP0176_DATASET) -> int:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from ..train import rb_dagger_42c as C
    from .events import driver_tables, replay, store
    from .events import rb_record as rr

    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({"ids": [j["job_id"] for j in js], "horizon": int(js[0]["horizon"])})
                                   + "\n")
    rows_path = out / "rows.jsonl"
    done = {r["job_id"] for r in tr._read(rows_path)}
    s5 = _s5_rows()
    todo = sorted([j for j in js if j["job_id"] not in done], key=lambda j: -price(j, s5))
    ev = out / "events"
    ev.mkdir(parents=True, exist_ok=True)
    if workers <= 1:
        for j in todo:
            tr._append_row(rows_path, play_job((j, str(ev), models, head)))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            for f in as_completed([ex.submit(play_job, (j, str(ev), models, head)) for j in todo]):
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
    driver_tables.attach_views(con, str(ev / "dataset"))
    have = {int(x[0]) for x in con.execute("SELECT episode_id FROM episodes").fetchall()}
    problems += [f"{r['job_id']}: episode not in the dataset" for r in rows if int(r["es_episode_id"]) not in have]
    problems += C.head_check(con, rows)
    short = min(rows, key=lambda r: float(r.get("seconds") or 0.0))
    eid = int(short["es_episode_id"])
    tables = replay.load_tables(con, eid)
    replayed, row = replay.replay_episode(tables)
    bad = replay.compare_rows({t: store.read_table(con, t, eid) for t in replay.ev.TABLES}, replayed)
    diff = replay.compare_episode_row(tables["episodes"][0]["row"], row)
    if bad or diff:
        problems.append(f"the replay of {short['job_id']} differs")
    con176 = None
    if exp0176_dataset.exists():
        con176 = store.connect()
        con176.execute("SET threads = 1; SET memory_limit = '1GB'")
        ver = store.verify(con176, exp0176_dataset, json.loads((REPO / EXP0176_MANIFEST).read_text()))
        if ver:
            problems += [f"EXP-0176 dataset: {x}" for x in ver]
            con176 = None
        else:
            store.attach_views(con176, str(exp0176_dataset))
            driver_tables.attach_views(con176, str(exp0176_dataset))
    elif not dry:
        problems.append(f"EXP-0176's dataset is missing: {exp0176_dataset}")
    doc = reading(rows, js, dry)
    doc["stock_and_head"] = stock_tables(con, rows, con176)
    problems += head_problems(doc["stock_and_head"], rows, {k: v for k, v in s5.items()
                                                             if k in {_key(r) for r in rows}})
    doc["stock_query"] = "eval/events/analyses/stock_and_head_by_tier.sql"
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
    diff = [k for k in ("status", "arms") if json.dumps(new.get(k), sort_keys=True, default=str) !=
            json.dumps(old.get(k), sort_keys=True, default=str)]
    print("MATCH" if not diff else f"MISMATCH {diff}")
    return 0 if not diff else 2


# --- pre-registration ---


def document() -> dict[str, Any]:
    from ..train import rb_accept_head as H
    from ..train import rb_dagger as dg
    from ..train import rb_dagger_42c as C
    from .events import driver_tables

    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    an = Path(driver_tables.__file__).parent / "analyses"
    return json.loads(json.dumps({
        "format": "rb-prereg-orderer-swap42-v1", "driver": DRIVER, "ruling": "rebuild ruling 78 (the director's call)",
        "method": __doc__, "arms": list(ARMS), "own_world_episodes": list(OWN_WORLD_EPISODES),
        "calm_wide": list(CALM_WIDE), "decode": DECODE, "dataset": DATASET, "allowance_vcpu_h": ALLOWANCE,
        "overhead": dict(OVERHEAD), "base_models_sha256": dg.BASE_MODELS_SHA256, "base_decode": dg.BASE_DECODE,
        "inputs": {p: _sha(REPO / p) for p in (S5, S5_HEAD, S5_V42, EXP0176_MANIFEST, dg.BASE_MODELS)},
        "pins": {"dagger42c": C.PREREG_SHA256, "transfer42": T.PREREG_SHA256},
        "module_sha256": {"rb_accept_head": _sha(Path(H.__file__)),
                          **{q: _sha(an / q) for q in ("stock_and_head_by_tier.sql", "accept_head_by_episode.sql")}},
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
    ap.add_argument("--models", default=str(REPO / S5))
    ap.add_argument("--head", default=str(REPO / S5_HEAD))
    ap.add_argument("--exp0176-dataset", default=str(EXP0176_DATASET))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=tr.HORIZON)
    ap.add_argument("--plays", type=int, help="dry run: the first n plays")
    ap.add_argument("--arms", help="dry run: a comma list of arms")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        print("[swap42] refused: --out-dir is required", file=sys.stderr)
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
        if a.arms:
            js = [j for j in js if j["arm"] in a.arms.split(",")]
        js = js[:a.plays] if a.plays else js
        if not a.dry_run:
            problems = prereg_problems()
            if a.plays is not None or a.arms or a.horizon != tr.HORIZON or Path(a.models) != REPO / S5 or \
                    Path(a.head) != REPO / S5_HEAD:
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
        return exit_(run(out, js, a.workers, a.source_commit, a.dry_run, a.models, a.head, Path(a.exp0176_dataset)))
    except ValueError as exc:
        print(f"[swap42] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
