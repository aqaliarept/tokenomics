"""add-gate-v4 rulings 5 and 6, task 3.6: a play-only routing check on the rebuilt candidate `s6` (no fit).

At 42 producers the recorded events show `s6`'s orderer spreading orders badly over like suppliers: it splits every
order over the eligible producers in proportion to softmax(its scores) (`env/allocator.allocate_suborders`), so every
buyer gives the high-score suppliers large shares at once (ruling 6). On EXP-0182's world-episodes (12 shocked at 12, the
first played episode of each 42 world), `s6`'s producer net and everything else unchanged, the `order` policy is
replaced per arm (`ARMS`):
- `o:sampled`: `s6`'s scores, one supplier per slot drawn from softmax(score) with the keyed uniform, the order whole
  (`routing_diagnostics.ordering_sampled_whole`);
- `o:argmax_whole` (ruling 6, reported only, never deciding): the same scores, each order whole to the highest score
  (`routing_diagnostics.ordering_forced_whole`);
- `o:mwwk:inputs`: `mww_keyed` for the producers' ordering agents, `s6`'s orderer for the consumers';
- `o:mwwk`: `mww_keyed` for every ordering agent.

**Job path.** The gate's job runner (`gate_cli.run_job`, subject `rebuilt`): the config hash, the rule values read at
reset, the contract monitor, the gate row, the working cells and the event record are the gate's. In each worker
`gate_rebuilt.play` is replaced by `arm_play`, a copy (held equal to the original by a test that pins its source) that
swaps only `order`; every play's configuration must hash to the gate job's for its entry, else a contract failure.

**Rows, order, resumption, events:** as `gate_v4_labeller` (rows and recorded episodes per job, resumable, `finalise`,
longest first). After the plays `SPREAD_QUERY` and `SPLIT_QUERY` run over the dataset.

**Reading (ruling 5, pre-stated in notes/3.6.md)**, the 42 cells deciding, against EXP-0181's baseline A on the same
world-episodes, beside `s6` (EXP-0181) and the labeller (EXP-0182): `decode` when `o:sampled` reaches the gate's margin
with no losing world in both 42 cells; else `orderer` when an `mww_keyed` arm closes at least half of `s6`'s gap to the
labeller in both 42 cells; else `not_routing`; `undefined` with any planned episode unplayed, or (not `decode`) when a 42
cell has no labeller value or `s6` no positive gap to it. 12 shocked reported only; `o:argmax_whole` reported only.
`--mode recompute` rebuilds the reading, verifies the dataset and re-runs both queries against `queries.json`."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import gate_v4_labeller as LB

REPO = LB.REPO
EXP0182_ROWS = REPO / "experiments/EXP-0182-gate-v4-labeller/artifacts/rows.jsonl"
S6_MODELS = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt"
S6_HEAD = REPO / "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt"
SPREAD_QUERY = LB.ANALYSES / "supplier_spread.sql"
SPLIT_QUERY = LB.ANALYSES / "order_split.sql"

ARMS = ("o:sampled", "o:argmax_whole", "o:mwwk:inputs", "o:mwwk")  # ruling 5 + ruling 6's reported arm
REPORTED_ONLY = ("o:argmax_whole",)
MWWK_ARMS = ("o:mwwk:inputs", "o:mwwk")
DECIDING_CELLS = ((42, "calm"), (42, "shocked"))
CELLS = ((12, "shocked"),) + DECIDING_CELLS
HALF = 0.5
# EXP-0181's recorded `s6` seconds by size and regime: the order of the jobs (every arm priced as `s6`)
SECONDS = {(42, "calm"): 113.5, (42, "shocked"): 141.2, (12, "shocked"): 15.7}
ROWS, FAILURES, STAGING = LB.ROWS, LB.FAILURES, LB.STAGING


# --- the arm's policies (in workers) ---


def arm_order(arm: str | None, order: Any) -> Any:
    """The arm's ordering policy from `s6`'s `order` (None: `order` itself)."""
    from . import routing_diagnostics as rd

    if arm is None:
        return order
    if arm == "o:sampled":
        return rd.ordering_sampled_whole(order)
    if arm == "o:argmax_whole":
        return rd.ordering_forced_whole(order)
    if arm == "o:mwwk":
        return rd.ordering_mww_keyed
    if arm == "o:mwwk:inputs":
        def policy(env: Any, agent: str) -> Any:
            return rd.ordering_mww_keyed(env, agent) if producers_agent(env, agent) else order(env, agent)

        return policy
    raise ValueError(f"unknown arm {arm!r}")


def producers_agent(env: Any, agent: str) -> bool:
    """Whether an ordering agent routes a producer's orders (inputs and investments): its domain id is the producer's,
    or, under product-stream ordering (ADR-0052, the joint stack's), `<producer>__<product>` (`common.stream_id`)."""
    role, aid = env._role[agent]
    if role != "order":
        return False
    pids = set(env.spec_.producer_ids)
    return aid in pids or str(aid).rsplit("__", 1)[0] in pids


def arm_play(job: Mapping[str, Any], env: Any, monitor: Any, pair: tuple[str, str]) -> None:
    """`gate_rebuilt.play` (copied; the original's source pinned by a test) with the job's arm swapping `order` only,
    and the configuration checked against the gate job's."""
    import torch

    from ..env.producer_turns import default_fund_policy
    from ..train import rb_accept_head as H
    from ..train import rb_dagger_42d as R42
    from ..train import rb_dagger_level as L
    from ..train import rb_dagger_level_amend as A
    from ..train import rb_student as st
    from .contract import ContractViolation
    from .gate_rebuilt import DECODE
    from .rb_accept12_probe import _accept_replaced
    from .routing_audit import config_digest
    from .runner import run_episode

    want = job.get("config_digest")
    if want is not None and config_digest(env.config) != want:
        raise ContractViolation("config_digest", f"{job['world']}/{job['episode']} {job.get('arm')}: the world "
                                                 f"hashes {config_digest(env.config)[:12]}, the gate job's {want[:12]}")
    models, head = pair
    torch.set_num_threads(1)
    pol = H.StudentAccept(H.load_head(str(head)))
    with R42.routed_need_heads(), _accept_replaced(pol), L._Patched():
        sp, so = L.load_level(str(models))
        intent: list[dict[str, Any]] = []
        prod, order, accept = A.decode_policies(A.ToggleDecode(DECODE), intent)(sp, so, st.EdgeCount(),
                                                                                st.ClipCount())
        run_episode(env, prod, arm_order(job.get("arm"), order), seed=int(job["episode"]), action_seed=None,
                    monitor=monitor, fund_policy=default_fund_policy, accept_policy=accept)


def _init(horizon: int, pair: tuple[str, str]) -> None:
    from . import gate_cli as g
    from . import gate_rebuilt as grb

    g._init_worker(horizon, None, None, pair)
    grb.play = arm_play  # type: ignore[assignment]  # this worker's process only


# --- jobs ---


def plan(horizon: int = LB.HORIZON, limit: int | None = None, arms: Sequence[str] = ARMS,
         sizes: Sequence[int] = (12, 42)) -> list[dict]:
    """Every (arm, world-episode) job on EXP-0182's world-episodes, longest first."""
    from dataclasses import replace

    from . import gate_cli as g
    from . import gate_rebuilt as grb
    from .registry import load_registry
    from .roster import Roster, RosterMember

    one = Roster(name="routing", replicates=1, members=(
        RosterMember("entity_planner_buyahead_k5_rf5_ex", "makeable_split", "joint_stack", False),))
    by_id = {e.id: e for e in load_registry(LB.REGISTRY).entries}
    eps = [(j["world"], j["episode"], j["size"], j["regime"]) for j in LB.plan(horizon)
           if j["kind"] == "labeller" and j["size"] in sizes]
    if limit:
        eps = [x for s in sizes for x in [y for y in eps if y[2] == s][:limit]]
    jobs = []
    for arm in arms:
        for w, ep, size, regime in eps:
            e = replace(by_id[w], episode_seeds=(int(ep),))
            (cand,) = [j for j in g.build_jobs([e], one, grb.SUBJECT) if j["subject"] == g.CANDIDATE]
            job = dict(cand) | {"arm": arm, "subject": f"routing:{arm}", "config_digest": LB.gate_config_digest(e)}
            jobs.append(job | {"key": LB.key_of(job), "kind": "arm"})
    return sorted(jobs, key=lambda j: -SECONDS[(int(j["size"]), j["regime"])])


def play(args: tuple[dict, str, str]) -> dict[str, Any]:
    """One arm job through the gate's job runner, recorded; its failure as a row (never fatal)."""
    from . import gate_cli as g
    from .events import record as erec

    job, out, dataset = args
    eid = erec.episode_id(dataset, job["key"])
    t0 = time.perf_counter()
    row = g.run_job(job | {"es_dataset": dataset, "es_episode_id": eid,
                           "es_work": str(Path(out) / "events" / STAGING / str(eid))})
    if "check" in row:
        return {"kind": "arm", "key": job["key"], "failure": row.get("error_type"), "check": row["check"],
                "message": str(row.get("message", ""))[:2000]}
    return {"kind": "arm", "key": job["key"], "arm": job["arm"], "world": job["world"],
            "episode": int(job["episode"]), "size": int(job["size"]), "regime": job["regime"],
            "units": float(row["units"]), "dead": row["dead"] == "true", "demand_digest": row["demand_digest"],
            "shock_digest": row["shock_digest"], "row": row, "seconds": round(time.perf_counter() - t0, 3),
            "es_episode_id": str(eid)}


# --- the run ---


def run(out: Path, dataset: str, workers: int, horizon: int, source_commit: str, dry_run: bool, limit: int | None,
        sizes: Sequence[int] = (12, 42), log: Callable[[str], None] = print) -> int:
    import shutil

    from .events import store
    from .gate_rebuilt import checkpoint_problems

    out.mkdir(parents=True, exist_ok=True)
    pair = (str(S6_MODELS), str(S6_HEAD))
    bad = checkpoint_problems({"rebuilt_models": pair[0], "rebuilt_head": pair[1]},
                              {"rebuilt_models": LB._sha(S6_MODELS), "rebuilt_head": LB._sha(S6_HEAD)})
    if bad:
        raise ValueError(f"the checkpoint pair is not s6's: {bad}")
    jobs = plan(horizon, limit, ARMS, sizes)
    pins = {"format": "gate-v4-routing-v1", "dataset": dataset, "horizon": horizon, "dry_run": dry_run,
            "limit": limit, "sizes": list(sizes), "arms": list(ARMS), "registry_sha256": LB._sha(LB.REGISTRY),
            "inputs_sha256": [LB._sha(p) for p in (LB.EXP0181_EP12, LB.EXP0181_EP42, EXP0182_ROWS)],
            "queries_sha256": [LB._sha(SPREAD_QUERY), LB._sha(SPLIT_QUERY)], "source_commit": source_commit,
            "jobs": [j["key"] for j in jobs]}
    spec_path = out / "plan.json"
    if spec_path.exists():
        if json.loads(spec_path.read_text())["pins"] != pins:
            raise ValueError(f"{out} holds a run with other pins; refusing to resume")
    else:
        LB._write_atomic(spec_path, json.dumps({"pins": pins, "host": {"machine": platform.machine(),
                                                                       "node": platform.node()}}, indent=2) + "\n")
    con = store.connect(memory="2GB")
    done = LB._rows(out)
    LB._close(out, con, [r["es_episode_id"] for r in done if "es_episode_id" in r], log)
    staged = out / "events" / STAGING
    if staged.is_dir():
        shutil.rmtree(staged)
    todo = [j for j in jobs if j["key"] not in {r["key"] for r in done}]
    log(f"[routing] {len(jobs)} jobs, {len(done)} done, {len(todo)} to play")

    def finish(r: dict) -> None:
        if "failure" in r:
            LB._append(out / FAILURES, r)
            log(f"[routing] FAILURE {r['key']}: {r['check']} {r['message'][:200]}")
            return
        LB._append(out / ROWS, r)
        LB._close(out, con, [r["es_episode_id"]], log)
        log(f"[routing] {r['arm']} {r['world']} {r['episode']} units={r['units']:g} {r['seconds']:.0f}s")

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=_init,
                             initargs=(horizon, pair)) as pool:
        futs = [pool.submit(play, (j, str(out), dataset)) for j in todo]
        for f in as_completed(futs):
            finish(f.result())
    return finalise(out, dataset, source_commit, horizon, con)


def finalise(out: Path, dataset: str, source_commit: str, horizon: int, con: Any,
             log: Callable[[str], None] = print) -> int:
    from . import gate_events as ge

    rows = LB._rows(out)
    ge.finish(out, con, source_commit, dataset)
    bad = ge.verify(out, con)
    have = ge.episode_ids(out, con)
    want = {int(r["es_episode_id"]) for r in rows}
    bad += [f"row without an episode: {e}" for e in sorted(want - have)] + [
        f"episode without a row: {e}" for e in sorted(have - want)]
    queries(out, con)
    doc = reading(out, rows, horizon)
    doc["dataset_problems"] = bad
    if bad:
        doc["status"] = "invalid"
    LB._write_atomic(out / "reading.json", json.dumps(doc, indent=2, sort_keys=True) + "\n")
    log(f"[routing] status {doc['status']}; label {doc['label']}")
    return 0 if doc["status"] == "valid" else 2


def query_results(out: Path, con: Any) -> dict[str, Any]:
    """Both queries over the run's dataset, as `queries.json` holds them (JSON-normalised for comparison)."""
    from ..train import m6_event_slice as es
    from .events import store

    store.attach_views(con, out / "events" / es.DATASET_DIR)
    res = {}
    for q in (SPREAD_QUERY, SPLIT_QUERY):
        cur = con.execute(q.read_text())
        cols = [d[0] for d in cur.description]
        res[q.name] = {"sha256": LB._sha(q), "rows": [dict(zip(cols, [LB._plain(v) for v in r]))
                                                      for r in cur.fetchall()]}
    return json.loads(json.dumps(res, sort_keys=True, default=str))


def queries(out: Path, con: Any) -> None:
    res = query_results(out, con)
    LB._write_atomic(out / "queries.json", json.dumps(res, indent=1, sort_keys=True, default=str) + "\n")


# --- reading ---


def _cell_ratio(units: Mapping[tuple[str, int], float], base: Mapping[tuple[str, int], float],
                keys: Sequence[tuple[str, int]]) -> tuple[float | None, list[str], dict[str, float]]:
    """(cell ratio, losing worlds, world ratios): world = mean units over its episodes / mean baseline; cell = the
    equal-weight mean of world ratios (as EXP-0182)."""
    worlds: dict[str, list[tuple[float, float]]] = {}
    for k in keys:
        worlds.setdefault(k[0], []).append((units[k], base[k]))
    wr = {w: statistics.fmean(u for u, _ in v) / statistics.fmean(b for _, b in v) for w, v in worlds.items()}
    return (statistics.fmean(wr.values()) if wr else None), sorted(w for w, r in wr.items() if r < 1.0), wr


def reading(out: Path, rows: Sequence[Mapping[str, Any]], horizon: int) -> dict[str, Any]:
    """Ruling 5's pre-stated reading (notes/3.6.md) and the validity checks."""
    from . import gate as G
    from . import gate_cli as g
    from .roster import roster_from_dict

    jobs = json.loads((out / "plan.json").read_text())["pins"]["jobs"]
    failures = ([json.loads(x) for x in (out / FAILURES).read_text().splitlines()]
                if (out / FAILURES).exists() else [])
    full = horizon == LB.HORIZON
    prev: dict[tuple[str, int], list] = {}
    rosters = {}
    for size, ep, sp in ((12, LB.EXP0181_EP12, LB.EXP0181_SPEC12), (42, LB.EXP0181_EP42, LB.EXP0181_SPEC42)):
        for r in g.read_rows(ep):
            prev.setdefault((r.world, r.episode), []).append(r)
        rosters[size] = roster_from_dict(json.loads(sp.read_text())["roster"])
    lab = {(r["world"], int(r["episode"])): float(r["units"])
           for r in map(json.loads, EXP0182_ROWS.read_text().splitlines()) if r["kind"] == "labeller"}
    problems = [f"failure {f['key']}: {f['check']}" for f in failures]
    played = {}
    for r in rows:
        k = (r["world"], r["episode"])
        played[(r["arm"], k)] = r
        cand = next((x for x in prev.get(k, []) if x.subject == G.CANDIDATE), None)
        if full and (cand is None or cand.demand_digest != r["demand_digest"]
                     or cand.shock_digest != r["shock_digest"]):
            problems.append(f"digest: {r['key']} does not pair with EXP-0181's candidate row")
    base, s6 = {}, {}
    for k, rs in prev.items():
        rs = [x for x in rs if not G.is_twin(x.subject)]
        size = rs[0].size
        base[k] = G.episode_baseline({m: G._subject_value(rs, m) for m in rosters[size].member_ids})
        s6[k] = G._subject_value(rs, G.CANDIDATE)
    planned: dict[tuple[str, int, str], list[tuple[str, int]]] = {}
    for key in jobs:
        w, ep, subject, _ = json.loads(key)
        arm = subject.split(":", 1)[1]
        cell = (LB._size_of(w), LB._regime_of(w))
        planned.setdefault((arm, *cell), []).append((w, ep))
    cells: dict[str, Any] = {}
    for size, regime in CELLS:
        name = f"{size}:{regime}"
        keys = sorted({k for (a, z, g_), ks in planned.items() if (z, g_) == (size, regime) for k in ks})
        if not keys:
            continue
        s6r, s6lose, _ = _cell_ratio(s6, base, keys)
        labr, lablose, _ = _cell_ratio(lab, base, keys) if all(k in lab for k in keys) else (None, [], {})
        gap = (labr - s6r) if labr is not None and s6r is not None else None
        cell: dict[str, Any] = {"margin": LB.MARGINS[regime], "s6": s6r, "s6_losing": s6lose, "labeller": labr,
                                "labeller_losing": lablose, "gap": gap, "arms": {}}
        for arm in ARMS:
            ks = planned.get((arm, size, regime), [])
            if not ks:
                continue
            unplayed = [k for k in ks if (arm, k) not in played]
            if unplayed:
                cell["arms"][arm] = {"undefined": True, "unplayed": [list(k) for k in unplayed]}
                continue
            units = {k: played[(arm, k)]["units"] for k in ks}
            ratio, losing, wr = _cell_ratio(units, base, ks)
            closed = ((ratio - s6r) / gap) if gap and gap > 0 else None
            cell["arms"][arm] = {"ratio": ratio, "losing": losing, "worlds": wr, "gap_closed": closed,
                                 "clears": ratio >= LB.MARGINS[regime] and not losing,
                                 "deaths": sum(1 for k in ks if played[(arm, k)]["dead"])}
        cells[name] = cell
    label, why = _label(cells)
    return {"format": "gate-v4-routing-reading-v1", "status": "invalid" if problems else "valid",
            "problems": problems, "full_horizon": full, "label": label, "why": why, "cells": cells,
            "unplayed": sorted(set(jobs) - {r["key"] for r in rows})}


def _label(cells: Mapping[str, Any]) -> tuple[str, str]:
    """Ruling 5: `decode` / `orderer` / `not_routing` from the two 42 cells; `undefined` when a deciding arm or cell is
    incomplete, or (not `decode`) when a 42 cell has no labeller value or no positive gap from `s6` to it, so that
    the half-gap test is not defined. `o:argmax_whole` never decides."""
    deciding = [cells.get(f"{z}:{g_}") for z, g_ in DECIDING_CELLS]
    if any(c is None for c in deciding):
        return "undefined", "a 42 cell was not planned"
    for c in deciding:
        for arm in ("o:sampled", *MWWK_ARMS):
            a = c["arms"].get(arm)
            if a is None or a.get("undefined"):
                return "undefined", f"{arm} has unplayed episodes"
    if all(c["arms"]["o:sampled"]["clears"] for c in deciding):
        return "decode", "o:sampled reaches the margin with no losing world in both 42 cells"
    for z_g, c in zip(DECIDING_CELLS, deciding):
        if c.get("labeller") is None:
            return "undefined", f"no labeller value in the {z_g[0]}:{z_g[1]} cell"
        if c.get("gap") is None or c["gap"] <= 0:
            return "undefined", f"s6 has no gap to the labeller in the {z_g[0]}:{z_g[1]} cell (gap {c.get('gap')})"
    for arm in MWWK_ARMS:
        if all(c["arms"][arm]["gap_closed"] >= HALF for c in deciding):
            return "orderer", f"{arm} closes at least half of s6's gap to the labeller in both 42 cells"
    return "not_routing", "no mww_keyed arm closes half of the gap in both 42 cells"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("run", "finalise", "recompute"), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=LB.HORIZON)
    ap.add_argument("--limit", type=int, help="dry run: at most this many world-episodes per size")
    ap.add_argument("--sizes", default="12,42", help="dry run: the sizes played")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    sizes = tuple(int(x) for x in a.sizes.split(",") if x)
    if a.mode == "run" and not a.dry_run and (a.horizon != LB.HORIZON or a.limit or sizes != (12, 42)
                                              or len(a.source_commit) != 40):
        ap.error("a real run needs horizon 100, no filter and a 40-hex --source-commit")
    from .events import store

    if a.mode == "run":
        return run(out, a.dataset or out.name, a.workers, a.horizon, a.source_commit, a.dry_run, a.limit, sizes)
    pins = json.loads((out / "plan.json").read_text())["pins"]
    con = store.connect(memory="2GB")
    if a.mode == "finalise":
        LB._close(out, con, [r["es_episode_id"] for r in LB._rows(out) if "es_episode_id" in r], print)
        return finalise(out, pins["dataset"], pins["source_commit"], pins["horizon"], con)
    from . import gate_events as ge

    doc = reading(out, LB._rows(out), pins["horizon"])
    old = json.loads((out / "reading.json").read_text())
    vbad = ge.verify(out, con)
    qok = query_results(out, con) == json.loads((out / "queries.json").read_text())
    ok = not vbad and qok and all(doc[k] == old[k] for k in ("status", "label", "cells"))
    print(f"[routing] recompute {'MATCH' if ok else 'MISMATCH'}" + (f"; verify: {vbad[:2]}" if vbad else "")
          + ("" if qok else "; queries differ from queries.json"))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
