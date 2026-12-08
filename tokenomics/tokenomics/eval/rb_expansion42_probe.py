"""EXP-0171: the expansion probe at 42 (rebuild ruling 71): play only, events recorded. It separates the expansion head
from the rest of the candidate stack `s2` at 42 producers, where EXP-0170 found it never expands its inventory limit.

**Arms** on EXP-0170's nine 42-producer world-episodes (`rb_transfer42_read.jobs`, the same jobs, world rules and
accept slots), each playing EXP-0169's `s2` through amendment 2's own-state heads with the `acc:exp` decode:
- `own`: unchanged, the neutrality check, on **one world-episode chosen to fit the allowance** (`OWN_WORLD_EPISODES`:
  `ws_loaded` calm-004, the cheapest, on the same ccx23 type as EXP-0170; both arms on all nine would need a guard of
  1.55 against 1.0). Its row must equal EXP-0170's `s2` row (units, death), else the run is `invalid`;
- `reactive`: the expansion bit set to 1 when the producer's own wanted asks were cut by its inventory headroom in the
  previous cycle (ruling 67's diagnostic arm, `rb_level_probe`'s rule), the other bits and every quantity as `s2`
  decides them. No planner is needed. Every arm counts the action components that differ from `s2`'s own beyond the
  bit: that count is zero by construction (only the bit is written), not a measured check, and is kept as a guard.

- `neutral` (the director's addition): `s2` unchanged but for the three raw counts of producers in its inputs, shown at
  the size it was fitted on: producer `input[28]` `suppliers`, `product[19]` `declarers`, orderer `global[8]`
  `eligible_producer_count`, each x 12 / the world's number of producers (`NEUTRAL_COLUMNS`; after the size-free shares
  are computed, which stay as they are; every other column, the heads and the decode as in `own`). The slot block's
  fourth raw count (`suppliers`, column 22) is not rescaled: only the three named columns were past the clip in
  EXP-0170.

**The readings (pre-stated, each on its own):** **`expansion`** when the `reactive` arm reaches at least `LINE` (0.95)
of R's units on at least `MIN_WORLD_EPISODES` (7) of the 9 world-episodes (R = EXP-0166's best member per
world-episode, as EXP-0170), else **`more_than_expansion`**; **`inputs`** when the `neutral` arm does, else
**`not_inputs`**. What follows (stated before play): `inputs` -> the raw counts leave the inputs (the shares stay) and
the fit is repeated on the kept records before any 42-producer world enters DAgger; `expansion` without `inputs` -> the
expansion head is taught at 42; neither -> the level and orderer heads are read at 42. Validity (a miss = `invalid`, exit 2): one row per planned play, the `own` rows equal
to EXP-0170's, digests equal to the present teacher's row (EXP-0166), the dataset verifies, the replay exact.

**Reported, never deciding** (from the same plays and the labeller's own recorded 42 plays):
- per world-episode and arm: units against R, the base stack (EXP-0170) and the labeller; the guards; expansions; the
  inventory limit at the end;
- the student's wanted asks (before decode fits them into the headroom) against what passed, by producer tier, from
  the play's intent;
- its level L-hat against the labeller's by tier: the student's mean L-hat where it wants a positive ask, over all
  such decisions and over the unbound ones only (the labeller's selection: decoded asks below the headroom); the
  labeller's level recovered from its own recorded plays (`level_from_asks.sql` on EXP-0166's 42-producer dataset,
  verified first against its committed manifest `LABELLER42_MANIFEST`, a miss = `invalid`; ask + position where the ask
  is positive and the producer-cycle is not `bound`). The labeller's level is an integer (`q:level` asks
  ceil(L) - position): it sits about half a unit above a continuous L-hat of the same plan;
- the three input columns past the clip on 90-95% of decisions at 42 (producer `input[28]` `suppliers`,
  `product[19]` `declarers`, orderer `global[8]` `eligible_producer_count`): their definitions and their mean value in
  the 12- and the 42-producer worlds' configurations (counts of producers: they grow with the economy's size).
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
from statistics import fmean
from typing import Any

import numpy as np

from . import rb_receipts_v_read as rv
from . import rb_teacher_read as tr
from . import rb_transfer42_read as T

DRIVER = "tokenomics.eval.rb_expansion42_probe"
FORMAT = "rb-expansion42-probe-v1"
REPO = tr.REPO
DATASET = "EXP-0171-expansion42"
ARMS = ("own", "reactive", "neutral")
FIT_SIZE = 12  # the number of producers the students were fitted on
# `neutral` (the director's addition to ruling 71): the three raw counts shown at the fitted size, each x 12 / the
# world's producers, after the shares are computed (the shares and every other column unchanged); (block, column,
# logged): the producer's counts are log1p'd in the features, the orderer's is raw
NEUTRAL_COLUMNS = {"producer": (("input", 28, True), ("product", 19, True)), "orderer": (("global", 8, False),)}
OWN_WORLD_EPISODES: tuple[str, ...] | None = ("rb-v-ws_loaded-42-calm-004|1654544087",)  # the neutrality check runs
# on one world-episode, chosen to fit the allowance (the superviser's decision: both arms on all nine give a guard of
# 1.55 against 1.0); calm-004 is the cheapest, on the same ccx23 type as EXP-0170
LINE = 0.95
MIN_WORLD_EPISODES = 7
READINGS = {"reactive": ("expansion", "more_than_expansion"), "neutral": ("inputs", "not_inputs")}
EXP0170_ROWS = "experiments/EXP-0170-rb-transfer42/artifacts/run/read/rows.jsonl"
LABELLER42_DATASET = Path("/srv/research/event-data/EXP-0166-rb-receipts-v-read/run42/events42/dataset")
LABELLER42_MANIFEST = "experiments/EXP-0166-rb-receipts-v-read/artifacts/run42/events/manifest.json"  # verified first
COUNT_COLUMNS = {
    "producer.input[28]": ("suppliers", "producers declaring the input product (`m6_gnn.V5_ECONOMY_COLS`, raw count, "
                                        "log1p); its share of the producers is appended (`rb_student.SHARE_COLS`)"),
    "producer.product[19]": ("declarers", "producers declaring the product (`m6_gnn.V5_PRODUCT_COLS`, raw count, "
                                          "log1p); its share appended (`rb_student.SHARE_COLS`)"),
    "orderer.global[8]": ("eligible_producer_count", "producers eligible for the order's product "
                                                     "(`rb_student.ORDERER_SHARE`, raw count, slog1p in the norm); its "
                                                     "share appended")}
ALLOWANCE = 1.6  # rebuild ruling 71, raised by the director with the `neutral` arm: from stage 3
SETUP_S = T.SETUP_S
STOP_FACTOR = T.STOP_FACTOR
TYPES = T.TYPES
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_expansion42_v1.json"
PREREG_SHA256 = "ff73354c0e6894d623562f4fcb1213044f0f91fd6bb0b47bfa4330d444eab731"


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jobs(horizon: int = tr.HORIZON) -> list[dict]:
    out = []
    for j in T.jobs(horizon):
        if j["stack"] != "s2":
            continue
        for arm in ARMS:
            if arm == "own" and OWN_WORLD_EPISODES is not None and rv._key(j) not in OWN_WORLD_EPISODES:
                continue
            out.append(j | {"job_id": f"{arm}|{rv._key(j)}", "arm": arm, "kind": "expansion42"})
    return out


def _rescale(f: dict[str, Any], cols: Sequence[tuple[str, int, bool]], scale: float) -> dict[str, Any]:
    out = dict(f)
    for blk, col, logged in cols:
        x = out.get(blk)
        if isinstance(x, np.ndarray) and x.ndim == 2 and x.shape[0]:
            x = x.copy()
            x[:, col] = (np.log1p(np.expm1(x[:, col].astype(np.float64)) * scale) if logged
                         else x[:, col].astype(np.float64) * scale).astype(x.dtype)
            out[blk] = x
    return out


class NeutralCounts:
    """`rb_student`'s producer and orderer features with the three raw counts x `FIT_SIZE` / the world's producers
    (module attributes, restored on exit); the shares are computed before, from the true counts."""

    def __enter__(self) -> None:
        from ..train import rb_student as st

        self.saved = (st.producer_features, st.orderer_features)
        pf, of = self.saved

        def producer_features(env: Any, pid: str, view: Any) -> dict[str, Any]:
            return _rescale(pf(env, pid, view), NEUTRAL_COLUMNS["producer"], FIT_SIZE / env.spec_.num_producers)

        def orderer_features(env: Any, agent: str) -> tuple[list, dict[str, Any] | None]:
            slots, f = of(env, agent)
            return slots, (None if f is None else _rescale(f, NEUTRAL_COLUMNS["orderer"],
                                                           FIT_SIZE / env.spec_.num_producers))

        st.producer_features, st.orderer_features = producer_features, orderer_features  # type: ignore[assignment]

    def __exit__(self, *a: Any) -> None:
        from ..train import rb_student as st

        st.producer_features, st.orderer_features = self.saved  # type: ignore[assignment]


def play_job(args: tuple[dict, str]) -> dict[str, Any]:
    """One `s2` play under amendment 2's own-state heads and `acc:exp`, recorded with its intent; `reactive` replaces the
    expansion bit by "cut last cycle"."""
    import torch

    from ..env.decode import decode_producing
    from ..env.producer_turns import default_fund_policy
    from ..env.spaces import ACTION_LOGIT_BOUND as B
    from ..train import rb_dagger_level as L
    from ..train import rb_dagger_level_amend as A
    from ..train import rb_dagger_level_amend2 as A2
    from ..train import rb_level_probe as P
    from ..train import rb_student as st
    from . import rb_teacher_grid as gr
    from .events import rb_record as rr
    from .events import record as erec
    from .fund_trace import producer_roles
    from .runner import run_episode

    job, out = args
    arm = job["arm"]
    torch.set_num_threads(1)
    envs: list[Any] = []
    intent: list[dict[str, Any]] = []
    counts = {"decisions": 0, "bit_on": 0, "placed": 0, "student_bit_on": 0, "other_components_differ": 0}
    by_tier: dict[str, dict[str, float]] = {}
    import contextlib

    with A2.own_state_heads(), rr.recorded(envs), (NeutralCounts() if arm == "neutral" else contextlib.nullcontext()):
        env = L.env_for(job)
        sp, so = A2.load_level(str(REPO / T.S2))
        edge, clip = st.EdgeCount(), st.ClipCount()
        dec = A.ToggleDecode(T.DECODE)
        prod, order, accept = A.decode_policies(dec, intent)(sp, so, edge, clip)
        cut: dict[str, bool] = {}
        roles: dict[str, str] = {}

        def p(e: Any, agent: str) -> Any:
            if not roles:
                roles.update({str(k): v for k, v in producer_roles(e.system).items()})
            pid = e._role[agent][1]
            act = np.asarray(prod(e, agent), dtype=np.float32).copy()
            own = act.copy()
            g_n = e.spec_.num_inputs
            counts["student_bit_on"] += int(act[g_n + 2] > 0)
            on = cut.get(pid, False) if arm == "reactive" else bool(act[g_n + 2] > 0)
            act[g_n + 2] = B if on else -B
            counts["other_components_differ"] += int(any(i != g_n + 2 for i in np.flatnonzero(act != own)))
            view = e.system.producing_agents[pid].view()
            wide = decode_producing(e.spec_, np.asarray(act), P._wide(view))
            got = decode_producing(e.spec_, np.asarray(act), view)
            w, g = sum(wide.replenishments.values()), sum(got.replenishments.values())
            cut[pid] = w > max(0, int(view.headroom))
            counts["decisions"] += 1
            counts["bit_on"] += int(on)
            counts["placed"] += int(got.do_inventory_expansion)
            tier = roles.get(pid, "unknown")
            t = by_tier.setdefault(tier, {"decisions": 0, "wanted": 0.0, "passed": 0.0, "level_sum": 0.0,
                                          "level_n": 0, "cut": 0, "level_sum_unbound": 0.0, "level_n_unbound": 0})
            t["decisions"] += 1
            t["cut"] += int(cut[pid])
            bound = g >= max(0, int(view.headroom))  # `level_from_asks.sql`'s rule on the decoded asks
            t["wanted"] += w
            t["passed"] += g
            x = json.loads(intent[-1]["intent"])
            for gp, lv in x["level_hat"].items():
                if x["wanted"].get(gp, 0) > 0:
                    t["level_sum"] += float(lv)
                    t["level_n"] += 1
                    if not bound:
                        t["level_sum_unbound"] += float(lv)
                        t["level_n_unbound"] += 1
            intent[-1]["seq"] = counts["decisions"] - 1
            return act

        probe, capacity = tr.Probe(), gr.CapacityProbe()
        capacity.attach(env)
        t0 = time.perf_counter()
        run_episode(env, probe.producing(p), probe.ordering(order), seed=int(job["episode"]), action_seed=None,
                    fund_policy=default_fund_policy, accept_policy=accept)
        stats = env.episode_stats
        u = stats["consumer_fulfilled_units"]
        row = tr._row(job | {"job_id": job["job_id"], "kind": "expansion42", "arm": arm, "family": job.get("family")},
                      stats, float(sum(u.values()) if isinstance(u, dict) else u), time.perf_counter() - t0, probe,
                      capacity)
        limits = [pa.inventory_limit for pa in env.system.producing_agents.values() if pa.inventory_limit > 0]
    eid = erec.episode_id(DATASET, job["job_id"])
    work = Path(out) / "event_work" / str(eid)
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=DATASET, job_key=job["job_id"], arm=arm, world=job["world"],
                                          world_seed=int(job["entry"]["world_seed"]), seed=int(job["episode"]),
                                          horizon=int(job["horizon"]), seconds=float(row.get("seconds") or 0.0)),
                 {"decision_intent": intent})
    return dict(row) | {"job_id": job["job_id"], "arm": arm, "arm_counts": counts, "by_tier": by_tier,
                        "limit_end_mean": fmean(limits) if limits else None, "clip": clip.report(),
                        "es_episode_id": str(eid), "es_work": str(work)}


# --- the reading ---


def labeller_levels(dataset: Path) -> tuple[dict[str, dict[str, float]], list[str]]:
    """The labeller's level by world-episode and tier from its own recorded 42 plays: ask + position where the ask is
    positive and the producer-cycle is not `bound` (`level_from_asks.sql`), after the staged copy is verified against
    EXP-0166's committed manifest (`LABELLER42_MANIFEST`; a miss is returned and makes the run `invalid`). Its level is an
    integer (`q:level` asks ceil(L) - position), about half a unit above a continuous L-hat."""
    from .events import store

    man = json.loads((REPO / LABELLER42_MANIFEST).read_text())
    if not dataset.exists():
        return {}, [f"the labeller's 42 dataset is missing: {dataset}"]
    con = store.connect()
    con.execute("SET threads = 1; SET memory_limit = '1GB'")
    problems = [f"labeller dataset: {x}" for x in store.verify(con, dataset, man)]
    if problems:
        return {}, problems
    store.attach_views(con, str(dataset))
    sql = (Path(store.__file__).parent / "analyses" / "level_from_asks.sql").read_text().rstrip().rstrip(";")
    out: dict[str, dict[str, float]] = {}
    for world, ep, tier, lv, n in con.execute(
            f"SELECT world, episode, tier, avg(ask_plus_position), count(*) FROM ({sql}) "
            f"WHERE positive AND NOT bound GROUP BY ALL").fetchall():
        out.setdefault(f"{world}|{int(ep)}", {})[tier] = float(lv)
    return out, []


def count_columns(horizon: int = tr.HORIZON) -> dict[str, Any]:
    """Each count column's definition and its mean over the products (declarers, suppliers) in the 12-producer V worlds
    and the 42-producer worlds of this probe, from their configurations."""
    from ..train import rb_dagger_level as L
    from ..train import rb_imitation as ri

    def mean_declarers(js: Sequence[Mapping[str, Any]]) -> float:
        vals = []
        seen = set()
        for j in js:
            if j["world"] in seen:
                continue
            seen.add(j["world"])
            cfg = ri._entry(j).config()
            per: dict[Any, int] = {}
            for pc in cfg.producer_configs:
                for x in pc.produces:
                    per[x] = per.get(x, 0) + 1
            vals += list(per.values())
        return fmean(vals) if vals else float("nan")

    d12, d42 = mean_declarers(L.v12_jobs(None, horizon)), mean_declarers(T.jobs(horizon))
    return {k: {"name": n, "definition": d, "grows_with_producers": True,
                "mean_declarers_per_product_at_12": round(d12, 3), "mean_declarers_per_product_at_42": round(d42, 3)}
            for k, (n, d) in COUNT_COLUMNS.items()}


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], labeller: Mapping[str, Any],
            dry: bool = False) -> dict[str, Any]:
    refs = T.references()
    ref70 = {rv._key(r): r for r in tr._read(REPO / EXP0170_ROWS) if r["stack"] == "s2"}
    by_id = {r["job_id"]: r for r in rows}
    invalid = [f"{j['job_id']}: no row" for j in plan if j["job_id"] not in by_id]
    for r in rows:
        if r["arm_counts"]["other_components_differ"]:  # zero by construction (only the bit is written); kept as a guard
            invalid.append(f"{r['job_id']}: a component other than the expansion bit differs")
        if not dry:
            ref = refs["present"].get(rv._key(r))
            if ref is None or (ref["demand_digest"], ref["shock_digest"]) != (r["demand_digest"], r["shock_digest"]):
                invalid.append(f"{r['job_id']}: digests differ from the present teacher's row (or none)")
            if r["arm"] == "own":
                e = ref70.get(rv._key(r))
                if e is None or (float(e["units"]), bool(e["dead"])) != (float(r["units"]), bool(r["dead"])):
                    invalid.append(f"{r['job_id']}: own differs from EXP-0170's s2 row")
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid}
    if invalid:
        return doc
    base70 = {rv._key(r): r for r in tr._read(REPO / EXP0170_ROWS) if r["stack"] == "base"}
    per: dict[str, Any] = {}
    for r in rows:
        k = rv._key(r)
        R, lab = refs["R"][k], refs["labeller"].get(k)
        g = r["gate_row"]
        cell = per.setdefault(k, {})
        cell[r["arm"]] = {"units": r["units"], "of_R": r["units"] / R["units"], "dead": bool(r["dead"]),
                          "of_base": r["units"] / base70[k]["units"] if k in base70 else None,
                          "of_labeller": r["units"] / lab["units"] if lab else None,
                          "full_share": float(g["orders_full"]) / max(1.0, float(g["orders_placed"])),
                          "expansions": r["arm_counts"]["placed"], "limit_end_mean": r["limit_end_mean"],
                          "cut_share": {t: (v.get("cut", 0) / v["decisions"] if v["decisions"] else None)
                                        for t, v in r["by_tier"].items()},
                          "wanted_vs_passed": {t: {"wanted": v["wanted"], "passed": v["passed"],
                                                   "passed_share": v["passed"] / v["wanted"] if v["wanted"] else None}
                                               for t, v in r["by_tier"].items()},
                          "level_by_tier": {t: (v["level_sum"] / v["level_n"] if v["level_n"] else None)
                                            for t, v in r["by_tier"].items()},
                          "level_by_tier_unbound": {t: (v["level_sum_unbound"] / v["level_n_unbound"]
                                                        if v.get("level_n_unbound") else None)
                                                    for t, v in r["by_tier"].items()},
                          "labeller_level_by_tier": labeller.get(k)}
    readings, deciding = {}, {}
    for arm, (yes, no) in READINGS.items():
        xs = [v[arm]["of_R"] for v in per.values() if arm in v]
        n_at = sum(x >= LINE for x in xs)
        readings[arm] = yes if n_at >= MIN_WORLD_EPISODES else no
        deciding[arm] = {"line": LINE, "at_line": n_at, "of": len(xs), "needed": MIN_WORLD_EPISODES,
                         "of_R": sorted(round(x, 3) for x in xs)}
    return doc | {"reading": readings, "deciding": deciding,
                  "per_world_episode": per, "count_columns": count_columns(),
                  "note": "play only; s2 trained at 12; the reactive bit a diagnostic, never a candidate policy"}


# --- size ---


def price(job: Mapping[str, Any], ref70: Mapping[str, Mapping[str, Any]]) -> float:
    r = ref70.get(rv._key(job))
    s = float(r["seconds"]) if r else max(float(x["seconds"]) for x in ref70.values())
    return s + T.RECORD_42_S


def size_plan(js: Sequence[Mapping[str, Any]], type_: str = "ccx23") -> dict[str, Any]:
    ref70 = {rv._key(r): r for r in tr._read(REPO / EXP0170_ROWS) if r["stack"] == "s2"}
    w = TYPES[type_]
    cs = [STOP_FACTOR * price(j, ref70) for j in js]
    work = max(sum(cs) / w, max(cs)) + 60.0
    est = (work + SETUP_S) * w / 3600
    guard = STOP_FACTOR * est
    return {"run": guard <= ALLOWANCE, "type": type_, "workers": w, "plays": len(cs), "cpu_s": round(sum(cs), 1),
            "longest_s": round(max(cs), 1), "work_s": round(work, 1), "estimate_vcpu_h": round(est, 3),
            "guard_vcpu_h": round(guard, 2), "stop_s": int(STOP_FACTOR * work), "allowance": ALLOWANCE,
            "rule": "DIAGNOSTICS 61: each play at 1.5 x its EXP-0170 s2 seconds + the recording; guard = 1.5 x estimate"}


# --- run ---


def run(out: Path, js: Sequence[dict], workers: int, source_commit: str, dry: bool, labeller_dataset: Path) -> int:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from .events import rb_record as rr
    from .events import replay, store

    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({"ids": [j["job_id"] for j in js], "horizon": int(js[0]["horizon"])})
                                   + "\n")
    rows_path = out / "rows.jsonl"
    done = {r["job_id"] for r in tr._read(rows_path)}
    ref70 = {rv._key(r): r for r in tr._read(REPO / EXP0170_ROWS) if r["stack"] == "s2"}
    todo = sorted([j for j in js if j["job_id"] not in done], key=lambda j: -price(j, ref70))
    ev = out / "events"
    ev.mkdir(parents=True, exist_ok=True)
    if workers <= 1:
        for j in todo:
            tr._append_row(rows_path, play_job((j, str(ev))))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            for f in as_completed([ex.submit(play_job, (j, str(ev))) for j in todo]):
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
    short = min(rows, key=lambda r: float(r.get("seconds") or 0.0))
    eid = int(short["es_episode_id"])
    tables = replay.load_tables(con, eid)
    replayed, row = replay.replay_episode(tables)
    bad = replay.compare_rows({t: store.read_table(con, t, eid) for t in replay.ev.TABLES}, replayed)
    diff = replay.compare_episode_row(tables["episodes"][0]["row"], row)
    if bad or diff:
        problems.append(f"the replay of {short['job_id']} differs")
    lab, lab_problems = labeller_levels(labeller_dataset)
    problems += lab_problems
    (out / "labeller_levels.json").write_text(json.dumps(lab, indent=1, sort_keys=True) + "\n")
    doc = reading(rows, js, lab, dry)
    doc["labeller_manifest_sha256"] = _sha(REPO / LABELLER42_MANIFEST)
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
    lab = json.loads((out / "labeller_levels.json").read_text())
    new = reading(tr._read(out / "rows.jsonl"), js, lab, bool(old.get("dry_run")))
    keys = ("reading", "deciding", "per_world_episode", "count_columns")
    diff = [k for k in keys if json.dumps(new.get(k), sort_keys=True, default=str) !=
            json.dumps(old.get(k), sort_keys=True, default=str)]
    print("MATCH" if not diff else f"MISMATCH {diff}")
    return 0 if not diff else 2


# --- pre-registration ---


def document() -> dict[str, Any]:
    from ..train import rb_dagger_level_amend2 as A2

    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    return {"format": "rb-prereg-expansion42-v1", "driver": DRIVER, "ruling": "rebuild ruling 71 (the director)",
            "method": __doc__, "arms": list(ARMS), "own_world_episodes": OWN_WORLD_EPISODES, "fit_size": FIT_SIZE,
            "neutral_columns": {k: [list(x) for x in v] for k, v in NEUTRAL_COLUMNS.items()},
            "readings": {k: list(v) for k, v in READINGS.items()}, "line": LINE, "min_world_episodes": MIN_WORLD_EPISODES,
            "dataset": DATASET, "allowance_vcpu_h": ALLOWANCE, "count_columns": COUNT_COLUMNS,
            "labeller_manifest": {LABELLER42_MANIFEST: _sha(REPO / LABELLER42_MANIFEST)},
            "inputs": {p: _sha(REPO / p) for p in (EXP0170_ROWS, T.S2, T.EXP0166_ROWS, T.EXP0166_42_ROWS)},
            "pins": {"rb_transfer42_read": T.PREREG_SHA256, "rb_dagger_level_amend2": A2.PREREG_SHA256},
            "module_sha256": {"rb_transfer42_read": _sha(Path(T.__file__))},
            "x86": True, "source_sha256": hashlib.sha256(body.encode()).hexdigest()}


def _document() -> dict[str, Any]:
    """`document()` in its JSON form (tuples as lists), so it compares equal to the frozen file it writes."""
    return json.loads(json.dumps(document()))


def prereg_problems() -> list[str]:
    if not PREREG_SHA256 or not PREREG.exists():
        return [f"{PREREG.name} is not pinned"]
    raw = PREREG.read_bytes()
    out = [] if hashlib.sha256(raw).hexdigest() == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(raw), _document()
    return out + [f"{PREREG.name}: {k} differs" for k in sorted(set(doc) | set(want)) if doc.get(k) != want.get(k)]


def freeze() -> str:
    text = json.dumps(_document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--labeller-dataset", default=str(LABELLER42_DATASET))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", default="", help="dry run: world names")
    ap.add_argument("--episodes", type=int, default=0, help="dry run: episodes per world")
    ap.add_argument("--horizon", type=int, default=tr.HORIZON)
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        print("[expansion42] refused: --out-dir is required", file=sys.stderr)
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
        if not a.dry_run:
            from ..train import rb_dagger_level as L
            from ..train import rb_dagger_level_amend as A
            from ..train import rb_dagger_level_amend2 as A2

            problems = prereg_problems() + T.prereg_problems() + A2.prereg_problems() + A.prereg_problems() + \
                L.prereg_problems() + L.copied_problems()
            if a.worlds or a.episodes or a.horizon != tr.HORIZON:
                problems.append("a filter needs --dry-run")
            if a.mode == "run" and len(a.source_commit) != 40:
                problems.append("a real run needs a 40-hex --source-commit")
            if a.mode == "run" and not Path(a.labeller_dataset).exists():
                problems.append(f"the labeller's 42 dataset is missing: {a.labeller_dataset}")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                raise ValueError("; ".join(problems))
        js = jobs(a.horizon)
        if a.worlds:
            want = set(a.worlds.split(","))
            js = [j for j in js if j["world"] in want]
        if a.episodes:
            keep: dict[str, list] = {}
            for j in js:
                keep.setdefault(j["world"], [])
                if j["episode"] not in keep[j["world"]] and len(keep[j["world"]]) < a.episodes:
                    keep[j["world"]].append(j["episode"])
            js = [j for j in js if j["episode"] in keep[j["world"]]]
        if a.mode == "size":
            plan = size_plan(js, a.type) | {"prereg_sha256": PREREG_SHA256}
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            return exit_(0 if plan["run"] else 3)
        return exit_(run(out, js, a.workers, a.source_commit, a.dry_run, Path(a.labeller_dataset)))
    except ValueError as exc:
        print(f"[expansion42] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
