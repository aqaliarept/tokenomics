"""EXP-0178: play-only level arms on `s5` at 42 (rebuild ruling 80, the director's (i) with (B)). Does `s5` reach the
line at 42 when only its final tier's level changes? Only the final tier's predicted level L-hat changes, before
the position subtraction; everything else in `s5` stays (the intermediate tier's level, the toggles, the orderer, the
learned accept head). Diagnostic arms; none enters a student.

**The decode copy:** `decode_policies_hooked` is `rb_dagger_level_amend.decode_policies` (pinned by EXP-0169's
amendment; its source hash `DECODE_SOURCE_SHA256` is checked, `copied_problems`) with one hook, `level_hook(env, pid, f,
lev) -> lev`, applied to L-hat per input row of `f["inputs"]`; the ask max(0, L-hat - p), the 64x cap
min(64, ask / m) and the env's inventory-headroom fit (ADR-0025) are unchanged. Without a hook it plays `s5` exactly.

**Arms** on EXP-0170's nine 42-producer world-episodes (final-tier producers only, the tier by what the producer
declares, `fund_trace.producer_roles`):
- `own`: `s5` unchanged, the neutrality check on calm-004; its row must equal EXP-0176's `s5` row (units, death, the
  full-order fields, the head's declines and composites), else `invalid`;
- `follow:1`: L-hat replaced by 1 x 3 x the per-cycle input need of the orders routed to the producer, from its own view
  at the producing turn: for input g, the sum over the products x it declares of `ProductRow.recent_routed_qty` times
  `Relations.product_input_required[(x, g)]`. `recent_routed_qty` is domain telemetry (`routed_ema`): an EMA, alpha
  0.3, whose effective weight is about 5 to 6 cycles; it counts a re-routed order again each time it is routed; it is
  what a producer sees today (its view holds no record of the orders received in the last three cycles);
- `scale:1.5`: L-hat x 1.5.

**The reading, each arm on its own (pre-stated, ruling 80):** **`lifts`** when it is at 0.95 of R or more on at least 7
of the 9 world-episodes **and** the mean full-order ratio to R over the nine is 0.95 or more; else `not_lifts` (deaths
named beside). **The pair reading:** `follow:1` lifts only -> **`follow_orders`**; both lift -> **`more_stock_enough`**;
`scale:1.5` lifts only -> **`carrier_suspect`**; neither -> **`neither`** (with the tables, to the director).
Validity (a miss = `invalid`, exit 2): one row per planned play; digests equal to EXP-0176's `s5` rows; `own` equal;
every row's episode in the dataset; the dataset verifies; the head's declines equal `accept_head_by_episode.sql`; the
stock tables' head counts equal to the rows (and `s5`'s own on EXP-0176); EXP-0176's dataset verifies against its
committed manifest; the shortest play replayed exact; the decode copy's drift guard.

**Reported, never deciding:** per arm and world-episode the units and the full-order share against R and against `s5`;
per tier the stock held and the head's declines against `s5`'s own play (`stock_and_head_by_tier.sql` on this dataset
and on EXP-0176's; R's plays at 42 are not in the record, so R enters by its rows only); the two `ws_wide` calm
world-episodes. The dataset's `arm` reads `s5:acc:exp` for every arm: split by `episodes.job_key`.

**Size (DIAGNOSTICS 61):** each play at 1.5 x `s5`'s measured seconds on that world-episode (EXP-0176's V-42 rows) x
the arm's measured overhead (`OVERHEAD`: one horizon-15 sample on calm-004, 0.83 to 0.92 of `own`; priced at 1.0;
`scale:1.5` may run longer at horizon 200, its larger stock; the guard's 18% margin under 2.0 covers it) + the recording
at 42; guard = 1.5 x estimate inside `ALLOWANCE` (2.0 of ruling 77's step).

**The hook fired (validity):** every arm play records how many final-tier decisions the hook changed (`hook`:
final calls, final changed, other calls); an arm play with none changed, or an `own` play that ran a hook, is `invalid`;
a mismatch between the producers' ids and `producer_roles`' keys raises. A full-order ratio to R missing on any of the
nine world-episodes means `lifts` cannot hold (named in `full_ratio_missing`). The pre-registration pins amendments 1
and 2 (their play path and heads run every job) and the module hash of `rb_orderer_swap42.py` (its helpers run here:
any later edit there voids this pre-registration).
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
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

DRIVER = "tokenomics.eval.rb_level_arms42"
FORMAT = "rb-level-arms42-v1"
DATASET = "EXP-0178-level-arms42"
ARMS = ("own", "follow:1", "scale:1.5")
PAIR = {(True, False): "follow_orders", (True, True): "more_stock_enough", (False, True): "carrier_suspect",
        (False, False): "neither"}  # (follow:1 lifts, scale:1.5 lifts)
LINE, MIN_AT, FULL_LINE = 0.95, 7, 0.95
OVERHEAD = {"own": 1.0, "follow:1": 1.0, "scale:1.5": 1.0}  # measured 0.83 / 0.91 of own at horizon 15; priced at 1.0
ALLOWANCE = 2.0  # ruling 80 (of ruling 77's step, 3.991 left)
TYPES = {"ccx13": 2, "ccx23": 4}
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_level_arms42_v1.json"
PREREG_SHA256 = "e0fdfd4192cb0f48fcddb70c916b7e1e6e4288b2c3d97556c0fa93cd5f0a2113"
DECODE_SOURCE_SHA256 = "da161538ed7c2494c08df07cb46e8fc56def40c9b9ad18301bb0f3cbbe9e524d"  # amend.decode_policies
FOLLOW_WINDOW = 3  # cycles: the label's window (ruling 77)
LevelHook = Callable[[Any, str, dict, np.ndarray], np.ndarray]


def copied_problems() -> list[str]:
    from ..train import rb_dagger_level_amend as A

    got = hashlib.sha256(inspect.getsource(A.decode_policies).encode()).hexdigest()
    return [] if got == DECODE_SOURCE_SHA256 else [f"rb_dagger_level_amend.decode_policies changed since it was "
                                                   f"copied ({DECODE_SOURCE_SHA256[:12]} -> {got[:12]})"]


def decode_policies_hooked(decode: Any, sink: list | None = None, level_hook: LevelHook | None = None) -> Any:
    """`rb_dagger_level_amend.decode_policies` (copied; drift guard `copied_problems`) with `level_hook` on L-hat."""
    from ..train import rb_dagger_level as L
    from ..train import rb_dagger_level_amend as A

    def policies(sp: Any, so: Any, edge: Any = None, clip: Any = None) -> tuple[Any, Any, Any]:
        import torch

        from ..env.producer_turns import default_accept_policy
        from ..env.spaces import ACTION_LOGIT_BOUND as B
        from ..train import rb_student_v2 as v2

        _p, order, _a = v2.policies(sp, so, None, clip)
        sp.eval()

        def prod(env: Any, agent: str) -> np.ndarray:
            pid = env._role[agent][1]
            f = v2.producer_features(env, pid, env.system.producer_entity_view(pid), sp)
            if clip is not None:
                clip.add("producer", sp.norm, f)
            with torch.no_grad():
                gates, raw, p, m = L.heads_batch(sp, [L._strip_copies(f, sp.copies)])
                lev = sp.level_over_m(raw).numpy().astype(np.float64) * m if raw.shape[0] else np.zeros(0)
            if level_hook is not None:  # the copy's one change: the arm's level, before the position subtraction
                lev = level_hook(env, pid, f, lev)
            s = env.spec_
            top = L.ACT_TOP if s.replenish_bound == "headroom" else 1.0
            mr = float(max(1, s.max_replenish[pid]))
            act = np.zeros(s.producing_action_dim, dtype=np.float32)
            wanted, levels = {}, {}
            for gp, lv, pos in zip(f["inputs"], lev, p):
                if gp in s.input_index:
                    ask = max(0.0, float(lv) - float(pos))
                    frac = ask / mr
                    if edge is not None:
                        edge.n += 1
                        edge.edge += int(frac >= top)
                    act[s.input_index[gp]] = min(top, frac) * B if ask > 0 else -B
                    wanted[str(int(gp))] = int(round(min(top, frac) * mr)) if ask > 0 else 0
                    levels[str(int(gp))] = round(float(lv), 4)
            c = int(env.system.cycle_counter)
            fired, prob = decode.bits(pid, c, gates.numpy()[0])
            g_n = s.num_inputs
            act[g_n:g_n + 3] = np.where(np.asarray(fired), B, -B)
            if sink is not None:
                sink.append({"cycle": c, "agent": pid, "role": "producer", "intent": json.dumps(
                    {"wanted": wanted, "level_hat": levels, "p": [round(x, 6) for x in prob], "fired": fired,
                     "acc": {str(k): round(decode.acc.get((pid, k), A.ACC_START), 6)
                             for k in A.ACC_BITS[decode.decode]}},
                    sort_keys=True)})
            return act

        return prod, order, default_accept_policy

    return policies


def _finals(env: Any, cache: dict) -> set[str]:
    key = id(env.system)
    if key not in cache:
        from .fund_trace import producer_roles

        cache.clear()
        finals = {str(p) for p, t in producer_roles(env.system).items() if t == "final"}
        ids = {str(p) for p in env.system.producing_agents}
        if not finals or not finals <= ids:  # a key mismatch must not pass silently (the review)
            raise ValueError(f"producer_roles' final producers {sorted(finals)[:3]} are not the system's producer ids")
        cache[key] = finals
    return cache[key]


def routed_need(view: Any) -> dict[int, float]:
    """Per input product g, the producer's per-cycle input need of the orders routed to it, from its own view: the sum
    over its product rows x of `recent_routed_qty` x `Relations.product_input_required[(x, gi)]` (row positions)."""
    out: dict[int, float] = {}
    for (xi, gi), n in view.relations.product_input_required.items():
        g = int(view.input_rows[gi].input_product)
        out[g] = out.get(g, 0.0) + float(view.product_rows[xi].recent_routed_qty) * float(n)
    return out


def level_hook(arm: str) -> LevelHook | None:
    """The arm's hook: None for `own`; `scale:<k>`; `follow:<k>` (module docstring)."""
    if arm == "own":
        return None
    kind, k = arm.split(":")
    factor = float(k)
    if kind not in ("scale", "follow"):
        raise ValueError(f"unknown arm {arm}")
    cache: dict = {}
    stats = {"final_calls": 0, "final_changed": 0, "other_calls": 0}

    def hook(env: Any, pid: str, f: dict, lev: np.ndarray) -> np.ndarray:
        if str(pid) not in _finals(env, cache) or not len(lev):
            stats["other_calls"] += 1
            return lev
        stats["final_calls"] += 1
        if kind == "scale":
            new = lev * factor
        else:
            need = routed_need(env.system.producer_entity_view(pid))
            new = np.asarray([factor * FOLLOW_WINDOW * need.get(int(g), 0.0) for g in f["inputs"]], np.float64)
        stats["final_changed"] += int(not np.array_equal(new, lev))
        return new

    hook.stats = stats  # type: ignore[attr-defined]
    return hook


def play(job: dict, out: str, models: str, head_path: str, dataset: str) -> dict[str, Any]:
    """One `s5` play (its accept head) with the arm's level hook, on amendment 1's play path (its decode policies
    replaced for the job by the hooked copy, restored after); the head's declines in `accept_head`."""
    from ..train import rb_accept_head as H
    from ..train import rb_dagger_level_amend as A
    from ..train import rb_dagger_level_amend2 as A2
    from .events import driver_tables, store

    pol = H.StudentAccept(H.load_head(head_path))
    hook = level_hook(job["arm"])
    orig = A.decode_policies

    def wrapped(dec: Any, intent: list) -> Any:
        build = decode_policies_hooked(dec, intent, hook)

        def f(*a: Any) -> Any:
            prod, order, _default = build(*a)
            return prod, order, pol

        return f

    A.decode_policies = wrapped  # type: ignore[assignment]
    try:
        with A2.own_state_heads():
            A.DATASET = dataset  # inside: `own_state_heads` sets amendment 2's name on entry
            row = A.play_labelled((job, models, "acc:exp", out, job["arm"], False))
    finally:
        A.decode_policies = orig  # type: ignore[assignment]
    if pol.rows:
        w = store.SegmentWriter(Path(row["es_work"]))
        driver_tables.write(w, int(row["es_episode_id"]), {"accept_head": [dict(r, seq=i)
                                                                           for i, r in enumerate(pol.rows)]})
        w.close()
    hs = dict(getattr(hook, "stats", {"final_calls": 0, "final_changed": 0, "other_calls": 0}))
    return dict(row) | {"job_id": job["job_id"], "arm": job["arm"], "hook": hs,
                        "head_declines": int(sum(r["declined"] for r in pol.rows)),
                        "head_composites": int(sum(r["composites"] for r in pol.rows))}


def timing(arms: tuple[str, ...], horizon: int = 15, world_episode: str = "rb-v-ws_loaded-42-calm-004|1654544087",
           out: str = "/srv/research/scratch/level-arms-timing") -> dict[str, Any]:
    """Each arm's play seconds on one world-episode at a short horizon, against `own`'s (the orderer overhead's
    method, EXP-0177): the size's measured factor per arm."""
    from . import rb_orderer_swap42 as S
    from . import rb_transfer42_read as T

    js = [j for j in T.jobs(horizon) if j["stack"] == "s2" and f"{j['world']}|{int(j['episode'])}" == world_episode]
    res = {}
    for arm in ("own", *arms):
        j = dict(js[0]) | {"arm": arm, "job_id": f"{arm}|{world_episode}", "kind": "levelarms42"}
        t0 = time.perf_counter()
        r = play(j, out, str(S.REPO / S.S5), str(S.REPO / S.S5_HEAD), "EXP-0178-timing")
        res[arm] = {"wall": round(time.perf_counter() - t0, 2), "seconds": r["seconds"], "units": r["units"]}
    own = res["own"]["seconds"]
    return {"horizon": horizon, "world_episode": world_episode, "arms": res,
            "overhead": {a: round(v["seconds"] / own, 3) for a, v in res.items()}}


# --- the driver ---


def _S() -> Any:
    from . import rb_orderer_swap42 as S

    return S


def _key(x: Mapping[str, Any]) -> str:
    return f"{x['world']}|{int(x['episode'])}"


def jobs(horizon: int | None = None) -> list[dict]:
    from . import rb_teacher_read as tr
    from . import rb_transfer42_read as T

    out = []
    for j in T.jobs(horizon or tr.HORIZON):
        if j["stack"] != "s2":
            continue
        for arm in ARMS:
            if arm == "own" and _key(j) not in _S().OWN_WORLD_EPISODES:
                continue
            out.append(dict(j) | {"job_id": f"{arm}|{_key(j)}", "arm": arm, "kind": "levelarms42"})
    return out


def play_job(args: tuple[dict, str, str, str]) -> dict[str, Any]:
    job, out, models, head = args
    import torch

    torch.set_num_threads(1)
    return play(job, out, models, head, DATASET)


def arm_reading(rows: Mapping[str, Mapping[str, Any]], refs: Mapping[str, Any], n: int = 9) -> dict[str, Any]:
    """`lifts` / `not_lifts` for one arm: at 0.95 of R on at least 7 of the n, and the mean full-order ratio to R."""
    from . import rb_teacher_read as tr

    of_r, full = {}, {}
    for k, r in rows.items():
        R = refs["R"].get(k)
        if R is None:
            continue
        of_r[k] = float(r["units"]) / float(R["units"])
        fs, fr = tr._full_share(r), tr._full_share(R)
        full[k] = fs / fr if fs is not None and fr else None
    at = sum(v >= LINE for v in of_r.values())
    missing = sorted(k for k in rows if full.get(k) is None)
    mean_full = None if missing or not full else sum(full.values()) / len(full)  # all n ratios, else no mean
    lifts = len(of_r) == n and at >= MIN_AT and mean_full is not None and mean_full >= FULL_LINE
    return {"reading": "lifts" if lifts else "not_lifts", "at_line": at, "of": len(of_r), "needed": MIN_AT,
            "mean_full_ratio": mean_full, "full_line": FULL_LINE, "full_ratio_missing": missing,
            "deaths": sorted(k for k, r in rows.items() if r["dead"]), "of_R": of_r, "full_ratio_to_R": full}


def _ratio(a: float | None, b: float | None) -> float | None:
    return a / b if a is not None and b else None


def hook_problems(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """The hook fired: every arm play changed the level of final-tier decisions and never touched another tier's
    (non-final calls pass through by construction; `own` has no hook)."""
    out = []
    for r in rows:
        h = r.get("hook") or {}
        if r["arm"] == "own":
            if h.get("final_calls", 0) or h.get("final_changed", 0):
                out.append(f"{r['job_id']}: own ran a hook")
        elif not h.get("final_changed"):
            out.append(f"{r['job_id']}: the hook changed no final-tier level")
    return out


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], dry: bool = False,
            s5: Mapping[str, Mapping[str, Any]] | None = None, refs: Mapping[str, Any] | None = None
            ) -> dict[str, Any]:
    from ..train import rb_dagger_42 as D
    from . import rb_teacher_read as tr

    S = _S()
    s5 = s5 if s5 is not None else S._s5_rows()
    by_id = {r["job_id"]: r for r in rows}
    invalid = [f"{j['job_id']}: no row" for j in plan if j["job_id"] not in by_id]
    for r in rows:
        ref = s5.get(_key(r))
        if not dry and (ref is None or (ref["demand_digest"], ref["shock_digest"]) !=
                        (r["demand_digest"], r["shock_digest"])):
            invalid.append(f"{r['job_id']}: digests differ from s5's EXP-0176 row (or none)")
        if not dry and r["arm"] == "own" and (ref is None or S._own_fields(ref) != S._own_fields(r)):
            invalid.append(f"{r['job_id']}: own differs from s5's EXP-0176 row")
    invalid += copied_problems() + hook_problems(rows)
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid}
    if invalid:
        return doc
    refs = refs if refs is not None else D.v42_refs()
    arms: dict[str, Any] = {}
    for arm in ARMS[1:]:
        ar = {_key(r): r for r in rows if r["arm"] == arm}
        if not ar:
            continue
        rd = arm_reading(ar, refs, 9 if not dry else len(ar))
        rd["per_world_episode"] = {k: {"units": r["units"], "of_s5": float(r["units"]) / float(s5[k]["units"])
                                       if k in s5 else None, "dead": bool(r["dead"]),
                                       "full_ratio_to_s5": _ratio(tr._full_share(r), tr._full_share(s5[k]))
                                       if k in s5 else None, "hook": r.get("hook"),
                                       "head_declines": r.get("head_declines"),
                                       "head_composites": r.get("head_composites")} for k, r in sorted(ar.items())}
        rd["calm_wide"] = {k: rd["per_world_episode"].get(k) for k in S.CALM_WIDE}
        arms[arm] = rd
    pair = None
    if "follow:1" in arms and "scale:1.5" in arms:
        pair = PAIR[(arms["follow:1"]["reading"] == "lifts", arms["scale:1.5"]["reading"] == "lifts")]
    return doc | {"arms": arms, "pair_reading": pair}


def size_plan(js: Sequence[Mapping[str, Any]], type_: str = "ccx13") -> dict[str, Any]:
    from . import rb_transfer42_read as T

    S = _S()
    w = TYPES[type_]
    s5 = S._s5_rows()
    cs = [S.STOP_FACTOR * (float(s5[_key(j)]["seconds"]) * OVERHEAD[j["arm"]] + T.RECORD_42_S) for j in js]
    work = max(sum(cs) / w, max(cs)) + 60.0
    est = (work + S.SETUP_S) * w / 3600
    guard = S.STOP_FACTOR * est
    return {"run": guard <= ALLOWANCE, "type": type_, "workers": w, "plays": len(cs), "cpu_s": round(sum(cs), 1),
            "longest_s": round(max(cs), 1), "work_s": round(work, 1), "estimate_vcpu_h": round(est, 3),
            "guard_vcpu_h": round(guard, 3), "stop_s": int(S.STOP_FACTOR * work), "allowance": ALLOWANCE,
            "overhead": dict(OVERHEAD), "priced_on": S.S5_V42,
            "rule": "DIAGNOSTICS 61: each play at 1.5 x its measured seconds + the recording; guard = 1.5 x estimate"}


def run(out: Path, js: Sequence[dict], workers: int, source_commit: str, dry: bool, models: str, head: str,
        exp0176_dataset: Path) -> int:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from ..train import rb_dagger_42c as C
    from . import rb_teacher_read as tr
    from .events import driver_tables, replay, store
    from .events import rb_record as rr

    S = _S()
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({"ids": [j["job_id"] for j in js], "horizon": int(js[0]["horizon"])})
                                   + "\n")
    rows_path = out / "rows.jsonl"
    done = {r["job_id"] for r in tr._read(rows_path)}
    s5 = S._s5_rows()
    todo = sorted([j for j in js if j["job_id"] not in done], key=lambda j: -float(s5[_key(j)]["seconds"]))
    ev = out / "events"
    ev.mkdir(parents=True, exist_ok=True)
    if workers <= 1:
        for j in todo:
            tr._append_row(rows_path, play_job((j, str(ev), models, head)))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            for fu in as_completed([ex.submit(play_job, (j, str(ev), models, head)) for j in todo]):
                tr._append_row(rows_path, fu.result())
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
        ver = store.verify(con176, exp0176_dataset, json.loads((S.REPO / S.EXP0176_MANIFEST).read_text()))
        if ver:
            problems += [f"EXP-0176 dataset: {x}" for x in ver]
            con176 = None
        else:
            store.attach_views(con176, str(exp0176_dataset))
            driver_tables.attach_views(con176, str(exp0176_dataset))
    elif not dry:
        problems.append(f"EXP-0176's dataset is missing: {exp0176_dataset}")
    doc = reading(rows, js, dry)
    doc["stock_and_head"] = S.stock_tables(con, rows, con176)
    doc["stock_query"] = "eval/events/analyses/stock_and_head_by_tier.sql"
    problems += S.head_problems(doc["stock_and_head"], rows, {k: v for k, v in s5.items()
                                                               if k in {_key(r) for r in rows}})
    if problems:
        doc |= {"status": "invalid", "invalid": list(doc.get("invalid") or []) + problems}
    doc |= {"dry_run": dry, "source_commit": source_commit,
            "events": {"manifest_sha256": store.manifest_sha256(man), "verify": "MATCH" if not problems else problems,
                       "replay": {"job_id": short["job_id"], "exact": not bad and not diff}}}
    (out / "reading.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    return 0 if doc["status"] == "valid" else 2


def recompute(out: Path) -> int:
    from . import rb_teacher_read as tr

    old = json.loads((out / "reading.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    js = [j for j in jobs(int(plan["horizon"])) if j["job_id"] in set(plan["ids"])]
    new = reading(tr._read(out / "rows.jsonl"), js, bool(old.get("dry_run")))
    diff = [k for k in ("status", "arms", "pair_reading") if json.dumps(new.get(k), sort_keys=True, default=str) !=
            json.dumps(old.get(k), sort_keys=True, default=str)]
    print("MATCH" if not diff else f"MISMATCH {diff}")
    return 0 if not diff else 2


def document() -> dict[str, Any]:
    from ..train import rb_accept_head as H
    from ..train import rb_dagger_42c as C
    from ..train import rb_dagger_level_amend as A
    from ..train import rb_dagger_level_amend2 as A2
    from .events import driver_tables

    S = _S()
    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    an = Path(driver_tables.__file__).parent / "analyses"
    return json.loads(json.dumps({
        "format": "rb-prereg-level-arms42-v1", "driver": DRIVER,
        "ruling": "rebuild ruling 80 (the director: (i) with (B))",
        "method": __doc__, "arms": list(ARMS), "pair": {f"{a}|{b}": v for (a, b), v in PAIR.items()}, "line": LINE,
        "min_at": MIN_AT, "full_line": FULL_LINE, "dataset": DATASET, "allowance_vcpu_h": ALLOWANCE,
        "overhead": dict(OVERHEAD), "follow_window": FOLLOW_WINDOW, "decode_source_sha256": DECODE_SOURCE_SHA256,
        "inputs": {p: hashlib.sha256((S.REPO / p).read_bytes()).hexdigest()
                   for p in (S.S5, S.S5_HEAD, S.S5_V42, S.EXP0176_MANIFEST)},
        "pins": {"dagger42c": C.PREREG_SHA256, "orderer_swap42": S.PREREG_SHA256, "amend1": A.PREREG_SHA256,
                 "amend2": A2.PREREG_SHA256},
        "module_sha256": {"rb_accept_head": hashlib.sha256(Path(H.__file__).read_bytes()).hexdigest(),
                          "rb_orderer_swap42": hashlib.sha256(Path(S.__file__).read_bytes()).hexdigest(),
                          **{q: hashlib.sha256((an / q).read_bytes()).hexdigest()
                             for q in ("stock_and_head_by_tier.sql", "accept_head_by_episode.sql")}},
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
    from . import rb_teacher_read as tr

    S = _S()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx13", choices=tuple(TYPES))
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--models", default=str(S.REPO / S.S5))
    ap.add_argument("--head", default=str(S.REPO / S.S5_HEAD))
    ap.add_argument("--exp0176-dataset", default=str(S.EXP0176_DATASET))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=tr.HORIZON)
    ap.add_argument("--plays", type=int, help="dry run: the first n plays")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        print("[levelarms42] refused: --out-dir is required", file=sys.stderr)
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
            problems = prereg_problems() + copied_problems()
            if a.plays is not None or a.horizon != tr.HORIZON or Path(a.models) != S.REPO / S.S5 or \
                    Path(a.head) != S.REPO / S.S5_HEAD:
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
        print(f"[levelarms42] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
