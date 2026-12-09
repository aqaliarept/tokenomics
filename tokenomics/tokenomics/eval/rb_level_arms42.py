"""EXP-0178 (rebuild ruling 80; in preparation: the arms and the size wait for the director): play-only level arms on
`s5` at 42. Only the final tier's predicted level L-hat changes, before the position subtraction; everything else in
`s5` stays (the intermediate tier's level, the toggles, the orderer, the learned accept head).

**The decode copy:** `decode_policies_hooked` is `rb_dagger_level_amend.decode_policies` (pinned by EXP-0169's
amendment; its source hash `DECODE_SOURCE_SHA256` is checked, `copied_problems`) with one hook, `level_hook(env, pid, f,
lev) -> lev`, applied to L-hat per input row of `f["inputs"]`; the ask max(0, L-hat - p), the 64x cap
min(64, ask / m) and the env's inventory-headroom fit (ADR-0025) are unchanged. Without a hook it plays `s5` exactly
(the `own` neutrality play).

**The arms' levels** (final-tier producers only, the tier by what the producer declares, `fund_trace.producer_roles`):
- `scale:<k>`: L-hat x k;
- `follow:<k>`: L-hat replaced by k x 3 x the per-cycle input need of the orders routed to the producer, from its own
  view at the producing turn: for input g, the sum over the products x it declares of `ProductRow.recent_routed_qty`
  (domain telemetry `routed_ema`, an EMA, alpha 0.3, of the units routed to it; re-routed orders counted again) times
  `Relations.product_input_required[(x, g)]`. An EMA, not a three-cycle sum (the producer's view holds no record of the
  orders received in the last three cycles; the superviser's (i), pending the director).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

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
        cache[key] = {str(p) for p, t in producer_roles(env.system).items() if t == "final"}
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
    cache: dict = {}

    def hook(env: Any, pid: str, f: dict, lev: np.ndarray) -> np.ndarray:
        if str(pid) not in _finals(env, cache) or not len(lev):
            return lev
        if kind == "scale":
            return lev * factor
        if kind == "follow":
            need = routed_need(env.system.producer_entity_view(pid))
            return np.asarray([factor * FOLLOW_WINDOW * need.get(int(g), 0.0) for g in f["inputs"]], np.float64)
        raise ValueError(f"unknown arm {arm}")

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
    return dict(row) | {"job_id": job["job_id"], "arm": job["arm"],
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
