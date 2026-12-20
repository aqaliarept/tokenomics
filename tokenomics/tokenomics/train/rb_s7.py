"""rebuild-learned-stack task 5.6 (rebuild ruling 88, settled at ce10bf17 and 3c208570): the refit `s7`, `s6` taught the
arm `buf:peak` (EXP-0192 / EXP-0193: the level target of both composite tiers floored at F_i = 2 x the largest routed
input need of the 14 cycles before, and the expansion toggle pressed where a floor binds and the floored targets pass
0.8 of the inventory limit).

**The units (3c208570, questions 1-2).** `s6`'s producer (EXP-0179's `RoutedNeedProducer`) with two units, each off at
its start parameters so `s7` equals `s6` bit for bit there:
- **level:** in level units (L / m), L'/m = L-hat/m + g * relu(k * z_i + c - L-hat/m), z_i = peak_i / m
  (`rb_need_tracker`: the window's largest routed need of input i, own state; the record column `peak14`). Start
  g = 0, k = 1, c = 0; the arm's target is exact at g = 1, k = 2, c = 0. In the raw scale of form A (L-hat / m =
  expm1(raw)) a row the unit lifts reads raw' = log1p(L'/m); a row it does not lift keeps raw unchanged.
- **expansion toggle:** logit_2 += g_t * relu(`TOG_SCALE` * (w * binds * load + b)), g_t >= 0 (3c208570's form with a fixed
  scale inside the ramp, an equivalent form: the press must be steep at the line and Adam cannot move w by 10^3), binds = whether some row's k * z + c exceeds its
  L-hat / m, load = sum over the decision's rows of max(L-hat/m, k * z + c) * m over the inventory limit (0 without a
  limit), both computed from the head's own output (detached). Start g_t = 0, w = 1, b = -1; the rule is
  w * load > 0.8 where a floor binds, i.e. the threshold -b / w (reported) at 0.8.

**The labels (questions 3-4):** what the arm played: level T_i / m = max(L-hat_i, F_i) / m on every producer's input
rows (primal producers have none); toggles = `s6`'s decoded bits with the expansion bit pressed by the 0.8 rule. Every
other head and the orderer are frozen; the fit moves the six unit parameters only (`TRAINABLE`).

**The round (question 5):** the arm's rollouts on fresh training draws (`rb_s7_worlds`), records written by the arm's
play (`eval/buffer_check.floored_policies(records=...)`), events recorded. **Fidelity (question 7)** is read inside
`s7`'s development read by reuse, per cell, against EXP-0193's rows."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from . import rb_dagger_42d as R42
from . import rb_dagger_level as L
from . import rb_dagger_level_amend2 as A2
from . import rb_need_tracker as T

START = {"floor_g": 0.0, "floor_k": 1.0, "floor_c": 0.0, "tog_g": 0.0, "tog_w": 1.0, "tog_b": -1.0}
# The review of 5.6: both gains are held >= 0 (clamped after every step), so a unit can only lift the level and raise
# the expansion logit; the press starts with its threshold above the line (-b / w = 1 > 0.8), so its first gradient
# on g comes from the states whose load passes 1 (nearly all pressed), not from the many states where a floor binds
# and the label is 0. w is held >= `W_MIN` so the threshold keeps its sign.
NONNEGATIVE = ("floor_g", "tog_g")
W_MIN = 1.0e-3
LABEL = {"floor_g": 1.0, "floor_k": T.PEAK, "floor_c": 0.0}  # the arm's level target, exactly
TRAINABLE = tuple(START)  # the fit moves these only (ruling 88: every other head frozen)
EXPANSION = 2  # the expansion toggle's index in the gate logits
TOG_SCALE = 1.0e3  # the press's fixed slope factor (an equivalent form of 3c208570's g * relu(w x + b))


def _s7_class() -> Any:
    import torch
    from torch import nn

    base = R42._rn_class()

    class S7Producer(base):  # type: ignore[misc, valid-type]
        """`s6`'s producer with the floor unit on the level and the press unit on the expansion toggle."""

        s7 = True

        def __init__(self, *a: Any, **k: Any) -> None:
            super().__init__(*a, **k)
            for name, v in START.items():
                setattr(self, name, nn.Parameter(torch.tensor(float(v))))

        def units(self) -> dict[str, float]:
            return {name: float(getattr(self, name).detach()) for name in START}

    return S7Producer


def widen_s7(sp: Any) -> Any:
    """`s6` with the two units at their start parameters (its own weights copied)."""
    net = _s7_class()(copies=sp.copies, form=sp.form, b0=float(sp.b0))
    if sp.turn is not None:
        net.add_turn_heads(**sp.turn.config())
    state = {k: v.clone() for k, v in sp.state_dict().items()}
    for name in START:
        state[name] = getattr(net, name).detach().clone()
    net.load_state_dict(state)
    return net


def set_units(net: Any, values: Mapping[str, float]) -> None:
    import torch

    with torch.no_grad():
        for name, v in values.items():
            getattr(net, name).fill_(float(v))


def constrain(net: Any) -> None:
    """The gains >= 0 and w >= `W_MIN` (after every step of a fit)."""
    import torch

    with torch.no_grad():
        for name in NONNEGATIVE:
            getattr(net, name).clamp_(min=0.0)
        net.tog_w.clamp_(min=W_MIN)


def _z(fs: Sequence[Mapping[str, Any]], m: np.ndarray) -> np.ndarray:
    """z per input row: the record's (or the live view's) `peak14` over m; 0 where a view carries none."""
    parts = [np.asarray(f.get("peak14", np.zeros(len(f["inputs"]))), np.float64) for f in fs]
    peak = np.concatenate(parts) if parts else np.zeros(0)
    return peak / np.maximum(1.0, m)


def heads_batch(net: Any, fs: Sequence[Mapping[str, Any]]) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    """`rb_dagger_42d.heads_batch` (s6's) with the two units on an `s7` net. `net.fitting` (the fit's branch, as `loss_cached` computes it; set to compare the two) selects
    the fit's lifted branch: there a row below its floor takes it at any gain, so the gain has a gradient at 0; in a play
    only a row the unit lifts (d > 0). The gains are held >= 0, so the two coincide wherever g > 0."""
    import torch

    gates, raw, p, m = R42.heads_batch(net, fs)
    if not getattr(net, "s7", False) or not raw.shape[0]:
        return gates, raw, p, m
    if net.form != "A":
        raise ValueError("the floor unit is written for form A (s6's)")
    y = net.level_over_m(raw)
    z = torch.from_numpy(_z(fs, m).astype(np.float32))
    floor = net.floor_k * z + net.floor_c
    d = net.floor_g * torch.relu(floor - y)
    # a row the unit does not lift keeps raw, bit for bit (so the start plays `s6`); in a fit the rows below their floor
    # take the lifted branch at any gain, so the gain has a gradient at 0
    lifting = (floor - y > 0) if getattr(net, "fitting", False) else (d > 0)
    raw2 = torch.where(lifting, torch.log1p(y + d), raw)
    seg = torch.from_numpy(np.repeat(np.arange(len(fs)), [len(f["inputs"]) for f in fs]).astype(np.int64))
    with torch.no_grad():
        yd, fd = y.detach().double(), floor.detach().double()
        binds = torch.zeros(len(fs), dtype=torch.float64).index_add_(0, seg, (fd > yd).double()).clamp(max=1.0)
        tot = torch.zeros(len(fs), dtype=torch.float64).index_add_(
            0, seg, torch.maximum(yd, fd) * torch.from_numpy(np.asarray(m, np.float64)))
        g = np.stack([np.asarray(f["global"], np.float64)[0] for f in fs])
        lim = torch.from_numpy(np.round(np.expm1(g[:, A2.COL_LIMIT])))
        load = torch.where(lim > 0, tot / lim.clamp(min=1.0), torch.zeros_like(tot))
    press = net.tog_g * torch.relu(TOG_SCALE * (net.tog_w * (binds * load).float() + net.tog_b))
    gates2 = gates.clone()
    gates2[:, EXPANSION] = gates[:, EXPANSION] + press
    return gates2, raw2, p, m


def load_s7(path: str) -> tuple[Any, Any]:
    import torch

    from . import rb_student_v2 as v2

    d = torch.load(path, weights_only=True)
    if not d.get("s7"):
        return R42.load_level(path)
    sp = _s7_class()(copies=d["producer_copies"], form=d["form"], b0=d["b0"])
    if d.get("turn"):
        sp.add_turn_heads(**d["turn"])
    sp.load_state_dict(d["producer"])
    so = v2.StudentV2Orderer(copies=d["orderer_copies"])
    so.load_state_dict(d["orderer"])
    return sp, so


def save_s7(path: Any, sp: Any, so: Any) -> str:
    import torch

    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"producer": sp.state_dict(), "orderer": so.state_dict(), "producer_copies": sp.copies,
                "orderer_copies": so.copies, "form": sp.form, "b0": float(sp.b0),
                "turn": sp.turn.config() if sp.turn is not None else None, "own_state": True, "routed_need": True,
                "s7": bool(getattr(sp, "s7", False)), "units": sp.units() if getattr(sp, "s7", False) else None}, path)
    return R42._sha(path)


@contextlib.contextmanager
def s7_heads() -> Iterator[None]:
    """`rb_dagger_42d.routed_need_heads` with this module's heads, loader and saver on top (restored after)."""
    with R42.routed_need_heads():
        saved = (L.heads_batch, L.load_level, L.save_level)
        L.heads_batch, L.load_level, L.save_level = heads_batch, load_s7, save_s7  # type: ignore[assignment]
        try:
            yield
        finally:
            L.heads_batch, L.load_level, L.save_level = saved  # type: ignore[assignment]


@contextlib.contextmanager
def tracked_features(tracker: T.NeedTracker) -> Iterator[None]:
    """The producer's features carry `peak14` from its own tracker (the live form of the record column)."""
    from . import rb_student_v2 as v2

    orig = v2.producer_features

    def features(env: Any, pid: str, view: Any, *a: Any, **k: Any) -> Any:
        f = orig(env, pid, view, *a, **k)
        return f | T.record_columns(tracker, pid, int(env.system.cycle_counter), f)

    v2.producer_features = features  # type: ignore[assignment]
    try:
        yield
    finally:
        v2.producer_features = orig  # type: ignore[assignment]


def s7_play(job: Mapping[str, Any], env: Any, monitor: Any, pair: tuple[str, str], sink: list | None = None) -> None:
    """One episode of `s7` (`gate_rebuilt.play`'s policies and run with `s7`'s heads, its own need tracker fed at
    the accept turn, `s5`'s accept head as `s6` plays it)."""
    import torch

    from ..env.producer_turns import default_fund_policy
    from ..eval.gate_rebuilt import DECODE
    from ..eval.rb_accept12_probe import _accept_replaced
    from ..eval.runner import run_episode
    from . import rb_accept_head as H
    from . import rb_dagger_level_amend as A
    from . import rb_student as st

    models, head = pair
    torch.set_num_threads(1)
    pol = H.StudentAccept(H.load_head(str(head)))
    tracker = T.NeedTracker()

    def accept(env_: Any, agent: str) -> Any:
        pid = env_._role[agent][1]
        tracker.record(pid, int(env_.system.cycle_counter), env_.system.producing_agents[pid].bids)
        return pol(env_, agent)

    with s7_heads(), _accept_replaced(pol), L._Patched(), tracked_features(tracker):
        sp, so = load_s7(str(models))
        intent: list[dict[str, Any]] = []  # the decode's pre-decode intent (`decision_intent`, ruling 68)
        prod, order, _accept = A.decode_policies(A.ToggleDecode(DECODE), intent)(sp, so, st.EdgeCount(),
                                                                                 st.ClipCount())
        run_episode(env, prod, order, seed=int(job["episode"]), action_seed=None, monitor=monitor,
                    fund_policy=default_fund_policy, accept_policy=accept)
    if sink is not None:
        sink.extend(dict(r, seq=i) for i, r in enumerate(intent))


# --- the fit (5.8; the six unit parameters on the round's records) ---


def unit_report(net: Any) -> dict[str, float]:
    u = net.units()
    return u | {"threshold": (-u["tog_b"] / u["tog_w"]) if u["tog_w"] else math.nan}


def cache(net: Any, recs: Sequence, batch: int = 512) -> dict[str, Any]:
    """`s6`'s frozen outputs on the records, once (every weight but the six units is frozen, so the fit needs them
    only once): the gate logits and the raw level per input row, z and m per row, each row's decision, the decision's
    inventory limit, and the labels. `loss_cached` on it equals `rb_dagger_level.level_losses` (gates + inputs) on the
    records at any unit values (a test)."""
    import torch

    gates, raws, zs, ms, segs, lims = [], [], [], [], [], []
    off = 0
    with torch.no_grad():
        for i in range(0, len(recs), batch):
            fs = [f for f, _ in recs[i:i + batch]]
            g, r, _p, m = R42.heads_batch(net, fs)
            gates.append(g)
            raws.append(r)
            zs.append(torch.from_numpy(_z(fs, m).astype(np.float32)))
            ms.append(torch.from_numpy(np.asarray(m, np.float64)))
            segs.append(torch.from_numpy(off + np.repeat(np.arange(len(fs)), [len(f["inputs"]) for f in fs])
                                         .astype(np.int64)))
            gl = np.stack([np.asarray(f["global"], np.float64)[0] for f in fs])
            lims.append(torch.from_numpy(np.round(np.expm1(gl[:, A2.COL_LIMIT]))))
            off += len(fs)
    return {"n": len(recs), "gates": torch.cat(gates), "raw": torch.cat(raws), "z": torch.cat(zs),
            "m": torch.cat(ms), "seg": torch.cat(segs), "lim": torch.cat(lims),
            "tog": torch.from_numpy(np.stack([y["toggles"] for _, y in recs]).astype(np.float32)),
            "y": torch.from_numpy(np.concatenate([y["level"] for _, y in recs]).astype(np.float32)),
            "mask": torch.from_numpy(np.concatenate([y["mask"] for _, y in recs]).astype(np.float32))}


def loss_cached(net: Any, c: Mapping[str, Any]) -> Any:
    """`heads_batch`'s units (the fit's branch) and `level_losses`' two terms on a cache, per decision."""
    import torch

    n = c["n"]
    y = net.level_over_m(c["raw"])
    floor = net.floor_k * c["z"] + net.floor_c
    d = net.floor_g * torch.relu(floor - y)
    raw2 = torch.where(floor - y > 0, torch.log1p(y + d), c["raw"])
    with torch.no_grad():
        yd, fd = y.detach().double(), floor.detach().double()
        binds = torch.zeros(n, dtype=torch.float64).index_add_(0, c["seg"], (fd > yd).double()).clamp(max=1.0)
        tot = torch.zeros(n, dtype=torch.float64).index_add_(0, c["seg"], torch.maximum(yd, fd) * c["m"])
        load = torch.where(c["lim"] > 0, tot / c["lim"].clamp(min=1.0), torch.zeros_like(tot))
    press = net.tog_g * torch.relu(TOG_SCALE * (net.tog_w * (binds * load).float() + net.tog_b))
    gates = torch.cat([c["gates"][:, :EXPANSION], (c["gates"][:, EXPANSION] + press).unsqueeze(1),
                       c["gates"][:, EXPANSION + 1:]], 1)
    g = torch.nn.functional.binary_cross_entropy_with_logits(gates, c["tog"], reduction="sum") / n
    lev = L.level_deviance(net, raw2, c["y"], c["mask"]) / n
    return g + lev


def fit_units(net: Any, so: Any, train: Mapping[str, list], held: Mapping[str, list], *, steps: int = 2000,
              lr: float = 0.05, every: int = 50, seed: int = 0) -> dict[str, Any]:
    """The six unit parameters by full-batch Adam on `loss_cached` (`level_losses`' gates BCE + level deviance)
    over the round's producer records, every other weight frozen (`s6`'s outputs cached once); the held loss every
    `every` steps, the step with the lowest held loss kept. The gains are clamped >= 0 after every step."""
    import copy

    import torch

    torch.manual_seed(seed)
    for p in net.parameters():
        p.requires_grad_(False)
    params = [getattr(net, n) for n in TRAINABLE]
    ct, ch = cache(net, list(train["producer"])), cache(net, list(held["producer"]))
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    curve, best, best_state = [], math.inf, None
    with torch.no_grad():
        start = float(loss_cached(net, ch))
    for step in range(1, steps + 1):
        loss = loss_cached(net, ct)
        opt.zero_grad()
        loss.backward()
        opt.step()
        constrain(net)
        if step % every == 0 or step == steps:
            with torch.no_grad():
                h = float(loss_cached(net, ch))
            curve.append({"step": step, "train": float(loss.detach()), "held": h, "units": unit_report(net)})
            if h < best:
                best, best_state = h, copy.deepcopy({n: getattr(net, n).detach().clone() for n in TRAINABLE})
    if best_state is not None:
        set_units(net, {n: float(v) for n, v in best_state.items()})
    for p in params:
        p.requires_grad_(False)
    return {"start_held": start, "best_held": best, "curve": curve, "units": unit_report(net), "steps": steps,
            "lr": lr, "train_decisions": ct["n"], "held_decisions": ch["n"]}
