"""EXP-0169's DAgger with the level labeller (`train/rb_dagger_level.py`, rebuild rulings 65-66): the position and
`max_replenish` read from the features, the level label against the q:level teacher's own ask, both forms' starts, the
decode's cap on the ask, the gate and phase 0's rules, the drift guards."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tokenomics.train import rb_dagger as dg  # noqa: E402
from tokenomics.train import rb_dagger_level as L  # noqa: E402


def test_the_drift_guards_hold() -> None:
    assert L.copied_problems() == []


@pytest.fixture(scope="module")
def recorded() -> dict:
    """Round 0 with the labeller driving (beta 1) and the base stack driving (beta 0) on one training world, horizon 6."""
    from tokenomics.eval import rb_teacher_read as tr

    combo = tr.combination()
    out = {}
    for beta in (1.0, 0.0):
        j = L.train_jobs(0, beta, None, combo, 1, 6)[0]
        out[beta] = L.record_job(j) | {"job": j}
    return out


def test_position_and_m_come_from_the_features(recorded: dict) -> None:
    rec = recorded[0.0]
    env = rec["env"]
    for f, _y in rec["producer"][-12:]:  # the last cycle's decisions, against the final state's view
        p, m = L.position_and_m(f)
        assert m >= 1 and len(p) == len(f["inputs"]) and np.all(p >= 0)
    sp = env.spec_
    ms = {pid: max(1, sp.max_replenish[pid]) for pid in sp.producer_ids}
    assert any(v > 1 for v in ms.values())


def test_the_level_label_is_the_labellers_ask_plus_the_position(recorded: dict) -> None:
    """On labeller-acted decisions the played ask is max(0, ceil(L) - position) (q:level), so the recorded level and the
    played ask agree wherever the ask is positive and below the action's edge."""
    import json

    rec = recorded[1.0]
    n = 0
    for (f, y), lab in zip(rec["producer"], rec["labels"]):
        assert lab["acted_by"] == "teacher"
        p, m = L.position_and_m(f)
        asks = json.loads(lab["driver_action"])["asks"]
        levels = json.loads(lab["label_action"])["level"]
        for k, gp in enumerate(f["inputs"]):
            if str(int(gp)) in asks:
                want = max(0, math.ceil(levels[str(int(gp))] - 1e-7) - int(p[k]))
                assert asks[str(int(gp))] == want, (gp, asks, levels, p[k])
                n += 1
        if y["mask"].sum():
            lv = y["level"][y["mask"] > 0].astype(np.float64) * m
            assert np.all(lv >= 0) and np.allclose(lv, np.round(lv), atol=1e-3)  # the integer level (ruling 66 (a))
    assert n > 10


def test_form_a_starts_as_the_base_stack_and_form_b_keeps_its_gates(recorded: dict) -> None:
    from tokenomics.train import rb_imitation as ri

    files = [("w", None, "base")]  # unused by the start when the blocks are given below
    pm, om = ri.load_models(str(dg.base_models_path()))
    import tokenomics.train.rb_dagger_offline2 as o2

    recs = recorded[0.0]["producer"] + recorded[1.0]["producer"]
    orde = recorded[0.0]["orderer"] + recorded[1.0]["orderer"]
    saved = o2.round0_blocks
    from tokenomics.train import rb_student as st

    sp1, so1 = st.from_base(pm, om)

    def blocks(_files: Any, pb: Any, ob: Any) -> Any:
        def cat(rs: Any, names: Any) -> dict:
            out = {}
            for k in names:
                rows = [f[k] for f, _ in rs if k in f and isinstance(f[k], np.ndarray) and f[k].ndim == 2
                        and f[k].shape[0]]
                if rows:
                    out[k] = np.concatenate(rows).astype(np.float32)
            return out
        return cat(recs, pb), cat(orde, ob)

    o2.round0_blocks = blocks
    try:
        forms = L.new_students(pm, om, files, b0=math.log(0.5))
    finally:
        o2.round0_blocks = saved
    forms.pop("_copies")
    chk = L.start_check(forms, {"producer": recs, "orderer": orde[:200]})
    assert chk["A"]["equal"] and chk["A"]["ask_max_diff_units"] <= 1e-3
    assert chk["B"]["equal"]
    # form A in play, decision by decision on the base stack's own play: the same decoded producing commands
    from tokenomics.env.decode import decode_producing
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval.runner import run_episode

    bp, bo, ba = dg.base_stack()
    ap, _ao, _aa = L.policies(*forms["A"])
    j = L.v12_jobs(1, 6)[0]
    env = L.env_for(j)
    n = [0]

    def p(e: Any, agent: str) -> Any:
        a, b = bp(e, agent), ap(e, agent)
        view = e.system.producing_agents[e._role[agent][1]].view()
        assert decode_producing(e.spec_, np.asarray(a), view) == decode_producing(e.spec_, np.asarray(b), view)
        n[0] += 1
        return a

    run_episode(env, p, bo, seed=int(j["episode"]), action_seed=None, fund_policy=default_fund_policy, accept_policy=ba)
    assert n[0] >= 50


def test_the_decode_caps_the_ask_not_the_level() -> None:
    """The level is uncapped; the action bound (64 x m under `headroom`) applies to the ask after the position."""
    cls = L._level_class()
    net = cls(form="A")
    big = torch.tensor([math.log1p(200.0)])  # L-hat / m = 200: above the old head's edge
    assert float(net.level_over_m(big)) == pytest.approx(200.0, rel=1e-5)
    netb = cls(form="B")
    assert float(netb.level_over_m(torch.tensor([30.0]))) == pytest.approx(math.exp(L.ETA_MAX), rel=1e-6)


def test_the_level_deviance_is_nonnegative_and_keeps_a_gradient() -> None:
    cls = L._level_class()
    for form in ("A", "B"):
        net = cls(form=form)
        raw = torch.tensor([-25.0, 0.3, 2.0, 12.0], requires_grad=True) if form == "B" else \
            torch.tensor([-0.4, 1e-9, 0.3, 3.0], requires_grad=True)
        y = torch.tensor([1.0, 0.0, 0.7, 2.0])
        loss = L.level_deviance(net, raw, y, torch.ones(4))
        assert float(loss.detach()) >= -1e-6
        loss.backward()
        assert torch.all(torch.isfinite(raw.grad))


def _row(units: float, dead: bool = False, cap: float = 10.0) -> dict:
    return {"units": units, "dead": dead, "capacity": {"cap_end": cap},
            "gate_row": {"consumer_fill_rate": "{}", "orders_full": 1, "orders_placed": 1}}


def test_the_gate_rule() -> None:
    base = {f"w{i}|1": _row(1000.0) for i in range(4)}
    a = {k: _row(980.0) for k in base}
    b = {k: _row(1010.0) for k in base}
    b["w3|1"] = _row(960.0)
    g = L.gate_reading({"A": a, "B": b}, base)
    assert g["forms"]["A"]["passes"] and not g["forms"]["B"]["passes"] and g["chosen"] == "A" and g["stop"] is None
    g = L.gate_reading({"A": {k: _row(960.0) for k in base}}, base)
    assert g["chosen"] is None and g["stop"] == "gate_fails"
    g = L.gate_reading({"A": a, "B": {k: _row(990.0) for k in base}}, base)
    assert g["chosen"] == "B"  # the larger sum of units


def test_phase0_stops_on_a_labeller_behind_or_a_base_stack_that_loses() -> None:
    def rows(vals: Any, part: str = "V", regime: str = "calm") -> dict:
        return {f"w{i}|1": dict(_row(v), part=part, regime=regime) for i, v in enumerate(vals)}

    inv = rows([1000, 1100, 900, 1050])
    refs = {"invest": inv, "members": {k: [dict(r, arm="ref:a", units=r["units"] - 100)] for k, r in inv.items()},
            "base_cutoff": rows([800, 820, 790, 805])}
    ok = L.phase0_reading(rows([1001, 1099, 902, 1049]), rows([801, 819, 791, 806]), refs)
    assert ok["pass"] and ok["stop"] is None
    behind = L.phase0_reading(rows([900, 1001, 799, 951]), rows([801, 819, 791, 806]), refs)
    assert behind["stop"] == "labeller_fails"
    moved = L.phase0_reading(rows([1001, 1099, 902, 1049]), rows([700, 721, 689, 705]), refs)
    assert moved["stop"] == "base_moved"
