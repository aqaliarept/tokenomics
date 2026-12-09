"""EXP-0178's level arms (`eval/rb_level_arms42.py`, rebuild ruling 80, in preparation): the decode copy's drift guard,
the hooks (final tier only; `scale` multiplies L-hat; `follow` reads the producer's own view) and `routed_need`."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from tokenomics.eval import rb_level_arms42 as M  # noqa: E402


def test_the_copy_matches_the_pinned_decode() -> None:
    assert M.copied_problems() == []
    assert M.level_hook("own") is None


def _view() -> SimpleNamespace:
    rows = [SimpleNamespace(recent_routed_qty=2.0), SimpleNamespace(recent_routed_qty=1.0)]
    inputs = [SimpleNamespace(input_product=100), SimpleNamespace(input_product=101)]
    rel = SimpleNamespace(product_input_required={(0, 0): 3, (1, 0): 1, (1, 1): 2})
    return SimpleNamespace(product_rows=rows, input_rows=inputs, relations=rel)


def test_routed_need_and_the_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    assert M.routed_need(_view()) == {100: 7.0, 101: 2.0}
    monkeypatch.setattr(M, "_finals", lambda env, cache: {"p_final"})
    env = SimpleNamespace(system=SimpleNamespace(producer_entity_view=lambda pid: _view()))
    lev = np.asarray([4.0, 5.0])
    f = {"inputs": [100, 101]}
    assert np.allclose(M.level_hook("scale:1.5")(env, "p_final", f, lev), [6.0, 7.5])
    assert np.allclose(M.level_hook("follow:1")(env, "p_final", f, lev), [21.0, 6.0])  # 3 x the per-cycle need
    assert np.allclose(M.level_hook("follow:1.5")(env, "p_mid", f, lev), lev)  # not the final tier: unchanged


def _r(units: float, full: int = 9, dead: bool = False) -> dict:
    return {"units": units, "dead": dead, "gate_row": {"orders_full": full, "orders_placed": 10}}


def test_the_arm_and_pair_readings() -> None:
    ks = [f"w{i}|1" for i in range(9)]
    refs = {"R": {k: _r(100.0) for k in ks}}
    good = {k: _r(96.0) for k in ks}
    assert M.arm_reading(good, refs)["reading"] == "lifts"
    thin_full = {k: _r(96.0, full=8) for k in ks}  # full-order ratio 0.889 < 0.95
    assert M.arm_reading(thin_full, refs)["reading"] == "not_lifts"
    six = dict(good, **{k: _r(90.0) for k in ks[:3]})
    assert M.arm_reading(six, refs)["at_line"] == 6 and M.arm_reading(six, refs)["reading"] == "not_lifts"
    assert M.PAIR[(True, False)] == "follow_orders" and M.PAIR[(True, True)] == "more_stock_enough"
    assert M.PAIR[(False, True)] == "carrier_suspect" and M.PAIR[(False, False)] == "neither"


def test_the_plan_and_size() -> None:
    js = M.jobs()
    assert len(js) == 19 and sum(j["arm"] == "own" for j in js) == 1
    p = M.size_plan(js)
    assert p["run"] and p["guard_vcpu_h"] <= M.ALLOWANCE


def test_the_hook_counts_and_its_validity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(M, "_finals", lambda env, cache: {"p_final"})
    env = SimpleNamespace(system=SimpleNamespace(producer_entity_view=lambda pid: _view()))
    h = M.level_hook("scale:1.5")
    h(env, "p_final", {"inputs": [100, 101]}, np.asarray([4.0, 5.0]))
    h(env, "p_mid", {"inputs": [100]}, np.asarray([4.0]))
    assert h.stats == {"final_calls": 1, "final_changed": 1, "other_calls": 1}
    rows = [{"job_id": "a", "arm": "scale:1.5", "hook": h.stats}, {"job_id": "b", "arm": "follow:1",
                                                                     "hook": {"final_changed": 0}},
            {"job_id": "c", "arm": "own", "hook": {"final_calls": 0, "final_changed": 0, "other_calls": 0}}]
    assert M.hook_problems(rows) == ["b: the hook changed no final-tier level"]


def test_a_key_mismatch_raises() -> None:
    env = SimpleNamespace(system=SimpleNamespace(producing_agents={"p1": None}))
    import tokenomics.eval.fund_trace as ft

    orig = ft.producer_roles
    ft.producer_roles = lambda system: {"x9": "final"}
    try:
        with pytest.raises(ValueError, match="not the system's producer ids"):
            M._finals(env, {})
    finally:
        ft.producer_roles = orig


def test_a_missing_full_ratio_blocks_lifts() -> None:
    ks = [f"w{i}|1" for i in range(9)]
    refs = {"R": {k: _r(100.0) for k in ks}}
    rows = {k: _r(96.0) for k in ks}
    rows["w0|1"] = dict(rows["w0|1"], gate_row={"orders_full": 9, "orders_placed": None})
    r = M.arm_reading(rows, refs)
    assert r["reading"] == "not_lifts" and r["full_ratio_missing"] == ["w0|1"] and r["mean_full_ratio"] is None
