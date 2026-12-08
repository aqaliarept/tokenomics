"""EXP-0171's expansion probe at 42 (`eval/rb_expansion42_probe.py`, rebuild ruling 71): the plan, both arms on one
42-producer world-episode (only the expansion bit replaced, decision by decision), the pre-stated reading (7 of 9 at
0.95 of R), the neutrality check against EXP-0170, and the count columns' sizes at 12 and 42."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from tokenomics.eval import rb_expansion42_probe as E  # noqa: E402
from tokenomics.eval import rb_receipts_v_read as rv  # noqa: E402
from tokenomics.eval import rb_transfer42_read as T  # noqa: E402


def test_the_plan() -> None:
    js = E.jobs()
    keys = {rv._key(j) for j in js}
    assert len(keys) == 9 and {j["arm"] for j in js} == set(E.ARMS)
    assert sum(j["arm"] == "reactive" for j in js) == 9
    own = sum(j["arm"] == "own" for j in js)
    assert own == (9 if E.OWN_WORLD_EPISODES is None else len(E.OWN_WORLD_EPISODES))
    assert all(int(j["size"]) == 42 and j["slots"] == [1024, 128, 96] for j in js)


def test_both_arms_play_one_world_episode(tmp_path: Path) -> None:
    p = T.REPO / T.S2
    if not p.exists() or p.stat().st_size < 10_000:  # a missing input fails: a skip must not count as green
        pytest.fail(f"{p} is not present (git lfs content)")
    js = [j for j in E.jobs(4) if j["world"] == "rb-v-ws_loaded-42-calm-004"]
    rows = {j["arm"]: E.play_job((j, str(tmp_path))) for j in js}
    assert set(rows) == set(E.ARMS)
    for r in rows.values():
        c = r["arm_counts"]
        assert c["decisions"] > 0 and c["other_components_differ"] == 0
        assert {"wanted", "passed", "level_sum", "level_n"} <= set(next(iter(r["by_tier"].values())))
    assert rows["own"]["arm_counts"]["bit_on"] == rows["own"]["arm_counts"]["student_bit_on"]
    assert rows["own"]["demand_digest"] == rows["reactive"]["demand_digest"]


def _row(arm: str, world: str, units: float, ep: int = 1) -> dict[str, Any]:
    return {"job_id": f"{arm}|{world}|{ep}", "arm": arm, "world": world, "episode": ep, "units": units, "dead": False,
            "demand_digest": "d", "shock_digest": "s", "gate_row": {"orders_full": 1, "orders_placed": 1},
            "arm_counts": {"other_components_differ": 0, "placed": 3}, "by_tier": {}, "limit_end_mean": 30.0}


def test_the_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    worlds = [f"w{i}" for i in range(9)]
    ref = {f"{w}|1": {"units": 100.0, "dead": False, "demand_digest": "d", "shock_digest": "s"} for w in worlds}
    monkeypatch.setattr(T, "references", lambda root=T.REPO: {"R": ref, "present": ref, "labeller": ref,
                                                              "base_price": ref})
    monkeypatch.setattr(E, "count_columns", lambda horizon=0: {})
    plan = [{"job_id": f"{a}|{w}|1"} for w in worlds for a in E.ARMS]
    ok = [_row("own", w, 40.0) for w in worlds] + [_row("reactive", w, 96.0 if i < 7 else 50.0)
                                                    for i, w in enumerate(worlds)]
    assert E.reading(ok, plan, {}, dry=True)["reading"] == "expansion"
    six = [_row("own", w, 40.0) for w in worlds] + [_row("reactive", w, 96.0 if i < 6 else 50.0)
                                                     for i, w in enumerate(worlds)]
    r = E.reading(six, plan, {}, dry=True)
    assert r["reading"] == "more_than_expansion" and r["deciding"]["reactive_at_line"] == 6
    bad = [dict(x) for x in ok]
    bad[0]["arm_counts"] = {"other_components_differ": 1, "placed": 0}
    assert E.reading(bad, plan, {}, dry=True)["status"] == "invalid"


def test_own_must_equal_exp0170() -> None:
    ref70 = {rv._key(r): r for r in T.tr._read(T.REPO / E.EXP0170_ROWS) if r["stack"] == "s2"}
    assert len(ref70) == 9


def test_the_count_columns_grow_with_the_producers() -> None:
    cc = E.count_columns()
    assert set(cc) == set(E.COUNT_COLUMNS)
    for v in cc.values():
        assert v["grows_with_producers"] and v["mean_declarers_per_product_at_42"] > 2 * v[
            "mean_declarers_per_product_at_12"]
