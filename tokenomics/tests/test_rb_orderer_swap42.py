"""EXP-0177's orderer swap at 42 (`eval/rb_orderer_swap42.py`, rebuild ruling 78): the plan, the arms' orderers, the
pre-stated reading per arm (`routing` / `partly` / `not_routing`), the size and `stock_and_head_by_tier.sql`."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from tokenomics.eval import rb_orderer_swap42 as S  # noqa: E402


def test_the_plan_and_the_orderers() -> None:
    js = S.jobs()
    assert len(js) == 19 and sum(j["arm"] == "own" for j in js) == 1
    assert {S._key(j) for j in js} >= set(S.CALM_WIDE) and all(j["slots"] == [1024, 128, 96] for j in js)
    from tokenomics.eval.rotation_routers import ordering_makeable_split

    assert S.orderer("own") is None and S.orderer("makeable_split") is ordering_makeable_split
    assert callable(S.orderer("base_orderer"))
    p = S.size_plan(js)
    assert p["run"] and p["guard_vcpu_h"] <= S.ALLOWANCE


def _r(units: float, dead: bool = False) -> dict[str, Any]:
    return {"units": units, "dead": dead, "gate_row": {"orders_full": 1, "orders_placed": 2}}


def test_the_reading_per_arm() -> None:
    ks = [f"w{i}|1" for i in range(7)] + list(S.CALM_WIDE)
    R = {k: _r(100.0) for k in ks}
    refs = {"R": R, "labeller": R, "base": R, "s2": R, "s3": R}
    s5 = {k: _r(90.0) for k in ks}
    good = {k: _r(96.0) for k in ks}
    assert S.arm_reading(good, s5, refs)["reading"] == "routing"
    calm_only = {k: _r(91.0) for k in ks}
    assert S.arm_reading(calm_only, s5, refs)["reading"] == "partly"
    no_calm = dict(good, **{S.CALM_WIDE[0]: _r(89.0)})
    assert S.arm_reading(no_calm, s5, refs)["reading"] == "not_routing"
    dead = dict(good, **{"w0|1": _r(96.0, True)})
    assert S.arm_reading(dead, s5, refs)["reading"] == "partly"  # a death fails the line


def test_the_stock_query_on_a_recorded_play(tmp_path: Path) -> None:
    from tokenomics.env import TokenomicsAECEnv
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval import baselines as bl
    from tokenomics.eval.events import driver_tables, record, store
    from tokenomics.eval.events import rb_record as rr
    from tokenomics.eval.rb_record_read78 import query
    from tokenomics.eval.rotation_routers import ordering_round_robin
    from tokenomics.eval.runner import run_episode
    from tokenomics.train import rb_accept_head as H

    cfg = replace(record.world_config(3, regime="calm"), fund_mechanism="spend_receipts")
    env = TokenomicsAECEnv(config=cfg, horizon=20, producer_turns=True)
    env.record_events = True
    pol = H.StudentAccept(H.make_head())
    run_episode(env, bl.producing_policy("entity_planner_buyahead_k5_rf5"), ordering_round_robin, seed=1,
                fund_policy=default_fund_policy, accept_policy=pol)
    eid = record.episode_id("stock-test", "k")
    rr.write_job(tmp_path / "work" / str(eid), eid,
                 rr.job_tables(env, dataset="stock-test", job_key="k", arm="a", world="w", world_seed=3, seed=1,
                               horizon=20, seconds=0.0),
                 {"accept_head": [dict(r, seq=i) for i, r in enumerate(pol.rows)]})
    segs = rr.Segments(tmp_path, "stock-test")
    segs.close([(eid, tmp_path / "work" / str(eid))])
    segs.finish("0" * 40)
    con = store.connect()
    store.attach_views(con, str(tmp_path / "dataset"))
    driver_tables.attach_views(con, str(tmp_path / "dataset"))
    got = query(con, "stock_and_head_by_tier.sql")
    assert sum(int(r["head_composites"]) for r in got) == sum(r["composites"] for r in pol.rows)
    assert sum(int(r["producer_cycles"]) for r in got) == 20 * len(env.system.producing_agents)
    held = con.execute("SELECT sum(quantity) FROM producer_stock").fetchone()[0]
    assert sum(float(r["stock_mean"]) * int(r["producer_cycles"]) for r in got) == pytest.approx(float(held))


def test_the_head_counts_and_the_own_fields() -> None:
    rows = [{"arm": "base_orderer", "world": "w", "episode": 1, "head_declines": 3, "head_composites": 10}]
    tables = {"base_orderer": {"w|1": {"final": {"head_declined": 1, "head_composites": 4, "stock_mean": 0.0},
                                       "intermediate": {"head_declined": 2, "head_composites": 6, "stock_mean": 0.0}}}}
    assert S.head_problems(tables, rows, {}) == []
    tables["base_orderer"]["w|1"]["final"]["head_declined"] = 2
    assert S.head_problems(tables, rows, {}) == ["stock tables base_orderer w|1: head (4, 10) != row (3, 10)"]
    a = {"units": 5.0, "dead": False, "gate_row": {"orders_full": 3, "orders_placed": 4}, "head_declines": 1,
         "head_composites": 2}
    assert S._own_fields(a) == S._own_fields(dict(a, gate_row={"orders_full": "3", "orders_placed": "4"}))
    assert S._own_fields(a) != S._own_fields(dict(a, head_declines=2))
