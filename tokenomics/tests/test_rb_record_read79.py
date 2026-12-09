"""Rebuild ruling 79's record read (`eval/rb_record_read79.py`): `label_assignment.sql` and `declined_even_share.sql`
on a recorded play (labels written as the rollouts write them; declines from the stock-net rule), and the pre-stated
reading's two lines."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tokenomics.eval import rb_record_read79 as R


def _dataset(tmp_path: Path) -> Any:
    pytest.importorskip("duckdb")
    from tokenomics.env import TokenomicsAECEnv
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval import baselines as bl
    from tokenomics.eval.events import driver_tables, record, store
    from tokenomics.eval.events import rb_record as rr
    from tokenomics.eval.fund_trace import producer_roles
    from tokenomics.eval.rotation_routers import ordering_round_robin
    from tokenomics.eval.runner import run_episode
    from tokenomics.eval.stock_net_accept import StockNetAccept

    cfg = replace(record.world_config(3, regime="calm"), fund_mechanism="spend_receipts")
    env = TokenomicsAECEnv(config=cfg, horizon=20, producer_turns=True)
    env.record_events = True
    run_episode(env, bl.producing_policy("entity_planner_buyahead_k5_rf5"), ordering_round_robin, seed=1,
                fund_policy=default_fund_policy, accept_policy=StockNetAccept())
    roles = {str(k): v for k, v in producer_roles(env.system).items()}
    finals = [p for p, t in roles.items() if t == "final"]
    labels = [{"cycle": c, "seq": i, "agent": p, "role": "producer", "acted_by": "student", "driver_action": "{}",
               "label_action": json.dumps({"level": {"100": 5 + i}, "toggles": [False] * 3})}
              for c in (3, 4) for i, p in enumerate(finals)]
    eid = record.episode_id("r79-test", "roundC:x")
    rr.write_job(tmp_path / "work" / str(eid), eid,
                 rr.job_tables(env, dataset="r79-test", job_key="roundC:x", arm="a", world="w", world_seed=3, seed=1,
                               horizon=20, seconds=0.0), {"label_decision": labels})
    segs = rr.Segments(tmp_path, "r79-test")
    segs.close([(eid, tmp_path / "work" / str(eid))])
    segs.finish("0" * 40)
    con = store.connect()
    store.attach_views(con, str(tmp_path / "dataset"))
    driver_tables.attach_views(con, str(tmp_path / "dataset"))
    return con, labels, finals


def test_the_queries_on_a_recorded_play(tmp_path: Path) -> None:
    con, labels, finals = _dataset(tmp_path)
    la = R.query(con, "label_assignment.sql")
    assert len(la) == len(labels) and {r["producer"] for r in la} == set(finals)
    for r in la:  # the received need = the routed bids' inputs of product 100 in cycles c .. c + 2
        want = 0
        for (inputs,) in con.execute("SELECT inputs FROM bid_routed WHERE producer = ? AND cycle BETWEEN ? AND ?",
                                     [r["producer"], int(r["cycle"]), int(r["cycle"]) + 2]).fetchall():
            want += sum(q for g, q in json.loads(inputs) if g == 100)
        assert int(r["received"]) == want
    de = R.query(con, "declined_even_share.sql")
    n_dec = con.execute("SELECT count(*) FROM bid_outcome WHERE outcome = 'rejected' AND reason = 'declined' "
                        "AND order_kind IN ('consumer', 'replenishment')").fetchone()[0]
    assert sum(int(r["declined"]) for r in de) == n_dec > 0
    assert all(0 <= int(r["even_short"]) <= int(r["declined"]) for r in de)
    first = R.query(con, "label_assignment_first.sql")
    assert len(first) == len(la) and all(int(f["received"]) <= int(r["received"]) for f, r in zip(first, la))
    rr_ = R.query(con, "reroute_share.sql")
    tot = con.execute("SELECT sum(quantity) FROM bid_routed WHERE inputs <> '[]'").fetchone()[0]
    assert sum(int(r["routed_qty"]) for r in rr_) == tot
    assert all(0 <= int(r["rerouted_qty"] or 0) <= int(r["routed_qty"]) for r in rr_)


def _row(cycle: int, p: str, label: float, rec: float, g: int = 7) -> dict[str, Any]:
    return {"world": "w", "episode": 1, "job_key": "roundC:k", "episode_id": 1, "cycle": cycle, "producer": p,
            "input_product": g, "label": label, "received": rec}


def test_the_reading_lines() -> None:
    # labels follow the orders received, sums agree: not `assignment` (corr high)
    follow = [_row(1, "a", 10, 10), _row(1, "b", 0, 0), _row(2, "a", 0, 0), _row(2, "b", 10, 10)]
    r = R.reading(follow, [])
    assert r["per_product"]["agree"] and not r["within_product"]["under_line"] and r["reading"] == "to_director"
    # sums agree, labels spread evenly while the orders sit on one producer: `assignment`
    even = [_row(1, "a", 5, 10), _row(1, "b", 5, 0), _row(2, "a", 5, 0), _row(2, "b", 5, 10)]
    r = R.reading(even, [])
    assert r["reading"] == "assignment" and r["within_product"]["label_mass_on_none_received"] == 0.5
    # sums disagree: not `assignment`
    lean = [_row(1, "a", 1, 10), _row(1, "b", 1, 0), _row(2, "a", 1, 0), _row(2, "b", 1, 10)]
    assert R.reading(lean, [])["reading"] == "to_director"


def test_the_total_lines() -> None:
    rows = [_row(1, "a", 9, 10), _row(1, "b", 0, 0)]
    assert R.total(rows)["reading"] == "split_only"
    assert R.total([_row(1, "a", 8, 10)])["reading"] == "total_short"
    assert R.total([_row(1, "a", 12, 10)])["reading"] == "total_over"
