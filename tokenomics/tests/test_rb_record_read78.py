"""Rebuild ruling 78's read of the record (`eval/rb_record_read78.py`): `like_supplier_slack.sql` on a recorded
hand-written play (its unfilled units equal `lost_by_reason.sql`'s for consumer and input orders; every class known),
and the pre-stated branch's shares."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tokenomics.eval import rb_record_read78 as R


def test_the_like_supplier_query_on_a_recorded_play(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    from tokenomics.env import TokenomicsAECEnv
    from tokenomics.env.producer_turns import default_accept_policy, default_fund_policy
    from tokenomics.eval import baselines as bl
    from tokenomics.eval.events import driver_tables, record, store
    from tokenomics.eval.events import rb_record as rr
    from tokenomics.eval.rotation_routers import ordering_round_robin
    from tokenomics.eval.runner import run_episode

    cfg = replace(record.world_config(3, regime="calm"), fund_mechanism="spend_receipts")
    env = TokenomicsAECEnv(config=cfg, horizon=30, producer_turns=True)
    env.record_events = True
    run_episode(env, bl.producing_policy("entity_planner_buyahead_k5_rf5"), ordering_round_robin, seed=1,
                fund_policy=default_fund_policy, accept_policy=default_accept_policy)
    eid = record.episode_id("like-test", "k")
    rr.write_job(tmp_path / "work" / str(eid), eid,
                 rr.job_tables(env, dataset="like-test", job_key="k", arm="a", world="w", world_seed=3, seed=1,
                               horizon=30, seconds=0.0))
    segs = rr.Segments(tmp_path, "like-test")
    segs.close([(eid, tmp_path / "work" / str(eid))])
    segs.finish("0" * 40)
    con = store.connect()
    store.attach_views(con, str(tmp_path / "dataset"))
    driver_tables.attach_views(con, str(tmp_path / "dataset"))
    like = R.query(con, "like_supplier_slack.sql")
    lost = R.query(con, "lost_by_reason.sql")
    want = sum(int(r["unfilled"] or 0) for r in lost if r["kind"] in ("consumer", "replenishment"))
    assert want > 0 and sum(int(r["unfilled"]) for r in like) == want
    assert {r["class"] for r in like} <= {"like_stock", "like_capacity_inputs", "like_capacity", "none", "no_like",
                                          "unrouted"}
    assert all(r["grp"] == "unrouted" or r["class"] != "unrouted" for r in like)


def _row(grp: str, cls: str, u: int, kind: str = "consumer") -> dict[str, Any]:
    return {"grp": grp, "class": cls, "unfilled": u, "kind": kind, "supplier_tier": "final"}


def test_the_branch_shares() -> None:
    rows = [_row("rejected:declined", "like_capacity_inputs", 40), _row("rejected:declined", "like_capacity", 20),
            _row("rejected:displaced", "like_stock", 30), _row("unrouted", "unrouted", 10)]
    s = R.shares(rows)
    assert s["unfilled"] == 100 and s["share_ruled"] == 0.6 and s["share_strict"] == 0.4
    assert R.shares([])["share_ruled"] is None
