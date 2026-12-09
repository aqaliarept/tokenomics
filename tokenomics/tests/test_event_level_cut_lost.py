"""`level_cut_by_tier.sql` and `lost_by_reason.sql` (rebuild ruling 74's read of EXP-0172 at 42): the first equals
`level_from_asks.sql`'s rows aggregated by tier; the second's unfilled units are placed - delivered, split without
remainder over the last failing sub-order's group, and its totals equal the recorded orders."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("duckdb")

from tokenomics.env import TokenomicsAECEnv  # noqa: E402
from tokenomics.eval import baselines as bl  # noqa: E402
from tokenomics.eval.events import rb_record as rr  # noqa: E402
from tokenomics.eval.events import record, store  # noqa: E402
from tokenomics.eval.rotation_routers import ordering_round_robin  # noqa: E402
from tokenomics.eval.runner import run_episode  # noqa: E402

AN = Path(store.__file__).parent / "analyses"
HORIZON = 30
GROUPS = ("failed_ttl", "rejected_displaced", "rejected_no_fit", "rejected_outage", "failed_dropped", "unrouted", "other")


def _rows(con: Any, sql: str) -> list[dict]:
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


@pytest.fixture(scope="module")
def con(tmp_path_factory: pytest.TempPathFactory) -> Any:
    out = tmp_path_factory.mktemp("lost")
    cfg = replace(record.world_config(3, regime="calm"), fund_mechanism="spend_receipts")
    env = TokenomicsAECEnv(config=cfg, horizon=HORIZON)
    env.record_events = True
    base = bl.producing_policy("entity_planner_buyahead_k5_rf5")

    def policy(e: Any, agent: str) -> Any:
        act = np.asarray(base(e, agent), dtype=np.float64).copy()
        if int(e.system.cycle_counter) % 3 == 0:  # over-ask every third cycle: some producer-cycles are cut
            g_n = e.spec_.num_inputs
            act[:g_n] = np.where(act[:g_n] > 0, act[:g_n], 0.0) + 5.0
        return act

    run_episode(env, policy, ordering_round_robin, seed=1)
    eid = record.episode_id("lost-test", "bar")
    segs = rr.Segments(out, "lost-test")
    rr.write_job(out / "work" / str(eid), eid, rr.job_tables(env, dataset="lost-test", job_key="bar", arm="bar",
                                                              world="w-a", world_seed=3, seed=1, horizon=HORIZON,
                                                              seconds=0.0))
    segs.close([(eid, out / "work" / str(eid))])
    segs.finish("0" * 40)
    c = store.connect()
    store.attach_views(c, str(out / "dataset"))
    return c


def test_level_cut_by_tier_aggregates_level_from_asks(con: Any) -> None:
    rows = _rows(con, (AN / "level_from_asks.sql").read_text())
    agg = {r["tier"]: r for r in _rows(con, (AN / "level_cut_by_tier.sql").read_text())}
    assert set(agg) == {r["tier"] for r in rows}
    for tier, a in agg.items():
        tr = [r for r in rows if r["tier"] == tier]
        pc = {(r["cycle"], r["producer"]): r["bound"] for r in tr}
        assert a["producer_cycles"] == len(pc)
        assert a["cut_share"] == pytest.approx(sum(pc.values()) / len(pc))
        lv = [r["ask"] + r["position"] for r in tr if r["ask"] > 0 and not r["bound"]]
        assert a["level_rows"] == len(lv)
        assert (a["level_mean"] is None and not lv) or a["level_mean"] == pytest.approx(sum(lv) / len(lv))
        assert a["ask_sum"] == sum(r["ask"] for r in tr)
    assert any(a["cut_share"] > 0 for a in agg.values())


def test_lost_by_reason_accounts_for_every_unit(con: Any) -> None:
    rows = _rows(con, (AN / "lost_by_reason.sql").read_text())
    placed = dict(con.execute("SELECT kind, sum(quantity) FROM order_placed GROUP BY 1").fetchall())
    delivered = dict(con.execute("SELECT kind, sum(c) FROM (SELECT kind, order_id, max(completed_qty) AS c "
                                 "FROM order_resolved GROUP BY ALL) GROUP BY 1").fetchall())
    for kind, q in placed.items():
        rk = [r for r in rows if r["kind"] == kind]
        assert sum(r["placed"] for r in rk) == q
        assert sum(r["delivered"] for r in rk) == (delivered.get(kind) or 0)
    for r in rows:
        assert r["unfilled"] == r["placed"] - r["delivered"]
        assert sum(r[g] or 0 for g in GROUPS) == r["unfilled"] and all((r[g] or 0) >= 0 for g in GROUPS)
        if r["kind"] == "consumer":
            assert r["buyer_tier"] == "final"
    assert sum(r["unfilled"] for r in rows if r["kind"] == "consumer") > 0  # losses exercised
