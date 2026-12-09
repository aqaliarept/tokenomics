"""`level_cut_by_tier.sql`, `lost_by_reason.sql`, `failed_ttl_inputs.sql` and `label_levels_by_tier.sql` (rebuild
ruling 74's read of EXP-0172 at 42): the first equals `level_from_asks.sql`'s rows aggregated by tier; the second's
unfilled units are placed - delivered, split without remainder over the last failing sub-order's group, and its totals
equal the recorded orders; the third puts every accepted-then-failed bid in exactly one class; the fourth counts every
level label once."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("duckdb")

from tokenomics.env import TokenomicsAECEnv  # noqa: E402
from tokenomics.eval import baselines as bl  # noqa: E402
from tokenomics.eval.events import rb_record as rr  # noqa: E402
from tokenomics.eval.events import driver_tables, record, store  # noqa: E402
from tokenomics.eval.rotation_routers import ordering_round_robin  # noqa: E402
from tokenomics.eval.runner import run_episode  # noqa: E402

AN = Path(store.__file__).parent / "analyses"
HORIZON = 30
LABELS: list[dict] = []
GROUPS = ("failed_ttl", "rejected_displaced", "rejected_no_fit", "rejected_outage", "failed_dropped", "unrouted",
          "other")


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
    labels = []  # synthetic level labels on the played producers: label_levels_by_tier.sql's input
    for c in (1, 2, 3):
        for i, (pid, pa) in enumerate(sorted(env.system.producing_agents.items())):
            ins = sorted({int(g) for x in pa.produces if x in pa.sheets for g in pa.sheets[x].inputs})
            labels.append({"cycle": c, "seq": i, "agent": pid, "role": "producer", "acted_by": "student",
                           "driver_action": json.dumps({}),
                           "label_action": json.dumps({"toggles": [False] * 3,
                                                       "level": {str(g): float((c + i + g) % 4) for g in ins}})})
    LABELS.extend(labels)
    rr.write_job(out / "work" / str(eid), eid, rr.job_tables(env, dataset="lost-test", job_key="bar", arm="bar",
                                                              world="w-a", world_seed=3, seed=1, horizon=HORIZON,
                                                              seconds=0.0), {"label_decision": labels})
    segs.close([(eid, out / "work" / str(eid))])
    segs.finish("0" * 40)
    c = store.connect()
    store.attach_views(c, str(out / "dataset"))
    driver_tables.attach_views(c, str(out / "dataset"))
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


def test_failed_ttl_inputs_partitions_the_failed_bids(con: Any) -> None:
    """`failed_ttl_inputs.sql`: every accepted-then-failed (ttl) bid with a reservation falls in exactly one class; the
    classes follow the supplier's stock and inbound at acceptance; `held_all` only among `held` bids."""
    rows = _rows(con, (AN / "failed_ttl_inputs.sql").read_text())
    n = con.execute("SELECT count(DISTINCT f.bid_key) FROM bid_outcome f "
                    "JOIN bid_outcome a ON a.episode_id = f.episode_id AND a.bid_key = f.bid_key "
                    "AND a.outcome = 'accepted' "
                    "JOIN reservation_state r ON r.episode_id = f.episode_id AND r.bid_key = f.bid_key "
                    "WHERE f.outcome = 'failed' AND f.reason = 'ttl'").fetchone()[0]
    assert n > 0 and sum(r["bids"] for r in rows) == n
    assert {r["class"] for r in rows} <= {"held", "inbound", "missing", "no_inputs"}
    for r in rows:
        assert 0 <= r["held_all"] <= r["bids"] and (r["held_all"] == 0 or r["class"] == "held")


def test_label_levels_by_tier_aggregates_every_label(con: Any) -> None:
    """`label_levels_by_tier.sql`: every (decision, input) label counted once, with its mean and positive share."""
    rows = _rows(con, (AN / "label_levels_by_tier.sql").read_text())
    vals = [v for x in LABELS for v in json.loads(x["label_action"])["level"].values()]
    assert vals and sum(r["labels"] for r in rows) == len(vals)
    assert sum(r["level_mean"] * r["labels"] for r in rows) == pytest.approx(sum(vals))
    assert sum(r["positive_share"] * r["labels"] for r in rows) == pytest.approx(sum(v > 0 for v in vals))
    assert {r["tier"] for r in rows} <= {"raw", "intermediate", "final"}
    assert {r["family"] for r in rows} == {"ws_loaded"}
