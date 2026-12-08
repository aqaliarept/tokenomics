"""`replenish_by_tier.sql` and `stock_and_fill.sql` (rebuild ruling 64): input buying by chain tier, and stock and
consumer fill, per arm and world equal a Python reading of the recorded orders and snapshots, each producer's tier from
`fund_trace.producer_roles` on the live system."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")

from tokenomics.env import TokenomicsAECEnv  # noqa: E402
from tokenomics.eval import baselines as bl  # noqa: E402
from tokenomics.eval.events import rb_record as rr  # noqa: E402
from tokenomics.eval.events import record, store  # noqa: E402
from tokenomics.eval.fund_trace import producer_roles  # noqa: E402
from tokenomics.eval.rotation_routers import ordering_round_robin  # noqa: E402
from tokenomics.eval.runner import run_episode  # noqa: E402

AN = Path(store.__file__).parent / "analyses"
CASES = (("bar", "w-a", 3, "calm", "entity_planner_buyahead_k5_rf5"), ("plain", "w-b", 4, "shocked", "entity_planner"))
HORIZON = 30


def _python(env: Any) -> dict[str, dict[str, Any]]:
    roles = {str(k): v for k, v in producer_roles(env.system).items()}
    placed, resolved, cycles = {}, {}, set()
    for cyc in env.event_log:
        for row in cyc:
            n = type(row).__name__
            if n == "OrderPlacedRow" and row.kind == "replenishment":
                placed[row.order_id] = row
            elif n == "OrderResolvedRow":
                resolved[row.order_id] = row
            elif n == "ProducerCommandRow":
                cycles.add(int(row.cycle))
    out: dict[str, dict[str, Any]] = {}
    for tier in ("raw", "intermediate", "final"):
        ps = [p for p, r in roles.items() if r == tier]
        os_ = [o for o in placed.values() if str(o.owner) in ps and o.order_id in resolved]  # resolved in the episode
        asked = sum(o.quantity for o in os_)
        deliv = sum(resolved[o.order_id].completed_qty for o in os_)
        ask_cyc = {(o.cycle, str(o.owner)) for o in os_}
        q = [sum(o.quantity for o in os_ if lo <= o.cycle <= hi) for lo, hi in ((1, 25), (26, 50), (51, 75), (76, 100))]
        out[tier] = {"orders": len(os_), "asked": asked, "delivered": deliv, "max_order": max((o.quantity for o in os_),
                                                                                              default=None),
                     "ask_cycle_share": len(ask_cyc) / (len(cycles) * len(ps)) if ps else None, "q": q}
    return out


@pytest.fixture(scope="module")
def played(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("tier")
    segs = rr.Segments(out, "tier-test")
    want, done, sf = {}, [], {}
    for arm, world, seed, regime, policy in CASES:
        cfg = replace(record.world_config(seed, regime=regime), fund_mechanism="spend_receipts")
        env = TokenomicsAECEnv(config=cfg, horizon=HORIZON)
        env.record_events = True
        run_episode(env, bl.producing_policy(policy), ordering_round_robin, seed=1)
        eid = record.episode_id("tier-test", arm)
        rr.write_job(out / "work" / str(eid), eid, rr.job_tables(env, dataset="tier-test", job_key=arm, arm=arm,
                                                                  world=world, world_seed=seed, seed=1,
                                                                  horizon=HORIZON, seconds=0.0))
        done.append((eid, out / "work" / str(eid)))
        want[(arm, world)] = _python(env)
        sf[(arm, world)] = _stock_fill(env)
    segs.close(done)
    segs.finish("0" * 40)
    con = store.connect()
    store.attach_views(con, str(out / "dataset"))
    return {"con": con, "want": want, "stock_fill": sf}


def test_replenish_by_tier_equals_the_recorded_orders(played: dict) -> None:
    cur = played["con"].execute((AN / "replenish_by_tier.sql").read_text())
    cols = [d[0] for d in cur.description]
    got = {(r["arm"], r["world"], r["tier"]): r for r in (dict(zip(cols, x)) for x in cur.fetchall())}
    n = 0
    for (arm, world), tiers in played["want"].items():
        for tier, w in tiers.items():
            if w["ask_cycle_share"] is None:
                assert (arm, world, tier) not in got
                continue
            g = got[(arm, world, tier)]
            assert (int(g["orders"]), int(g["asked"]), int(g["delivered"])) == (w["orders"], w["asked"], w["delivered"])
            assert (None if g["max_order"] is None else int(g["max_order"])) == w["max_order"]
            assert float(g["ask_cycle_share"]) == pytest.approx(w["ask_cycle_share"])
            assert [int(g[f"asked_q{i}"]) for i in (1, 2, 3, 4)] == w["q"]
            n += w["orders"]
    assert n > 20  # the equality is not all zero
    assert {k[2] for k in got} == {"raw", "intermediate", "final"}


def _stock_fill(env: Any) -> dict[str, Any]:
    states, stock, ordered, delivered = [], {}, 0, 0
    for cyc in env.event_log:
        for row in cyc:
            n = type(row).__name__
            if n == "ProducerStateRow":
                states.append((int(row.cycle), str(row.producer), int(row.inventory_limit)))
            elif n == "ProducerStockRow":
                k = (int(row.cycle), str(row.producer))
                stock[k] = stock.get(k, 0) + int(row.quantity)
            elif n == "OrderResolvedRow" and row.kind == "consumer":
                ordered += int(row.quantity)
                delivered += int(row.completed_qty)
    held = [stock.get((c, p), 0) for c, p, _ in states]
    lim = [(stock.get((c, p), 0), l) for c, p, l in states if l > 0]
    return {"mean_stock": sum(held) / len(held), "mean_limit": sum(l for *_, l in states) / len(states),
            "at_limit_share": (sum(s >= 0.95 * l for s, l in lim) / len(lim)) if lim else None,
            "ordered": ordered, "delivered": delivered}


def test_stock_and_fill_equals_the_recorded_snapshots(played: dict, tmp_path_factory: pytest.TempPathFactory) -> None:
    cur = played["con"].execute((AN / "stock_and_fill.sql").read_text())
    cols = [d[0] for d in cur.description]
    got = {(r["arm"], r["world"]): r for r in (dict(zip(cols, x)) for x in cur.fetchall())}
    for key, w in played["stock_fill"].items():
        g = got[key]
        assert float(g["mean_stock"]) == pytest.approx(w["mean_stock"]) and float(g["mean_limit"]) == pytest.approx(
            w["mean_limit"])
        assert (None if g["at_limit_share"] is None else float(g["at_limit_share"])) == (
            None if w["at_limit_share"] is None else pytest.approx(w["at_limit_share"]))
        assert (int(g["ordered"]), int(g["delivered"])) == (w["ordered"], w["delivered"]) and w["ordered"] > 0
        assert float(g["fill"]) == pytest.approx(w["delivered"] / w["ordered"])
