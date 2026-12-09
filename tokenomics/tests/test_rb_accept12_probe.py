"""EXP-0175's stock-net rule at 12 (`eval/rb_accept12_probe.py`, rebuild ruling 77 item 3): the plan, both arms on one
12-producer world-episode on amendment 2's play path (the rule's declines in `accept_rule`), the parallel input's
decision against the rule's (`eval/stock_net_parallel.py`), and the pre-stated reading (not `short` against `s2` by the
3 SE floor in either cell, no death)."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from tokenomics.eval import rb_accept12_probe as P  # noqa: E402
from tokenomics.eval import stock_net_parallel as SP  # noqa: E402
from tokenomics.eval.stock_net_accept import stock_net_decision  # noqa: E402


def test_the_plan() -> None:
    js = P.jobs()
    assert sum(j["arm"] == "stocknet" for j in js) == 28 and sum(j["arm"] == "own" for j in js) == 1
    assert len({P._key(j) for j in js}) == 28 and all(int(j["size"]) == 12 for j in js)
    assert set(P.OWN_WORLD_EPISODES) <= {P._key(j) for j in js}


@dataclass
class _Bid:
    inputs: dict[int, int]
    price: float
    quantity: int = 1

    def is_composite(self) -> bool:
        return bool(self.inputs)

    def capacity_unit_price(self) -> float:
        return self.price


@dataclass
class _Res:
    bid: _Bid


@dataclass
class _Lists:
    bids: tuple
    reservations: tuple = ()
    pending: tuple = ()


@dataclass
class _Dec:
    accept: tuple
    bid_priority: tuple = ()
    reservation_priority: tuple = ()
    pending_priority: tuple = ()


@dataclass
class _PA:
    bids: tuple
    inventory: dict[int, int]
    held: tuple = ()
    accept: tuple | None = None

    def turn_lists(self) -> _Lists:
        return _Lists(self.bids, self.held)

    def default_turn_decision(self) -> _Dec:
        return _Dec(self.accept if self.accept is not None else tuple(True for _ in self.bids))


def test_the_parallel_input_nets_the_defaults_accepts() -> None:
    """The rule does not net a bid it declined; the parallel input nets every bid the default accepted."""
    pa = _PA((_Bid({7: 5}, 3.0), _Bid({7: 2}, 2.0)), {7: 4})
    _d, rule = stock_net_decision(pa)  # type: ignore[arg-type]
    assert rule == [0] and SP.parallel_declines(pa) == [0, 1]  # type: ignore[arg-type]
    same = _PA((_Bid({7: 2}, 3.0), _Bid({7: 2}, 2.0), _Bid({7: 2}, 1.0), _Bid({}, 0.5)), {7: 4},
               held=(_Res(_Bid({7: 1}, 9.0)),))
    _d, rule = stock_net_decision(same)  # type: ignore[arg-type]
    assert rule == SP.parallel_declines(same) == [1, 2]  # type: ignore[arg-type]
    assert SP.default_composites(same) == 3  # type: ignore[arg-type]
    rejected = _PA((_Bid({7: 9}, 3.0), _Bid({7: 2}, 2.0)), {7: 4}, accept=(False, True))
    assert SP.parallel_declines(rejected) == []  # type: ignore[arg-type]  # a default reject is never netted


def test_both_arms_play_one_world_episode(tmp_path: Path) -> None:
    p = P.REPO / P.STUDENT
    if not p.exists() or p.stat().st_size < 10_000:  # a missing input fails: a skip must not count as green
        pytest.fail(f"{p} is not present (git lfs content)")
    js = [j for j in P.jobs(4) if P._key(j) in P.OWN_WORLD_EPISODES]
    rows = {j["arm"]: P.play_job((j, str(tmp_path), str(p))) for j in js}
    assert set(rows) == set(P.ARMS)
    assert rows["own"]["demand_digest"] == rows["stocknet"]["demand_digest"]
    assert rows["own"]["declines_by_tier"] == {} and rows["own"]["parallel_by_tier"] == {}
    dt = rows["stocknet"]["declines_by_tier"]
    assert dt and all(v["declined"] <= v["default_accepted"] for v in dt.values())
    for v in rows["stocknet"]["parallel_by_tier"].values():
        assert v["rule"] <= v["parallel"] <= v["composites"] and v["differ"] == v["parallel"] - v["rule"]
    assert rows["stocknet"]["bids"]["turns"] == 4 * 12 and rows["stocknet"]["bids"]["slots"] > 0
    work = Path(rows["stocknet"]["es_work"])
    with gzip.open(work / "accept_rule.jsonl.gz", "rt") as fh:
        assert sum(1 for _ in fh) == 4 * 12
    with gzip.open(work / "accept_parallel.jsonl.gz", "rt") as fh:
        assert sum(1 for _ in fh) == 4 * 12
    assert not (Path(rows["own"]["es_work"]) / "accept_rule.jsonl.gz").exists()
    from tokenomics.eval.events import record

    for arm, r in rows.items():  # the episode carries this run's dataset name and key (not amendment 2's)
        with gzip.open(Path(r["es_work"]) / "episodes.jsonl.gz", "rt") as fh:
            ep = [json.loads(x) for x in fh]
        assert [e["dataset"] for e in ep] == [P.DATASET] and ep[0]["job_key"] == r["play_key"]
        assert int(r["es_episode_id"]) == record.episode_id(P.DATASET, r["play_key"])
        assert r["play_key"].startswith(f"{arm}:s2:acc:exp|")


def _row(arm: str, world: str, units: float, regime: str = "calm", dead: bool = False) -> dict[str, Any]:
    return {"job_id": f"{arm}|{world}|1", "arm": arm, "world": world, "episode": 1, "units": units, "dead": dead,
            "part": "V", "regime": regime, "demand_digest": "d", "shock_digest": "s",
            "gate_row": {"orders_full": 1, "orders_placed": 2}, "declines_by_tier": {}, "parallel_by_tier": {}}


def test_the_reading() -> None:
    worlds = [(f"c{i}", "calm") for i in range(4)] + [(f"s{i}", "shocked") for i in range(4)]
    s2 = {f"{w}|1": _row("s2", w, 100.0 + i, r) for i, (w, r) in enumerate(worlds)}
    plan = [{"job_id": f"stocknet|{w}|1"} for w, _r in worlds] + [{"job_id": "own|c0|1"}]

    def rows(delta: float, dead: str | None = None, own: float = 100.0) -> list:
        return [_row("stocknet", w, 100.0 + i + delta + (0.5 if i % 2 else -0.5), r, dead == w)
                for i, (w, r) in enumerate(worlds)] + [_row("own", "c0", own)]

    r = P.reading(rows(0.0), plan, dry=True, s2=s2)
    assert r["status"] == "valid" and r["reading"] == "accept_at_12" and not r["deciding"]["short_cells"]
    short = P.reading(rows(-20.0), plan, dry=True, s2=s2)
    assert short["reading"] == "accept_at_42_only" and short["deciding"]["short_cells"]
    assert P.reading(rows(5.0, dead="s1"), plan, dry=True, s2=s2)["reading"] == "accept_at_42_only"
    assert P.reading(rows(0.0, own=99.0), plan, dry=False, s2=s2)["status"] == "invalid"  # own differs
    assert P.reading(rows(0.0)[:-1], plan, dry=True, s2=s2)["status"] == "invalid"  # a missing row


def test_the_size_prices_measured_plays() -> None:
    p = P.size_plan(P.jobs())
    assert p["plays"] == 29 and p["type"] == "ccx13" and p["run"]
    assert p["guard_vcpu_h"] == pytest.approx(1.5 * p["estimate_vcpu_h"], abs=2e-3)


def test_the_parallel_input_is_read_by_a_query(tmp_path: Path) -> None:
    """A recorded play with the measured rule (hand-written stack, no checkpoint): `accept_parallel_by_tier.sql` sums to
    the policy's own rows, and the manifest names schema version 4."""
    from dataclasses import replace

    from tokenomics.env import TokenomicsAECEnv
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval import baselines as bl
    from tokenomics.eval.events import driver_tables, record, store
    from tokenomics.eval.events import rb_record as rr
    from tokenomics.eval.rotation_routers import ordering_round_robin
    from tokenomics.eval.runner import run_episode

    cfg = replace(record.world_config(3, regime="calm"), fund_mechanism="spend_receipts")
    env = TokenomicsAECEnv(config=cfg, horizon=20, producer_turns=True)
    env.record_events = True
    acc = P.MeasuredStockNet()
    run_episode(env, bl.producing_policy("entity_planner_buyahead_k5_rf5"), ordering_round_robin, seed=1,
                fund_policy=default_fund_policy, accept_policy=acc)
    eid = record.episode_id("par-test", "stocknet")
    rr.write_job(tmp_path / "work" / str(eid), eid,
                 rr.job_tables(env, dataset="par-test", job_key="stocknet", arm="stocknet", world="w-a", world_seed=3,
                               seed=1, horizon=20, seconds=0.0),
                 {"accept_rule": [dict(x, seq=i) for i, x in enumerate(acc.rows)],
                  "accept_parallel": [dict(x, seq=i) for i, x in enumerate(acc.parallel)]})
    segs = rr.Segments(tmp_path, "par-test")
    segs.close([(eid, tmp_path / "work" / str(eid))])
    man = segs.finish("0" * 40)
    assert man["driver_tables"]["schema_version"] >= 4 and "schema_v4_sha256" in man["driver_tables"]
    con = store.connect()
    store.attach_views(con, str(tmp_path / "dataset"))
    driver_tables.attach_views(con, str(tmp_path / "dataset"))
    sql = (Path(store.__file__).parent / "analyses" / "accept_parallel_by_tier.sql").read_text()
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    for k in ("composites", "rule", "parallel", "differ"):
        assert sum(r[k] for r in rows) == sum(x[k] for x in acc.parallel)
    assert sum(r["rule"] for r in rows) > 0 and {r["tier"] for r in rows} <= {"raw", "intermediate", "final"}
    assert all(x["rule"] <= x["parallel"] and x["differ"] == x["parallel"] - x["rule"] for x in acc.parallel)
