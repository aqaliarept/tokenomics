"""Parity of the market view with the event record (add-producer-market-observations task 1.3, design.md D4.3,
ADR-0067): on recorded dry-run episodes (horizon 12, 12 producers; plain auction and producer turns; today's fund rule
and `spend_cutoff`) every value of every producer's market view at every played cycle equals what
`eval/events/analyses/market_observations.sql` computes from the events; a replay of a recorded episode rebuilds the
same views. Hand-written stack (`entity_planner` + `round_robin`), no torch."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")

from tokenomics.domain import market_system as ms  # noqa: E402
from tokenomics.domain.market_view import ProducerMarketView  # noqa: E402
from tokenomics.env import TokenomicsAECEnv  # noqa: E402
from tokenomics.eval.baselines import PRODUCING_BASELINES  # noqa: E402
from tokenomics.eval.events import record, replay, store  # noqa: E402
from tokenomics.eval.market_env import enable_market_view  # noqa: E402
from tokenomics.eval.rotation_routers import ordering_round_robin  # noqa: E402
from tokenomics.eval.runner import run_episode  # noqa: E402

SQL = Path(store.__file__).resolve().parent / "analyses" / "market_observations.sql"
DATASET = "market-parity"
# (world seed, regime, episode seed, producer turns, fund mechanism)
CASES = ((3, "calm", 1, False, None), (4, "shocked", 1, True, None), (3, "calm", 2, True, "spend_cutoff"),
         (4, "shocked", 2, False, "spend_cutoff"))
HORIZON = 12
BUILD = ms.build_market_system  # the real builder, taken once (the fixture patches the module attribute)

Views = dict[int, dict[str, ProducerMarketView]]


def _name(c: tuple) -> str:
    return f"w{c[0]}-{c[1]}-s{c[2]}-{'turns' if c[3] else 'auction'}-{c[4] or 'cutoff'}"


def _cfg(c: tuple) -> Any:
    cfg = record.world_config(c[0], regime=c[1])
    return replace(cfg, fund_mechanism=c[4]) if c[4] else cfg


def _capturing_builder(views: Views) -> Any:
    """`build_market_system` that records every producer's view at the start of each cycle (after the fold)."""
    def build(*args: Any, **kwargs: Any) -> Any:
        s = BUILD(*args, **kwargs)
        views[s.cycle_counter] = {p: s.market_view(p) for p in s.producing_agents}
        inner = s.complete_cycle

        def complete_cycle() -> Any:
            res = inner()
            views[s.cycle_counter] = {p: s.market_view(p) for p in s.producing_agents}
            return res

        s.complete_cycle = complete_cycle
        return s

    return build


def flatten(views: Views, cycles: int) -> dict[tuple, float]:
    """The views as the query's long form: (cycle, producer, level, product, supplier, field) -> value."""
    out: dict[tuple, float] = {}

    def held(prefix: str, h: Any, key: tuple) -> None:
        out[(*key, f"{prefix}_value")] = h.value
        out[(*key, f"{prefix}_age")] = float(h.age)
        out[(*key, f"{prefix}_known")] = float(h.known)

    def rng(r: Any, key: tuple) -> None:
        out[(*key, "price_high")], out[(*key, "price_low")] = r.high, r.low
        out[(*key, "price_age")], out[(*key, "price_known")] = float(r.age), float(r.known)

    def outcomes(o: Any, key: tuple) -> None:
        for n, v in o.flows.items():
            out[(*key, f"ema_{n}")] = v
        for n, v in o.lost_by_group.items():
            out[(*key, f"lost_{n}")] = v
        out[(*key, "delay")], out[(*key, "delivered_any")] = o.delay, float(o.delivered_any)

    for t, by_pid in views.items():
        if t > cycles:
            continue  # the trailing, unplayed cycle: its consumer orders are never in the record
        for pid, m in by_pid.items():
            k = (t, pid, "producer", None, None)
            for f in ("fund", "budget", "budget_share", "receipts", "receipts_ema"):
                out[(*k, f)] = float(getattr(m, f))
            out[(*k, "budget_known")] = float(m.budget_known)
            for d in m.declared:
                k = (t, pid, "declared", d.product, None)
                out[(*k, "derived_demand")], out[(*k, "declarers")] = float(d.derived_demand), float(d.declarers)
                out[(*k, "downstream_stock")] = float(d.downstream_stock)
            for b in m.bought:
                k = (t, pid, "bought", b.product, None)
                out[(*k, "suppliers")] = float(b.suppliers)
                rng(b.accepted_price, k)
                out[(*k, "lowest_entry_price")], out[(*k, "entry_known")] = b.lowest_entry_price, float(b.entry_known)
                held("own_order_price", b.own_order_price, k)
                held("own_lost_on_price", b.own_lost_on_price, k)
                held("own_accepted_price", b.own_accepted_price, k)
                outcomes(b.outcomes, k)
            for s in m.suppliers:
                k = (t, pid, "supplier", s.product, s.supplier)
                rng(s.accepted_price, k)
                out[(*k, "entry_price")], out[(*k, "entry_known")] = s.entry_price, float(s.entry_known)
                held("own_routed_price", s.own_routed_price, k)
                held("own_lost_on_price", s.own_lost_on_price, k)
                held("own_accepted_price", s.own_accepted_price, k)
                outcomes(s.outcomes, k)
    return out


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    mp = pytest.MonkeyPatch()
    out = tmp_path_factory.mktemp("market-parity")
    writer = store.SegmentWriter(out / "segment")
    played: dict[int, dict[str, Any]] = {}
    try:
        for c in CASES:
            cfg, views = _cfg(c), {}
            mp.setattr(ms, "build_market_system", _capturing_builder(views))
            env = enable_market_view(TokenomicsAECEnv(config=cfg, horizon=HORIZON, producer_turns=c[3]))
            env.record_events = True
            t0 = time.perf_counter()
            stats = run_episode(env, PRODUCING_BASELINES["entity_planner"], ordering_round_robin, seed=c[2])
            assert isinstance(env.system, ms.MarketViewSystem)
            eid = record.episode_id(DATASET, _name(c))
            record.write_episode(writer, eid, record.episode_tables(
                cfg, record.Played(stats, env, time.perf_counter() - t0),
                arm=record.ARM_TURNS if c[3] else record.ARM_AUCTION, world=f"sparse_wide-12-{c[1]}",
                world_seed=c[0], seed=c[2], horizon=HORIZON, producer_turns=c[3], job_key=_name(c),
                dataset=DATASET))
            played[eid] = {"case": c, "views": views, "cycles": int(stats["cycles"]),
                           "row": record.stats_json(stats)}
    finally:
        mp.undo()
    writer.close()
    con = store.connect()
    store.convert(out / "segment", out / "parquet", con)
    store.attach_views(con, out / "parquet")
    cur = con.execute(SQL.read_text())
    rows = cur.fetchall()
    sql: dict[int, dict[tuple, float]] = {}
    for eid, cycle, producer, level, product, supplier, field, value in rows:
        sql.setdefault(int(eid), {})[(int(cycle), producer, level, product, supplier, field)] = value
    return {"con": con, "played": played, "sql": sql, "out": out}


def test_every_value_of_every_view_equals_the_query(dataset: dict[str, Any]) -> None:
    total = 0
    for eid, p in dataset["played"].items():
        py = flatten(p["views"], p["cycles"])
        q = dataset["sql"][eid]
        assert set(py) == set(q), (p["case"], sorted(set(py) ^ set(q))[:5])
        diff = [(k, py[k], q[k]) for k in py if py[k] != q[k]]
        assert not diff, (p["case"], len(diff), diff[:5])
        total += len(py)
    assert total > 50_000  # 4 episodes x 12 cycles x 12 producers x every field


def test_the_parity_is_not_trivial(dataset: dict[str, Any]) -> None:
    """The episodes exercise what the view measures: prices known, losses on price, deliveries with a delay,
    derived demand upstream, downstream stock, budgets known under the mechanism, receipts."""
    vals: dict[str, float] = {}
    for eid, p in dataset["played"].items():
        for k, v in flatten(p["views"], p["cycles"]).items():
            f = k[-1] if k[2] != "producer" or k[-1] != "budget_known" else f"budget_known:{p['case'][4]}"
            vals[f] = max(vals.get(f, 0.0), v)
    for f in ("price_known", "entry_known", "own_order_price_known", "own_accepted_price_known",
              "own_routed_price_known", "delivered_any", "derived_demand", "downstream_stock", "receipts",
              "ema_ordered", "ema_funded", "ema_accepted", "ema_delivered", "budget_known:spend_cutoff"):
        assert vals.get(f, 0.0) > 0, f
    assert vals.get("budget_known:None", 0.0) == 0.0


def test_a_replay_rebuilds_the_same_views(dataset: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    for eid, p in dataset["played"].items():
        views: Views = {}
        monkeypatch.setattr(replay, "build_system", _capturing_builder(views))
        tables = replay.load_tables(dataset["con"], eid)
        replay.replay_episode(tables)
        assert {t: v for t, v in views.items() if t <= p["cycles"]} == \
               {t: v for t, v in p["views"].items() if t <= p["cycles"]}, p["case"]


def test_the_query_notices_a_changed_flow(dataset: dict[str, Any]) -> None:
    con = store.connect()
    store.attach_views(con, dataset["out"] / "parquet")
    con.execute("CREATE OR REPLACE VIEW bid_routed AS SELECT * REPLACE (tokens + 1 AS tokens) FROM "
                f"read_parquet('{dataset['out'] / 'parquet' / 'bid_routed'}/*.parquet')")
    changed = {(int(r[0]), *r[1:7]): r[7] for r in con.execute(SQL.read_text()).fetchall()}
    base = {(eid, *k): v for eid, q in dataset["sql"].items() for k, v in q.items()}
    assert set(changed) == set(base)
    assert sum(1 for k in base if base[k] != changed[k]) > 100


@pytest.mark.parametrize("reason,group", [("outage", "hidden"), ("declined", "declined"), ("displaced", "price"),
                                          ("no_fit", "capacity"), ("dropped", "capacity")])
def test_every_reason_maps_to_its_group(dataset: dict[str, Any], reason: str, group: str) -> None:
    """The episodes lose own orders only `late` (and `unfunded`) at economy level, so the query's reason map is
    checked by relabelling the recorded `ttl` failures: their units move from `lost_late` to the reason's group, at
    both levels, and `outage` never appears in the output (ADR-0055, ADR-0061 D2)."""
    con = store.connect()
    store.attach_views(con, dataset["out"] / "parquet")
    con.execute(f"CREATE OR REPLACE VIEW bid_outcome AS SELECT * REPLACE (CASE WHEN reason = 'ttl' THEN '{reason}' "
                f"ELSE reason END AS reason) FROM read_parquet('{dataset['out'] / 'parquet' / 'bid_outcome'}/*.parquet')")
    rows = con.execute(SQL.read_text()).fetchall()
    assert not any("outage" in str(r) for r in rows)
    base = {(eid, *k): v for eid, q in dataset["sql"].items() for k, v in q.items()}
    new = {(int(r[0]), *r[1:7]): r[7] for r in rows}

    def total(d: dict, level: str, field: str) -> float:
        return sum(v for k, v in d.items() if k[3] == level and k[6] == field)

    for level in ("bought", "supplier"):
        late = total(base, level, "lost_late")
        assert late > 0, level
        assert total(new, level, "lost_late") == 0.0
        moved = total(new, level, f"lost_{group}") - total(base, level, f"lost_{group}")
        assert moved == pytest.approx(late), (level, group)
