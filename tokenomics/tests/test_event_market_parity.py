"""Parity of the market view with the event record (add-producer-market-observations task 1.3, design.md D4.3,
ADR-0067): on recorded dry-run episodes (horizon 12, 12 producers; plain auction and producer turns; today's fund rule
and `spend_cutoff`) every value of every producer's market view at every played cycle equals what
`eval/events/analyses/market_observations.sql` computes from the events; an event replay of a recorded episode
rebuilds the same views. Hand-written producers (`entity_planner`, or the hand-written stack's producer `k5_rf5`), with
`round_robin`; no torch.

Besides the 12-producer worlds, a small hand-built world (`_tiny`: two suppliers of a raw input, one with capacity 4,
an intermediate on two capacity types, outages) played by the hand-written stack's producer `k5_rf5` loses own orders at economy level to
`price`, `capacity`, `hidden` and `late` (and `unfunded` under `entity_planner`), so the query's groups are checked on
real losses. `declined` is unreachable with hand-written stacks: the default accept turn reproduces the auction, and a
bid it declines that would not have fitted is labelled `displaced` (ADR-0067); `unrouted` is unreachable with
`round_robin`, which routes every order."""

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
from tokenomics.eval.baselines import ORDERING_BASELINES, producing_policy  # noqa: E402
from tokenomics.eval.events import record, replay, store  # noqa: E402
from tokenomics.eval.market_env import enable_market_view  # noqa: E402
from tokenomics.eval.rotation_routers import ordering_round_robin  # noqa: E402
from tokenomics.eval.runner import run_episode  # noqa: E402

SQL = Path(store.__file__).resolve().parent / "analyses" / "market_observations.sql"
DATASET = "market-parity"
PLANNER, HAND_WRITTEN_K5 = "entity_planner", "entity_planner_buyahead_k5_rf5"
# (world seed or "tiny", regime, episode seed, producer turns, fund mechanism, producing policy)
CASES = ((3, "calm", 1, False, None, PLANNER), (4, "shocked", 1, True, None, PLANNER),
         (3, "calm", 2, True, "spend_cutoff", PLANNER), (4, "shocked", 2, False, "spend_cutoff", PLANNER),
         ("tiny", "outage", 1, False, None, HAND_WRITTEN_K5),
         ("tiny", "outage", 1, True, "spend_cutoff", HAND_WRITTEN_K5),
         ("tiny", "outage", 1, False, None, PLANNER),
         # add-partial-delivery 1.2 (ADR-0069): partial delivery with a splitting orderer, so parts and `partial`
         # resolutions happen (8-tuples: + the rule and the orderer)
         ("tiny", "outage", 1, False, None, HAND_WRITTEN_K5, "by_part", "proportional"),
         (3, "calm", 1, True, "spend_cutoff", PLANNER, "by_part", "proportional"))
HORIZON = 12
BUILD = ms.build_market_system  # the real builder, taken once (the fixture patches the module attribute)

Views = dict[int, dict[str, ProducerMarketView]]


def _name(c: tuple) -> str:
    extra = f"-{c[6]}-{c[7]}" if len(c) > 6 else ""
    return f"w{c[0]}-{c[1]}-s{c[2]}-{'turns' if c[3] else 'auction'}-{c[4] or 'cutoff'}-{c[5]}{extra}"


def _tiny() -> Any:
    """`test_domain_market_view.tiny()` with an outage of pb (cycles 2-5): raw 1 (pa capacity 4, pb), raw 2 (pc),
    intermediate 3 on capacity types a and b (pd), final 4 (pe); consumers order 4 and, competing for pa, product 1.
    Producer ids sort in configuration order: the env acts in sorted-id order and the event store's replay in
    configuration order (it records no acting order), which coincide in every family world."""
    from tokenomics.domain.config import (Configuration, ConsumerConfig, ProcessSheet, ProducingAgentConfig,
                                          Restoration, Upgrade)
    from tokenomics.domain.shocks import ShockEvent, ShockKind, ShockModel, ShockTarget

    def producer(pid: str, caps: dict[str, int], produces: set[int]) -> ProducingAgentConfig:
        t = sorted(caps)[0]
        return ProducingAgentConfig(pid, caps, 0, Restoration(1, 1, t, cost=10), Upgrade(1, 1, t, cost=10),
                                    produces=frozenset(produces), inventory_limit=50, replenish_cost_per_unit=5)

    def outage(pid: str, start: int, duration: int) -> ShockEvent:
        return ShockEvent(ShockKind.PRODUCER_OUTAGE, ShockTarget(producer=pid), start, duration, 1.0)

    cfg = Configuration(
        cycle_emission=200,
        process_sheets=[ProcessSheet(1, {"a": 1}), ProcessSheet(2, {"b": 2}),
                        ProcessSheet(3, {"a": 1, "b": 1}, {1: 2}), ProcessSheet(4, {"c": 1}, {3: 1, 2: 1})],
        producer_configs=[producer("pa", {"a": 4}, {1}), producer("pb", {"a": 10}, {1}),
                          producer("pc", {"b": 10}, {2}), producer("pd", {"a": 10, "b": 10}, {3}),
                          producer("pe", {"c": 10}, {4})],
        consumers=[ConsumerConfig("cF", 4, schedule=((4, 2),)), ConsumerConfig("c1", 1, schedule=((1, 3),))],
        shocks=ShockModel(events=(outage("pb", 2, 4),)))
    cfg.validate()
    return cfg


def _cfg(c: tuple) -> Any:
    cfg = _tiny() if c[0] == "tiny" else record.world_config(c[0], regime=c[1])
    cfg = replace(cfg, fund_mechanism=c[4]) if c[4] else cfg
    return replace(cfg, partial_delivery=c[6]) if len(c) > 6 else cfg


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

    def smooth(row: Any, key: tuple) -> None:  # ruling 12
        held("accepted_low_avg", row.accepted_low_avg, key)
        held("displaced_price", row.displaced_price, key)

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
            k = (t, pid, "producer", None, None, None)
            for f in ("fund", "budget", "budget_share", "receipts", "receipts_ema"):
                out[(*k, f)] = float(getattr(m, f))
            out[(*k, "budget_known")] = float(m.budget_known)
            for d in m.declared:
                k = (t, pid, "declared", None, d.product, None)
                out[(*k, "derived_demand")], out[(*k, "declarers")] = float(d.derived_demand), float(d.declarers)
                out[(*k, "downstream_stock")] = float(d.downstream_stock)
            for b in m.slots:
                k = (t, pid, "slot", b.role, b.product, None)
                out[(*k, "suppliers")] = float(b.suppliers)
                rng(b.accepted_price, k)
                smooth(b, k)
                out[(*k, "lowest_entry_price")], out[(*k, "entry_known")] = b.lowest_entry_price, float(b.entry_known)
                out[(*k, "entry_unknown")] = float(b.entry_unknown)
                held("own_order_price", b.own_order_price, k)
                held("own_lost_on_price", b.own_lost_on_price, k)
                held("own_accepted_price", b.own_accepted_price, k)
                outcomes(b.outcomes, k)
            for s in m.suppliers:
                k = (t, pid, "supplier", s.role, s.product, s.supplier)
                rng(s.accepted_price, k)
                smooth(s, k)
                out[(*k, "entry_price")], out[(*k, "entry_known")] = s.entry_price, float(s.entry_known)
                out[(*k, "entry_age")] = float(s.entry_age)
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
            order = ORDERING_BASELINES[c[7]] if len(c) > 6 else ordering_round_robin
            stats = run_episode(env, producing_policy(c[5]), order, seed=c[2])
            assert isinstance(env.system, ms.MarketViewSystem)
            eid = record.episode_id(DATASET, _name(c))
            record.write_episode(writer, eid, record.episode_tables(
                cfg, record.Played(stats, env, time.perf_counter() - t0),
                arm=record.ARM_TURNS if c[3] else record.ARM_AUCTION, world=f"{c[0]}-{c[1]}",
                world_seed=0 if c[0] == "tiny" else c[0], seed=c[2], horizon=HORIZON, producer_turns=c[3], job_key=_name(c),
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
    for eid, cycle, producer, level, slot, product, supplier, field, value in rows:
        sql.setdefault(int(eid), {})[(int(cycle), producer, level, slot, product, supplier, field)] = value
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
    assert total > 50_000  # 7 episodes x 12 cycles x (12 or 5) producers x every field


def test_the_parity_is_not_trivial(dataset: dict[str, Any]) -> None:
    """The episodes exercise what the view measures: prices known, losses on price, deliveries with a delay,
    derived demand upstream, downstream stock, budgets known under the mechanism, receipts."""
    vals: dict[str, float] = {}
    for eid, p in dataset["played"].items():
        for k, v in flatten(p["views"], p["cycles"]).items():
            f = k[-1] if k[2] != "producer" or k[-1] != "budget_known" else f"budget_known:{p['case'][4]}"
            vals[f] = max(vals.get(f, 0.0), v)
            vals[f"{k[2]}:{k[-1]}"] = max(vals.get(f"{k[2]}:{k[-1]}", 0.0), v)
    for f in ("price_known", "entry_known", "own_order_price_known", "own_accepted_price_known",
              "own_routed_price_known", "delivered_any", "derived_demand", "downstream_stock", "receipts",
              "ema_ordered", "ema_funded", "ema_accepted", "ema_delivered", "budget_known:spend_cutoff"):
        assert vals.get(f, 0.0) > 0, f
    assert vals.get("budget_known:None", 0.0) == 0.0
    # real own-order losses in every group a hand-written stack can reach, at both levels
    for f in ("slot:lost_price", "slot:lost_capacity", "slot:lost_hidden", "slot:lost_late",
              "slot:lost_unfunded", "supplier:lost_price", "supplier:lost_capacity", "supplier:lost_hidden",
              "supplier:lost_late", "own_lost_on_price_known", "entry_age", "entry_unknown",
              "slot:accepted_low_avg_known", "slot:displaced_price_known", "supplier:accepted_low_avg_known",
              "supplier:displaced_price_known"):
        assert vals.get(f, 0.0) > 0, f
    assert vals.get("slot:lost_declined", 0.0) == 0.0 and vals.get("slot:lost_unrouted", 0.0) == 0.0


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
    changed = {(int(r[0]), *r[1:8]): r[8] for r in con.execute(SQL.read_text()).fetchall()}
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
    new = {(int(r[0]), *r[1:8]): r[8] for r in rows}

    def total(d: dict, level: str, field: str) -> float:
        return sum(v for k, v in d.items() if k[3] == level and k[7] == field)

    for level in ("slot", "supplier"):
        late = total(base, level, "lost_late")
        assert late > 0, level
        assert total(new, level, "lost_late") == 0.0
        moved = total(new, level, f"lost_{group}") - total(base, level, f"lost_{group}")
        assert moved == pytest.approx(late), (level, group)


def test_an_unknown_failure_reason_stops_the_query(dataset: dict[str, Any]) -> None:
    """As `market_view.reason_group` raises on a failed bid with an unknown reason, the query raises too."""
    import duckdb

    con = store.connect()
    store.attach_views(con, dataset["out"] / "parquet")
    con.execute("CREATE OR REPLACE VIEW bid_outcome AS SELECT * REPLACE (CASE WHEN reason = 'ttl' THEN 'mystery' "
                f"ELSE reason END AS reason) FROM read_parquet('{dataset['out'] / 'parquet' / 'bid_outcome'}/*.parquet')")
    with pytest.raises(duckdb.Error, match="unknown reason mystery"):
        con.execute(SQL.read_text()).fetchall()


def test_one_product_bought_for_two_slots_stays_apart_in_view_and_query(dataset: dict[str, Any]) -> None:
    """Ruling 10 on recorded episodes: whenever a producer holds an input slot and an investment slot of the same
    product and both have an own order price, the view and the query give each slot its own value (they differ in
    these episodes, so a product key would have mixed them), and the two agree."""
    seen = 0
    for eid, p in dataset["played"].items():
        q = dataset["sql"][eid]
        for t, by_pid in p["views"].items():
            if t > p["cycles"]:
                continue
            for pid, m in by_pid.items():
                for inv in (b for b in m.slots if b.role != "input"):
                    inp = m.slot_row("input", inv.product)
                    if inp is None or not (inp.own_order_price.known and inv.own_order_price.known):
                        continue
                    if inp.own_order_price.value == inv.own_order_price.value:
                        continue
                    k = (t, pid, "slot", "{role}", inv.product, None, "own_order_price_value")
                    a = q[tuple(inv.role if x == "{role}" else x for x in k)]
                    b = q[tuple("input" if x == "{role}" else x for x in k)]
                    assert (a, b) == (inv.own_order_price.value, inp.own_order_price.value) and a != b
                    seen += 1
    assert seen > 0, "no recorded producer priced one product differently as an input and as an investment"


def test_partial_delivery_cases_split_and_resolve_partial(dataset: dict[str, Any]) -> None:
    """add-partial-delivery 1.2: the rule's cases really split orders and resolve some `partial`, so the parity above
    covers parts delivered at economy level and orders losing only their undelivered units."""
    con = dataset["con"]
    ids = [eid for eid, p in dataset["played"].items() if len(p["case"]) > 6]
    assert len(ids) == 2
    for eid in ids:
        n = con.execute("SELECT count(*) FROM order_resolved WHERE episode_id = ? AND outcome = 'partial'",
                        [eid]).fetchone()[0]
        assert n > 0, dataset["played"][eid]["case"]
    other = [eid for eid in dataset["played"] if eid not in ids]
    assert con.execute(f"SELECT count(*) FROM order_resolved WHERE outcome = 'partial' AND episode_id IN "
                       f"({','.join(str(e) for e in other)})").fetchone()[0] == 0
