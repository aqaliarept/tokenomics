"""add-supply-cause-by-ttl task 1.2: the chain timing recorder (`eval/chain_timing.ChainTimingObserver`) on
hand-built episodes, one per lag (design.md D2). A fake system: P assembles `good` from `mid`, M makes `mid` from
`raw`, U makes `raw`; the recorder is driven by planted fund flags, bid outcomes and resolutions, as
`System.start_ordering` / `System.complete_cycle` would hand them over. No torch."""

from __future__ import annotations

import json
from types import SimpleNamespace

from tokenomics.domain.config import ProcessSheet, ProducingAgentConfig, Restoration, Upgrade
from tokenomics.domain.order import Order
from tokenomics.domain.producing_agent import ProducingAgent
from tokenomics.domain.requests import ConsumerRequest, ReplenishmentRequest
from tokenomics.domain.system import BidOutcome, OrderResolution
from tokenomics.eval import chain_timing as ct
from tokenomics.eval import supply_trace as st

GOOD = ProcessSheet("good", {"a": 1}, {"mid": 1})  # final: 1 a + 1 mid per unit
MID = ProcessSheet("mid", {"m": 1}, {"raw": 1})    # intermediate
RAW = ProcessSheet("raw", {"u": 1})                # primal
SHEETS = {"good": GOOD, "mid": MID, "raw": RAW}


def _producer(pid: str, cap_type: str, sheet: ProcessSheet) -> ProducingAgent:
    cfg = ProducingAgentConfig(id=pid, capacities={cap_type: 10}, degradation=0,
                               restoration=Restoration("raw", 1, cap_type), upgrade=Upgrade("raw", 1, cap_type),
                               produces=frozenset({sheet.product}), inventory_limit=10)
    return ProducingAgent(cfg, {sheet.product: sheet})


class World:
    """Fake system driven cycle by cycle (as tests/test_supply_trace.py's World)."""

    def __init__(self, observer: type[st.SupplyObserver] = ct.ChainTimingObserver) -> None:
        self.p, self.m, self.u = _producer("P", "a", GOOD), _producer("M", "m", MID), _producer("U", "u", RAW)
        self.m.inventory["raw"] = 5  # M can make mid: the missing mid is not (b3)
        self.system = SimpleNamespace(cycle_counter=0, _outages_by_cycle={}, process_sheets=SHEETS,
                                      producing_agents={"P": self.p, "M": self.m, "U": self.u}, orders={},
                                      complete_cycle=lambda: None)
        self.obs = observer()
        self.obs.attach_system(self.system)

    def consumer(self, oid: int, qty: int = 2) -> None:
        """A consumer order placed for the next played cycle (`System._place_consumer_orders`)."""
        self.system.orders[oid] = Order.new_consumer_order(
            oid, GOOD, ConsumerRequest(consumer_id="c0", product="good", tokens=10, quantity=qty),
            placement_cycle=self.system.cycle_counter + 1)

    def input(self, oid: int, pid: str, product: str, qty: int = 2) -> None:
        """A replenishment order the producer's command places this cycle (unfunded until the fund backs it)."""
        self.system.orders[oid] = Order.new_replenishment_order(
            oid, SHEETS[product], ReplenishmentRequest(pid, product, qty, float("nan")))

    def cycle(self, outcomes: list[tuple] = (), resolutions: list[tuple] = (), fund: tuple = ()) -> None:
        c = self.system.cycle_counter = self.system.cycle_counter + 1
        for oid in fund:  # start_ordering's fund
            self.system.orders[oid].fund(5)
        self.obs.before(self.system)
        result = SimpleNamespace(
            bid_outcomes=[BidOutcome(pid, oid, self.system.orders[oid].kind(), self.system.orders[oid].product, 2,
                                     2, out, reason) for pid, oid, out, reason in outcomes],
            order_resolutions=[OrderResolution(oid, self.system.orders[oid].kind(), self.system.orders[oid].product,
                                               2, done, 2 if done else 0) for oid, done in resolutions])
        self.obs.after(result)
        for oid, _ in resolutions:
            self.system.orders.pop(oid)
        assert c == self.obs.cycle

    def timing(self) -> dict:
        return self.obs.timing()


def test_recipe_levels() -> None:
    assert ct.recipe_levels(SHEETS) == {"good": 2, "mid": 1, "raw": 0}
    assert [ct.level_name(d) for d in (0, 1, 2)] == ["raw", "intermediate", "depth2"]


def test_consumer_order_held_in_its_first_cycle() -> None:
    w = World()
    w.consumer(1)
    w.cycle([("P", 1, "accepted", None), ("P", 1, "completed", None)], [(1, True)])
    t = w.timing()
    assert t["consumer_held"] == {"0": 1}
    assert t["consumer_resolved"] == {"completed": {"0": 1}, "lost": {}, "open": 0}


def test_consumer_order_held_a_cycle_late() -> None:
    w = World()
    w.consumer(1)
    w.cycle([("P", 1, "rejected", "displaced")])
    w.cycle([("P", 1, "accepted", None), ("P", 1, "completed", None)], [(1, True)])
    t = w.timing()
    assert t["consumer_held"] == {"1": 1}
    assert t["consumer_resolved"]["completed"] == {"1": 1}


def test_consumer_order_never_held_and_one_open() -> None:
    w = World()
    w.consumer(1)
    w.consumer(2)
    w.cycle([("P", 1, "rejected", "no_fit")])
    w.cycle([("P", 1, "rejected", "no_fit")], [(1, False)])
    t = w.timing()
    assert t["consumer_held"] == {"never": 1, "open": 1}
    assert t["consumer_resolved"] == {"completed": {}, "lost": {"1": 1}, "open": 1}


def test_input_order_funded_late() -> None:
    """Planted: the domain funds a producer order in its first cycle or never (it expires unfunded); the recorder
    measures whatever lag the events show."""
    w = World()
    w.input(10, "M", "raw")
    w.cycle()                      # placed, not funded
    w.cycle([("U", 10, "accepted", None), ("U", 10, "completed", None)], [(10, True)], fund=(10,))
    raw = w.timing()["input"]["raw"]
    assert raw["funding"] == {"1": 1} and raw["accept"] == {"1": 1} and raw["delivery"] == {"1": 1}
    assert raw["placed"] == 1 and raw["never_funded"] == 0 and raw["never_accepted"] == 0


def test_input_order_never_accepted_and_one_never_funded() -> None:
    w = World()
    w.input(10, "P", "mid")
    w.input(11, "P", "mid")
    w.cycle([("M", 10, "rejected", "no_fit")], [(11, False)], fund=(10,))  # 11 expires unfunded
    w.cycle([("M", 10, "rejected", "no_fit")])
    w.cycle([("M", 10, "rejected", "no_fit")], [(10, False)])
    mid = w.timing()["input"]["intermediate"]
    assert mid["funding"] == {"0": 1, "never": 1}
    assert mid["accept"] == {"never": 2} and mid["delivery"] == {"rejected": 2}
    assert (mid["placed"], mid["never_funded"], mid["never_accepted"], mid["funded_never_accepted"]) == (2, 1, 2, 1)
    cells = w.obs.cells()
    pooled = ct.pool([cells, cells])
    row = pooled["input"]["intermediate"]
    assert row["placed"] == 4 and row["share_never_funded"] == 0.5 and row["share_never_accepted"] == 1.0
    assert row["share_funded_never_accepted"] == 1.0
    assert pooled["calendar_min"] == ct.CALENDAR_MIN


def _late_input_episode(w: World) -> None:
    """Consumer order 1 (placed cycle 1, TTL 2) held by P in cycle 1; P buys the missing mid (order 10) in cycle 1;
    the order is lost in its last cycle 3 (reservation TTL); the mid arrives in cycle 4."""
    w.consumer(1)
    w.input(10, "P", "mid")
    w.cycle([("P", 1, "accepted", None), ("M", 10, "accepted", None)], fund=(10,))
    w.cycle()
    w.cycle([("P", 1, "failed", "ttl")], [(1, False)])
    w.cycle([("M", 10, "completed", None)], [(10, True)])


def test_input_arrives_one_cycle_after_the_orders_last_cycle() -> None:
    w = World()
    _late_input_episode(w)
    cells = w.obs.cells()
    assert float(cells["st_b2_late"]) == 2.0  # the observer's class
    t = w.timing()
    assert t["b2"] == {"units": 2, "ordered": {"0": 2}, "arrival": {"1": 2}, "ordered_first": {"0": 2},
                       "arrival_first": {"1": 2}, "level": {"intermediate": 2}}
    assert t["consumer_held"] == {"0": 1} and t["consumer_resolved"]["lost"] == {"2": 1}
    mid = t["input"]["intermediate"]
    assert mid["funding"] == {"0": 1} and mid["accept"] == {"0": 1} and mid["delivery"] == {"3": 1}
    assert ct.timing_problems(cells) == []


def test_input_still_open_when_the_order_is_lost() -> None:
    w = World()
    w.consumer(1)
    w.input(10, "P", "mid")
    w.cycle([("P", 1, "accepted", None)], fund=(10,))
    w.cycle()
    w.cycle([("P", 1, "failed", "ttl")], [(1, False)])
    cells = w.obs.cells()
    assert float(cells["st_b2_open"]) == 2.0
    assert json.loads(cells[ct.CT_B2])["arrival"] == {"open": 2}
    assert ct.timing_problems(cells) == []


def test_the_recorder_leaves_the_observer_cells_unchanged() -> None:
    plain, timed = World(st.SupplyObserver), World()
    _late_input_episode(plain)
    _late_input_episode(timed)
    a, b = plain.obs.cells(), timed.obs.cells()
    assert {k: v for k, v in b.items() if not k.startswith("ct_")} == a
    assert set(b) - set(a) == set(ct.CT_COLUMNS)


def test_timing_problems_flag_a_b2_mismatch_and_a_placement_mismatch() -> None:
    w = World()
    _late_input_episode(w)
    cells = w.obs.cells()
    assert ct.timing_problems({**cells, ct.CT_B2_UNITS: "1.0"}) != []
    assert ct.timing_problems({**cells, ct.CT_PLACEMENT_MISMATCH: "1.0"}) != []
    v = World()
    v.consumer(1)
    v.system.orders[1].placement_cycle = 5  # placed for another cycle than the one it is first live in
    v.cycle()
    assert float(v.obs.cells()[ct.CT_PLACEMENT_MISMATCH]) == 1.0


def test_b2_link_is_the_latest_live_order_and_the_earliest_is_kept_beside_it() -> None:
    """P orders mid in cycle 1 (rejected upstream in cycle 2) and again in cycle 2 (still open); the order is lost
    in cycle 3: the observer links the cycle-2 order (b2_open), the earliest is the cycle-1 one."""
    w = World()
    w.consumer(1)
    w.input(10, "P", "mid")
    w.cycle([("P", 1, "accepted", None)], fund=(10,))
    w.input(11, "P", "mid")
    w.cycle([("M", 10, "rejected", "no_fit")], [(10, False)], fund=(11,))
    w.cycle([("P", 1, "failed", "ttl")], [(1, False)])
    cells = w.obs.cells()
    assert float(cells["st_b2_open"]) == 2.0
    b2 = json.loads(cells[ct.CT_B2])
    assert b2["ordered"] == {"1": 2} and b2["arrival"] == {"open": 2}
    assert b2["ordered_first"] == {"0": 2} and b2["arrival_first"] == {"rejected": 2}
    assert ct.timing_problems(cells) == []
