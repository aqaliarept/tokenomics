"""The slack observer (add-capacity-slack-read task 1.1, design D3).

- capacity identity (worked + held + free = cap, free >= 0) on the plain auction, an acceptance
  rule and producer turns, on bare producers and on played episodes;
- a pending claim is neither worked nor held; a reservation that waits holds, then frees its
  capacity when it fails at its TTL; a dropped reservation is neither worked nor held;
- the lost consumer units equal the routing tracer's;
- an episode played with and without the observer gives equal rows (both production paths; the
  learned stack, torch guarded, on one EXP-0139 world-episode at horizon 12).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from tokenomics.domain.config import ProducingAgentConfig, Restoration, Upgrade
from tokenomics.domain.producing_agent import (FAIL_DROPPED, FAIL_TTL, AcceptanceDecision,
                                               AcceptanceView, Bid, ProducingAgent,
                                               ProductionResult, TurnDecision)
from tokenomics.eval import slack_trace as stc

REPO = Path(__file__).resolve().parents[2]
ATLAS_V2 = REPO / "experiments/EXP-0052-headroom-atlas-confirm/reclassified/atlas_v2.json"
EXP0139_SELECTION = REPO / "experiments/EXP-0139-m6-ttl-read/artifacts/run/selection.json"
TURN_MODELS = REPO / "experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt"
START_MODELS = REPO / "experiments/EXP-0110-m6-stage0/artifacts/start_models.pt"
PROD = "entity_planner_buyahead_k5_rf5"
WORLD = "ws-atlas-v1-12-0060"  # shocked (capacity hits, outages), 12 producers
HORIZON = 12


def _lfs(p: Path) -> bool:
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


needs_atlas = pytest.mark.skipif(not _lfs(ATLAS_V2), reason="records absent")

C = {k: i for i, k in enumerate(stc.CAPACITY_COLUMNS)}
PC = {k: i for i, k in enumerate(stc.PRODUCER_CYCLE_COLUMNS)}


# --- bare producers ---


def producer(cap: int = 10, ttl: int = 2) -> ProducingAgent:
    cfg = ProducingAgentConfig(id="p", capacities={"c": cap}, degradation=0,
                               restoration=Restoration(require=1, restores=10, type="c"),
                               upgrade=Upgrade(require=1, increases=10, type="c"))
    return ProducingAgent(cfg, reservation_ttl=ttl)


def bid(c: int, tokens: int, oid: str, inputs: dict | None = None) -> Bid:
    return Bid(capacities={"c": c}, tokens=tokens, order_id=oid, product=5,
               inputs=dict(inputs or {}))


class Bench:
    """One bare producer under the observer; `cycle()` plays one `produce` on `path`."""

    def __init__(self, p: ProducingAgent, path: str,
                 accept: Callable[[Bid], bool] = lambda b: True,
                 kind_of: Callable[[str], str] = lambda oid: stc.CONSUMER) -> None:
        self.p, self.path, self.accept = p, path, accept
        self.n = 0
        self.obs = stc.SlackObserver()
        self.obs.watch_producer("p", p, kind_of, lambda: self.n)
        if path == stc.POLICY:
            def rule(v: AcceptanceView) -> list[AcceptanceDecision]:
                return [AcceptanceDecision(self.accept(b)) for b in v.bids]

            p.acceptance = rule

    def cycle(self, bids: Sequence[Bid] = (), outage: bool = False) -> ProductionResult:
        self.n += 1
        self.p.place_bids(list(bids))
        if self.path == stc.SCHEDULED:
            d = self.p.default_turn_decision()
            lists = self.p.turn_lists()
            d = TurnDecision(tuple(self.accept(b) for b in lists.bids), d.bid_priority,
                             d.reservation_priority, d.pending_priority)
            self.p.set_turn(d)
        return self.p.produce(outage=outage)

    def row(self, cycle: int) -> dict[str, Any]:
        rows = [r for r in self.obs.capacity if r[C["cycle"]] == cycle]
        assert len(rows) == 1
        pc = [r for r in self.obs.producer_cycles if r[PC["cycle"]] == cycle][0]
        out = dict(zip(stc.CAPACITY_COLUMNS, rows[0]))
        out.update(path=pc[PC["path"]], pending=pc[PC["pending_claims"]])
        return out

    def check(self) -> None:
        tr = self.obs.trace()
        assert tr["problems"] == [] and stc.capacity_problems(tr) == []


ALL_PATHS = (stc.AUCTION, stc.POLICY, stc.SCHEDULED)
WAITING_PATHS = (stc.POLICY, stc.SCHEDULED)  # the paths where an accepted bid can wait


@pytest.mark.parametrize("path", ALL_PATHS)
def test_capacity_identity_and_worked_by_completed_bids(path: str) -> None:
    b = Bench(producer(12), path)
    r = b.cycle([bid(8, 80, "a"), bid(3, 40, "c")])
    assert {x.order_id for x in r.completed} == {"a", "c"}
    row = b.row(1)
    assert row["path"] == path
    assert (row["cap"], row["worked_consumer"], row["held"], row["free"]) == (12, 11, 0, 1)
    b.check()


@pytest.mark.parametrize("path", ALL_PATHS)
def test_worked_capacity_is_split_by_order_kind(path: str) -> None:
    kinds = {"c": stc.CONSUMER, "i": stc.INPUT, "v": stc.INVESTMENT}
    b = Bench(producer(20), path, kind_of=lambda oid: kinds[oid[0]])
    b.cycle([bid(5, 90, "c1"), bid(4, 60, "i1"), bid(3, 30, "v1"), bid(2, 15, "i2")])
    row = b.row(1)
    assert (row["worked_consumer"], row["worked_input"], row["worked_investment"],
            row["free"]) == (5, 6, 3, 6)
    assert sorted(r[3:] for r in b.obs.completed) == [["consumer", 1], ["input", 2],
                                                      ["investment", 1]]
    b.check()


def test_the_order_kind_names_are_pinned() -> None:
    assert stc.KIND_OF_ORDER == {"consumer": stc.CONSUMER, "replenishment": stc.INPUT,
                                 "investment": stc.INVESTMENT}
    assert stc.WORK_KINDS == ("consumer", "input", "investment")


@pytest.mark.parametrize("path", WAITING_PATHS)
def test_a_pending_claim_is_neither_worked_nor_held(path: str) -> None:
    b = Bench(producer(10), path)
    r = b.cycle([bid(8, 80, "a"), bid(5, 30, "b")])  # both accepted, b does not fit
    assert [x.order_id for x in r.accepted] == ["a", "b"]
    assert [x.order_id for x in r.completed] == ["a"]
    assert [x.bid.order_id for x in b.p.pending] == ["b"] and not b.p.reservations
    row = b.row(1)
    assert (row["worked_consumer"], row["held"], row["free"], row["pending"]) == (8, 0, 2, 1)
    b.cycle()  # the pending claim runs next cycle: worked then
    row = b.row(2)
    assert (row["worked_consumer"], row["held"], row["free"], row["pending"]) == (5, 0, 5, 0)
    b.check()


@pytest.mark.parametrize("path", ALL_PATHS)
def test_cap_is_the_capacity_before_degradation(path: str) -> None:
    p = producer(10)
    p.degradation = 10  # 10% of max per cycle, applied at the end of produce
    b = Bench(p, path)
    b.cycle([bid(4, 40, "a")])
    b.cycle([bid(4, 40, "b")])
    assert [(b.row(c)["cap"], b.row(c)["max"], b.row(c)["free"]) for c in (1, 2)] == [(10, 10, 6), (9, 10, 5)]
    b.check()


@pytest.mark.parametrize("path", ALL_PATHS)
def test_a_waiting_reservation_holds_then_frees_its_capacity_at_ttl(path: str) -> None:
    b = Bench(producer(10, ttl=2), path)
    b.cycle([bid(6, 60, "w", {7: 1})])  # composite, no stock: reserves and waits
    assert [x.bid.order_id for x in b.p.reservations] == ["w"]
    b.cycle()
    r = b.cycle()
    assert [x.order_id for x in r.failed] == ["w"] and r.failure_reasons == [FAIL_TTL]
    held = [b.row(c)["held"] for c in (1, 2, 3)]
    free = [b.row(c)["free"] for c in (1, 2, 3)]
    assert held == [6, 6, 0] and free == [4, 4, 10]
    assert all(b.row(c)["worked_consumer"] == 0 for c in (1, 2, 3))
    b.check()


@pytest.mark.parametrize("path", ALL_PATHS)
def test_a_reservation_that_assembles_is_worked_in_its_completing_cycle(path: str) -> None:
    b = Bench(producer(10), path)
    b.cycle([bid(6, 60, "w", {7: 1})])
    b.p.inventory = {7: 2}  # the input arrives (a delivery between the two produce calls)
    r = b.cycle()
    assert [x.order_id for x in r.completed] == ["w"]
    assert (b.row(1)["held"], b.row(2)["held"], b.row(2)["worked_consumer"]) == (6, 0, 6)
    assert b.obs.stock == [[2, "p", 7, 1]]  # stock right after produce: after consumption
    b.check()


@pytest.mark.parametrize("path", ALL_PATHS)
def test_a_dropped_reservation_is_neither_worked_nor_held(path: str) -> None:
    b = Bench(producer(10), path)
    b.cycle([bid(6, 60, "w", {7: 1})])
    b.p.capacities["c"] = 4  # a capacity hit before the next produce: re-validation drops it
    r = b.cycle()
    assert [x.order_id for x in r.failed] == ["w"] and r.failure_reasons == [FAIL_DROPPED]
    row = b.row(2)
    assert (row["cap"], row["max"], row["worked_consumer"], row["held"], row["free"]) == (4, 10, 0, 0, 4)
    assert stc.degraded(b.obs.capacity[-1]) == 6
    b.check()


@pytest.mark.parametrize("path", ALL_PATHS)
def test_an_outage_holds_reservations_and_works_nothing(path: str) -> None:
    b = Bench(producer(10), path)
    b.cycle([bid(6, 60, "w", {7: 1})])
    b.p.inventory = {7: 1}
    b.cycle([bid(2, 20, "x")], outage=True)
    row = b.row(2)
    assert (row["outage"], row["worked_consumer"], row["held"], row["free"]) == (True, 0, 6, 4)
    b.check()


def test_a_broken_split_is_a_problem() -> None:
    """Mutation check of the identity: a held claim counted twice makes free negative."""
    b = Bench(producer(10), stc.AUCTION)
    b.cycle([bid(6, 60, "w", {7: 1})])
    tr = b.obs.trace()
    tr["capacity"][0][C["held"]] += 6
    assert stc.capacity_problems(tr)
    tr["capacity"][0][C["held"]] -= 6
    tr["capacity"][0][C["free"]] += 1
    assert stc.capacity_problems(tr)


# --- played episodes ---


def _phase1_env(turns: bool):
    from tokenomics.env import TokenomicsAECEnv

    return TokenomicsAECEnv(horizon=HORIZON, producer_turns=turns)


def _atlas_job() -> dict[str, Any]:
    from tokenomics.eval.decoder_check import MWWK, decoder_arm, select_views, world_entry
    from tokenomics.eval.roster import DEFAULT_ROSTER, load_roster, member_id
    from tokenomics.eval.routing_audit import build_jobs
    from tokenomics.eval.shock_profiles import SHOCKS_I_SMOKE
    from tokenomics.eval.teacher_audit import load_atlas

    view = select_views(load_atlas(ATLAS_V2), [WORLD])[0]
    arm = decoder_arm(MWWK, load_roster(DEFAULT_ROSTER))
    arm = {**arm, "producing": PROD, "subject": member_id(PROD, arm["ordering"])}
    # shocks-i-smoke: the shock window moved to cycles 2-8, so shocks fall inside horizon 12
    entry = world_entry(view, SHOCKS_I_SMOKE)
    job = [j for j in build_jobs([entry], [arm], 1, HORIZON, None, {})][0]
    job.update(arm=MWWK, order_ttl=2)
    return job


def _play(kind: str, turns: bool, observe: bool) -> tuple[dict, dict, stc.SlackObserver | None, Any]:
    """One horizon-12 episode: (episode_stats, tracer summary, observer, env)."""
    from tokenomics.eval.routing_trace import RoutingTracer
    from tokenomics.eval.runner import run_episode

    if kind == "phase1":
        from tokenomics.eval.baselines import ORDERING_BASELINES, PRODUCING_BASELINES

        env = _phase1_env(turns)
        prod, order, seed = (PRODUCING_BASELINES["restore_when_low"],
                             ORDERING_BASELINES["proportional"], 3)
    else:
        from tokenomics.eval.decoder_check import decoder_policies, job_draw_key
        from tokenomics.eval.joint_stack import joint_stack_env
        from tokenomics.eval.routing_audit import job_config
        from tokenomics.eval.routing_diagnostics import set_draw_key

        job = _atlas_job()
        env = joint_stack_env(job_config(job), HORIZON, producer_turns=turns)
        set_draw_key(env, job_draw_key(job))
        prod, order, _ = decoder_policies(job)
        seed = job["episode"]
    obs = None
    if observe:
        obs = stc.SlackObserver()
        obs.attach(env)
    tracer = RoutingTracer()
    tracer.attach(env)
    stats = run_episode(env, prod, order, seed=seed)
    return stats, tracer.summary(), obs, env


def _episode_checks(kind: str, turns: bool) -> stc.SlackObserver:
    stats, summary, obs, env = _play(kind, turns, True)
    stats0, summary0, _, _ = _play(kind, turns, False)
    assert stats == stats0 and summary == summary0  # the observer changes nothing
    assert obs is not None
    tr = obs.trace()
    assert stc.identity_problems(tr, stc.traced_lost_consumer_units(summary)) == []
    want = {stc.SCHEDULED} if turns else {stc.AUCTION}
    assert {r[PC["path"]] for r in tr["producer_cycles"]} == want
    assert tr["cycles"] == stats["cycles"]
    assert len(tr["producer_cycles"]) == tr["cycles"] * len(tr["producers"])  # every producer-cycle
    owned = sum(len({r[C["type"]] for r in tr["capacity"] if r[C["producer"]] == p})
                for p in tr["producers"])
    assert len(tr["capacity"]) == tr["cycles"] * owned  # every owned type, every cycle
    delivered = sum(r[1] for r in tr["delivered"])
    assert delivered == stats["consumer_completed_units"]
    assert sum(r[2] for r in tr["demand"]) == sum(stats["consumer_ordered_units"].values())
    end = sorted([pid, int(x), int(n)] for pid, p in env.system.producing_agents.items()
                 for x, n in p.inventory.items() if n)
    assert sorted(tr["end_stock"]) == end  # the stock the episode ended with
    json.dumps(tr)  # serialisable as is
    return obs


def _work(tr: dict) -> dict[str, int]:
    return {k: sum(r[C[f"worked_{k}"]] for r in tr["capacity"]) for k in stc.WORK_KINDS}


@pytest.mark.parametrize("turns", [False, True])
def test_phase1_episode_both_paths(turns: bool) -> None:
    obs = _episode_checks("phase1", turns)
    assert sum(r[C["held"]] for r in obs.capacity) > 0  # composites waited: the split is exercised
    w = _work(obs.trace())  # restore_when_low buys no inputs: only restorations work
    assert w["investment"] > 0 and w["input"] == 0 and w["consumer"] == 0


@needs_atlas
@pytest.mark.parametrize("turns", [False, True])
def test_atlas_episode_both_paths_lost_units_equal_the_tracer(turns: bool) -> None:
    obs = _episode_checks("atlas", turns)
    tr = obs.trace()
    assert stc.lost_units(tr) > 0  # the lost-units identity is not vacuous here
    assert any(r[C["outage"]] for r in tr["capacity"])  # the shocked world's outage is recorded
    assert all(v > 0 for v in _work(tr).values())  # every order kind worked: the split is checked
    assert tr["completed"] and tr["deliveries"] and tr["end_stock"] and tr["demand"]
    for r in tr["lost"]:
        assert r[2] <= r[3] <= r[2] + tr["ttl"]  # resolved inside its window
    _bounds_check(tr)


def test_reattached_after_every_reset() -> None:
    """Two episodes on one env and one observer: the second trace is a fresh observer's (random
    policies, so the two seeds play different episodes on the deterministic phase-1 world)."""
    from tokenomics.eval.baselines import ORDERING_BASELINES, PRODUCING_BASELINES
    from tokenomics.eval.runner import run_episode

    prod, order = PRODUCING_BASELINES["random"], ORDERING_BASELINES["random"]
    env, obs = _phase1_env(False), stc.SlackObserver()
    obs.attach(env)
    run_episode(env, prod, order, seed=3)
    first = obs.trace()
    run_episode(env, prod, order, seed=5)
    second = obs.trace()
    env2, fresh = _phase1_env(False), stc.SlackObserver()
    fresh.attach(env2)
    run_episode(env2, prod, order, seed=5)
    assert second == fresh.trace() and second["problems"] == [] and first["problems"] == []
    assert first["capacity"] != second["capacity"]  # two different episodes: not vacuous
    assert second["cycles"] == fresh.trace()["cycles"] > 0
    assert second["capacity"][0][C["cycle"]] == 1


def test_an_under_counted_held_capacity_is_a_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    """The held check reads the domain's own reserved capacity: a disagreement is recorded."""
    real = ProducingAgent.reserved_capacity
    monkeypatch.setattr(ProducingAgent, "reserved_capacity",
                        lambda self: {t: c + 1 for t, c in real(self).items()})
    _, _, obs, _ = _play("phase1", False, True)
    assert obs is not None and any("reserved capacity" in x for x in obs.problems)


def test_worked_and_units_against_the_system_records() -> None:
    """A completed bid outcome the producer rows do not hold is recorded as a problem."""
    from tokenomics.domain.system import BidOutcome, CycleResult, ProducerAuctionRecord

    obs = stc.SlackObserver()
    obs._cycle = {"p": {"cap": 10, "worked": {k: 0 for k in stc.WORK_KINDS}, "units": {},
                        "accepted": 0, "stock": {}}}
    res = CycleResult(score=0, producer_auctions=(ProducerAuctionRecord("p", 10, 0),),
                      bid_outcomes=(BidOutcome("p", "o1", "investment", 5, 1, 6, "completed", None),))
    obs._after_cycle(1, {}, res)
    assert any("worked" in x for x in obs.problems) and any("completed units" in x for x in obs.problems)


def test_a_partly_delivered_order_loses_only_its_undelivered_units() -> None:
    """Lost units = quantity - completed_qty (the routing tracer's measure); a completed order and a
    producer order lose nothing here."""
    from tokenomics.domain.system import CycleResult, OrderResolution

    obs = stc.SlackObserver()
    obs.ttl = 2
    live = {"o1": (5, 2, 3), "o2": (6, 3, 1)}
    res = CycleResult(score=0, consumer_completed_units=1, order_resolutions=(
        OrderResolution("o1", "consumer", 5, 3, False, 1),
        OrderResolution("o2", "consumer", 6, 1, True, 1),
        OrderResolution("r1", "replenishment", 7, 4, False, 0)))
    obs._after_cycle(4, live, res)
    tr = obs.trace()
    assert tr["lost"] == [["o1", 5, 2, 4, 3, 2]] and stc.lost_units(tr) == 2
    assert tr["delivered"] == [[4, 1]] and tr["problems"] == []


def test_lost_units_problem_is_reported() -> None:
    tr = stc.SlackObserver().trace()
    tr["lost"] = [["o1", 5, 1, 3, 2, 2]]
    assert stc.lost_units_problems(tr, 2.0) == []
    assert stc.lost_units_problems(tr, 3.0)


# --- the learned stack and the bar on their read job path (torch guarded) ---


@contextmanager
def _observed(observers: list[stc.SlackObserver]) -> Iterator[None]:
    """Attach a fresh observer to the env either arm's job builds (m6_indep_read's seam)."""
    from tokenomics.train import m6_imitation as im
    from tokenomics.train import m6_onpolicy as op

    turn_env, episode_env = op.turn_env, im._episode_env

    def wrap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def build(job: Any) -> Any:
            env = fn(job)
            o = stc.SlackObserver()
            o.attach(env)
            observers.append(o)
            return env

        return build

    op.turn_env, im._episode_env = wrap(turn_env), wrap(episode_env)
    try:
        yield
    finally:
        op.turn_env, im._episode_env = turn_env, episode_env


@pytest.mark.skipif(not (_lfs(EXP0139_SELECTION) and _lfs(TURN_MODELS) and _lfs(START_MODELS)),
                    reason="records absent")
def test_learned_and_bar_rows_equal_with_and_without_the_observer() -> None:
    pytest.importorskip("torch")
    from tokenomics.eval.routing_audit import TRACE_PREFIX
    from tokenomics.train import m6_indep_read as ir
    from tokenomics.train import m6_ttl_read as tr

    doc = json.loads(EXP0139_SELECTION.read_text())
    entry = ir.kept_entries(doc, 12)[0]
    jobs = [j for j in tr.ttl_jobs(entry, [2], HORIZON, str(TURN_MODELS), str(START_MODELS),
                                   tr.stage_name(False))
            if j["episode"] == entry["episode_seeds"][0] and j["replicate"] == 0]
    assert {j["arm"] for j in jobs} == {tr.DECIDING, tr.BAR}
    for job in jobs:
        plain = tr.play_ttl_job(job)
        observers: list[stc.SlackObserver] = []
        with _observed(observers):
            seen = tr.play_ttl_job(job)
        assert "error" not in seen and len(observers) == 1, seen.get("error")
        drop = {"seconds"}
        assert {k: v for k, v in seen.items() if k not in drop} == \
            {k: v for k, v in plain.items() if k not in drop}, job["arm"]
        trace = observers[0].trace()
        traced = stc.traced_lost_consumer_units(seen, TRACE_PREFIX)
        assert stc.identity_problems(trace, traced) == [], job["arm"]
        paths = {r[PC["path"]] for r in trace["producer_cycles"]}
        assert paths == ({stc.SCHEDULED} if job["arm"] == tr.DECIDING else {stc.AUCTION})
        pending = sum(r[PC["pending_claims"]] for r in trace["producer_cycles"])
        if job["arm"] == tr.DECIDING:  # the accept turn left claims pending: not vacuous
            assert pending > 0 and stc.lost_units(trace) > 0
        else:
            assert pending == 0
        _bounds_check(trace)  # the four bounds solve and nest on the read job path


# --- slack bounds (task 1.2, design D4) on hand-built traces ---
#
# Products: 1 primal (consumer); 2 composite = 1 x product 3 + capacity; 3 primal input;
# 4 composite = 1 x product 5; 5 composite input = 1 x product 6; 6, 7, 8 primal. One capacity type "c",
# one unit of it per unit of every product.

SHEETS = {1: [], 2: [[3, 1]], 3: [], 4: [[5, 1]], 5: [[6, 1]], 6: [], 7: [], 8: []}


def _bounds_check(trace: dict) -> stc.SlackResult:
    res = stc.slack_bounds(trace)
    assert res.problems == [], res.problems
    assert all(b.status == stc.OPTIMAL for b in res.bounds.values())
    assert res.classes is not None and min(res.classes.values()) >= 0
    assert sum(res.classes.values()) == pytest.approx(res.lost)
    assert res.lost == stc.lost_units(trace)
    for n, b in res.bounds.items():  # the size the size rule reads is the program solved
        assert stc.lp_size(trace, n) == (b.variables, b.rows, b.nonzeros)
    return res


def cap_rows(pid: str, cycles: Sequence[int], cap: int = 10, mx: int | None = None,
             worked: int = 0, held: int = 0, outage: bool = False) -> list[list[Any]]:
    mx = cap if mx is None else mx
    return [[t, pid, "c", cap, mx, worked, 0, 0, held, cap - worked - held, outage]
            for t in cycles]


def make_trace(produces: dict[str, list[int]], capacity: list[list[Any]],
               lost: Sequence[tuple[int, int, int]],
               stock: Sequence[tuple[int, str, int, int]] = (), ttl: int = 1) -> dict[str, Any]:
    """A trace in the observer's schema; `lost` = (product, placement, lost units) per order,
    `stock` = (cycle, producer, product, units) right after `produce`."""
    cycles = sorted({r[0] for r in capacity})
    sheets = [[x, {"c": 1}, [list(i) for i in SHEETS[x]]] for x in sorted(SHEETS)]
    producers = {pid: {"produces": sorted(xs), "sheets": sheets} for pid, xs in produces.items()}
    tr = {"format": stc.TRACE_FORMAT, "ttl": ttl, "cycles": len(cycles), "producers": producers,
          "capacity": capacity, "stock": [list(s) for s in stock],
          "lost": [[f"o{n}", x, p, p + ttl, q, q] for n, (x, p, q) in enumerate(lost)],
          "problems": []}
    assert stc.capacity_problems(tr) == []
    return tr


def values(res: stc.SlackResult) -> dict[str, float]:
    return {n: round(float(b.value), 6) for n, b in res.bounds.items()}  # type: ignore[arg-type]


CYC = (1, 2, 3)


def trace_a() -> dict[str, Any]:  # free capacity and leftover stock in the window
    return make_trace({"a": [2]}, cap_rows("a", CYC, worked=5), [(2, 1, 4)],
                      stock=[(t, "a", 3, 10) for t in CYC])


def trace_b(upstream_free_at: int = 1) -> dict[str, Any]:  # no stock; idle upstream earlier
    rows = cap_rows("a", CYC, worked=5)
    rows += [r for t in CYC for r in cap_rows("u", [t], worked=5 if t == upstream_free_at else 10)]
    return make_trace({"a": [2], "u": [3]}, rows, [(2, 1, 4)])


def trace_c() -> dict[str, Any]:  # the capacity held by a waiting reservation
    return make_trace({"a": [1]}, cap_rows("a", CYC, worked=6, held=4), [(1, 1, 3)])


def trace_d() -> dict[str, Any]:  # capacity missing against the maximum
    return make_trace({"a": [1]}, cap_rows("a", CYC, cap=6, mx=10, worked=6), [(1, 1, 3)])


def trace_e() -> dict[str, Any]:  # every unit of capacity worked at max
    return make_trace({"a": [1]}, cap_rows("a", CYC, worked=10), [(1, 1, 3)])


@pytest.mark.parametrize("build,cls,units", [
    (trace_a, "A", 4), (trace_b, "B", 4), (trace_c, "C", 3), (trace_d, "D", 3), (trace_e, "E", 3)])
def test_each_class_in_isolation(build: Callable[[], dict], cls: str, units: int) -> None:
    res = _bounds_check(build())
    assert res.classes == {c: (float(units) if c == cls else 0.0) for c in stc.CLASSES}


def test_the_chain_values_of_the_isolated_classes() -> None:
    assert values(_bounds_check(trace_a())) == {stc.F_A: 4, stc.F_B: 4, stc.F_C: 4, stc.F_D: 4}
    assert values(_bounds_check(trace_b())) == {stc.F_A: 0, stc.F_B: 4, stc.F_C: 4, stc.F_D: 4}
    assert values(_bounds_check(trace_c())) == {stc.F_A: 0, stc.F_B: 0, stc.F_C: 3, stc.F_D: 3}
    assert values(_bounds_check(trace_d())) == {stc.F_A: 0, stc.F_B: 0, stc.F_C: 0, stc.F_D: 3}


def test_extra_capacity_is_capped_by_what_the_bound_offers() -> None:
    # 2 free per cycle over a 2-cycle window: at most 4 of 9 lost units
    tr = make_trace({"a": [1]}, cap_rows("a", CYC, worked=8), [(1, 1, 9)])
    assert values(_bounds_check(tr))[stc.F_A] == 4


def test_an_extra_unit_never_takes_stock_a_realised_assembly_needed() -> None:
    """Stock 2 after cycle 1's produce, 0 after cycle 2's: a realised assembly in cycle 2 used it.
    Spending it in cycle 1 would have left cycle 2's assembly without inputs: not counted."""
    later_used = make_trace({"a": [2]}, cap_rows("a", CYC, worked=5), [(2, 1, 2)],
                            stock=[(1, "a", 3, 2), (2, "a", 3, 0), (3, "a", 3, 0)])
    assert values(_bounds_check(later_used))[stc.F_A] == 0
    half_used = make_trace({"a": [2]}, cap_rows("a", CYC, worked=5), [(2, 1, 2)],
                           stock=[(1, "a", 3, 2), (2, "a", 3, 1), (3, "a", 3, 1)])
    assert values(_bounds_check(half_used))[stc.F_A] == 1
    unused = make_trace({"a": [2]}, cap_rows("a", CYC, worked=5), [(2, 1, 2)],
                        stock=[(t, "a", 3, 2) for t in CYC])
    assert values(_bounds_check(unused))[stc.F_A] == 2


def test_an_input_made_in_t_is_usable_only_from_t_plus_1() -> None:
    # window 1..2; upstream idle only in cycle 2, the window's last cycle: too late
    assert values(_bounds_check(trace_b(upstream_free_at=2)))[stc.F_B] == 0
    assert values(_bounds_check(trace_b(upstream_free_at=1)))[stc.F_B] == 4
    # idle upstream in cycle 1, assembler idle only in cycle 1: the input arrives too late too
    rows = cap_rows("a", [1], worked=5) + cap_rows("a", [2, 3], worked=10)
    rows += cap_rows("u", [1], worked=5) + cap_rows("u", [2, 3], worked=10)
    tr = make_trace({"a": [2], "u": [3]}, rows, [(2, 1, 4)])
    assert values(_bounds_check(tr))[stc.F_D] == 0


def test_an_extra_input_may_be_composite_on_its_makers_leftover_stock() -> None:
    # 4 <- 5 <- 6: u makes 5 in cycle 1 from its leftover 6, a assembles 4 in cycle 2
    rows = cap_rows("a", CYC, worked=5) + cap_rows("u", CYC, worked=5)
    tr = make_trace({"a": [4], "u": [5]}, rows, [(4, 1, 3)],
                    stock=[(t, "u", 6, 2) for t in CYC])
    assert values(_bounds_check(tr)) == {stc.F_A: 0, stc.F_B: 2, stc.F_C: 2, stc.F_D: 2}


def test_a_producer_in_outage_makes_nothing_extra() -> None:
    tr = make_trace({"a": [1]}, cap_rows("a", CYC, cap=6, mx=10, outage=True), [(1, 1, 3)])
    res = _bounds_check(tr)
    assert values(res) == {stc.F_A: 0, stc.F_B: 0, stc.F_C: 0, stc.F_D: 0}
    assert res.classes is not None and res.classes["E"] == 3
    rows = cap_rows("a", [1], cap=6, mx=10, outage=True) + cap_rows("a", [2, 3], cap=6, mx=10)
    assert values(_bounds_check(make_trace({"a": [1]}, rows, [(1, 1, 9)])))[stc.F_A] == 6


def test_extra_units_count_only_inside_the_window_and_for_the_lost_product() -> None:
    late = make_trace({"a": [1]}, cap_rows("a", [1, 2], worked=10) + cap_rows("a", [3]),
                      [(1, 1, 3)])  # window 1..2, capacity free only in cycle 3
    assert values(_bounds_check(late))[stc.F_D] == 0
    other = make_trace({"a": [1]}, cap_rows("a", CYC), [(6, 1, 3)])  # nobody declares 6
    assert values(_bounds_check(other))[stc.F_D] == 0
    # a producer makes only what it declares
    rows = cap_rows("a", CYC) + cap_rows("b", CYC, worked=10)
    undeclared = make_trace({"a": [1], "b": [6]}, rows, [(6, 1, 3)])
    assert values(_bounds_check(undeclared))[stc.F_D] == 0


def test_the_classes_sum_to_the_lost_units() -> None:
    """All five classes in one trace, on disjoint products and producers."""
    rows = (cap_rows("a", CYC, worked=5) + cap_rows("b", CYC, worked=5)
            + cap_rows("u", [1], worked=5) + cap_rows("u", [2, 3], worked=10)
            + cap_rows("c", CYC, worked=6, held=4) + cap_rows("d", CYC, cap=6, mx=10, worked=6)
            + cap_rows("e", CYC, worked=10))
    tr = make_trace({"a": [2], "b": [4], "u": [5], "c": [1], "d": [7], "e": [8]}, rows,
                    [(2, 1, 4), (4, 1, 2), (4, 2, 2), (1, 1, 3), (7, 1, 3), (8, 2, 5)],
                    stock=[(t, "a", 3, 10) for t in CYC] + [(t, "u", 6, 4) for t in CYC])
    res = _bounds_check(tr)
    assert res.lost == 19
    assert res.classes == {"A": 4.0, "B": 4.0, "C": 3.0, "D": 3.0, "E": 5.0}
    assert sum(res.classes.values()) == res.lost


def test_lost_demand_is_bucketed_by_product_and_placement() -> None:
    tr = make_trace({"a": [1]}, cap_rows("a", CYC),
                    [(1, 1, 2), (1, 1, 3), (1, 2, 4), (2, 1, 1)], ttl=2)
    got = stc.lost_buckets(tr)
    assert [(b.product, b.placement, b.first, b.last, b.lost) for b in got] == [
        (1, 1, 1, 3, 5), (1, 2, 2, 3, 4), (2, 1, 1, 3, 1)]  # windows clipped to played cycles


def test_no_lost_units_solve_trivially() -> None:
    res = _bounds_check(make_trace({"a": [1]}, cap_rows("a", CYC), []))
    assert res.classes == {c: 0.0 for c in stc.CLASSES}


def test_an_unsolved_bound_is_reported_as_such(monkeypatch: pytest.MonkeyPatch) -> None:
    import scipy.optimize

    class Failed:
        status, message, fun = 4, "numerical difficulties", 0.0

    monkeypatch.setattr(scipy.optimize, "linprog", lambda *a, **k: Failed())
    res = stc.slack_bounds(trace_a())
    assert all(b.status == stc.UNSOLVED and b.value is None for b in res.bounds.values())
    assert res.classes is None
    assert len(res.problems) == 4 and all("unsolved" in p for p in res.problems)


def test_a_chain_that_does_not_nest_is_a_problem() -> None:
    ok = {stc.F_A: 1.0, stc.F_B: 1.0 - 1e-9, stc.F_C: 2.0, stc.F_D: 3.0}
    assert stc.nesting_problems(ok, 3) == []
    bad = {stc.F_A: 2.0, stc.F_B: 1.0, stc.F_C: 2.0, stc.F_D: 3.0}
    assert len(stc.nesting_problems(bad, 3)) == 1
    assert len(stc.nesting_problems({**ok, stc.F_D: 3.5}, 3)) == 1  # above the lost units
    assert stc.slack_classes(ok, 3) == {"A": 1.0, "B": 0.0, "C": 1.0, "D": 1.0, "E": 0.0}


# --- review round 1: shared capacity, assembler capacity, overlapping buckets, upstream outage,
# --- inputs made before the window opens


def test_one_producers_products_share_its_capacity() -> None:
    # 2 free per cycle over window 1..2 serve products 1 and 7 together: 4, not 4 per product
    tr = make_trace({"a": [1, 7]}, cap_rows("a", CYC, worked=8), [(1, 1, 5), (7, 1, 5)])
    assert values(_bounds_check(tr)) == {stc.F_A: 4, stc.F_B: 4, stc.F_C: 4, stc.F_D: 4}


def test_an_extra_composite_is_capped_by_the_assemblers_capacity() -> None:
    # ample stock, 1 free per cycle at the assembler over window 1..2: 2 of 5
    tr = make_trace({"a": [2]}, cap_rows("a", CYC, worked=9), [(2, 1, 5)],
                    stock=[(t, "a", 3, 10) for t in CYC])
    assert values(_bounds_check(tr))[stc.F_D] == 2


def test_overlapping_buckets_of_one_product_share_the_extra_units() -> None:
    # windows 1..2 and 2..3 overlap in cycle 2, the only cycle with free capacity (2 units)
    rows = cap_rows("a", [1, 3], worked=10) + cap_rows("a", [2], worked=8)
    tr = make_trace({"a": [1]}, rows, [(1, 1, 3), (1, 2, 3)])
    assert values(_bounds_check(tr))[stc.F_D] == 2


def test_an_upstream_producer_in_outage_makes_no_extra_input() -> None:
    # the upstream is idle in cycle 1 only because it is in outage there; worked out afterwards
    rows = cap_rows("a", CYC, worked=5)
    rows += cap_rows("u", [1], outage=True) + cap_rows("u", [2, 3], worked=10)
    tr = make_trace({"a": [2], "u": [3]}, rows, [(2, 1, 4)])
    assert values(_bounds_check(tr))[stc.F_D] == 0


def test_inputs_may_be_made_before_the_orders_window_opens() -> None:
    # window 3..4; the assembler is free only in 3 and 4, the upstream idle only in 1 and 2
    cyc = (1, 2, 3, 4)
    rows = cap_rows("a", [1, 2], worked=10) + cap_rows("a", [3, 4], worked=5)
    rows += cap_rows("u", [1, 2], worked=5) + cap_rows("u", [3, 4], worked=10)
    assert {r[0] for r in rows} == set(cyc)
    tr = make_trace({"a": [2], "u": [3]}, rows, [(2, 3, 4)])
    assert values(_bounds_check(tr)) == {stc.F_A: 0, stc.F_B: 4, stc.F_C: 4, stc.F_D: 4}
