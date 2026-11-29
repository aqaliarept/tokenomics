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
