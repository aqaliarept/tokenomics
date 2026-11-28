"""add-signal-by-term task 1.1 (design D2): the potential tracker's per-producer terms and the
producer neighbour relation.

- **Golden:** `rewards()` and `totals()` are byte-identical to the tracker before the per-producer
  fields (values recorded from commit 56ef155 on two horizon-12 episodes).
- **Sums:** on every cycle the producers' own run-down terms sum to the team's and their credited
  consumer units sum to `units_t` (D8's consistency check).
- **Completion rule:** with a splitting orderer, a split order's units go to each producer by its
  completed sub-orders in the cycle the order completes; a rejected order's partly delivered units
  credit nobody (director decision 2026-11-28).
- **Neighbours:** symmetric; a hand-built 3-producer chain and phase1 by hand.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")  # m6_imitation's world-episode jobs import torch

from tokenomics.domain.config import (  # noqa: E402
    Configuration,
    ProcessSheet,
    ProducingAgentConfig,
    Restoration,
    Upgrade,
    load_config,
)
from tokenomics.domain.system import CapacitySnapshot, CycleResult  # noqa: E402
from tokenomics.env.potential import (  # noqa: E402
    PotentialTracker,
    PotentialWeights,
    fold_sum,
    producer_neighbours,
)

REPO = Path(__file__).resolve().parents[2]
TRAINING = REPO / "experiments/EXP-0058-es-gradient-probe/bar"
PHASE1 = Path(__file__).resolve().parents[1] / "tokenomics/config/phase1.json"
W = PotentialWeights(lam=2.0, mu=3.0, nu=100.0, x=0.75, y=0.73)
SCALE = 0.37
needs = pytest.mark.skipif(not (TRAINING / "training_worlds.json").exists(), reason="records absent")

# (training world index, orderer) -> (world, episode, repr(rewards(SCALE)), repr(totals())), recorded
# with the tracker of commit 56ef155 (before the per-producer fields)
GOLDEN: dict[tuple[int, str], tuple[str, int, str, str]] = {
    (0, "mww_keyed"): (
        "ws-atlas-v1-12-0005", 78907865,
        "[-15.0, -15.0, -13.5, -10.688648648648648, -12.41268215584005, -12.366153846153846, "
        "-13.420061347866227, -14.55378425963204, -10.232054782692455, -11.430283613028251, "
        "-12.562117497119198, -8.344069410851663]",
        "{'units': 58.0, 'rundown': 13.48492778091619, 'starving': 48.0, 'death': 0.0}"),
    (1, "even_split"): (
        "ws-atlas-v1-12-0060", 401879355,
        "[-24.0, -21.0, -21.0, -19.89, -21.284863696063326, -11.381836435275993, "
        "-14.150358470263306, -22.041343753679826, -15.747588989747822, -18.740188679245282, "
        "-19.9585009654204, -20.17862729798125]",
        "{'units': 83.0, 'rundown': 4.041654143838603, 'starving': 84.0, 'death': 0.0}"),
}


def _play(world: int, orderer: str
          ) -> tuple[dict, PotentialTracker, list[CycleResult], Any, Callable[[int], None]]:
    """One horizon-12 episode of k5_rf5 + `orderer` on a training world, tracked; also returns every
    played cycle's `CycleResult` (read, after the tracker's own wrapper), the env, and a
    `replay(seed)` that plays another episode on the same env and tracker (results cleared first)."""
    from tokenomics.eval.baselines import producing_policy
    from tokenomics.eval.routing_audit import ordering_policy
    from tokenomics.eval.runner import run_episode
    from tokenomics.train import m6_imitation as im

    ts, train, _mon = im._training(str(TRAINING))
    job = im._jobs(ts, train[world:world + 1], "x", (0,), 12)[0]
    env = im._episode_env(job)
    tr = PotentialTracker(W)
    tr.attach(env)
    results: list[CycleResult] = []
    tracked_reset = env.reset

    def reset(*args: object, **kwargs: object) -> object:
        out = tracked_reset(*args, **kwargs)
        inner = env.system.complete_cycle

        def complete_cycle() -> CycleResult:
            r = inner()
            results.append(r)
            return r

        env.system.complete_cycle = complete_cycle  # type: ignore[method-assign]
        return out

    env.reset = reset  # type: ignore[method-assign]

    def replay(seed: int) -> None:
        results.clear()
        run_episode(env, producing_policy(im.BASE_PRODUCER), ordering_policy(orderer),
                    seed=seed, action_seed=None)

    replay(job["episode"])
    return job, tr, results, env, replay


@needs
@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_rewards_and_totals_byte_identical_and_terms_sum(key: tuple[int, str]) -> None:
    world, episode, rewards, totals = GOLDEN[key]
    job, tr, results, _env, _replay = _play(*key)
    assert (job["world"], job["episode"]) == (world, episode)
    assert repr(tr.rewards(SCALE)) == rewards
    assert repr(tr.totals()) == totals
    assert len(tr.producer_rundown) == len(tr.producer_units) == len(tr.terms) == len(results) == 12
    for t, own_r, own_u, res in zip(tr.terms, tr.producer_rundown, tr.producer_units, results,
                                    strict=True):
        pids = [s.producer_id for s in res.end_capacities]
        assert list(own_r) == pids and list(own_u) == pids  # every producer, producer order
        assert fold_sum(own_r.values()) == t.rundown  # exact, not approx
        assert sum(own_u.values()) == t.units == res.consumer_completed_units
        assert all(v >= 0 for v in own_r.values()) and all(v >= 0 for v in own_u.values())


@needs
def test_split_orders_credit_at_completion_and_rejected_partials_credit_nobody() -> None:
    _job, tr, results, _env, _replay = _play(1, "even_split")
    open_: dict[str, dict[str, int]] = {}  # independent ledger, rebuilt from the trace
    split_completed = 0
    rejected_partial = credited = delivered = 0
    for t, (own_u, res) in enumerate(zip(tr.producer_units, results, strict=True)):
        assert sum(own_u.values()) == res.consumer_completed_units
        expected = {pid: 0 for pid in own_u}
        for b in res.bid_outcomes:
            if b.order_kind == "consumer" and b.outcome == "completed":
                open_.setdefault(b.order_id, {})
                open_[b.order_id][b.producer_id] = open_[b.order_id].get(b.producer_id, 0) + b.quantity
                delivered += b.quantity
        for r in res.order_resolutions:
            if r.order_kind != "consumer":
                continue
            per = open_.pop(r.order_id, {})
            assert sum(per.values()) == r.completed_qty
            if r.completed:
                split_completed += len(per) > 1
                for pid, q in per.items():
                    expected[pid] += q
            else:
                rejected_partial += r.completed_qty
        assert own_u == expected, t
        credited += sum(own_u.values())
    # what this episode exercises (probe 2026-11-28: 20 split orders completed, 82 partial units)
    assert split_completed > 0 and rejected_partial > 0
    assert credited == tr.totals()["units"]
    # every delivered consumer unit is credited, dropped with a rejected order, or still open
    assert delivered == credited + rejected_partial + sum(sum(p.values()) for p in open_.values())
    assert credited < delivered


@needs
def test_reset_clears_the_ledger_and_the_per_producer_terms() -> None:
    """Order ids restart at o1 in a new System, so a ledger entry left from an order still open when
    the last episode ended would credit the next episode's order of the same id."""
    job, tr, results, env, replay = _play(1, "even_split")
    assert tr._delivered  # orders still open with delivered units at the horizon (probe: 8, 29 units)
    assert len(tr.producer_units) == len(tr.producer_rundown) == 12
    env.reset(seed=job["episode"] + 1)  # the env's reset restarts the tracker's episode
    assert tr._delivered == {} and tr.producer_units == [] and tr.producer_rundown == []
    replay(job["episode"] + 1)  # a second episode on the same env and tracker
    assert len(tr.terms) == len(tr.producer_rundown) == len(tr.producer_units) == len(results) == 12
    for t, own_r, own_u, res in zip(tr.terms, tr.producer_rundown, tr.producer_units, results,
                                    strict=True):
        assert fold_sum(own_r.values()) == t.rundown
        assert sum(own_u.values()) == t.units == res.consumer_completed_units


def test_producer_owning_no_type_has_a_zero_own_rundown() -> None:
    """ρ None (no owned type with max > 0): the team term skips the producer; its own term is 0.0
    and it still has a key, so per-producer rows always cover every producer."""
    tr = PotentialTracker(W)
    snaps = (CapacitySnapshot("a", {"c": 5}, {"c": 10}), CapacitySnapshot("b", {"c": 0}, {"c": 0}),
             CapacitySnapshot("c", {}, {}))
    tr._observe({}, CycleResult(0, end_capacities=snaps), False)
    assert tr.producer_rundown == [{"a": 0.25, "b": 0.0, "c": 0.0}]
    assert tr.producer_units == [{"a": 0, "b": 0, "c": 0}]
    assert tr.terms[0].rundown == 0.25


def _chain() -> Configuration:
    def prod(pid: str, cap: str, product: int) -> ProducingAgentConfig:
        # restoration buys product 1 (p1's): an investment, never a recipe input
        return ProducingAgentConfig(pid, {cap: 10}, 5, Restoration(1, 5, cap), Upgrade(1, 5, cap),
                                    produces=frozenset({product}))

    sheets = [ProcessSheet(1, {"c1": 1}), ProcessSheet(2, {"c2": 1}, {1: 1}),
              ProcessSheet(3, {"c3": 1}, {2: 1})]
    return Configuration(100, sheets, [prod("p1", "c1", 1), prod("p2", "c2", 2),
                                       prod("p3", "c3", 3)])


def _symmetric(n: dict[str, tuple[str, ...]]) -> bool:
    return all(p in n[q] and p != q for p, qs in n.items() for q in qs)


def test_neighbours_of_a_hand_built_chain() -> None:
    n = producer_neighbours(_chain())
    assert n == {"p1": ("p2",), "p2": ("p1", "p3"), "p3": ("p2",)}
    assert _symmetric(n)


def test_neighbours_exclude_self_supply() -> None:
    # p4 declares 1 and 2 (2 consumes 1): it neighbours p1 / p2 / p3, never itself
    c = _chain()
    p4 = ProducingAgentConfig("p4", {"c1": 10, "c2": 10}, 5, Restoration(1, 5, "c1"),
                              Upgrade(1, 5, "c1"), produces=frozenset({1, 2}))
    n = producer_neighbours(Configuration(100, c.process_sheets, [*c.producer_configs, p4]))
    assert n == {"p1": ("p2", "p4"), "p2": ("p1", "p3", "p4"), "p3": ("p2", "p4"),
                 "p4": ("p1", "p2", "p3")}
    assert _symmetric(n)


def test_neighbours_of_phase1_by_hand() -> None:
    # 30 <- {20, 11}, 20 <- {10}; restorations / upgrades buy 10 / 11 and do not count
    n = producer_neighbours(load_config(PHASE1))
    assert n == {"p1": ("p3",), "p2": ("p4",), "p3": ("p1", "p4"), "p4": ("p2", "p3")}


@needs
def test_neighbours_symmetric_on_a_training_world() -> None:
    from tokenomics.eval.routing_audit import job_config
    from tokenomics.train import m6_imitation as im

    ts, train, _mon = im._training(str(TRAINING))
    cfg = job_config(im._jobs(ts, train[:1], "x", (0,), 12)[0])
    n = producer_neighbours(cfg)  # type: ignore[arg-type]
    assert list(n) == [pc.id for pc in cfg.producer_configs]  # type: ignore[attr-defined]
    assert _symmetric(n) and any(n.values())
