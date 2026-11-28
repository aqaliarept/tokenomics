"""add-signal-by-term task 1.1 (design D2): the potential tracker's per-producer terms and the
producer neighbour relation.

- **Golden:** `rewards()` and `totals()` are byte-identical to the tracker before the per-producer
  fields (values recorded from commit 56ef155 on two horizon-12 episodes).
- **Sums:** on every cycle the producers' own run-down terms sum to the team's and their credited
  consumer units sum to `units_t` (D8's consistency check).
- **Completion rule:** with a splitting orderer, a split order's units go to each producer by its
  completed sub-orders in the cycle the order completes; a rejected order's partly delivered units
  credit nobody (director decision 2026-11-28).
- **Neighbours:** symmetric; a hand-built 3-producer chain and phase1 by hand; the reported `k1i`
  set (recipe + investment neighbours, director 2026-11-28) contains `k1` and is every other
  producer on phase1.

Task 1.2 (design D1, D2, D8; `train/m6_signal_terms.py`), horizon <= 12:
- set R plays no gate decision other than the greedy one; set G buys exactly the deployed inputs,
  and plays EXP-0130's `OnPolicy` episode unchanged;
- the same seed gives the same lists; a reserved world, a reserved episode and an episode an
  earlier stage played are refused; a resumed run completes to identical rows;
- `invalid` (exit 2) when the per-producer terms do not sum to the team terms or a row is missing;
- the size rule cuts 96 -> 72 -> 48 and refuses below 48.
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
    neighbour_sets,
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


def test_investment_neighbours_contain_recipe_neighbours_on_phase1() -> None:
    # restorations / upgrades / expansions buy 10 (p1's) and 11 (p2's): every producer buys from
    # p1 or p2 and p1 / p2 buy from each other, so k1i = every other producer
    sets = neighbour_sets(load_config(PHASE1))
    ids = ["p1", "p2", "p3", "p4"]
    assert sets["k1"] == producer_neighbours(load_config(PHASE1))
    assert sets["k1i"] == {p: tuple(q for q in ids if q != p) for p in ids}
    for name in ("k1", "k1i"):
        assert _symmetric(sets[name])
    assert all(set(sets["k1"][p]) <= set(sets["k1i"][p]) for p in ids)


def test_investment_neighbours_of_the_chain() -> None:
    # every producer restores / upgrades with product 1 (p1's): k1i adds p1 <-> p3
    sets = neighbour_sets(_chain())
    assert sets["k1"] == {"p1": ("p2",), "p2": ("p1", "p3"), "p3": ("p2",)}
    assert sets["k1i"] == {"p1": ("p2", "p3"), "p2": ("p1", "p3"), "p3": ("p1", "p2")}


@needs
def test_both_neighbour_sets_on_a_training_world() -> None:
    from tokenomics.eval.routing_audit import job_config
    from tokenomics.train import m6_imitation as im

    ts, train, _mon = im._training(str(TRAINING))
    cfg = job_config(im._jobs(ts, train[:1], "x", (0,), 12)[0])
    sets = neighbour_sets(cfg)  # type: ignore[arg-type]
    for name in ("k1", "k1i"):
        assert _symmetric(sets[name])
    assert all(set(sets["k1"][p]) <= set(sets["k1i"][p]) for p in sets["k1"])
    assert sum(map(len, sets["k1i"].values())) > sum(map(len, sets["k1"].values()))


# --- task 1.2: the rollout sets and the job layer ---

EXP = REPO / "experiments"
ATLAS = EXP / "EXP-0052-headroom-atlas-confirm/reclassified/atlas_v2.json"
EXP0110 = EXP / "EXP-0110-m6-stage0/artifacts"
TURN = EXP / "EXP-0126-m6-turn-imitation-v15/artifacts/models.pt"
START = EXP0110 / "start_models.pt"
EXP0127_CAL = EXP / "EXP-0127-m6-power-onpolicy/artifacts/stage0c/calibration.json"


def _real(path: Path) -> bool:
    return path.exists() and not path.read_bytes()[:40].startswith(b"version https://git-lfs")


needs_models = pytest.mark.skipif(
    not all(_real(p) for p in (TRAINING / "training_worlds.json", ATLAS, EXP0110 / "calibration.json",
                               TURN, START)), reason="inputs absent (git lfs pull)")
H = 6  # horizon of the played tests


def _argv(out: Path, *extra: str) -> list[str]:
    return ["--training-dir", str(TRAINING), "--atlas", str(ATLAS), "--exp0110", str(EXP0110),
            "--turn-models", str(TURN), "--start-models", str(START), "--out-dir", str(out), *extra]


def _dry(out: Path, *extra: str) -> int:
    from tokenomics.train import m6_signal_terms as st

    return st.main(["--mode", "run", "--dry-run", "--horizon", str(H), "--world-episodes", "1",
                    "--siblings", "2", "--workers", "1", *_argv(out), *extra])


@pytest.fixture(scope="module")
def inputs() -> Any:
    from tokenomics.train import m6_credit_horizon as ch

    return ch.load_inputs(str(TRAINING), str(ATLAS), str(EXP0110), str(TURN), str(START))


@pytest.fixture(scope="module")
def dry_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("signal_dry") / "run"
    assert _dry(out) == 0
    return out


def _rows(out: Path) -> list[dict]:
    import json

    return [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]


@needs_models
def test_set_r_gates_greedy_and_set_g_buys_the_deployed_inputs(dry_run: Path) -> None:
    rows = _rows(dry_run)
    assert sorted((r["set"], r["sibling"]) for r in rows) == [("G", 0), ("G", 1), ("R", 0), ("R", 1)]
    for r in rows:
        c = r["deployed_check"]
        assert c["decisions"] == r["decisions"] > 0
        if r["set"] == "R":
            assert c["gate_differs"] == 0 and r["counts"]["gate_flips"][0] == 0
            assert r["dfrac"][1] > 0 and r["dfrac"][0] > 0  # input buying explored
            assert c["input_differs"] > 0
        else:
            assert c["input_differs"] == 0 and c["input_raw_max_abs"] <= 1e-6  # one float32 ulp at most
            assert r["dfrac"] == [0.0, 0]
        assert {f for f, v in r["family_sq"].items() if v} == {r["exploring"]}
        assert r["cycles"] == H and len(r["producers"]) == 12
        assert r["replicate"] == 100 + r["sibling"]  # the orderer's DrawKey replicate, as EXP-0130


@needs_models
def test_plan_json_holds_both_neighbour_sets_of_every_played_world(inputs: Any, dry_run: Path) -> None:
    import json

    from tokenomics.eval.routing_audit import job_config
    from tokenomics.train import m6_signal_terms as st

    plan = json.loads((dry_run / "plan.json").read_text())
    played = {r["world"]: r for r in _rows(dry_run)}
    assert set(plan["worlds"]) == set(played) and played
    cfg = st.STConfig(horizon=H, world_episodes=1, siblings=2)
    for w, r in played.items():
        job = st.world_job(inputs, w, r["episode"], cfg, True)
        want = neighbour_sets(job_config(job))  # type: ignore[arg-type]
        got = plan["worlds"][w]
        assert got["producers"] == r["producers"] == list(want["k1"])
        for name in ("k1", "k1i"):
            assert {p: tuple(v) for p, v in got[name].items()} == want[name]
        assert sum(map(len, got["k1i"].values())) > sum(map(len, got["k1"].values()))


@needs_models
def test_the_deployed_check_sees_an_exploring_gate_in_set_r(inputs: Any, tmp_path: Path) -> None:
    """Mutation: set R played with set G's exploring producing step -> the check counts gate flips and
    the row is invalid, so the test above is not vacuous."""
    from tokenomics.train import m6_onpolicy as op
    from tokenomics.train import m6_signal_terms as st

    cfg = st.STConfig(horizon=H, world_episodes=1, siblings=2, sets=["R"])
    task = st.tasks_for(inputs, cfg, st.read_list(inputs.train_worlds, cfg, True), tmp_path, True)[0]
    orig = st.SignalPolicy._producing_r
    st.SignalPolicy._producing_r = op.OnPolicy.producing  # type: ignore[assignment]
    try:  # set R's temperatures keep v9's gate temperatures, which `OnPolicy.producing` samples at
        row = st.play_task(task)
    finally:
        st.SignalPolicy._producing_r = orig  # type: ignore[assignment]
    assert row["deployed_check"]["gate_differs"] > 0
    assert any("gate bits differ" in p for p in st.row_problems(row))


@needs_models
def test_set_g_plays_exp0130s_onpolicy_episode_unchanged(inputs: Any, dry_run: Path) -> None:
    """Set G = `OnPolicy(score=True)` on EXP-0130's gates-only composite at its temperatures: the
    deployed check and the unscored orderer change no reward, decision or score."""
    import numpy as np

    from tokenomics.eval.runner import run_episode
    from tokenomics.train import m6_credit_horizon as ch
    from tokenomics.train import m6_onpolicy as op
    from tokenomics.train import m6_signal_terms as st

    row = next(r for r in _rows(dry_run) if r["set"] == "G" and r["sibling"] == 0)
    cfg = st.STConfig(horizon=H, world_episodes=1, siblings=2)
    job = st.world_job(inputs, row["world"], row["episode"], cfg, True)
    model, om = ch.load_models(str(TURN), str(START))
    env, tr = ch._env_tracker({**job, "replicate": st.REPLICATE_BASE})
    pol = op.OnPolicy(model, model, om, st.sibling_rng("G", row["world"], row["episode"], 0), ch.EXPLORE_TEMPS,
                      score=True)
    run_episode(env, pol.producing, pol.ordering, seed=job["episode"], action_seed=None,
                fund_policy=pol.fund, accept_policy=pol.accept)
    assert [float(x) for x in tr.rewards(float(job["unit_scale"]))] == row["rewards"]
    z = np.load(dry_run / row["scores"])
    assert z["cycle"].tolist() == pol.rec["producer"]["cycle"]
    assert np.array_equal(z["score"], np.stack(pol.rec["producer"]["score"]))
    assert pol.counts == row["counts"]


def test_exp0127_sigma_is_its_recorded_calibration() -> None:
    import json

    from tokenomics.eval.provenance import sha256_file
    from tokenomics.train import m6_signal_terms as st

    if not _real(EXP0127_CAL):
        pytest.skip("EXP-0127 calibration.json absent (git lfs pull)")
    doc = json.loads(EXP0127_CAL.read_text())
    assert sha256_file(str(EXP0127_CAL)) == st.EXP0127_CALIBRATION_SHA256
    assert doc["temps"]["replenish_sigma"] == st.EXP0127_REPLENISH_SIGMA
    assert abs(doc["achieved"]["replenish_mean_abs_dfrac"] - st.EXP0127_TARGET_DFRAC) < 1e-9
    assert st.explore_temps("R").replenish_sigma == st.EXP0127_REPLENISH_SIGMA
    assert st.explore_temps("G") == st.ch.EXPLORE_TEMPS


@needs_models
def test_same_seed_same_lists(inputs: Any) -> None:
    from dataclasses import replace

    from tokenomics.train import m6_signal_terms as st

    cfg = st.STConfig()
    a, b = st.fresh_lists(inputs.train_worlds, cfg), st.fresh_lists(inputs.train_worlds, cfg)
    assert a == b and len(a["read"]) == 96 and len(a["timing"]) == 1
    assert len({tuple(x) for x in a["read"]}) == 96 and len({w for w, _e in a["read"]}) == 64
    assert st.fresh_lists(inputs.train_worlds, replace(cfg, sample_seed=cfg.sample_seed + 1)) != a
    dry = st.fresh_lists(inputs.train_worlds, cfg, dry_run=True)
    assert not {tuple(x) for x in dry["read"]} & {tuple(x) for x in a["read"]}
    # a cut keeps a prefix; the timing seed's world is the next the list ranks, its episode never listed
    assert st.read_list(inputs.train_worlds, replace(cfg, world_episodes=48)) == a["read"][:48]
    nxt = st.read_list(inputs.train_worlds, cfg, n=97)[-1]
    assert a["timing"][0][0] == nxt[0] and tuple(a["timing"][0]) not in {tuple(x) for x in a["read"]}
    assert st.timing_list(inputs.train_worlds, replace(cfg, world_episodes=48)) == a["timing"]  # cut-invariant
    assert st.list_problems(inputs, a, dry_run=False) == []


@needs_models
def test_a_reserved_world_and_a_played_episode_are_refused(inputs: Any) -> None:
    from tokenomics.eval.world_space import episode_seeds, sample_worlds
    from tokenomics.train import m6_credit_horizon as ch
    from tokenomics.train import m6_indep_read as ir
    from tokenomics.train import m6_signal_terms as st

    cfg = st.STConfig()
    lst = st.fresh_lists(inputs.train_worlds, cfg)
    w0, e0 = lst["read"][0]
    # an episode an earlier stage played (EXP-0134's gradient stage) on a listed world
    played = int(episode_seeds(w0, 1, ch.GRAD_STAGE)[0])
    p = st.list_problems(inputs, {**lst, "read": [*lst["read"][1:], [w0, played]]}, dry_run=False)
    assert any(f"{w0}|{played} was played by stage {ch.GRAD_STAGE!r}" in x for x in p)
    # a reserved world: its world seed in a closed confirmation set
    seed = int(inputs.ts.entries[w0].world_seed)
    src = {**st.reserved_sources(), "m6_indep": frozenset({seed})}
    p = st.list_problems(inputs, lst, dry_run=False, sources=src)
    assert any(f"world {w0} (seed {seed}) is reserved by 'm6_indep'" in x for x in p)
    # EXP-0137's real seeds: one of its reading episodes on a listed world, and one of its worlds
    e137 = next(iter(sorted(ir.confirmation_seeds())))
    p = st.list_problems(inputs, {**lst, "read": [*lst["read"][1:], [w0, e137]]}, dry_run=False)
    assert any(f"{w0}|{e137} is reserved by 'm6_indep'" in x for x in p)
    w137 = sample_worlds(ir.ATLAS_NAME, 12, 1)[0].world_id
    p = st.list_problems(inputs, {**lst, "read": [*lst["read"][1:], [w137, e0]]}, dry_run=False)
    assert any(f"{w137} is not a training world" in x for x in p)
    # the real-run refusals: a short source commit; the pinned v28 and its frozen lists pass (task 1.4)
    p = st.real_run_problems(inp=inputs, source_commit="abc", lists=lst)
    assert p == ["--source-commit is not a 40-hex commit"]
    assert st.real_run_problems(inp=inputs, source_commit="a" * 40, lists=lst) == []
    assert st.real_run_problems(inp=inputs, source_commit="a" * 40, lists=lst, prereg=[]) == []


@needs_models
def test_a_resumed_run_completes_to_identical_rows(dry_run: Path, tmp_path: Path) -> None:
    import shutil

    from tokenomics.train import m6_signal_terms as st

    out = tmp_path / "run"
    shutil.copytree(dry_run, out)
    full = [st.row_signature(r) for r in _rows(dry_run)]
    for p in [*sorted((out / "segments").glob("*/*__s1.json"))]:  # one sibling of each set lost
        p.unlink()
    for p in sorted((out / "local/scores").glob("*/*__s1.npz")):
        p.unlink()
    (out / "rows.jsonl").unlink()
    assert _dry(out) == 0
    assert [st.row_signature(r) for r in _rows(out)] == full
    # another config on the same directory is refused
    with pytest.raises(SystemExit) as e:
        _dry(out, "--sets", "G")
    assert e.value.code == 2


@needs_models
def test_invalid_when_terms_do_not_sum_or_a_row_is_missing(dry_run: Path, tmp_path: Path) -> None:
    import json
    import shutil

    from tokenomics.train import m6_signal_terms as st

    out = tmp_path / "run"
    shutil.copytree(dry_run, out)
    assert st.collect(out)[1] == []
    seg = sorted((out / "segments/R").glob("*.json"))[0]
    r = json.loads(seg.read_text())
    r["producer_units"][2][0] += 1  # one unit credited twice
    seg.write_text(json.dumps(r))
    _rows_, p = st.collect(out)
    assert any("do not sum to the team terms on 1 cycles (first 2)" in x for x in p)
    r["producer_units"][2][0] -= 1
    r["producer_rundown"][3][1] += 1e-12  # one run-down term off by far less than a unit
    seg.write_text(json.dumps(r))
    assert any("do not sum" in x for x in st.collect(out)[1])
    seg.unlink()
    assert st.finalize(out, {"dry_run": True}) == 2
    assert any("1 planned rows are missing" in x for x in json.loads((out / "spec.json").read_text())["problems"])


@needs_models
@pytest.mark.parametrize("plant", ["g_purchase", "other_family", "unplanned_row", "score_byte"])
def test_each_planted_invalid_condition_makes_the_run_invalid(dry_run: Path, tmp_path: Path, plant: str) -> None:
    import json
    import shutil

    from tokenomics.train import m6_signal_terms as st

    out = tmp_path / "run"
    shutil.copytree(dry_run, out)
    g0 = sorted((out / "segments/G").glob("*__s0.json"))[0]
    r = json.loads(g0.read_text())
    if plant == "g_purchase":
        r["deployed_check"]["input_differs"] = 1
        want = "decisions buy other inputs than the deployed policy in set G"
    elif plant == "other_family":
        r["family_sq"]["replenish"] = 1e-9
        want = "families ['replenish'] carry a score (only gates explores)"
    elif plant == "unplanned_row":
        r["sibling"] = 2
        g0 = g0.with_name(g0.name.replace("__s0", "__s2"))
        want = "1 rows are not in the plan"
    else:
        sp = out / r["scores"]
        b = bytearray(sp.read_bytes())
        b[len(b) // 2] ^= 1
        sp.write_bytes(bytes(b))
        want = "score file hash differs"
    g0.write_text(json.dumps(r))
    assert st.finalize(out, {"dry_run": True}) == 2
    spec = json.loads((out / "spec.json").read_text())
    assert spec["status"] == "invalid" and any(want in x for x in spec["problems"]), spec["problems"]


def _timing(seconds: float) -> dict:
    return {"episode_seconds": {"G": seconds, "R": seconds}, "valid": True, "dry_run": False}


def test_the_size_rule_cuts_96_72_48_and_refuses_below_48() -> None:
    from tokenomics.train import m6_signal_terms as st

    cfg = st.STConfig()
    t = _timing(11.0)
    est = {n: st.estimate(t, cfg, n)["billed_vcpu_h"] for n in (96, 72, 48)}
    assert est[96] > est[72] > est[48]

    def billed_for(limit: float) -> float:  # billed so far that leaves `limit` vCPU-h to plan
        return cfg.tranche_vcpu_h - cfg.stop_factor * limit

    for n, limit in ((96, est[96]), (72, (est[96] + est[72]) / 2), (48, (est[72] + est[48]) / 2)):
        s = st.size_rule(t, cfg, billed_for(limit))
        assert s["run"] and s["world_episodes"] == n and s["config"]["world_episodes"] == n
        assert s["cuts"] == ([] if n == 96 else [f"world_episodes:96->{n}"])
        assert s["stop_vcpu_h"] <= cfg.tranche_vcpu_h - billed_for(limit) + 1e-9
    s = st.size_rule(t, cfg, billed_for(est[48] * 0.99))
    assert not s["run"] and s["world_episodes"] is None and "floor" in s["reason"]
    assert s["shortfall"]["default_vcpu_h"] == est[96]
    assert not st.size_rule({**t, "valid": False}, cfg, 0.0)["run"]
    # sizing.md's default: about 3.3 billed vCPU-h at ~11 s per scored episode on 16 workers
    assert 3.0 < est[96] < 3.6


@pytest.fixture
def no_real_play(monkeypatch: pytest.MonkeyPatch) -> None:
    """For CLI tests of non-dry modes: if a refusal regressed, the test fails in seconds instead of playing the
    registered timing seed or read list on this box (review round 1). Only the worker pools are replaced (every task
    is played through them); they are outside v28's code fingerprints, so the guard itself never trips the v28
    check, and a test still sees the refusal it is about."""
    from tokenomics.train import m6_credit_horizon as ch
    from tokenomics.train import m6_signal_terms as st

    def stop(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("a test reached a real run")

    for mod, name in ((st, "_pool"), (ch, "_pool")):
        monkeypatch.setattr(mod, name, stop)


@needs_models
def test_filters_and_real_runs_without_the_pin_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           no_real_play: None) -> None:
    from tokenomics.train import m6_signal_terms as st

    # without the pin (or off it) a real timing must refuse before playing; with v28 pinned it would play the timing
    # seed, so the pin is removed / replaced here
    for pin in (None, "0" * 64):
        monkeypatch.setattr(st, "PREREG_V28_SHA256", pin)
        for argv in (["--mode", "run", "--horizon", "6", *_argv(tmp_path / "a")],
                     ["--mode", "timing", "--source-commit", "a" * 40, *_argv(tmp_path / "b")]):
            with pytest.raises(SystemExit) as e:
                st.main(argv)
            assert e.value.code == 2
        assert not (tmp_path / "b").exists()


def test_each_set_and_sibling_draws_its_own_exploration_stream() -> None:
    from tokenomics.train import m6_signal_terms as st

    def draw(s: str, sib: int, world: str = "w", episode: int = 7) -> list[float]:
        return st.sibling_rng(s, world, episode, sib).random(4).tolist()

    keys = [draw(s, i) for s in st.SETS for i in range(st.SIBLINGS)]
    assert len({tuple(k) for k in keys}) == len(keys)
    assert draw("G", 0) == draw("G", 0) and draw("G", 0) != draw("G", 0, world="v")
    assert draw("G", 0) != draw("G", 0, episode=8)


def _sizes(t: dict, billed: float = 0.0, pin: str = "p" * 64) -> dict:
    from tokenomics.train import m6_signal_terms as st

    return {**st.size_rule({**t, "prereg_sha256": pin}, st.STConfig(), billed), "dry_run": False,
            "prereg_sha256": pin}


def test_sizes_problems_refuses_each_unfit_sizes_json() -> None:
    from tokenomics.train import m6_signal_terms as st

    cfg, pin = st.STConfig(), "p" * 64
    good = _sizes(_timing(11.0))
    assert good["run"] and st.sizes_problems(good, cfg, pinned=pin) == []
    assert st.sizes_problems(good, cfg) != []  # sized under another pin than the registered v28
    cases = {
        "dry size": ({**good, "dry_run": True}, "comes from a dry --mode size"),
        "dry timing": ({**good, "timing": {**good["timing"], "dry_run": True}}, "timing.json comes from a dry run"),
        "other pin": ({**good, "prereg_sha256": "q" * 64}, "not sized (and timed) under the pinned v28"),
        "timed under another pin": ({**good, "timing": {**good["timing"], "prereg_sha256": "q" * 64}},
                                    "not sized (and timed) under the pinned v28"),
        "run false": ({**good, "run": False}, "says the run must not start"),
        "edited config": ({**good, "config": {**good["config"], "world_episodes": 72}},
                          "not the registered rule's output"),
        "rule says no": (_sizes(_timing(11.0), billed=7.9), "says the run must not start"),
        "no billed": ({k: v for k, v in good.items() if k != "billed_so_far"}, "cannot be re-run"),
    }
    for name, (sz, want) in cases.items():
        p = st.sizes_problems(sz, cfg, pinned=pin)
        assert any(want in x for x in p), (name, p)


@needs_models
def test_timing_scale_is_the_read_lists_mean_cost_over_the_timing_worlds(inputs: Any) -> None:
    from statistics import fmean

    from tokenomics.train import m6_signal_terms as st

    cfg = st.STConfig()
    lst = st.fresh_lists(inputs.train_worlds, cfg)
    c = inputs.ts.costs
    want = fmean(float(c[w]) for w, _e in lst["read"]) / float(c[lst["timing"][0][0]])
    assert st.timing_scale(inputs, cfg, lst["timing"]) == pytest.approx(want, rel=1e-12)
    assert want != pytest.approx(1.0)
    # the registered list length, whatever the cut
    from dataclasses import replace

    assert st.timing_scale(inputs, replace(cfg, world_episodes=48), lst["timing"]) == st.timing_scale(
        inputs, cfg, lst["timing"])


@needs_models
def test_timing_records_cost_scale_and_validity(inputs: Any, tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.train import m6_signal_terms as st

    cfg = st.STConfig(horizon=4, siblings=2, sets=["G"])
    tl = st.timing_list(inputs.train_worlds, cfg, True)
    doc = st.run_timing(inputs, cfg, tl, tmp_path / "a", 1, True)
    assert doc["valid"] is True and doc["problems"] == []
    assert doc["scale"] == st.timing_scale(inputs, cfg, tl, True)
    assert doc["episode_seconds"]["G"] == pytest.approx(doc["episode_seconds_raw"]["G"] * doc["scale"])
    assert doc["sets"]["G"]["rows"] == 2 and doc["dry_run"] is True
    monkeypatch.setattr(st, "row_problems", lambda r: ["planted"])
    doc = st.run_timing(inputs, cfg, tl, tmp_path / "a", 1, True)  # resumes: no task replayed
    assert doc["valid"] is False and doc["problems"] == ["planted", "planted"]
    assert st.size_rule(doc, cfg, 0.0)["run"] is False and "not valid" in st.size_rule(doc, cfg, 0.0)["reason"]


@needs_models
def test_the_atlas_world_exemption_covers_train_split_atlas_worlds_only(inputs: Any) -> None:
    from tokenomics.train import m6_signal_terms as st

    lst = {"read": st.fresh_lists(inputs.train_worlds, st.STConfig())["read"]}
    atlas_train = sorted(w for w, v in inputs.views.items() if (v or {}).get("split") == "train")
    w = next(x for x, _e in lst["read"] if x in atlas_train)
    seed = int(inputs.ts.entries[w].world_seed)
    src = {"atlas_world": frozenset({seed})}
    assert st.reserved_problems(lst, {w: seed}, src, frozenset(atlas_train)) == []
    p = st.reserved_problems(lst, {w: seed}, src, frozenset())
    assert any(f"world {w} (seed {seed}) is reserved by 'atlas_world'" in x for x in p)


# --- task 1.3: the offline readings (design D3 to D6) on synthetic rows ---


def _synth(m: int, P: int, *, a_u: float = 0.0, a_r: float = 0.0, d_r: str = "same", cross: float = 0.0,
           G: int = 4, T: int = 6, K: int = 8, noise: float = 1.0, seed: int = 0,
           k1: dict | None = None, k1i: dict | None = None, short: int = 0, us: float = 1.0
           ) -> tuple[list[dict], Callable, dict]:
    """Synthetic set-G rows: per seed G siblings of T cycles, P producers each deciding every cycle with an
    N(0, I_K) score s. Producer p's own consumer units = a_u <s_p, e0> + cross <s_{p+1}, −e0> + noise, its own
    run-down term (λ = 1) = a_r <s_p, d> + noise, d = e0 / −e0 / e1 (`same` / `opposite` / `orth`). Team terms
    are the per-producer sums (D8 holds exactly), Φ = us · units − run-down raw − 0.5 · starving. `short` = cycles the last sibling of
    each seed lacks (a shorter episode)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    e0 = np.eye(K)[0]
    d = {"same": e0, "opposite": -e0, "orth": np.eye(K)[1]}[d_r]
    prods = [f"p{i}" for i in range(P)]
    rows, scores = [], {}
    w = {"lam": 1.0, "mu": 0.5, "nu": 100.0, "x": 0.7, "y": 0.7}
    for j in range(m):
        for i in range(G):
            n = T - (short if i == G - 1 else 0)
            s = rng.normal(size=(n, P, K))
            u = a_u * s @ e0 + cross * np.roll(s, -1, axis=1) @ (-e0) + noise * rng.normal(size=(n, P))
            rd = -(a_r * s @ d + noise * rng.normal(size=(n, P)))  # raw: the term is −λ · raw
            pr = [[float(x) for x in rd[t]] for t in range(n)]
            pu = [[float(x) for x in u[t]] for t in range(n)]
            fold = []
            for t in range(n):
                acc = 0.0
                for v in pr[t]:
                    acc += v
                fold.append(acc)
            st_ = [int(rng.integers(0, 2)) for _ in range(n)]
            terms = {"units": [sum(pu[t]) for t in range(n)], "rundown": fold, "starving": st_, "death": [0] * n}
            rew = [us * terms["units"][t] - w["lam"] * terms["rundown"][t] - w["mu"] * st_[t] - w["nu"] * 0
                   for t in range(n)]
            rows.append({"set": "G", "exploring": "gates", "world": f"w{j:03d}", "episode": j, "sibling": i,
                         "replicate": 100 + i, "unit_scale": us, "unit_scale_from_bar": True, "weights": w,
                         "horizon": T, "cycles": n, "dead": False, "rewards": rew, "terms": terms,
                         "producers": prods, "producer_rundown": pr, "producer_units": pu, "decisions": n * P,
                         "family_sq": {"gates": 1.0, "replenish": 0.0}, "counts": {"gate_flips": [1, 10]},
                         "dfrac": [0.0, 0], "timing": {"seconds": 1.0},
                         "deployed_check": {"gate_differs": 0, "input_differs": 0, "input_raw_max_abs": 0.0}})
            scores[(j, i)] = (np.repeat(np.arange(n), P), np.asarray(prods * n), s.reshape(n * P, K))
    none = {p: [] for p in prods}
    worlds = {f"w{j:03d}": {"producers": prods, "k1": k1 or none, "k1i": k1i or k1 or none} for j in range(m)}
    return rows, (lambda r: scores[(int(r["episode"]), int(r["sibling"]))]), worlds


def _gates(**kw: Any) -> dict:
    from tokenomics.train import m6_signal_terms as st

    rows, sc, worlds = _synth(**kw)
    return st.readings(rows, sc, worlds)["families"]["gates"]


def test_team_credit_whole_reward_equals_m6_powers_per_seed_e3() -> None:
    """D4: with `team` credit and Φ, the estimate is `m6_power.per_seed_estimates(..., "E3", γ)` on the same rows
    (per-cycle summed scores, s0's seed layout), at every discount; a shorter sibling included."""
    import numpy as np

    from tokenomics.train import m6_power as pw
    from tokenomics.train import m6_stage0 as s0
    from tokenomics.train import m6_signal_terms as st

    rows, sc, worlds = _synth(5, 3, a_u=0.5, K=s0.PROJ_K, T=5, short=2, seed=3)
    keys, x = st.family_estimates(rows, sc, worlds, "G")
    seeds: dict[str, list[dict]] = {}
    for r in rows:
        cyc, _ag, s = sc(r)
        agg = np.zeros((len(r["rewards"]), s0.PROJ_K))
        np.add.at(agg, cyc, s)
        seeds.setdefault(f"{r['world']}|{r['episode']}", []).append(
            {"rewards": r["rewards"], "scores": {"producer": agg, "orderer": np.zeros((0, s0.PROJ_K))}})
    assert sorted(seeds) == keys
    for g in st.GAMMAS:
        ref = pw.per_seed_estimates(seeds, "E3", g)["producer"]
        got = x[st.cell_key("phi", "team", g)]
        assert np.abs(ref).max() > 0
        np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12)


def test_per_agent_credit_matches_a_loop_by_hand() -> None:
    """D4's per-agent streams (own, k1, k1i from task 1.1's fields and the neighbour sets) and the E3 advantage,
    against a plain loop over siblings, decisions and cycles; G = 3, a shorter sibling."""
    import numpy as np

    from tokenomics.train import m6_signal_terms as st

    k1 = {"p0": ["p1"], "p1": ["p0"], "p2": []}
    k1i = {"p0": ["p1", "p2"], "p1": ["p0"], "p2": ["p0"]}
    rows, sc, worlds = _synth(2, 3, a_u=0.4, a_r=0.3, G=3, T=4, K=3, short=1, k1=k1, k1i=k1i, seed=5, us=1.7)
    keys, x = st.family_estimates(rows, sc, worlds, "G")

    def stream(r: dict, term: str, rule: str, p: str) -> list[float]:
        i = r["producers"].index(p)
        if rule == "team":
            if term == "phi":
                return list(r["rewards"])
            w = {"units": 1.7, "rundown": -1.0, "starving": -0.5}[term]
            return [w * v for v in r["terms"][term]]
        key = "producer_units" if term == "units" else "producer_rundown"
        sgn = 1.7 if term == "units" else -1.0
        who = [p] + ([] if rule == "own" else {"k1": k1, "k1i": k1i}[rule][p])
        return [sgn * sum(c[r["producers"].index(q)] for q in who) for c in r[key]]

    def rtg(v: list[float], g: float) -> list[float]:
        out, acc = [0.0] * len(v), 0.0
        for t in reversed(range(len(v))):
            acc = v[t] + g * acc
            out[t] = acc
        return out

    for si, key in enumerate(keys):
        sibs = [r for r in rows if f"{r['world']}|{r['episode']}" == key]
        n = min(len(r["rewards"]) for r in sibs)
        for term, rule in st.cells():
            for g in st.GAMMAS:
                want = np.zeros(3)
                for i, r in enumerate(sibs):
                    cyc, ag, s = sc(r)
                    for c, a, v in zip(cyc, ag, s):
                        if c >= n:
                            continue
                        own = rtg(stream(r, term, rule, str(a)), g)[c]
                        others = [rtg(stream(o, term, rule, str(a)), g)[c] for o in sibs if o is not r]
                        want += (own - sum(others) / len(others)) * v
                np.testing.assert_allclose(x[st.cell_key(term, rule, g)][si], want / len(sibs), rtol=1e-10,
                                           atol=1e-12)


def test_null_draws_are_m6_powers_detection_null() -> None:
    import numpy as np

    from tokenomics.train import m6_power as pw
    from tokenomics.train import m6_signal_terms as st

    x = np.random.default_rng(1).normal(size=(20, 6))
    null = st.null_draws(x, 10, np.random.default_rng(7))
    assert float(np.quantile(null, 0.95)) == pw.detection(x, 0.0, 10, np.random.default_rng(7))[1]


def test_debiased_mean_norm_and_the_seeds_rule() -> None:
    import numpy as np

    from tokenomics.train import m6_signal_terms as st

    x = np.random.default_rng(2).normal(size=(4000, 5)) + np.asarray([0.3, 0, 0, 0, 0])
    assert st.debiased_mean_norm(x) == pytest.approx(0.3, abs=0.04)
    assert st.debiased_mean_norm(np.random.default_rng(3).normal(size=(4000, 5))) < 0.04
    assert st._seeds_ok(12, 24) and not st._seeds_ok(24, 24) and not st._seeds_ok(None, 24)
    assert st._seeds_ok(192, None) and not st._seeds_ok(384, None) and not st._seeds_ok(None, None)


@pytest.mark.parametrize("want,kw", [
    ("team", {"m": 32, "P": 3, "a_u": 1.0}),
    ("local_only", {"m": 32, "P": 12, "a_u": 0.12}),  # team's noise is 12 producers' units: only own passes q99
    ("none", {"m": 32, "P": 12}),
])
def test_units_signal_readings(want: str, kw: dict) -> None:
    us = _gates(**kw)["units_signal"]
    assert us["reading"] == want, us
    if want == "local_only":
        assert us["team_passing"] == [] and us["local_passing"]


@pytest.mark.parametrize("want,kw", [
    ("aligned", {"d_r": "same"}),
    ("opposed", {"d_r": "opposite"}),
    ("unrelated", {"d_r": "orth"}),
    ("undefined", {"a_r": 0.0}),
])
def test_terms_relation_readings(want: str, kw: dict) -> None:
    rel = _gates(**{"m": 32, "P": 3, "a_u": 1.0, "a_r": 1.0, **kw})["terms_relation"]
    assert rel["reading"] == want, rel
    if want == "undefined":
        assert rel["reason"] == "rundown never reproducible under team" and rel["gamma"] is None
        assert rel["case"] == "never_reproducible" and "reported_cross_discount" not in rel
    else:
        assert rel["gamma"] == 0.5 and rel["draws"] == 2000


def test_terms_relation_undefined_when_no_discount_has_both() -> None:
    """Director 2026-11-28: no common discount -> `undefined` (case `no_common_discount`), with the cosine of the
    two gradients each at its own shortest reproducible discount reported beside, never deciding: aligned,
    opposed or orthogonal gradients there leave the reading `undefined`."""
    import numpy as np

    from tokenomics.train import m6_signal_terms as st

    s = {st.cell_key(t, "team", g): {"reproducible": (t == "units" and g == 0.5) or (t == "rundown" and g >= 0.95)}
         for t in st.LOCAL_TERMS for g in st.GAMMAS}
    rng = np.random.default_rng(8)
    u = np.eye(4)[0] + 0.05 * rng.normal(size=(20, 4))
    seen = {}
    for name, r in (("aligned", u + 0.05 * rng.normal(size=u.shape)), ("opposed", -u),
                    ("unrelated", np.eye(4)[1] + 0.05 * rng.normal(size=u.shape))):
        x = {st.cell_key(t, "team", g): (u if t == "units" else r if g == 0.95 else 0 * u)
             for t in st.LOCAL_TERMS for g in st.GAMMAS}
        rel = st.terms_relation(s, x, 0)
        assert rel["reading"] == "undefined" and rel["case"] == "no_common_discount" and rel["gamma"] is None
        assert "no common discount" in rel["reason"]
        rc = rel["reported_cross_discount"]
        assert rc["deciding"] is False and (rc["units_gamma"], rc["rundown_gamma"]) == (0.5, 0.95)
        assert rc["draws"] == st.BOOT_DRAWS and rc["lo"] <= rc["cos"] <= rc["hi"]
        seen[name] = rc
        # and local credit's discount does not come from it (reading 2 has none)
        assert st.local_gamma(s, "rundown", rel) == 0.95 and st.local_gamma(s, "units", rel) == 0.5
    assert seen["aligned"]["lo"] > 0 and seen["opposed"]["hi"] < 0
    assert seen["unrelated"]["lo"] < 0 < seen["unrelated"]["hi"]


def test_local_credit_helps_and_cosine_failure_planted() -> None:
    """helps: 12 producers, own credit drops 11 producers' noise (seeds needed <= half of team's) and points with
    team; no_help (cosine): each producer's score moves its neighbour's units the other way, so team points
    against own."""
    g = _gates(m=48, P=12, a_u=0.3)
    assert g["units_signal"]["reading"] == "team"
    lc = g["local_credit"]["units"]["own"]
    assert lc["reading"] == "helps" and lc["failed"] == [], lc
    assert lc["seeds_needed_per_half"] <= lc["team_seeds_needed_per_half"] / 2
    g = _gates(m=32, P=4, a_u=0.5, cross=1.0)
    lc = g["local_credit"]["units"]["own"]
    assert lc["reading"] == "no_help" and "cosine_with_team_not_above_zero" in lc["failed"], lc
    assert lc["cos_with_team"]["hi"] < 0


def test_local_credit_seeds_failure_planted() -> None:
    """One producer: own = k1 = team, the same seeds needed, never half."""
    g = _gates(m=32, P=1, a_u=1.0)
    for r in ("own", "k1"):
        lc = g["local_credit"]["units"][r]
        assert lc["reading"] == "no_help" and lc["failed"] == ["seeds_needed_not_half_of_team"], lc


@pytest.mark.parametrize("cond", ["not_reproducible", "cosine_with_team_not_above_zero",
                                  "seeds_needed_not_half_of_team", "no_discount"])
def test_each_no_help_condition_alone(cond: str) -> None:
    """D6 reading 3, one failed condition at a time on synthetic cells (the others pass)."""
    import numpy as np

    from tokenomics.train import m6_signal_terms as st

    rng = np.random.default_rng(4)
    team = rng.normal(size=(20, 5)) * 0.1 + np.eye(5)[0]
    loc = -team if cond == "cosine_with_team_not_above_zero" else team + rng.normal(size=(20, 5)) * 0.01
    s = {st.cell_key("units", "team", 0.5): {"reproducible": True, "seeds_needed_per_half": 48,
                                              "median_cos": 0.9, "null_q95": 0.5},
         st.cell_key("units", "own", 0.5): {"reproducible": cond != "not_reproducible",
                                             "seeds_needed_per_half": 48 if cond == "seeds_needed_not_half_of_team"
                                             else 12, "median_cos": 0.9, "null_q95": 0.5}}
    x = {st.cell_key("units", "team", 0.5): team, st.cell_key("units", "own", 0.5): loc}
    v = st.local_verdict(s, x, 0, "units", "own", None if cond == "no_discount" else 0.5)
    assert v["reading"] == "no_help" and v["failed"] == [cond], v
    if cond == "not_reproducible":
        s[st.cell_key("units", "own", 0.5)]["reproducible"] = True
        assert st.local_verdict(s, x, 0, "units", "own", 0.5)["reading"] == "helps"


def test_no_k1i_cell_changes_any_reading() -> None:
    """Director's addition: `k1i` is computed in every cell, marked reported, and never decides `units_signal`,
    `terms_relation` or `local_credit`: replacing every k1i cell (zeros, team's, a strong signal, noise) or the
    k1i neighbour sets leaves all three unchanged."""
    import numpy as np

    from tokenomics.train import m6_signal_terms as st

    for kw in ({"m": 32, "P": 12, "a_u": 0.12}, {"m": 32, "P": 3, "a_u": 1.0, "a_r": 1.0, "d_r": "orth"}):
        rows, sc, worlds = _synth(**kw)
        _keys, x = st.family_estimates(rows, sc, worlds, "G")
        base = st.family_reading(0, x)
        assert all(not c["deciding"] for c in base["cells"].values() if c["rule"] == "k1i")
        assert all(c["deciding"] for c in base["cells"].values() if c["rule"] != "k1i")
        three = ("units_signal", "terms_relation", "local_credit")
        rng = np.random.default_rng(9)
        for plant in ("zeros", "team", "strong", "noise"):
            y = dict(x)
            for k in [k for k in x if k.split("|")[1] == "k1i"]:
                team = x[k.replace("|k1i|", "|team|")]
                y[k] = {"zeros": np.zeros_like(team), "team": team, "strong": 50.0 * np.ones_like(team),
                        "noise": rng.normal(size=team.shape) * 10}[plant]
            alt = st.family_reading(0, y)
            assert {k: alt[k] for k in three} == {k: base[k] for k in three}, plant
        every = {p: [q for q in worlds["w000"]["producers"] if q != p] for p in worlds["w000"]["producers"]}
        w2 = {w: {**v, "k1i": every} for w, v in worlds.items()}
        alt = st.readings(rows, sc, w2)["families"]["gates"]
        assert {k: alt[k] for k in three} == {k: base[k] for k in three}


def _write_run(out: Path, rows: list[dict], sc: Callable, worlds: dict, dry_run: bool = True) -> None:
    """A run directory from synthetic rows: plan.json, segments, score npz (the collect / recompute input)."""
    import json
    from dataclasses import asdict

    import numpy as np

    from tokenomics.train import m6_signal_terms as st

    cfg = st.STConfig(world_episodes=len(worlds), siblings=4, sets=["G"], horizon=rows[0]["horizon"])
    lst = sorted({(r["world"], r["episode"]) for r in rows})
    (out / "plan.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({"format": "m6-signal-terms-plan-v1", "config": asdict(cfg),
                                               "config_sha256": st.config_hash(cfg), "dry_run": dry_run,
                                               "lists": {"read": [list(x) for x in lst]}, "worlds": worlds}))
    for r in rows:
        cyc, ag, s = sc(r)
        sp = st.score_path(out, "G", r["world"], r["episode"], r["sibling"])
        sp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(sp, format=np.asarray(st.SCORE_FORMAT), cycle=cyc.astype(np.int32), agent=ag.astype(str),
                 score=s.astype(np.float32))
        rr = {**r, "scores": str(sp.relative_to(out)), "scores_sha256": st._sha256(sp)}
        rp = st.row_path(out, "G", r["world"], r["episode"], r["sibling"])
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rr))


def test_finalize_writes_the_reading_and_recompute_matches(tmp_path: Path) -> None:
    import json

    from tokenomics.train import m6_signal_terms as st

    rows, sc, worlds = _synth(8, 3, a_u=1.0, a_r=1.0, T=4)
    out = tmp_path / "run"
    _write_run(out, rows, sc, worlds)
    assert st.finalize(out, {"dry_run": True}) == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["status"] == "valid" and doc["note"] == "not a reading (dry run)"
    g = doc["families"]["gates"]
    assert g["units_signal"]["reading"] in ("team", "local_only", "none")
    assert set(g["local_credit"]) == {"units", "rundown"} and set(g["local_credit"]["units"]) == {"own", "k1"}
    assert set(g["cells"]) == {st.cell_key(t, r, gm) for t, r in st.cells() for gm in st.GAMMAS}
    assert set(g["term_shares"]["g0.5"]) == {"units", "rundown", "starving", "residual"}
    assert doc["phi_consistency"]["rule"].startswith("gates")
    res = (out / "RESULT.md").read_text()
    assert "not a reading (dry run)" in res and "## What it leads to (design.md D7)" in res
    assert st.main(["--mode", "recompute", "--out-dir", str(out)]) == 0
    doc["families"]["gates"]["cells"][st.cell_key("units", "team", 0.5)]["median_cos"] += 1e-6
    (out / "reading.json").write_text(json.dumps(doc))
    assert st.recompute(out) == 2
    # a row that breaks D8 (Φ is not the sum of its terms): invalid, no reading, exit 2
    rp = st.row_path(out, "G", rows[0]["world"], rows[0]["episode"], 0)
    r = json.loads(rp.read_text())
    r["rewards"][1] += 1e-9
    rp.write_text(json.dumps(r))
    assert st.finalize(out, {"dry_run": True}) == 2
    doc = json.loads((out / "reading.json").read_text())
    assert doc["status"] == "invalid" and doc["families"] is None
    assert any("recorded Φ is not" in p for p in doc["problems"])
    assert st.recompute(out) == 2


def test_a_row_without_weights_is_invalid() -> None:
    from tokenomics.train import m6_signal_terms as st

    rows, _sc, _w = _synth(1, 2, T=3)
    assert st.row_problems(rows[0]) == []
    r = {k: v for k, v in rows[0].items() if k != "weights"}
    assert any("no Φ weights recorded" in p for p in st.row_problems(r))


def test_leads_to_follows_d7() -> None:
    from tokenomics.train import m6_signal_terms as st

    def doc(gu: str, gr: str, ru: str, helps: bool = False, holds: bool = True) -> dict:
        lc = {"units": {"own": {"reading": "helps" if helps else "no_help"}}}
        return {"phi_consistency": {"holds": holds},
                "families": {"gates": {"units_signal": {"reading": gu}, "terms_relation": {"reading": gr},
                                       "local_credit": lc},
                             "replenish": {"units_signal": {"reading": ru}, "terms_relation": {"reading": "undefined"},
                                           "local_credit": {}}}}

    assert "Input buying reads" in st.leads_to(doc("none", "undefined", "team"))[0]
    assert "aligned" in st.leads_to(doc("team", "aligned", "none"))[0]
    assert "goes to the user" in st.leads_to(doc("local_only", "opposed", "none"))[0]
    assert "closed at 12 producers" in st.leads_to(doc("none", "undefined", "none"))[0]
    assert any("gates / units / own" in x for x in st.leads_to(doc("none", "undefined", "none", helps=True)))
    assert "not interpreted" in st.leads_to(doc("team", "aligned", "team", holds=False))[0]


@needs_models
def test_the_dry_run_writes_a_reading_marked_not_a_reading_and_recompute_matches(dry_run: Path) -> None:
    import json

    from tokenomics.train import m6_signal_terms as st

    doc = json.loads((dry_run / "reading.json").read_text())
    assert doc["note"] == "not a reading (dry run)" and doc["status"] == "valid"
    assert set(doc["families"]) == {"gates", "replenish"}
    assert all(v["units_signal"] is None and "fewer than 4 seeds" in v["reason"] for v in doc["families"].values())
    assert "not a reading (dry run)" in (dry_run / "RESULT.md").read_text()
    assert st.main(["--mode", "recompute", "--out-dir", str(dry_run)]) == 0


def test_units_signal_reads_the_99th_percentile() -> None:
    """Reading 1 counts a cell only above the null's 99th percentile: reproducible at the 95th is not enough."""
    from tokenomics.train import m6_signal_terms as st

    def stats(team95: bool, team99: bool, own99: bool) -> dict:
        return {st.cell_key("units", r, g): {"reproducible": team95 if r == "team" else True,
                                             "passes_q99": (team99 if r == "team" else own99),
                                             "seeds_needed_per_half": 48, "noise_rms": 1.0}
                for r in st.RULES for g in st.GAMMAS}

    assert st.units_signal(stats(True, False, False))["reading"] == "none"
    assert st.units_signal(stats(True, False, True))["reading"] == "local_only"
    assert st.units_signal(stats(True, True, True))["reading"] == "team"
    s = stats(False, False, False)
    s[st.cell_key("units", "team", 0.99)]["passes_q99"] = True  # 0.99 is not one of reading 1's discounts
    assert st.units_signal(s)["reading"] == "none"


def test_reproducible_is_strictly_above_the_null_quantiles() -> None:
    """A median just below the null's 95th percentile is not reproducible (found among cells with a weak planted
    signal of growing size)."""
    import numpy as np

    from tokenomics.train import m6_signal_terms as st

    near = 0
    for sd in range(300):
        x = np.random.default_rng(sd).normal(size=(8, 4)) + 0.02 * (sd % 50) * np.eye(4)[0]
        c = st.cell_stats(x, 0, "units", "team", 0.5)
        assert c["reproducible"] == (c["median_cos"] > c["null_q95"])
        assert c["passes_q99"] == (c["median_cos"] > c["null_q99"])
        if c["null_q95"] - 0.05 < c["median_cos"] <= c["null_q95"]:
            near += 1
            assert not c["reproducible"]
    assert near >= 1


def test_local_credit_needs_the_interval_not_the_point_cosine() -> None:
    """A positive point cosine whose 95% interval holds 0 fails the agreement condition."""
    import numpy as np

    from tokenomics.train import m6_signal_terms as st

    rng = np.random.default_rng(6)
    team = np.eye(5)[0] + 0.01 * rng.normal(size=(20, 5))
    loc = np.eye(5)[1] + 0.1 * np.eye(5)[0] + rng.normal(size=(20, 5))
    s = {st.cell_key("units", r, 0.5): {"reproducible": True, "seeds_needed_per_half": 48 if r == "team" else 12,
                                         "median_cos": 0.9, "null_q95": 0.5} for r in ("team", "own")}
    x = {st.cell_key("units", "team", 0.5): team, st.cell_key("units", "own", 0.5): loc}
    v = st.local_verdict(s, x, 0, "units", "own", 0.5)
    assert v["cos_with_team"]["cos"] > 0 and v["cos_with_team"]["lo"] < 0
    assert v["failed"] == ["cosine_with_team_not_above_zero"]


def test_local_credit_reads_at_reading_twos_discount_first() -> None:
    from tokenomics.train import m6_signal_terms as st

    s = {st.cell_key(t, "team", g): {"reproducible": True} for t in st.LOCAL_TERMS for g in st.GAMMAS}
    assert st.local_gamma(s, "units", {"gamma": 0.8}) == 0.8
    assert st.local_gamma(s, "units", {"gamma": None}) == 0.5
    s[st.cell_key("units", "team", 0.5)]["reproducible"] = False
    assert st.local_gamma(s, "units", {"gamma": None}) == 0.8
    assert st.local_gamma({k: {"reproducible": False} for k in s}, "units", {"gamma": None}) is None


def test_the_consistency_check_needs_both_short_discounts() -> None:
    from tokenomics.train import m6_signal_terms as st

    def gp(a: bool, b: bool) -> dict:
        return {"g0.5": a, "g0.8": b, "g0.95": True, "g0.99": True}

    assert st.phi_consistency(gp(True, True))["holds"] is True
    assert st.phi_consistency(gp(True, False))["holds"] is False
    assert st.phi_consistency(gp(False, True))["holds"] is False
    assert st.phi_consistency(None) is None


def test_cell_stats_pins_the_null_the_debiasing_and_seeds_needed() -> None:
    """Review r1: the null is m6_power.detection's at m // 2 per half on the row-space coordinates (95th exact, 99th
    from the same draws); μ̂ = sqrt(max(0, |x̄|² − Σ|x − x̄|² / (m (m − 1)))) exactly; seeds needed = n80 at μ̂ (not the
    raw mean norm) on the cell's own stream."""
    import math

    import numpy as np

    from tokenomics.train import m6_credit_horizon as ch
    from tokenomics.train import m6_power as pw
    from tokenomics.train import m6_signal_terms as st

    x5 = np.asarray([[1.0, 2.0], [0.5, -1.0], [2.0, 0.0], [-1.0, 1.5], [0.0, 0.5]])
    mu = x5.mean(0)
    want = math.sqrt(max(0.0, float(mu @ mu) - float(((x5 - mu) ** 2).sum()) / (5 * 4)))
    assert st.debiased_mean_norm(x5) == want and want > 0
    assert st.debiased_mean_norm(x5) != math.sqrt(max(0.0, float(mu @ mu) - float(((x5 - mu) ** 2).sum()) / 25))

    x = np.random.default_rng(11).normal(size=(10, 20)) + 0.6 * np.eye(20)[0]  # K > m: the reduction is active
    c = st.cell_stats(x, 1, "rundown", "k1", 0.8)
    rc = ch.row_space_coords(x)
    assert rc.shape == (10, 10)
    assert c["per_half"] == 5
    assert c["null_q95"] == pw.detection(rc, 0.0, 5, st._rng(1, "rundown", "k1", 0.8, "null"))[1]
    null = st.null_draws(rc, 5, st._rng(1, "rundown", "k1", 0.8, "null"))
    assert c["null_q99"] == float(np.quantile(null, 0.99))
    mh, raw = st.debiased_mean_norm(x), float(np.linalg.norm(x.mean(0)))
    assert c["mean_norm_debiased"] == mh and c["mean_norm"] == raw and mh < raw
    n, powers = pw.n80(x, mh, st._rng(1, "rundown", "k1", 0.8, "n80"))
    assert (c["seeds_needed_per_half"], c["power"]) == (n, powers)
    assert pw.n80(x, raw, st._rng(1, "rundown", "k1", 0.8, "n80")) != (n, powers)


def test_boot_cos_is_the_95_percent_interval_of_paired_draws() -> None:
    import numpy as np

    from tokenomics.train import m6_power as pw
    from tokenomics.train import m6_signal_terms as st

    rng = np.random.default_rng(12)
    a, b = rng.normal(size=(15, 6)) + np.eye(6)[0], rng.normal(size=(15, 6)) + 0.5 * np.eye(6)[0]
    got = st.boot_cos(a, b, np.random.default_rng(5))
    w = np.random.default_rng(5).multinomial(15, [1 / 15] * 15, size=st.BOOT_DRAWS) / 15
    bc = pw._cos_rows(w @ a, w @ b)
    assert (got["lo"], got["hi"]) == tuple(float(q) for q in np.quantile(bc, [0.025, 0.975]))
    assert got["draws"] == 2000 and st.BOOT_CI == 0.95
    assert got["cos"] == float(pw._cos_rows(a.mean(0)[None], b.mean(0)[None])[0])


def test_relation_gamma_reaches_099() -> None:
    from tokenomics.train import m6_signal_terms as st

    s = {st.cell_key(t, "team", g): {"reproducible": g == 0.99} for t in st.LOCAL_TERMS for g in st.GAMMAS}
    assert st.relation_gamma(s) == 0.99
    s[st.cell_key("units", "team", 0.8)]["reproducible"] = True
    s[st.cell_key("rundown", "team", 0.8)]["reproducible"] = True
    assert st.relation_gamma(s) == 0.8


def test_siblings_with_other_producer_orders_and_recompute_without_a_reading_are_refused(tmp_path: Path) -> None:
    from tokenomics.train import m6_signal_terms as st

    rows, sc, worlds = _synth(1, 3, T=3)
    rows[1] = {**rows[1], "producers": list(reversed(rows[1]["producers"]))}
    with pytest.raises(ValueError, match="different orders"):
        st.family_estimates(rows, sc, worlds, "G")
    assert st.main(["--mode", "recompute", "--out-dir", str(tmp_path / "nothing")]) == 2


# --- task 1.4: the pre-registration v28 (freeze, pin, refusals) ---


@needs_models
def test_freeze_rewrites_the_pinned_v28_from_the_code(inputs: Any, tmp_path: Path) -> None:
    import json

    from tokenomics.eval.provenance import sha256_file
    from tokenomics.train import m6_signal_terms as st

    assert st.PREREG_V28_SHA256 is not None and sha256_file(str(st.PREREG_V28_PATH)) == st.PREREG_V28_SHA256
    if not _real(EXP0127_CAL):
        pytest.skip("EXP-0127 calibration.json absent (git lfs pull)")
    out = tmp_path / "v28.json"
    assert st.freeze(inputs, path=out) == st.PREREG_V28_SHA256
    assert out.read_bytes() == st.PREREG_V28_PATH.read_bytes()
    assert st.prereg_problems() == []
    doc = json.loads(out.read_text())
    # what the task names: the lists, each set's exploration and σ, terms, rules, discounts, readings, size rule, SHAs
    assert doc["frozen"] == json.loads(json.dumps(st.frozen_section(inputs)))
    assert len(doc["frozen"]["lists"]["read"]) == 96 and len(doc["frozen"]["lists"]["timing"]) == 1
    assert None not in doc["frozen"]["unit_scales"].values()
    assert doc["sets"]["R"]["temps"]["replenish_sigma"] == st.EXP0127_REPLENISH_SIGMA
    assert doc["sets"]["G"]["temps"]["replenish_sigma"] == 0.0
    assert doc["sets"]["replenish_sigma"]["calibration_sha256"] == st.EXP0127_CALIBRATION_SHA256
    assert doc["discounts"] == [0.5, 0.8, 0.95, 0.99] and doc["credit"]["rules"] == ["team", "own", "k1", "k1i"]
    assert doc["credit"]["local_rules"] == ["own", "k1"] and doc["credit"]["reported_rules"] == ["k1i"]
    assert doc["readings"]["rules"] == json.loads(json.dumps(st.reading_rules()))
    assert doc["readings"]["rules"]["boot_quantiles"] == [0.025, 0.975]
    assert doc["size_rule"]["config"]["size_steps"] == [96, 72, 48] and doc["size_rule"]["config"]["tranche_vcpu_h"] == 8.0
    assert doc["stages"]["read"]["name"] == "m6-signal-terms" and doc["stages"]["timing"]["name"] == "m6-signal-terms-timing"
    assert "m6_indep" in doc["reserved"]["sources"] and doc["reserved"]["world_seed_exempt"] == ["atlas_world"]
    assert doc["formats"]["row"] == "m6-signal-terms-row-v2"
    assert set(doc["code_fingerprints"]) == {"jobs", "score", "potential", "lists_and_reserved", "validity",
                                             "size_rule", "readings"}
    # the four planning assumptions, as written in notes/user-decisions.md
    notes = REPO / "openspec/changes/add-signal-by-term/notes/user-decisions.md"
    if notes.exists():
        flat = " ".join(notes.read_text().split())
        assert all(a in flat for a in doc["planning_assumptions"]) and len(doc["planning_assumptions"]) == 4


def test_a_v28_off_its_pin_or_off_the_code_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from tokenomics.eval.provenance import sha256_file
    from tokenomics.train import m6_signal_terms as st

    assert st.prereg_problems(pinned="0" * 64) == ["m6_prereg_v28.json does not match its pinned SHA-256"]
    assert st.prereg_problems(path=tmp_path / "absent.json") == ["absent.json does not match its pinned SHA-256"]
    doc = json.loads(st.PREREG_V28_PATH.read_text())

    def check(d: dict) -> list[str]:
        p = tmp_path / "v28.json"
        p.write_text(json.dumps(d))
        return st.prereg_problems(path=p, pinned=sha256_file(str(p)))

    assert check(doc) == []
    edited = {**doc, "readings": {**doc["readings"], "rules": {**doc["readings"]["rules"], "units_signal_quantile": 0.95}}}
    assert check(edited) == ["the v28 pre-registration differs from the code in ['readings.rules']"]
    assert check({**doc, "discounts": [0.5, 0.8, 0.99]}) == ["the v28 pre-registration differs from the code in ['discounts']"]
    assert "not a m6-prereg-v28 document" in check({**doc, "format": "m6-prereg-v27"})[0]
    # a constant or a fingerprinted function changed in the code: the section is named
    monkeypatch.setattr(st, "SIGNAL_Q", 0.98)
    assert check(doc) == ["the v28 pre-registration differs from the code in ['readings.rules']"]
    monkeypatch.undo()
    real = st.code_fingerprints()
    monkeypatch.setattr(st, "code_fingerprints", lambda: {**real, "potential": "0" * 64})
    assert check(doc) == ["the v28 pre-registration differs from the code in ['code_fingerprints.potential']"]
    monkeypatch.undo()
    srcs = st.reserved_sources()
    p = tmp_path / "v28.json"
    p.write_text(json.dumps(doc))
    assert st.prereg_problems(path=p, pinned=sha256_file(str(p)),
                              reserved={**srcs, "m6_indep": srcs["m6_indep"] | {7}}) == [
        "the v28 pre-registration differs from the code in ['reserved.sources']"]


@needs_models
def test_real_runs_refuse_other_lists_inputs_or_commits(inputs: Any, tmp_path: Path) -> None:
    import json
    from dataclasses import replace

    from tokenomics.train import m6_signal_terms as st

    frozen = json.loads(st.PREREG_V28_PATH.read_text())["frozen"]
    cfg = st.STConfig()
    lst = st.fresh_lists(inputs.train_worlds, cfg)
    assert st.frozen_problems(frozen, inputs, lst) == []
    for n in (72, 48):  # the size rule's cuts: prefixes
        assert st.frozen_problems(frozen, inputs, st.fresh_lists(inputs.train_worlds, replace(cfg, world_episodes=n))) == []
    rr = lst["read"]
    assert st.frozen_problems(frozen, inputs, {**lst, "read": rr[:50]}) == [
        "the read list (50) is not a registered prefix of v28's (96)"]
    assert st.frozen_problems(frozen, inputs, {**lst, "read": [rr[1], rr[0], *rr[2:]]}) == [
        "the read list (96) is not a registered prefix of v28's (96)"]
    assert st.frozen_problems(frozen, inputs, {**lst, "timing": [[rr[0][0], 1]]}) == [
        "the timing list differs from v28's"]
    # a frozen section the inputs no longer rebuild (another list seed, other weights)
    other = {**frozen, "lists": {**frozen["lists"], "read": st.read_list(inputs.train_worlds, replace(cfg, sample_seed=1))}}
    assert "the frozen lists of v28 differs from what the inputs rebuild" in st.frozen_problems(other, inputs, lst)
    w = {**frozen, "weights": {**frozen["weights"], "lam": 1.0}}
    assert st.frozen_problems(w, inputs, lst) == ["the frozen weights of v28 differs from what the inputs rebuild"]
    # the real-run gate applies the frozen check itself (v28 read from the pinned file)
    assert st.real_run_problems(inp=inputs, source_commit="a" * 40, lists={**lst, "read": rr[:50]}) == [
        "the read list (50) is not a registered prefix of v28's (96)"]
    assert st.real_run_problems(inp=inputs, source_commit="a" * 40, lists={**lst, "timing": [[rr[0][0], 1]]}) == [
        "the timing list differs from v28's"]
    # an input hash mismatch, a short commit
    bad = replace(inputs, turn_models=inputs.start_models)
    p = st.real_run_problems(inp=bad, source_commit="a" * 40, lists=lst)
    assert p == ["--turn-models is not EXP-0126's models.pt"]
    assert st.real_run_problems(inp=inputs, source_commit="A" * 40, lists=lst) == ["--source-commit is not a 40-hex commit"]


@needs_models
def test_the_cli_refuses_a_real_timing_without_a_commit_and_a_dry_freeze(tmp_path: Path, no_real_play: None,
                                                                       capsys: pytest.CaptureFixture[str]) -> None:
    from tokenomics.train import m6_signal_terms as st

    with pytest.raises(SystemExit) as e:
        st.main(["--mode", "timing", "--workers", "1", *_argv(tmp_path / "t")])
    assert e.value.code == 2 and not (tmp_path / "t").exists()
    assert capsys.readouterr().err.strip() == "[signal_terms] refused: --source-commit is not a 40-hex commit"
    # the guard itself: past every refusal, a real timing would reach run_timing and fail here, never play
    with pytest.raises(AssertionError, match="a test reached a real run"):
        st.main(["--mode", "timing", "--workers", "1", "--source-commit", "a" * 40, *_argv(tmp_path / "t")])
    with pytest.raises(SystemExit) as e:
        st.main(["--mode", "freeze", "--dry-run", *_argv(tmp_path / "f")])
    assert e.value.code == 2


def _other_source(*a: Any, **k: Any) -> Any:  # a stand-in with another source than any registered function
    raise AssertionError("never called")


@pytest.mark.parametrize("module,name,section", [
    ("tokenomics.env.potential", "fold_sum", "potential"),
    ("tokenomics.env.potential", "neighbour_sets", "potential"),
    ("tokenomics.env.potential", "PotentialTracker", "potential"),
    ("tokenomics.train.m6_stage0", "advantages", "readings"),
    ("tokenomics.train.m6_power", "detection", "readings"),
    ("tokenomics.train.m6_power", "n80", "readings"),
    ("tokenomics.train.m6_signal_terms", "cell_stats", "readings"),
    ("tokenomics.train.m6_signal_terms", "row_problems", "validity"),
    ("tokenomics.train.m6_signal_terms", "size_rule", "size_rule"),
    ("tokenomics.train.m6_signal_terms", "read_list", "lists_and_reserved"),
    ("tokenomics.train.order_es_worlds", "reserved_seeds", "lists_and_reserved"),
    ("tokenomics.train.m6_signal_terms", "play_task", "jobs"),
    ("tokenomics.train.m6_stage0", "projection", "score"),
    ("tokenomics.train.m6_onpolicy", "decision_logp", "score"),
    ("tokenomics.train.m6_onpolicy", "prod_parts", "score"),
    ("tokenomics.train.m6_onpolicy", "turn_env", "score"),
    ("tokenomics.train.m6_credit_horizon", "_int_digest", "score"),
])
def test_a_changed_fingerprinted_function_names_its_section(module: str, name: str, section: str,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    from tokenomics.train import m6_signal_terms as st

    before = st.code_fingerprints()
    monkeypatch.setattr(importlib.import_module(module), name, _other_source)
    after = st.code_fingerprints()
    assert [k for k in before if before[k] != after[k]] == [section]


def test_a_rewired_parts_registry_names_the_score_section(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.train import m6_onpolicy as op
    from tokenomics.train import m6_signal_terms as st

    before = st.code_fingerprints()
    monkeypatch.setattr(op, "PARTS", {**op.PARTS, "prod": op.fund_parts})
    after = st.code_fingerprints()
    assert [k for k in before if before[k] != after[k]] == ["score"]


def test_the_grid_and_null_draws_are_frozen_values(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.train import m6_power as pw
    from tokenomics.train import m6_signal_terms as st

    assert st.prereg_problems() == []
    monkeypatch.setattr(pw, "NS", (12, 24, 48, 96, 192))
    assert st.prereg_problems() == ["the v28 pre-registration differs from the code in ['readings.rules']"]


@needs_models
def test_freeze_refuses_another_exp0127_calibration(inputs: Any, tmp_path: Path) -> None:
    from tokenomics.train import m6_signal_terms as st

    fake = tmp_path / "calibration.json"
    fake.write_text('{"temps": {"replenish_sigma": 0.42329326889848934}}')
    with pytest.raises(st.Refused, match="not EXP-0127's calibration.json"):
        st.freeze(inputs, path=tmp_path / "v28.json", exp0127_calibration=fake)
    with pytest.raises(st.Refused, match="not EXP-0127's calibration.json"):
        st.freeze(inputs, path=tmp_path / "v28.json", exp0127_calibration=tmp_path / "absent.json")
    assert not (tmp_path / "v28.json").exists()
