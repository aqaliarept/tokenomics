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
    # the real-run refusals: no v28 pin (task 1.4), a short source commit
    p = st.real_run_problems(inp=inputs, source_commit="abc", lists=lst)
    assert any("m6_prereg_v28" in x for x in p) and any("40-hex" in x for x in p)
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


@needs_models
def test_filters_and_real_runs_without_the_pin_are_refused(tmp_path: Path) -> None:
    from tokenomics.train import m6_signal_terms as st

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
    assert st.sizes_problems(good, cfg) != []  # no v28 pinned yet (task 1.4)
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
