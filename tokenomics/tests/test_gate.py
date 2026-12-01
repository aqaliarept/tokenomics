"""Gate arithmetic and verdict (design D6, add-measurement-gate-harness; gate-harness
"Hindsight-baseline arithmetic", "Gate report contents", "Verdict is reproducible from rows";
agent-acceptance clauses). The worked example in ARCHITECTURE.md §7.2 uses exactly the numbers of
`test_per_episode_max_differs_from_max_of_means` and `test_worlds_weigh_equally`."""

from __future__ import annotations

import json

import pytest

from tokenomics.eval.gate import (
    ACCEPT,
    CALM,
    CALM_CLAUSE,
    CANDIDATE,
    CSV_COLUMNS,
    NO_LOSING_CLAUSE,
    REJECT,
    RUN_DOWN_CLAUSE,
    SHOCKED,
    SHOCKED_CLAUSE,
    STARVATION_CLAUSE,
    ZERO_DEATH_CLAUSE,
    DigestMismatch,
    EpisodeRow,
    GateReport,
    SideEffectParams,
    ZeroBaselineWorld,
    compute_report,
    episode_baseline,
    recompute_from_csv,
    regime_ratio,
    row_from_dict,
    row_from_stats,
    row_to_dict,
    rows_from_csv,
    rows_to_csv,
    world_baseline,
    world_ratio,
)
from tokenomics.eval.roster import GATE_SIZES, Roster, RosterMember, contract_for, member_id

A = member_id("always_restore", "even_split")
B = member_id("restore_when_low", "proportional")
RND = member_id("random", "even_split")
PARAMS = SideEffectParams(x=0.5, y=0.25, version="params-test")
REG = "registry-test"


def _member(producing: str, ordering: str) -> RosterMember:
    return RosterMember(producing, ordering, contract_for(producing, ordering),
                        "random" in (producing, ordering))


ROSTER_AB = Roster(name="t", replicates=3, members=(
    _member("always_restore", "even_split"), _member("restore_when_low", "proportional")))
ROSTER_ABR = Roster(name="t", replicates=3, members=(
    *ROSTER_AB.members, _member("random", "even_split")))


def _row(world: str, episode: int, subject: str, units: float, *, replicate: int = 0,
         regime: str = CALM, size: int = 12, dead: bool = False, r_start: float | None = 0.8,
         r_end: float | None = 0.8, fill: dict[str, float | None] | None = None,
         digest: str | None = None, **monitored: float | None) -> EpisodeRow:
    return EpisodeRow(
        world=world, size=size, regime=regime, episode=episode, subject=subject,
        replicate=replicate, units=units, dead=dead,
        demand_digest=digest if digest is not None else f"d-{world}-{episode}",
        r_start=r_start, r_end=r_end,
        consumer_fill_rate=fill if fill is not None else {"c0": 1.0, "c1": 0.5},
        **monitored,
    )


def _world(world: str, a: list[float], b: list[float], cand: list[float], *,
           regime: str = CALM, size: int = 12, first_episode: int = 1000,
           **cand_kw: object) -> list[EpisodeRow]:
    """Rows of a world on which ROSTER_AB members A and B and the candidate deliver the given
    per-episode units."""
    rows: list[EpisodeRow] = []
    for i, (ua, ub, uc) in enumerate(zip(a, b, cand, strict=True)):
        ep = first_episode + i
        rows.append(_row(world, ep, A, ua, regime=regime, size=size))
        rows.append(_row(world, ep, B, ub, regime=regime, size=size))
        rows.append(_row(world, ep, CANDIDATE, uc, regime=regime, size=size, **cand_kw))  # type: ignore[arg-type]
    return rows


SMALL = (12,)  # fixture gate sizes: most tests judge one size; the default is GATE_SIZES


def _report(rows: list[EpisodeRow], roster: Roster = ROSTER_AB,
            params: SideEffectParams = PARAMS,
            gate_sizes: tuple[int, ...] = SMALL) -> GateReport:
    return compute_report(rows, roster, params, REG, gate_sizes)


def _passing(**cand_kw: object) -> list[EpisodeRow]:
    """A calm and a shocked world at size 12, both margins passing (1.2 and 1.2)."""
    return (_world("calm-1", [10, 10], [8, 8], [12, 12], **cand_kw)
            + _world("shock-1", [10, 10], [5, 5], [12, 12], regime=SHOCKED, **cand_kw))


# --- Hindsight-baseline arithmetic ---


def test_per_episode_max_differs_from_max_of_means() -> None:
    """A: 10, 4; B: 6, 8; candidate 9, 9 → per-episode baselines 10, 8 → world baseline 9 (the
    max of means would be max(7, 7) = 7), world ratio 1.0. Same numbers as ARCHITECTURE §7.2."""
    assert [episode_baseline({A: 10, B: 6}), episode_baseline({A: 4, B: 8})] == [10, 8]
    assert world_baseline([10, 8]) == 9
    assert world_ratio(9, 9) == 1.0
    rows = _world("w", [10, 4], [6, 8], [9, 9])
    w = _report(rows).worlds[0]
    assert (w.baseline, w.candidate_mean, w.ratio) == (9.0, 9.0, 1.0)
    assert max(sum([10, 4]) / 2, sum([6, 8]) / 2) == 7  # the retired max-of-means bar


def test_worlds_weigh_equally() -> None:
    """Ratios 1.2 (2 episodes) and 1.0 (3 episodes) → regime ratio 1.1, not the episode-weighted
    1.08. Same numbers as ARCHITECTURE §7.2."""
    assert regime_ratio([1.2, 1.0]) == 1.1
    rows = (_world("w1", [10, 10], [5, 5], [12, 12])
            + _world("w2", [10, 10, 10], [5, 5, 5], [10, 10, 10]))
    rep = _report(rows)
    assert [w.ratio for w in rep.worlds] == [1.2, 1.0]
    calm = next(r for r in rep.regimes if r.regime == CALM)
    assert calm.mean_ratio == 1.1
    assert calm.worlds == ("w1", "w2")


def test_random_member_value_is_replicate_mean() -> None:
    """A random member's per-episode value is its replicate mean (4, 10, 7 → 7), and that mean,
    not its best replicate, enters the per-episode max."""
    rows = [
        _row("w", 1, A, 5), _row("w", 1, B, 6), _row("w", 1, CANDIDATE, 7),
        *(_row("w", 1, RND, u, replicate=i) for i, u in enumerate([4, 10, 7])),
    ]
    assert _report(rows, ROSTER_ABR).worlds[0].baseline == 7.0


def test_candidate_replicates_are_averaged_and_each_is_judged() -> None:
    rows = [_row("w", 1, A, 10), _row("w", 1, B, 10),
            _row("w", 1, CANDIDATE, 8, replicate=0),
            _row("w", 1, CANDIDATE, 14, replicate=1, dead=True)]
    rep = _report(rows)
    assert rep.worlds[0].candidate_mean == 11.0
    (f,) = rep.clause(ZERO_DEATH_CLAUSE).failures
    assert (f.world, f.episode, f.replicate) == ("w", 1, 1)


# --- clauses at and around their thresholds ---


@pytest.mark.parametrize("cand,passed", [(105, True), (106, True), (104, False)])
def test_calm_margin_threshold(cand: float, passed: bool) -> None:
    rows = (_world("c", [100], [50], [cand])
            + _world("s", [100], [50], [120], regime=SHOCKED))
    rep = _report(rows)
    assert rep.clause(CALM_CLAUSE).passed is passed
    assert rep.clause(SHOCKED_CLAUSE).passed
    assert rep.overall == (ACCEPT if passed else REJECT)


@pytest.mark.parametrize("cand,passed", [(110, True), (111, True), (107, False)])
def test_shocked_margin_threshold(cand: float, passed: bool) -> None:
    rows = (_world("c", [100], [50], [120])
            + _world("s", [100], [50], [cand], regime=SHOCKED))
    rep = _report(rows)
    assert rep.clause(SHOCKED_CLAUSE).passed is passed
    assert rep.overall == (ACCEPT if passed else REJECT)
    if not passed:
        (f,) = rep.clause(SHOCKED_CLAUSE).failures
        assert (f.size, f.regime, f.value, f.threshold) == (12, SHOCKED, 1.07, 1.10)


def test_stochastic_world_is_judged_by_shocked_margin() -> None:
    """A shocked-regime world at 1.07 fails the shocked margin even though 1.07 clears the calm
    1.05 (agent-acceptance "Stochastic demand without shocks"): the margin follows the regime."""
    rows = _world("c", [100], [50], [120]) + _world("s", [100], [50], [107], regime=SHOCKED)
    rep = _report(rows)
    assert rep.clause(CALM_CLAUSE).passed and not rep.clause(SHOCKED_CLAUSE).passed


@pytest.mark.parametrize("cand,passed", [(100, True), (97, False)])
def test_no_losing_world_threshold(cand: float, passed: bool) -> None:
    """Mean calm ratio passes (1.2 and the other world average ≥ 1.05) but one world at 0.97
    rejects; exactly 1.0 passes."""
    rows = (_world("c1", [100], [50], [140]) + _world("c2", [100], [50], [cand])
            + _world("s", [100], [50], [120], regime=SHOCKED))
    rep = _report(rows)
    assert rep.clause(CALM_CLAUSE).passed
    assert rep.clause(NO_LOSING_CLAUSE).passed is passed
    if not passed:
        (f,) = rep.clause(NO_LOSING_CLAUSE).failures
        assert (f.world, f.value) == ("c2", 0.97)
        assert not next(r for r in rep.regimes if r.regime == CALM).no_losing_passed


def test_single_death_rejects_regardless_of_margins() -> None:
    rows = _passing()
    rows[2] = _row("calm-1", 1000, CANDIDATE, 12, dead=True)
    rep = _report(rows)
    assert rep.overall == REJECT and rep.failing_clauses == (ZERO_DEATH_CLAUSE,)
    (f,) = rep.clause(ZERO_DEATH_CLAUSE).failures
    assert (f.world, f.episode) == ("calm-1", 1000)
    assert rep.worlds[0].deaths == 1


@pytest.mark.parametrize("r_end,passed", [(0.4, True), (0.41, True), (0.39, False)])
def test_run_down_threshold(r_end: float, passed: bool) -> None:
    """X = 0.5, r_start = 0.8 → bar 0.4; r_end exactly at the bar passes."""
    rep = _report(_passing(r_start=0.8, r_end=r_end))
    assert rep.clause(RUN_DOWN_CLAUSE).passed is passed
    assert rep.overall == (ACCEPT if passed else REJECT)


@pytest.mark.parametrize("r_start,r_end,passed", [
    (None, 0.5, False), (0.8, None, False), (0.0, 0.0, True),
])
def test_run_down_unmeasurable_fails_closed_zero_start_passes(
    r_start: float | None, r_end: float | None, passed: bool,
) -> None:
    rep = _report(_passing(r_start=r_start, r_end=r_end))
    assert rep.clause(RUN_DOWN_CLAUSE).passed is passed


@pytest.mark.parametrize("rate,passed", [(0.25, True), (0.26, True), (0.24, False)])
def test_starvation_threshold(rate: float, passed: bool) -> None:
    rep = _report(_passing(fill={"c0": 1.0, "c1": rate}))
    assert rep.clause(STARVATION_CLAUSE).passed is passed


def test_zero_order_consumer_not_judged_by_starvation() -> None:
    rep = _report(_passing(fill={"c0": 1.0, "c1": None}))
    assert rep.clause(STARVATION_CLAUSE).passed and rep.overall == ACCEPT


def test_roster_rows_are_not_judged() -> None:
    """Only candidate episodes face death / run-down / starvation; a starving, dying baseline
    leaves the verdict unchanged."""
    rows = _passing()
    rows[0] = _row("calm-1", 1000, A, 10, dead=True, r_end=0.0, fill={"c0": 0.0})
    assert _report(rows).overall == ACCEPT


def test_one_clause_fails_names_clause_world_episode() -> None:
    """gate-harness "One clause fails": every margin passes but one episode starves a consumer →
    reject, naming the clause, world and episode."""
    rows = _passing()
    rows[5] = _row("calm-1", 1001, CANDIDATE, 12, fill={"c0": 1.0, "c1": 0.1})
    rep = _report(rows)
    assert rep.clause(CALM_CLAUSE).passed and rep.clause(SHOCKED_CLAUSE).passed
    assert rep.clause(NO_LOSING_CLAUSE).passed
    assert rep.overall == REJECT
    assert rep.failing_clauses == (STARVATION_CLAUSE,)
    (f,) = rep.clause(STARVATION_CLAUSE).failures
    assert (f.clause, f.world, f.episode, f.consumer, f.value) == (
        STARVATION_CLAUSE, "calm-1", 1001, "c1", 0.1)
    assert rep.worlds[0].starvation_failures == 1


def test_all_clauses_pass_accepts() -> None:
    rep = _report(_passing())
    assert rep.overall == ACCEPT and rep.failing_clauses == ()
    assert all(c.passed for c in rep.clauses)


# --- regimes with no worlds, sizes ---


def test_regime_with_no_worlds_fails_its_margin() -> None:
    """A size with calm worlds only fails the shocked margin: no evidence is not a pass."""
    rep = _report(_world("c", [100], [50], [120]))
    assert not rep.clause(SHOCKED_CLAUSE).passed
    (f,) = rep.clause(SHOCKED_CLAUSE).failures
    assert (f.size, f.regime, f.value) == (12, SHOCKED, None)
    assert rep.overall == REJECT


def test_margins_are_per_size() -> None:
    """A 12-producer surplus does not cover a 42-producer shortfall."""
    rows = (_passing()
            + _world("c42", [100], [50], [101], size=42)
            + _world("s42", [100], [50], [140], regime=SHOCKED, size=42))
    rep = _report(rows, gate_sizes=GATE_SIZES)
    (f,) = rep.clause(CALM_CLAUSE).failures
    assert (f.size, f.value) == (42, 1.01)
    assert [(r.size, r.regime) for r in rep.regimes] == [
        (12, CALM), (12, SHOCKED), (42, CALM), (42, SHOCKED)]


def test_missing_gate_size_rejects() -> None:
    """With the default gate sizes (12, 42), a report holding only 12-producer worlds fails both
    margins at 42: acceptance needs every margin at every gate size."""
    rep = compute_report(_passing(), ROSTER_AB, PARAMS, REG)
    assert rep.overall == REJECT
    assert {(f.clause, f.size, f.value) for c in rep.clauses for f in c.failures} == {
        (CALM_CLAUSE, 42, None), (SHOCKED_CLAUSE, 42, None)}


@pytest.mark.parametrize("size", [120, 1200])
def test_future_scale_rows_refused(size: int) -> None:
    """agent-acceptance "Future scale target": a ~120 or 1000+ producer result SHALL NOT gate, so
    a row at a non-gate size is refused instead of being judged (reported outside the verdict)."""
    assert GATE_SIZES == (12, 42)
    future = _world("future", [100], [50], [1], size=size, dead=True, fill={"c0": 0.0})
    with pytest.raises(ValueError, match=f"size {size} is not a gate size"):
        compute_report(_passing() + future, ROSTER_AB, PARAMS, REG)
    with pytest.raises(ValueError, match="not a gate size"):
        recompute_from_csv(rows_to_csv(_passing() + future), ROSTER_AB, PARAMS, REG, SMALL)


# --- zero-baseline worlds ---


def test_world_ratio_refuses_zero_baseline() -> None:
    with pytest.raises(ZeroBaselineWorld):
        world_ratio(5, 0)


def test_zero_baseline_world_is_non_gating() -> None:
    """agent-acceptance "Candidate positive on a zero-baseline world": excluded from every clause,
    no infinite ratio in any mean, reported separately."""
    zero = _world("zero", [0, 0], [0, 0], [3, 0], dead=True, fill={"c0": 0.0})
    rep = _report(_passing() + zero)
    assert rep.non_gating_worlds == ("zero",)
    z = next(w for w in rep.worlds if w.world == "zero")
    assert (z.gating, z.ratio, z.baseline, z.candidate_mean, z.deaths) == (False, None, 0.0, 1.5, 2)
    assert "zero" not in next(r for r in rep.regimes if r.regime == CALM).worlds
    assert rep.overall == ACCEPT


# --- row validation ---


def test_missing_member_refused() -> None:
    rows = [r for r in _world("w", [10], [6], [9]) if r.subject != B]
    with pytest.raises(ValueError, match="no rows for roster members"):
        _report(rows)


def test_non_member_subject_refused() -> None:
    rows = _world("w", [10], [6], [9]) + [_row("w", 1000, "noop/random", 3)]
    with pytest.raises(ValueError, match="neither the candidate nor a member"):
        _report(rows)


def test_random_member_needs_all_replicates() -> None:
    rows = [_row("w", 1, A, 5), _row("w", 1, B, 6), _row("w", 1, CANDIDATE, 7),
            _row("w", 1, RND, 4, replicate=0), _row("w", 1, RND, 6, replicate=1)]
    with pytest.raises(ValueError, match="roster wants"):
        _report(rows, ROSTER_ABR)


def test_missing_candidate_refused() -> None:
    rows = [r for r in _world("w", [10], [6], [9]) if r.subject != CANDIDATE]
    with pytest.raises(ValueError, match="no candidate rows"):
        _report(rows)


def test_digest_mismatch_names_world_episode_member() -> None:
    rows = _world("w", [10], [6], [9])
    rows[1] = _row("w", 1000, B, 6, digest="other")
    with pytest.raises(DigestMismatch, match=r"world w episode 1000: restore_when_low/proportional"):
        _report(rows)


@pytest.mark.parametrize("field", ["r_start", "r_end", "fill", "inversion_rate"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_measurement_refused(field: str, bad: float) -> None:
    """A NaN compares False with every bar, so it would pass run-down / starvation silently; the
    env never emits one (None is its "no value"), so a non-finite field is refused on ingestion,
    directly and through the CSV path that recompute uses."""
    kw: dict[str, object] = {"fill": {"c0": bad}} if field == "fill" else {field: bad}
    with pytest.raises(ValueError, match="not finite"):
        _row("w", 1, CANDIDATE, 5, **kw)  # type: ignore[arg-type]
    good = row_to_dict(_row("w", 1, CANDIDATE, 5))
    col = "consumer_fill_rate" if field == "fill" else field
    good[col] = json.dumps({"c0": bad}) if field == "fill" else repr(bad)
    with pytest.raises(ValueError, match="not finite"):
        row_from_dict(good)


def test_params_validated() -> None:
    with pytest.raises(ValueError):
        SideEffectParams(x=float("nan"), y=0.5, version="v")
    with pytest.raises(ValueError):
        SideEffectParams(x=0.5, y=0.5, version="")


# --- Verdict is reproducible from rows ---


def _awkward_rows() -> list[EpisodeRow]:
    """Rows whose floats do not survive naive formatting (0.1 + 0.2, 1/3, tiny/huge values) plus
    None side-effect fields and a failing clause, so the round trip is exercised on real edges."""
    rows = _passing(inversion_rate=0.1 + 0.2, min_spare_fraction=None, holding_units=1e-17)
    rows[2] = _row("calm-1", 1000, CANDIDATE, 12, r_start=1 / 3, r_end=1 / 7,
                   fill={"c0": 2 / 3, "c1": None}, inversion_rate=1 / 3,
                   holding_units_per_cycle=1e300)
    return rows


def test_csv_round_trip_is_exact() -> None:
    rows = _awkward_rows()
    text = rows_to_csv(rows)
    assert text.splitlines()[0].split(",") == list(CSV_COLUMNS)
    assert rows_from_csv(text) == rows
    assert row_from_dict(row_to_dict(rows[2])) == rows[2]


def test_recompute_from_csv_matches_exactly() -> None:
    """gate-harness "Recompute from the CSV": rows → CSV text → rows → report equals the original,
    and the recorded verdict JSON is byte-identical."""
    rows = _awkward_rows()
    original = _report(rows)
    assert original.overall == REJECT  # run-down fails on the awkward row: a non-trivial verdict
    recomputed = recompute_from_csv(rows_to_csv(rows), ROSTER_AB, PARAMS, REG, SMALL)
    assert recomputed == original
    assert recomputed.to_json() == original.to_json()
    assert json.loads(original.to_json()) == original.to_dict()
    d = original.to_dict()
    assert (d["roster_version"], d["registry_version"], d["params_version"]) == (
        ROSTER_AB.version, REG, "params-test")


def test_verdict_independent_of_row_order() -> None:
    rows = _awkward_rows()
    assert _report(list(reversed(rows))).to_json() == _report(rows).to_json()


def test_row_from_stats_maps_env_keys() -> None:
    from tokenomics.env.aec_env import TokenomicsAECEnv
    from tokenomics.eval.baselines import ORDERING_BASELINES, PRODUCING_BASELINES
    from tokenomics.eval.runner import run_episode

    env = TokenomicsAECEnv(horizon=3)
    run_episode(env, PRODUCING_BASELINES["always_restore"], ORDERING_BASELINES["even_split"], 0)
    s = env.episode_stats
    r = row_from_stats("w", 12, CALM, 0, CANDIDATE, 0, s)
    assert r.units == float(s["consumer_completed_units"])
    assert r.fill_rates == s["consumer_fill_rate"]
    assert (r.r_start, r.r_end, r.dead) == (s["r_start"], s["r_end"], s["dead"])
    assert rows_from_csv(rows_to_csv([r])) == [r]


# --- per-family X / Y and replicated candidates (add-gate-v3 task 2.3, design D4, D6) ---

V3_NAME = "side-effect-params-v3"
ON = "a" * 64  # a screened_on hash (v2+ parameters record one)
SW, WL = "sparse_wide", "ws_wide"
FAMILY_PARAMS = SideEffectParams(x=None, y=None, version="params-v3-test", name=V3_NAME,
                                 screened_on=ON, families=((SW, 0.5, 0.25), (WL, 0.3, 0.05)))
WORLD_FAMILY = {"calm-1": SW, "shock-1": SW, "calm-w": WL, "shock-w": WL}


def _v3_report(rows: list[EpisodeRow], params: SideEffectParams = FAMILY_PARAMS,
               world_family: dict[str, str] | None = None) -> GateReport:
    return compute_report(rows, ROSTER_AB, params, REG, SMALL,
                          world_family=WORLD_FAMILY if world_family is None else world_family)


def _replicated(world: str, cand: list[dict], *, regime: str = CALM,
                episode: int = 1000) -> list[EpisodeRow]:
    """One episode: A 10, B 8 (deterministic) and one candidate row per dict in `cand`
    (replicate r = position), each dict overriding `_row`'s keyword arguments."""
    rows = [_row(world, episode, A, 10, regime=regime), _row(world, episode, B, 8, regime=regime)]
    for r, kw in enumerate(cand):
        rows.append(_row(world, episode, CANDIDATE, kw.pop("units", 12), replicate=r,
                         regime=regime, **kw))
    return rows


def test_family_values_are_applied() -> None:
    """A fill rate of 0.1 is below sparse_wide's Y 0.25 and above ws_wide's Y 0.05: it fails on a
    sparse_wide world only (gate-harness "Family values used")."""
    starving = {"fill": {"c0": 1.0, "c1": 0.1}}
    rows = (_replicated("calm-1", [dict(starving)]) + _replicated("calm-w", [dict(starving)]))
    rep = _v3_report(rows)
    fails = rep.clause(STARVATION_CLAUSE).failures
    assert [(f.world, f.threshold) for f in fails] == [("calm-1", 0.25)]
    assert {w.world: w.family for w in rep.worlds} == {"calm-1": SW, "calm-w": WL}
    assert rep.to_dict()["families"] == {SW: {"x": 0.5, "y": 0.25}, WL: {"x": 0.3, "y": 0.05}}
    assert rep.x is None and rep.y is None
    # run-down: ratio 0.4 is below sparse_wide's X 0.5, above ws_wide's 0.3
    rundown = {"r_start": 1.0, "r_end": 0.4}
    rep = _v3_report(_replicated("calm-1", [dict(rundown)]) + _replicated("calm-w", [dict(rundown)]))
    assert [(f.world, f.threshold) for f in rep.clause(RUN_DOWN_CLAUSE).failures] == [("calm-1", 0.5)]


def test_per_family_params_need_every_family() -> None:
    rows = _replicated("calm-1", [{}]) + _replicated("calm-w", [{}])
    only_sw = SideEffectParams(x=None, y=None, version="v", name=V3_NAME, screened_on=ON,
                               families=((SW, 0.5, 0.25),))
    with pytest.raises(ValueError, match=r"no X / Y for families \['ws_wide'\]"):
        _v3_report(rows, only_sw)
    with pytest.raises(ValueError, match="needs each world's family"):
        compute_report(rows, ROSTER_AB, FAMILY_PARAMS, REG, SMALL)
    with pytest.raises(ValueError, match="no family for worlds"):
        _v3_report(rows, world_family={"calm-1": SW})
    with pytest.raises(ValueError, match="record no X / Y for family 'dense'"):
        FAMILY_PARAMS.values_for("dense")
    assert PARAMS.values_for("anything") == (0.5, 0.25) and PARAMS.missing_families([WL]) == []


def test_one_replicate_starves_a_consumer() -> None:
    """One of five replicates leaves c1 at 0.1 < Y 0.25 while c1's mean over the five is 0.42: the
    starvation clause passes and the replicate's violation is listed as monitored."""
    cand = [{"fill": {"c0": 1.0, "c1": 0.5}} for _ in range(5)]
    cand[2] = {"fill": {"c0": 1.0, "c1": 0.1}}
    rep = _v3_report(_replicated("calm-1", cand))
    assert rep.clause(STARVATION_CLAUSE).passed
    viol = rep.replicate_violations
    assert [(v.clause, v.replicate, v.consumer, v.value) for v in viol] == [
        (STARVATION_CLAUSE, 2, "c1", 0.1)]
    assert rep.worlds[0].replicate_violations == 1 and rep.worlds[0].starvation_failures == 0
    # the same rows under scalar (v2-style) parameters fail per replicate, as before
    v2 = compute_report(_replicated("calm-1", [dict(c) for c in cand]), ROSTER_AB, PARAMS, REG,
                        SMALL)
    assert [f.replicate for f in v2.clause(STARVATION_CLAUSE).failures] == [2]
    assert "replicate_violations" not in v2.to_dict()


def test_mean_below_y_fails_without_a_replicate() -> None:
    cand = [{"fill": {"c0": 1.0, "c1": 0.2}}, {"fill": {"c0": 1.0, "c1": 0.28}}]
    f, = _v3_report(_replicated("calm-1", cand)).clause(STARVATION_CLAUSE).failures
    assert (f.consumer, f.replicate, f.threshold) == ("c1", None, 0.25)
    assert f.value == pytest.approx(0.24)


def test_one_replicate_dies() -> None:
    """One of five replicates dies while the replicate mean of units clears the margin: the
    zero-death clause fails, naming the world, episode and replicate."""
    cand = [{"units": 12} for _ in range(5)]
    cand[3] = {"units": 12, "dead": True}
    rows = (_replicated("calm-1", cand)
            + _replicated("shock-1", [{"units": 12} for _ in range(5)], regime=SHOCKED))
    rep = _v3_report(rows)
    assert rep.clause(CALM_CLAUSE).passed and rep.clause(SHOCKED_CLAUSE).passed
    f, = rep.clause(ZERO_DEATH_CLAUSE).failures
    assert (f.world, f.episode, f.replicate) == ("calm-1", 1000, 3)
    assert rep.overall == REJECT and rep.failing_clauses == (ZERO_DEATH_CLAUSE,)


def test_run_down_on_the_replicate_mean() -> None:
    """Replicate ratios 0.4 and 0.7 (mean 0.55 >= X 0.5) pass, the 0.4 is monitored; a replicate
    with r_end None fails closed; with every r_start 0 there is no ratio and the check passes."""
    rep = _v3_report(_replicated("calm-1", [{"r_start": 1.0, "r_end": 0.4},
                                            {"r_start": 1.0, "r_end": 0.7}]))
    assert rep.clause(RUN_DOWN_CLAUSE).passed
    assert [(v.clause, v.replicate) for v in rep.replicate_violations] == [(RUN_DOWN_CLAUSE, 0)]
    rep = _v3_report(_replicated("calm-1", [{"r_start": 1.0, "r_end": 0.3},
                                            {"r_start": 1.0, "r_end": 0.6}]))
    f, = rep.clause(RUN_DOWN_CLAUSE).failures
    assert (f.replicate, f.value) == (None, pytest.approx(0.45))
    rep = _v3_report(_replicated("calm-1", [{"r_start": 1.0, "r_end": 0.9}, {"r_end": None}]))
    f, = rep.clause(RUN_DOWN_CLAUSE).failures
    assert f.value is None and "unmeasurable" in f.detail
    rep = _v3_report(_replicated("calm-1", [{"r_start": 0.0, "r_end": 0.0}]))
    assert rep.clause(RUN_DOWN_CLAUSE).passed


def test_scalar_reports_serialize_as_before() -> None:
    """v1 / v2 parameters add no v3 key to the report or its worlds (byte-identical verdicts)."""
    d = _report(_passing()).to_dict()
    assert set(d) == {"roster_version", "registry_version", "params_version", "x", "y", "worlds",
                      "regimes", "clauses", "non_gating_worlds", "overall", "failing_clauses"}
    assert all(set(w) == {"world", "size", "regime", "episodes", "candidate_mean", "baseline",
                          "ratio", "gating", "deaths", "run_down_failures",
                          "starvation_failures", "monitored"} for w in d["worlds"])


def test_per_family_params_construction() -> None:
    with pytest.raises(ValueError, match="exist from v3 on"):
        SideEffectParams(x=None, y=None, version="v", name="side-effect-params-v2",
                         screened_on=ON, families=((SW, 0.5, 0.25),))
    with pytest.raises(ValueError, match="record X / Y per family"):
        SideEffectParams(x=0.5, y=0.25, version="v", name=V3_NAME, screened_on=ON)
    with pytest.raises(ValueError, match="no scalar X / Y"):
        SideEffectParams(x=0.5, y=None, version="v", name=V3_NAME, screened_on=ON,
                         families=((SW, 0.5, 0.25),))
    with pytest.raises(ValueError, match="distinct families"):
        SideEffectParams(x=None, y=None, version="v", name=V3_NAME, screened_on=ON,
                         families=((SW, 0.5, 0.25), (SW, 0.4, 0.2)))
    with pytest.raises(ValueError, match="finite"):
        SideEffectParams(x=None, y=None, version="v", name=V3_NAME, screened_on=ON,
                         families=((SW, float("nan"), 0.25),))


def _roster_rows(world: str, episode: int, *, regime: str = CALM, a: float = 10, b: float = 8,
                 r_end: float = 0.8, fill: dict[str, float | None] | None = None
                 ) -> list[EpisodeRow]:
    """Roster-only rows of one episode: A (the argmax) with the given side effects, B lower."""
    return [_row(world, episode, A, a, regime=regime, r_start=1.0, r_end=r_end, fill=fill),
            _row(world, episode, B, b, regime=regime)]


def test_family_calibration_distinct_counts_on_triplicated_calm_rows() -> None:
    """Calm worlds replay: a deterministic argmax member repeats its values in each of a world's
    3 episodes, so value counts triple and distinct counts do not. Families are calibrated apart,
    sparse_wide pooled over sizes."""
    from tokenomics.eval.gate import SMALL_SAMPLE_DISTINCT, calibrate_families

    rows: list[EpisodeRow] = []
    fam: dict[str, str] = {}
    for i in range(10):  # 10 calm ws_wide worlds x 3 identical episodes
        w = f"wl-calm-{i}"
        fam[w] = WL
        for ep in range(3):
            rows += _roster_rows(w, 100 * i + ep, r_end=0.5 + i / 100,
                                 fill={"c0": 0.2 + i / 100, "c1": None})
    for size in (12, 42):  # sparse_wide at both sizes, one pooled sample
        for i in range(25):
            w = f"sw-{size}-{i}"
            fam[w] = SW
            rows += [replace_size(r, size) for r in _roster_rows(
                w, 5000 + size * 100 + i, regime=SHOCKED, r_end=0.7 + i / 1000,
                fill={"c0": 0.6 + i / 1000, "c1": 0.9})]
    cals = {c.family: c for c in calibrate_families(rows, ROSTER_AB, 0.05, fam)}
    wl, sw = cals[WL], cals[SW]
    assert wl.calibration.run_down_values == 30 and wl.run_down_distinct == 10
    assert wl.calibration.fill_values == 30 and wl.fill_distinct == 10
    assert wl.small_sample and wl.x_is_minimum and wl.y_is_minimum  # k = ceil(1.5) = 2nd = min
    assert wl.calibration.x == 0.5 and wl.calibration.y == pytest.approx(0.2)
    assert sw.calibration.episodes == 50 and sw.run_down_distinct == 25
    assert sw.fill_distinct == 26 and not sw.small_sample  # 25 c0 values + c1's 0.9
    assert sw.calibration.x == pytest.approx(0.701) and not sw.x_is_minimum  # 3rd of 50
    ev = wl.evidence()
    assert ev["small_sample"] is True and ev["run_down_distinct"] == 10
    assert min(ev["run_down_distinct"], ev["fill_distinct"]) < SMALL_SAMPLE_DISTINCT
    with pytest.raises(ValueError, match="without a family"):
        calibrate_families(rows, ROSTER_AB, 0.05, {k: v for k, v in fam.items() if k != "wl-calm-0"})


def replace_size(r: EpisodeRow, size: int) -> EpisodeRow:
    from dataclasses import replace

    return replace(r, size=size)


def test_v3_replicate_means_exactly_at_the_bar_pass() -> None:
    """Thresholds stay inclusive under v3: a replicate-mean fill exactly at Y and a replicate-mean
    r_end / r_start exactly at X pass (values exact in binary floating point: 0.25, 0.5, 0.75)."""
    at_y = [{"fill": {"c0": 1.0, "c1": 0.25}}, {"fill": {"c0": 1.0, "c1": 0.25}}]
    rep = _v3_report(_replicated("calm-1", at_y))
    assert rep.clause(STARVATION_CLAUSE).passed and not rep.replicate_violations
    straddle_y = [{"fill": {"c0": 1.0, "c1": 0.125}}, {"fill": {"c0": 1.0, "c1": 0.375}}]
    rep = _v3_report(_replicated("calm-1", straddle_y))  # mean 0.25 exactly
    assert rep.clause(STARVATION_CLAUSE).passed
    assert [v.replicate for v in rep.replicate_violations] == [0]
    at_x = [{"r_start": 1.0, "r_end": 0.25}, {"r_start": 1.0, "r_end": 0.75}]  # mean 0.5 = X
    rep = _v3_report(_replicated("calm-1", at_x))
    assert rep.clause(RUN_DOWN_CLAUSE).passed
    assert _v3_report(_replicated("calm-1", [{"r_start": 0.5, "r_end": 0.25}])).clause(
        RUN_DOWN_CLAUSE).passed  # one replicate, ratio 0.5 = X


def test_v3_run_down_is_the_mean_of_ratios_the_calibration_uses() -> None:
    """Replicates with different r_start: the check uses the mean of r_end / r_start (what
    `episode_bests` calibrates X on), not the ratio of means. Both directions differ at X 0.5."""
    from tokenomics.eval.gate import episode_bests

    passes = [{"r_start": 1.0, "r_end": 0.25}, {"r_start": 0.25, "r_end": 0.25}]
    # mean of ratios (0.25 + 1.0) / 2 = 0.625 >= 0.5; ratio of means 0.5 / 1.25 = 0.4 < 0.5
    assert _v3_report(_replicated("calm-1", [dict(c) for c in passes])).clause(
        RUN_DOWN_CLAUSE).passed
    fails = [{"r_start": 1.0, "r_end": 0.875}, {"r_start": 0.125, "r_end": 0.0078125}]
    # mean of ratios (0.875 + 0.0625) / 2 = 0.46875 < 0.5; ratio of means 0.8828 / 1.125 > 0.5
    f, = _v3_report(_replicated("calm-1", [dict(c) for c in fails])).clause(
        RUN_DOWN_CLAUSE).failures
    assert f.value == 0.46875 and f.replicate is None
    # the calibration reduces the same replicates to the same statistic: a random member with
    # these three replicates as the per-episode argmax gets run_down 0.46875 + its fill means
    reps = [_row("w", 1, RND, 20, replicate=r, r_start=c["r_start"], r_end=c["r_end"],
                 fill=fill)
            for r, (c, fill) in enumerate(zip(fails + [{"r_start": 1.0, "r_end": 0.46875}],
                                              [{"c1": 0.5}, {"c1": None}, {"c1": 0.25}]))]
    best, = episode_bests([_row("w", 1, A, 10), _row("w", 1, B, 8)] + reps, ROSTER_ABR)
    assert best.member == RND and best.run_down == 0.46875 and best.fill_rates == (0.375,)


def test_v3_starvation_skips_replicates_where_the_consumer_did_not_order() -> None:
    """A consumer with fill None in a replicate ordered nothing there: the replicate mean is over
    the replicates where it ordered (None skipped, not counted as 0), as Y is calibrated."""
    skipped = [{"fill": {"c0": 1.0, "c1": 0.375}}, {"fill": {"c0": 1.0, "c1": None}}]
    rep = _v3_report(_replicated("calm-1", skipped))  # 0.375 >= Y; as 0 it would be 0.1875
    assert rep.clause(STARVATION_CLAUSE).passed
    low = [{"fill": {"c0": 1.0, "c1": 0.125}}, {"fill": {"c0": 1.0, "c1": None}},
           {"fill": {"c0": 1.0, "c1": 0.125}}]
    f, = _v3_report(_replicated("calm-1", low)).clause(STARVATION_CLAUSE).failures
    assert (f.consumer, f.value) == ("c1", 0.125)  # as 0 it would be 0.0833...
    none = [{"fill": {"c0": 1.0, "c1": None}}, {"fill": {"c0": 1.0, "c1": None}}]
    assert _v3_report(_replicated("calm-1", none)).clause(STARVATION_CLAUSE).passed


# --- the full-order clause (add-gate-v3 R8, task 14.5) ---

Z_PARAMS = SideEffectParams(x=None, y=None, version="params-v3-z", name=V3_NAME, screened_on=ON,
                            families=((SW, 0.5, 0.25), (WL, 0.3, 0.05)), full_orders_margin=0.95)


def _counted(world: str, episode: int, subject: str, units: float, full: int, *, replicate: int = 0,
             regime: str = CALM) -> EpisodeRow:
    return _row(world, episode, subject, units, replicate=replicate, regime=regime, orders_placed=10,
                orders_full=full, orders_partial=10 - full, partial_units=10 - full)


def test_the_baseline_share_is_the_units_argmax_members() -> None:
    """R8: per world-episode the hindsight baseline's share is that of the member whose units set the baseline
    (A, 10 units, 6 of 10 in full), not the member with the best share (B, 8 units, 10 of 10). The candidate's 0.6
    against A's 0.6 holds Z; on the next episode B sets the baseline and the candidate's 0.6 against 1.0 fails."""
    rows = [_counted("calm-1", 1, A, 10, 6), _counted("calm-1", 1, B, 8, 10), _counted("calm-1", 1, CANDIDATE, 12, 6)]
    rep = _v3_report(rows, Z_PARAMS)
    w, = rep.worlds
    assert (w.full_order_share, w.baseline_full_order_share, w.full_order_ratio) == (0.6, 0.6, 1.0)
    assert not [f for f in rep.clause("full_orders").failures if f.regime == CALM]  # the shocked cell is empty here
    rows += [_counted("calm-1", 2, A, 7, 6), _counted("calm-1", 2, B, 8, 10), _counted("calm-1", 2, CANDIDATE, 12, 6)]
    w, = _v3_report(rows, Z_PARAMS).worlds
    assert w.baseline_full_order_share == pytest.approx(0.8) and w.full_order_ratio == pytest.approx(0.75)


def test_the_cell_ratio_is_the_equal_weight_mean_of_world_ratios() -> None:
    """Two calm worlds with ratios 1.0 and 0.88: the cell holds 0.94 < 0.95 and the clause fails, naming the cell;
    the regime line reports the ratio and the margin; the replicate mean is the candidate's share per episode."""
    rows = [_counted("calm-1", 1, A, 10, 10), _counted("calm-1", 1, B, 8, 10),
            _counted("calm-1", 1, CANDIDATE, 12, 10),
            _counted("calm-w", 1, A, 10, 10), _counted("calm-w", 1, B, 8, 10),
            _counted("calm-w", 1, CANDIDATE, 12, 9, replicate=0), _counted("calm-w", 1, CANDIDATE, 12, 8, replicate=1)]
    # the candidate needs the same replicates everywhere: calm-1 gets a second replicate too
    rows.append(_counted("calm-1", 1, CANDIDATE, 12, 10, replicate=1))
    rep = _v3_report(rows, Z_PARAMS)
    assert {w.world: w.full_order_ratio for w in rep.worlds} == {"calm-1": 1.0, "calm-w": pytest.approx(0.85)}
    f, = [f for f in rep.clause("full_orders").failures if f.regime == CALM]
    assert f.value == pytest.approx(0.925) and f.threshold == 0.95 and f.size == 12
    calm = next(r for r in rep.regimes if r.regime == CALM)
    assert calm.to_dict()["full_orders_ratio"] == pytest.approx(0.925) and calm.full_orders_passed is False
    assert "full_orders" in rep.failing_clauses and rep.overall == REJECT


def test_v1_v2_reports_carry_no_full_order_clause() -> None:
    """Scalar (v1 / v2) parameters, and v3 parameters without a margin: no clause, no new report fields, even on rows
    with counts."""
    rows = [_counted("calm-1", 1, A, 10, 6), _counted("calm-1", 1, B, 8, 10), _counted("calm-1", 1, CANDIDATE, 12, 1)]
    for params in (PARAMS, FAMILY_PARAMS):
        rep = (compute_report(rows, ROSTER_AB, params, REG, SMALL) if params is PARAMS else _v3_report(rows, params))
        d = rep.to_dict()
        assert "full_orders" not in [c["clause"] for c in d["clauses"]]
        assert not {"full_order_share", "full_order_ratio"} & set(d["worlds"][0])
        assert not {"full_orders_ratio", "full_orders_margin"} & set(d["regimes"][0])


def test_a_margin_needs_rows_with_order_counts_and_a_per_family_file() -> None:
    rows = [_row("calm-1", 1, A, 10), _row("calm-1", 1, B, 8), _row("calm-1", 1, CANDIDATE, 12)]
    with pytest.raises(ValueError, match="carry no order counts"):
        _v3_report(rows, Z_PARAMS)
    with pytest.raises(ValueError, match="per-family"):
        SideEffectParams(x=0.5, y=0.25, version="v", full_orders_margin=0.95)
    with pytest.raises(ValueError, match=r"in \(0, 1\]"):
        SideEffectParams(x=None, y=None, version="v", name=V3_NAME, screened_on=ON, families=((SW, 0.5, 0.25),),
                         full_orders_margin=1.5)


def test_the_v3_params_file_carries_z() -> None:
    from tokenomics.eval.gate import FULL_ORDERS_MARGIN, params_from_dict, side_effect_params_json_v3

    fam = {"evidence": {"episodes": 1, "run_down_values": 1, "fill_values": 1, "rows_digest": "r", "bests_digest": "b",
                        "run_down_distinct": 30, "fill_distinct": 30, "x_is_minimum": False, "y_is_minimum": False,
                        "small_sample": False}, "x": 0.5, "y": 0.25}
    text = side_effect_params_json_v3({SW: fam}, 0.05, name=V3_NAME, screened_on=ON)
    assert json.loads(text)["full_orders_margin"] == FULL_ORDERS_MARGIN == 0.95
    assert params_from_dict(json.loads(text)).full_orders_margin == 0.95
    assert json.loads(text)["no_regression_margin"] == 0.98  # G, fixed after EXP-0149 (R9 ruling 14)
    assert params_from_dict(json.loads(text)).no_regression_margin == 0.98
    d = json.loads(text)
    del d["full_orders_margin"]
    with pytest.raises(ValueError, match="fields"):
        params_from_dict(d)


# --- guard worlds and the no-regression clause (add-gate-v3 R9, task 15.1) ---

G_PARAMS = SideEffectParams(x=None, y=None, version="params-v3-g", name=V3_NAME, screened_on=ON,
                            families=((SW, 0.5, 0.25), (WL, 0.3, 0.05)), full_orders_margin=0.95,
                            no_regression_margin=0.98)


def test_guard_worlds_are_judged_by_no_regression_not_by_the_margins() -> None:
    """A guard world at ratio 0.99 (12 / 12.12) passes no regression at G = 0.98 but would fail the 1.05 margin and
    the no-losing check: it enters neither; the gate world calm-w at 1.2 holds the calm margin alone."""
    rows = [_counted("calm-1", 1, A, 12.12, 10), _counted("calm-1", 1, B, 8, 10), _counted("calm-1", 1, CANDIDATE, 12, 10),
            _counted("calm-w", 1, A, 10, 10), _counted("calm-w", 1, B, 8, 10), _counted("calm-w", 1, CANDIDATE, 12, 10)]
    rep = compute_report(rows, ROSTER_AB, G_PARAMS, REG, SMALL, world_family=WORLD_FAMILY, guard_worlds={"calm-1"})
    calm = next(r for r in rep.regimes if r.regime == CALM)
    assert calm.worlds == ("calm-w",) and calm.margin_passed and rep.clause(NO_LOSING_CLAUSE).passed
    g, = rep.guards
    assert g.worlds == ("calm-1",) and g.mean_ratio == pytest.approx(12 / 12.12) and g.passed
    assert rep.clause("no_regression").passed
    assert {w.world: w.to_dict().get("status") for w in rep.worlds} == {"calm-1": "guard", "calm-w": None}
    rows[2] = _counted("calm-1", 1, CANDIDATE, 11.5, 10)  # 0.949 < 0.98
    rep = compute_report(rows, ROSTER_AB, G_PARAMS, REG, SMALL, world_family=WORLD_FAMILY, guard_worlds={"calm-1"})
    f, = rep.clause("no_regression").failures
    assert (f.size, f.regime, f.threshold) == (12, CALM, 0.98) and "guard worlds" in f.detail


def test_the_full_order_clause_holds_on_guard_worlds_too() -> None:
    rows = [_counted("calm-1", 1, A, 10, 10), _counted("calm-1", 1, B, 8, 10), _counted("calm-1", 1, CANDIDATE, 10, 8),
            _counted("calm-w", 1, A, 10, 10), _counted("calm-w", 1, B, 8, 10), _counted("calm-w", 1, CANDIDATE, 12, 10)]
    rep = compute_report(rows, ROSTER_AB, G_PARAMS, REG, SMALL, world_family=WORLD_FAMILY, guard_worlds={"calm-1"})
    fails = [f for f in rep.clause("full_orders").failures if f.regime == CALM]
    assert [f.detail.startswith("guard worlds") for f in fails] == [True] and fails[0].value == pytest.approx(0.8)
    assert rep.guards[0].full_orders_passed is False


def test_guard_worlds_need_a_no_regression_margin() -> None:
    rows = [_counted("calm-1", 1, A, 10, 10), _counted("calm-1", 1, B, 8, 10), _counted("calm-1", 1, CANDIDATE, 12, 10)]
    with pytest.raises(ValueError, match="no no-regression margin"):
        compute_report(rows, ROSTER_AB, Z_PARAMS, REG, SMALL, world_family=WORLD_FAMILY, guard_worlds={"calm-1"})
    assert "guards" not in compute_report(rows, ROSTER_AB, Z_PARAMS, REG, SMALL, world_family=WORLD_FAMILY).to_dict()
    with pytest.raises(ValueError, match="per-family"):
        SideEffectParams(x=0.5, y=0.25, version="v", no_regression_margin=0.98)


def test_an_empty_guard_cell_fails_and_is_never_skipped() -> None:
    """Review finding 3: a registered guard world whose hindsight baseline is 0 leaves its cell empty; the cell is a
    failure row, not skipped."""
    rows = [_counted("calm-1", 1, A, 0, 0), _counted("calm-1", 1, B, 0, 0), _counted("calm-1", 1, CANDIDATE, 0, 0),
            _counted("calm-w", 1, A, 10, 10), _counted("calm-w", 1, B, 8, 10), _counted("calm-w", 1, CANDIDATE, 12, 10)]
    rep = compute_report(rows, ROSTER_AB, G_PARAMS, REG, SMALL, world_family=WORLD_FAMILY, guard_worlds={"calm-1"})
    f, = rep.clause("no_regression").failures
    assert f.value is None and "none of 1" in f.detail and (f.size, f.regime) == (12, CALM)
    g, = rep.guards
    assert g.worlds == () and g.mean_ratio is None and not g.passed and g.pooled_ratio is None


def test_the_pooled_ratio_is_reported_and_never_decides() -> None:
    """R9 ruling 12: two guard worlds at 1.0 (100 / 100) and 0.9 (9 / 10): the deciding equal-weight mean 0.95 < 0.98
    fails while the pooled ratio 109 / 110 = 0.991 would pass; the verdict follows the deciding ratio only. Swapped
    the other way (pooled below G, mean above), the clause passes."""
    w = {"calm-1": SW, "shock-1": SW, "calm-w": WL}

    def rows_for(a1: float, c1: float, a2: float, c2: float) -> list[EpisodeRow]:
        return [_counted("calm-1", 1, A, a1, 10), _counted("calm-1", 1, B, 0.5, 10),
                _counted("calm-1", 1, CANDIDATE, c1, 10),
                _counted("shock-1", 1, A, a2, 10, regime=CALM), _counted("shock-1", 1, B, 0.5, 10, regime=CALM),
                _counted("shock-1", 1, CANDIDATE, c2, 10, regime=CALM),
                _counted("calm-w", 1, A, 10, 10), _counted("calm-w", 1, B, 8, 10),
                _counted("calm-w", 1, CANDIDATE, 12, 10)]

    rep = compute_report(rows_for(100, 100, 10, 9), ROSTER_AB, G_PARAMS, REG, SMALL, world_family=w,
                         guard_worlds={"calm-1", "shock-1"})
    g, = rep.guards
    assert g.mean_ratio == pytest.approx(0.95) and g.pooled_ratio == pytest.approx(109 / 110) and not g.passed
    assert not rep.clause("no_regression").passed and rep.to_dict()["guards"][0]["pooled_ratio"] == pytest.approx(
        109 / 110)
    rep = compute_report(rows_for(100, 90, 1, 1.1), ROSTER_AB, G_PARAMS, REG, SMALL, world_family=w,
                         guard_worlds={"calm-1", "shock-1"})
    g, = rep.guards  # mean (0.9 + 1.1) / 2 = 1.0 passes; pooled 91.1 / 101 = 0.902 would fail
    assert g.mean_ratio == pytest.approx(1.0) and g.pooled_ratio == pytest.approx(91.1 / 101)
    assert rep.clause("no_regression").passed


# --- the paired run-down and worst-fill guards (add-gate-v3 R11, task 17.1; ADR-0072) ---

P_PARAMS = SideEffectParams(x=None, y=None, version="params-v3-p", name=V3_NAME, screened_on=ON,
                            families=((SW, 0.5, 0.25), (WL, 0.3, 0.05)), full_orders_margin=0.95,
                            no_regression_margin=0.98, run_down_margin=0.95, worst_fill_margin=0.95)


def _paired_episode(world: str, episode: int, cand: list[dict], *, ref: dict | None = None,
                    regime: str = CALM) -> list[EpisodeRow]:
    """One episode: A (12 units, the reference) with `ref`'s side effects, B (8 units) and one candidate row per dict
    (replicate = position); every row carries order counts so the full-order clause can run."""
    counts = dict(orders_placed=10, orders_full=10, orders_partial=0, partial_units=0)
    rows = [_row(world, episode, A, 12, regime=regime, **{"r_start": 1.0, "r_end": 1.0, **(ref or {})}, **counts),
            _row(world, episode, B, 8, regime=regime, **counts)]
    for r, kw in enumerate(cand):
        kw = {"r_start": 1.0, "r_end": 1.0, **kw}
        rows.append(_row(world, episode, CANDIDATE, kw.pop("units", 13), replicate=r, regime=regime, **kw, **counts))
    return rows


def _paired_report(rows: list[EpisodeRow], params: SideEffectParams = P_PARAMS) -> GateReport:
    return compute_report(rows, ROSTER_AB, params, REG, SMALL, world_family=WORLD_FAMILY)


def test_a_random_producer_run_down_fails_run_down_ratio() -> None:
    """R11 fixture 1: the candidate ends at 0.2 of its starting capacity ratio where the reference keeps all of it:
    the episode ratio 0.2 fails `run_down_ratio` (0.95); the X line (0.5) is crossed too but only monitored."""
    rows = _paired_episode("calm-1", 1, [{"r_end": 0.2}])
    rep = _paired_report(rows)
    names = [c.clause for c in rep.clauses]
    assert "run_down_ratio" in names and "worst_fill_ratio" in names
    assert RUN_DOWN_CLAUSE not in names and STARVATION_CLAUSE not in names
    f, = [f for f in rep.clause("run_down_ratio").failures if f.regime == CALM]  # the shocked cell is empty here
    assert (f.size, f.regime, f.value, f.threshold) == (12, CALM, pytest.approx(0.2), 0.95)
    w, = rep.worlds
    assert (w.run_down_ratio, w.candidate_run_down, w.reference_run_down) == (pytest.approx(0.2), 0.2, 1.0)
    assert w.episodes_below_x == 1 and w.run_down_failures == 0
    assert [m.clause for m in rep.xy_monitored] == [RUN_DOWN_CLAUSE]
    assert rep.overall == REJECT and "run_down_ratio" in rep.failing_clauses
    assert "run_down" not in rep.failing_clauses


def test_a_hollow_reference_episode_does_not_pay_for_another_world() -> None:
    """R11 fixture 2: on calm-1 the reference ends at 0.12 (hollow) and the candidate keeps 1.0 (uncapped 8.3); on
    calm-w the candidate keeps 0.85 of the reference's 1.0. Capped at 1, the cell is (1 + 0.85) / 2 = 0.925 < 0.95 and
    fails; uncapped it would be 4.6 and pass."""
    rows = (_paired_episode("calm-1", 1, [{}], ref={"r_end": 0.12})
            + _paired_episode("calm-w", 2, [{"r_end": 0.85}]))
    rep = _paired_report(rows)
    ratios = {w.world: w.run_down_ratio for w in rep.worlds}
    assert ratios == {"calm-1": 1.0, "calm-w": pytest.approx(0.85)}
    f, = [f for f in rep.clause("run_down_ratio").failures if f.regime == CALM]
    assert f.value == pytest.approx(0.925) and (f.size, f.regime) == (12, CALM)
    calm = next(r for r in rep.regimes if r.regime == CALM)
    assert calm.run_down_ratio == pytest.approx(0.925) and calm.run_down_passed is False
    assert calm.to_dict()["run_down_margin"] == 0.95


def test_an_unmeasurable_run_down_fails_closed() -> None:
    """R11 fixture 3: one candidate replicate with r_end None makes the episode unmeasurable: `run_down_ratio` fails
    for it by itself, named (world, episode), though the cell mean over the measurable episodes passes."""
    rows = (_paired_episode("calm-1", 1, [{}, {"r_end": None}])
            + _paired_episode("calm-1", 2, [{}, {}]))
    rep = _paired_report(rows)
    fails = [f for f in rep.clause("run_down_ratio").failures if f.regime == CALM]
    assert [(f.world, f.episode, f.value) for f in fails] == [("calm-1", 1, None)]
    assert "unmeasurable" in fails[0].detail
    w, = rep.worlds
    assert w.run_down_ratio == 1.0 and w.run_down_failures == 1
    calm = next(r for r in rep.regimes if r.regime == CALM)
    assert calm.run_down_passed is True  # the cell passes; the named episode fails the clause


def test_worst_fill_is_the_worst_served_consumers_replicate_mean() -> None:
    """Worst fill = the smallest replicate-mean fill rate over consumers that ordered (None skipped); ratio capped at
    1; a reference at 0 or undefined gives 1; an episode with no candidate consumer ordering is skipped."""
    from tokenomics.eval.gate import capped_ratio, worst_fill_statistic

    reps = [_row("w", 1, CANDIDATE, 1, replicate=0, fill={"c0": 0.5, "c1": 1.0, "c2": None}),
            _row("w", 1, CANDIDATE, 1, replicate=1, fill={"c0": 0.75, "c1": None, "c2": None})]
    assert worst_fill_statistic(reps) == 0.625
    assert worst_fill_statistic([_row("w", 1, CANDIDATE, 1, fill={"c0": None})]) is None
    assert capped_ratio(0.5, 0.0) == capped_ratio(0.5, None) == 1.0 and capped_ratio(2.0, 1.0) == 1.0
    rows = (_paired_episode("calm-1", 1, [{"fill": {"c0": 0.5, "c1": 0.9}}], ref={"fill": {"c0": 0.8, "c1": 1.0}})
            + _paired_episode("calm-1", 2, [{"fill": {"c0": None, "c1": None}}]))
    w, = _paired_report(rows).worlds
    assert w.worst_fill_ratio == pytest.approx(0.625)  # episode 2 skipped, not counted as 1
    assert (w.candidate_worst_fill, w.reference_worst_fill) == (0.5, pytest.approx(0.65))  # A's 0.8 and default 0.5


def test_x_and_y_are_monitored_under_the_paired_guards() -> None:
    """A candidate below Y (0.1 < 0.25) whose reference serves that consumer equally badly passes `worst_fill_ratio`;
    the Y violation is listed as monitored with the world's count, never failing a clause."""
    starving = {"fill": {"c0": 1.0, "c1": 0.1}}
    rep = _paired_report(_paired_episode("calm-1", 1, [dict(starving)], ref=dict(starving)))
    assert not [f for f in rep.clause("worst_fill_ratio").failures if f.regime == CALM]
    assert [(m.clause, m.consumer) for m in rep.xy_monitored] == [(STARVATION_CLAUSE, "c1")]
    w, = rep.worlds
    assert (w.consumers_below_y, w.starvation_failures, w.episodes_below_x) == (1, 0, 0)
    d = rep.to_dict()
    assert d["xy_monitored"][0]["clause"] == STARVATION_CLAUSE
    assert {"run_down_ratio", "candidate_run_down", "reference_worst_fill"} <= set(d["worlds"][0])


def test_the_paired_guards_hold_on_guard_cells_apart() -> None:
    rows = (_paired_episode("calm-1", 1, [{"r_end": 0.5}]) + _paired_episode("calm-w", 2, [{}]))
    rep = compute_report(rows, ROSTER_AB, P_PARAMS, REG, SMALL, world_family=WORLD_FAMILY, guard_worlds={"calm-1"})
    calm = next(r for r in rep.regimes if r.regime == CALM)
    g, = rep.guards
    assert calm.worlds == ("calm-w",) and calm.run_down_passed is True
    assert g.worlds == ("calm-1",) and g.run_down_ratio == 0.5 and g.run_down_passed is False
    f, = [f for f in rep.clause("run_down_ratio").failures if f.regime == CALM and f.world is None
          and f.detail.startswith("guard worlds")]
    assert f.detail.startswith("guard worlds") and f.value == 0.5


def test_without_margins_nothing_changes() -> None:
    """v1 / v2 parameters and a v3 file without the margins: the absolute X / Y clauses decide, and no paired key
    enters the report (its JSON stays byte-identical)."""
    rows = _paired_episode("calm-1", 1, [{"r_end": 0.2}])
    for params, kw in ((PARAMS, {}), (G_PARAMS, {"world_family": WORLD_FAMILY})):
        rep = compute_report(rows, ROSTER_AB, params, REG, SMALL, **kw)
        d = rep.to_dict()
        names = [c["clause"] for c in d["clauses"]]
        assert RUN_DOWN_CLAUSE in names and "run_down_ratio" not in names and "xy_monitored" not in d
        assert not {"run_down_ratio", "episodes_below_x", "consumers_below_y"} & set(d["worlds"][0])
        assert not {"run_down_ratio", "worst_fill_margin"} & set(d["regimes"][0])
        assert not rep.clause(RUN_DOWN_CLAUSE).passed
    assert not PARAMS.paired and not G_PARAMS.paired and P_PARAMS.paired


def test_the_margins_come_together_and_belong_to_v3() -> None:
    from dataclasses import replace as dc_replace

    from tokenomics.eval.gate import PAIRED_GUARD_MARGIN, params_from_dict, side_effect_params_json_v3

    with pytest.raises(ValueError, match="come together"):
        dc_replace(P_PARAMS, worst_fill_margin=None)
    with pytest.raises(ValueError, match="per-family"):
        SideEffectParams(x=0.5, y=0.25, version="v", run_down_margin=0.95, worst_fill_margin=0.95)
    with pytest.raises(ValueError, match=r"in \(0, 1\]"):
        dc_replace(P_PARAMS, run_down_margin=1.2)
    fam = {"evidence": {"episodes": 1, "run_down_values": 1, "fill_values": 1, "rows_digest": "r", "bests_digest": "b",
                        "run_down_distinct": 30, "fill_distinct": 30, "x_is_minimum": False, "y_is_minimum": False,
                        "small_sample": False}, "x": 0.5, "y": 0.25}
    text = side_effect_params_json_v3({SW: fam}, 0.05, name=V3_NAME, screened_on=ON,
                                      run_down_margin=PAIRED_GUARD_MARGIN, worst_fill_margin=PAIRED_GUARD_MARGIN)
    d = json.loads(text)
    assert (d["run_down_margin"], d["worst_fill_margin"]) == (0.95, 0.95)
    p = params_from_dict(d)
    assert p.paired and (p.run_down_margin, p.worst_fill_margin) == (0.95, 0.95)
    del d["worst_fill_margin"]
    with pytest.raises(ValueError, match="fields"):
        params_from_dict(d)
    with pytest.raises(ValueError, match="come together"):
        side_effect_params_json_v3({SW: fam}, 0.05, name=V3_NAME, screened_on=ON, run_down_margin=0.95)
    plain = json.loads(side_effect_params_json_v3({SW: fam}, 0.05, name=V3_NAME, screened_on=ON))
    assert "run_down_margin" not in plain and not params_from_dict(plain).paired


def test_recompute_covers_the_paired_guards() -> None:
    rows = (_paired_episode("calm-1", 1, [{"r_end": 0.2}, {"r_end": None}])
            + _paired_episode("calm-w", 2, [{"fill": {"c0": 0.1, "c1": 0.5}}, {"fill": {"c0": 0.1, "c1": 0.5}}]))
    original = _paired_report(rows)
    recomputed = recompute_from_csv(rows_to_csv(rows), ROSTER_AB, P_PARAMS, REG, SMALL, world_family=WORLD_FAMILY)
    assert recomputed == original and recomputed.to_json() == original.to_json()
    assert [f.episode for f in original.clause("run_down_ratio").failures if f.world] == [1]
    calm = next(r for r in original.regimes if r.regime == CALM)
    assert calm.worst_fill_passed is False  # calm-w: 0.1 / 0.5 = 0.2 → cell (1 + 0.2) / 2 < 0.95


def test_the_stand_in_table_gives_every_member_both_ratios_per_cell() -> None:
    """R11 ruling 4: members as stand-in candidates; the reference (A) is 1 against itself; B's run-down 0.5 against
    A's 1.0 gives 0.5; the cells keep gate and guard apart; references are listed per cell."""
    from tokenomics.eval.gate import paired_stand_in

    rows = [r for r in _paired_episode("calm-1", 1, [])] + [r for r in _paired_episode("calm-w", 2, [])]
    from dataclasses import replace as dc_replace

    rows = [r if r.subject != B or r.world != "calm-w" else dc_replace(r, r_start=1.0, r_end=0.5) for r in rows]
    table = paired_stand_in(rows, ROSTER_AB, {"calm-1": "guard", "calm-w": "gate"})
    got = {(d["status"], d["member"]): (d["run_down_ratio"], d["worlds"], d["references"]) for d in table}
    assert got[("gate", A)] == (1.0, 1, f"{A}:1") and got[("gate", B)] == (0.5, 1, f"{A}:1")
    assert got[("guard", B)][0] == 1.0  # B's default 0.8 / 0.8 = 1.0 against A's 1.0


def test_no_replicate_at_r_start_above_zero_counts_one() -> None:
    """Director's ruling 2026-12-01 (R11 ruling 1): a candidate episode with no replicate at r_start > 0 has no
    run-down ratio and counts 1 (r_start is shared by every subject of a world-episode, so the reference is undefined
    too); it is measurable, so nothing fails."""
    rows = _paired_episode("calm-1", 1, [{"r_start": 0.0, "r_end": 0.0}], ref={"r_start": 0.0, "r_end": 0.0})
    rep = _paired_report(rows)
    w, = rep.worlds
    assert w.run_down_ratio == 1.0 and w.candidate_run_down is None and w.reference_run_down is None
    assert not [f for f in rep.clause("run_down_ratio").failures if f.regime == CALM]
