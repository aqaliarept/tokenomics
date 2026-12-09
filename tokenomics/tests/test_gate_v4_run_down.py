"""The run-down measure (add-gate-v4 D5, task 1.2; ADR-0077): a v4 parameter file with `run_down_measure =
working_capacity` reads the paired run-down guard on the working capacity at the end (the producers' summed current
capacity) against the hindsight-baseline member's, the 20-cycle projection reported beside it; a file without the field
decides as v3 (EXP-0157's recompute MATCH is `test_gate_v4_exp0157`). A v4 job's row carries both cells, a v3 job's
row neither."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tokenomics.eval import gate as G
from tokenomics.eval import gate_cli as g
from tokenomics.eval import registry as R
from tokenomics.eval.roster import Roster, RosterMember

ONE = Roster(name="t-roster", replicates=1, members=(
    RosterMember("entity_planner_buyahead_k5_rf5_ex", "makeable_split", "joint_stack", False),))
MEMBER = ONE.member_ids[0]
SCREENED = "0" * 64


def _params(measure: str | None) -> G.SideEffectParams:
    return G.SideEffectParams(x=None, y=None, version="t", name="side-effect-params-v4", screened_on=SCREENED,
                              families=(("ws_loaded", 0.5, 0.5),), run_down_margin=0.95, worst_fill_margin=0.95,
                              run_down_measure=measure)


def _row(world: str, regime: str, subject: str, units: float, r_end: float, working: int | None,
         projected: int | None) -> G.EpisodeRow:
    return G.EpisodeRow(world=world, size=12, regime=regime, episode=0, subject=subject, replicate=0, units=units,
                        dead=False, demand_digest="d", r_start=1.0, r_end=r_end, consumer_fill_rate={"c0": 0.9},
                        working_end=working, working_projected=projected)


def _pair(working: bool = True) -> list[G.EpisodeRow]:
    """The user's case (2026-12-07): the candidate upgrades, so current over max falls (0.72 against the member's
    0.80) while its working capacity at the end is 22% above the member's."""
    out = []
    for world, regime in (("w-calm", "calm"), ("w-shocked", "shocked")):
        out += [_row(world, regime, G.CANDIDATE, 110.0, 0.72, 1220 if working else None, 900 if working else None),
                _row(world, regime, MEMBER, 100.0, 0.80, 1000 if working else None, 1000 if working else None)]
    return out


def _report(rows: list[G.EpisodeRow], measure: str | None) -> G.GateReport:
    return G.compute_report(rows, ONE, _params(measure), "t-registry", gate_sizes=(12,),
                            world_family={"w-calm": "ws_loaded", "w-shocked": "ws_loaded"})


def test_working_capacity_passes_where_current_over_max_fails() -> None:
    old, new = _report(_pair(), None), _report(_pair(), G.WORKING_CAPACITY)
    assert not old.clause(G.RUN_DOWN_RATIO_CLAUSE).passed  # 0.72 / 0.80 = 0.90 < 0.95
    assert new.clause(G.RUN_DOWN_RATIO_CLAUSE).passed  # min(1, 1220 / 1000) = 1
    w = next(x for x in new.worlds if x.world == "w-calm")
    assert (w.run_down_ratio, w.candidate_run_down, w.reference_run_down) == (1.0, 1220.0, 1000.0)
    assert (w.candidate_projected, w.reference_projected, w.projected_ratio) == (900.0, 1000.0, 0.9)  # reported
    cell = new.regimes[0].to_dict()
    assert cell["run_down_measure"] == G.WORKING_CAPACITY and cell["projected_ratio"] == 0.9
    assert "run_down_measure" not in old.regimes[0].to_dict()
    assert "projected_ratio" not in next(x for x in old.worlds if x.world == "w-calm").to_dict()


def test_working_capacity_below_the_reference_fails() -> None:
    rows = [replace(r, working_end=900) if r.subject == G.CANDIDATE else r for r in _pair()]
    rep = _report(rows, G.WORKING_CAPACITY)
    assert not rep.clause(G.RUN_DOWN_RATIO_CLAUSE).passed  # 900 / 1000 = 0.90


def test_rows_without_working_capacity_are_refused_under_the_measure() -> None:
    with pytest.raises(ValueError, match="carry no working capacity"):
        _report(_pair(working=False), G.WORKING_CAPACITY)
    assert _report(_pair(working=False), None).clause(G.RUN_DOWN_RATIO_CLAUSE).passed is False  # v3 reads r


def test_the_measure_needs_the_paired_guards_and_a_known_name() -> None:
    with pytest.raises(ValueError, match="paired guards"):
        G.SideEffectParams(x=None, y=None, version="t", name="side-effect-params-v4", screened_on=SCREENED,
                           families=(("ws_loaded", 0.5, 0.5),), run_down_measure=G.WORKING_CAPACITY)
    with pytest.raises(ValueError, match="none of"):
        _params("current_over_max")


def test_parameter_files_carry_the_measure_and_v3_is_unchanged() -> None:
    path = R.REGISTRY_V3.parent / "side_effect_params_v3.json"
    v3 = G.load_side_effect_params(path)
    assert v3.run_down_measure is None and v3.paired
    d = json.loads(path.read_text())
    d.pop("content_hash")
    d[G.RUN_DOWN_MEASURE_FIELD] = G.WORKING_CAPACITY
    d["content_hash"] = G.content_hash(d)
    assert G.params_from_dict(d).run_down_measure == G.WORKING_CAPACITY
    d.pop("content_hash")
    for k in G.PAIRED_FIELDS:
        d.pop(k)
    d["content_hash"] = G.content_hash(d)
    with pytest.raises(ValueError, match="fields"):
        G.params_from_dict(d)  # the measure without the paired guards' margins is not a v3+ field set


def test_csv_round_trip_and_v3_rows_unchanged() -> None:
    rows = _pair()
    assert G.rows_from_csv(G.rows_to_csv(rows)) == rows
    plain = _pair(working=False)
    assert set(G.row_to_dict(plain[0])) == set(G.CSV_COLUMNS)
    assert "working_end" not in G.rows_to_csv(plain).splitlines()[0]
    with pytest.raises(ValueError, match="both be ints"):
        replace(rows[0], working_projected=None)


@pytest.fixture(scope="module")
def v3() -> R.Registry:
    return R.load_registry(R.REGISTRY_V3)


def _first(reg: R.Registry) -> R.WorldEntry:
    e = next(x for x in reg.entries if x.size == 12 and x.family == "ws_loaded" and x.status == "gate")
    return replace(e, episode_seeds=e.episode_seeds[:1])


def test_a_v4_row_carries_the_working_cells_and_a_v3_row_none(v3: R.Registry, tmp_path: Path) -> None:
    (j4,) = g.build_jobs([_first(R.draft_worlds_v4(v3))], ONE, None)
    (j3,) = g.build_jobs([_first(v3)], ONE, None)
    g._worker_init(2, None, None)  # a fresh worker per set: the worker keeps each world's configuration by id
    r4 = g.run_job(j4)
    g._worker_init(2, None, None)
    r3 = g.run_job(j3)
    assert "check" not in r4 and "check" not in r3
    assert not set(G.WORKING_COLUMNS) & set(r3)
    assert int(r4["working_end"]) > 0 and int(r4["working_projected"]) >= 0
    path = tmp_path / "episodes.csv"
    g._append_row(path, r4)
    header = path.read_text().splitlines()[0].split(",")
    assert header.index("working_projected") < header.index("fund_use")  # the working cells before the rule cells
    (back,) = g.read_rows(path)
    assert (back.working_end, back.working_projected) == (int(r4["working_end"]), int(r4["working_projected"]))
