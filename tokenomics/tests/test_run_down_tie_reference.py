"""add-run-down-tie-reference 1.1 (D2, D3; ADR-0079): the paired run-down guard's reference among the members tied at
the hindsight baseline. Under `run_down_reference = least_tied` it is the tied member with the least run-down
statistic (ties to the smallest id, an unmeasurable one passed over); `worst_fill_ratio` keeps `reference_member`;
without the field every verdict and recompute is byte-identical (EXP-0157, EXP-0190); a file with the field and no
paired guards is refused."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tokenomics.eval import gate as G
from tokenomics.eval.roster import Roster

REPO = Path(__file__).resolve().parents[2]
EXP0190 = REPO / "experiments/EXP-0190-gate-v4-report/artifacts/report"
EXP0157 = REPO / "experiments/EXP-0157-gate-v3-rederive"
V41 = REPO / "openspec/changes/add-run-down-tie-reference/candidate/side_effect_params_v4_1.json"


def _pointer(p: Path) -> bool:
    return not p.is_file() or p.read_bytes()[:3] == b"ver"


_IDS: dict[str, str] = {}


def _roster() -> Roster:
    """Four deterministic roster-v4 members, named pa .. pd here in id order."""
    from tokenomics.eval.roster import ROSTER_V4, load_roster

    full = load_roster(ROSTER_V4)
    ms = sorted((m for m in full.members if full.replicates_for(m) == 1), key=lambda m: m.id)[:4]
    _IDS.update(zip(("pa", "pb", "pc", "pd"), (m.id for m in ms)))
    return Roster(name="tie-test", replicates=1, members=tuple(ms))


def _rows(units: dict[str, float], work: dict[str, float | None], cand_work: float) -> list:
    """One world-episode's rows from a recorded EXP-0190 row as a template: each member's units and working capacity
    at the end, and the candidate's."""
    from tokenomics.eval import gate_cli as g

    tpl = next(x for x in g.read_rows(EXP0190 / "episodes.csv") if x.subject == G.CANDIDATE)
    def cap(w: float | None) -> dict:
        return {"working_end": None if w is None else int(w),
                "working_projected": None if w is None else int(w)}

    _roster()
    out = [replace(tpl, subject=_IDS[m], replicate=0, units=u, aw_units=int(u), **cap(work[m])) for m, u in units.items()]
    return out + [replace(tpl, subject=G.CANDIDATE, replicate=0, units=10.0, aw_units=10, **cap(cand_work))]


@pytest.fixture(scope="module", autouse=True)
def _content() -> None:
    if _pointer(EXP0190 / "episodes.csv"):
        pytest.skip("EXP-0190's rows are LFS pointers here")


def test_a_tie_reads_against_the_least_capacity() -> None:
    rows = _rows({"pa": 9.0, "pb": 9.0, "pc": 9.0, "pd": 5.0}, {"pa": 300.0, "pb": 200.0, "pc": 250.0, "pd": 10.0},
                 220.0)
    ro = _roster()
    assert G.tied_members(rows, ro) == [_IDS["pa"], _IDS["pb"], _IDS["pc"]]
    assert G.reference_member(rows, ro) == _IDS["pa"]
    assert G.run_down_reference_member(rows, ro, G.WORKING_CAPACITY, None) == _IDS["pa"]
    assert G.run_down_reference_member(rows, ro, G.WORKING_CAPACITY, G.LEAST_TIED) == _IDS["pb"]
    eps = {int(rows[0].episode): rows}
    today = G.paired_world(eps, sorted(eps), ro, measure=G.WORKING_CAPACITY)
    least = G.paired_world(eps, sorted(eps), ro, measure=G.WORKING_CAPACITY, rd_reference=G.LEAST_TIED)
    assert today.run_down_ratio == pytest.approx(220.0 / 300.0)
    assert least.run_down_ratio == 1.0  # 220 >= the least tied member's 200: capped at 1
    assert least.worst_fill_ratio == today.worst_fill_ratio  # worst fill keeps `reference_member`


def test_no_tie_reads_as_today() -> None:
    rows = _rows({"pa": 9.0, "pb": 8.0, "pc": 7.0, "pd": 5.0}, {"pa": 300.0, "pb": 100.0, "pc": 50.0, "pd": 10.0},
                 150.0)
    ro = _roster()
    assert G.run_down_reference_member(rows, ro, G.WORKING_CAPACITY, G.LEAST_TIED) == _IDS["pa"]
    eps = {int(rows[0].episode): rows}
    a = G.paired_world(eps, sorted(eps), ro, measure=G.WORKING_CAPACITY)
    b = G.paired_world(eps, sorted(eps), ro, measure=G.WORKING_CAPACITY, rd_reference=G.LEAST_TIED)
    assert a == b


def test_an_unmeasurable_tied_member_is_passed_over() -> None:
    rows = _rows({"pa": 9.0, "pb": 9.0, "pc": 9.0, "pd": 5.0}, {"pa": 300.0, "pb": None, "pc": 250.0, "pd": 10.0},
                 220.0)
    ro = _roster()
    assert G.run_down_reference_member(rows, ro, G.WORKING_CAPACITY, G.LEAST_TIED) == _IDS["pc"]
    none = _rows({"pa": 9.0, "pb": 9.0, "pc": 5.0, "pd": 5.0}, {"pa": None, "pb": None, "pc": 1.0, "pd": 1.0}, 1.0)
    assert G.run_down_reference_member(none, ro, G.WORKING_CAPACITY, G.LEAST_TIED) == _IDS["pa"]  # none measurable


def test_the_field_needs_the_paired_guards_and_a_measure() -> None:
    d = json.loads(V41.read_text())
    p = G.params_from_dict(d)
    assert p.run_down_reference == G.LEAST_TIED and G.name_version_tag(p.name) == 4
    v4 = G.load_side_effect_params(G.PARAMS_V4)
    assert v4.run_down_reference is None and p.screened_on == v4.screened_on
    for drop in (("run_down_margin", "worst_fill_margin"), ("run_down_measure",)):
        bad = {k: v for k, v in d.items() if k not in drop and k != "content_hash"}
        bad["content_hash"] = G.content_hash(bad)
        with pytest.raises(ValueError, match="run_down_reference belongs|fields"):  # refused either way
            G.params_from_dict(bad)
    other = {k: v for k, v in d.items() if k != "content_hash"} | {G.RUN_DOWN_REFERENCE_FIELD: "most_tied"}
    other["content_hash"] = G.content_hash(other)
    with pytest.raises(ValueError, match="is none of"):
        G.params_from_dict(other)


def test_recorded_verdicts_are_byte_identical_without_the_field() -> None:
    """EXP-0190's report and EXP-0157's re-derived screen recompute MATCH under their own (field-less) files."""
    from tokenomics.eval import gate_cli as g

    r = g.recompute_details(EXP0190)
    assert r.status == "valid" and r.ok
    if _pointer(EXP0157 / "spec.json"):
        pytest.skip("EXP-0157's files are LFS pointers here")
    ok, problems = g.recompute_rederive(EXP0157, log=lambda s: None)
    assert ok, problems


def test_a_tie_of_equal_capacity_goes_to_the_smallest_id() -> None:
    rows = _rows({"pa": 9.0, "pb": 9.0, "pc": 9.0, "pd": 5.0}, {"pa": 300.0, "pb": 200.0, "pc": 200.0, "pd": 10.0},
                 220.0)
    assert G.run_down_reference_member(rows, _roster(), G.WORKING_CAPACITY, G.LEAST_TIED) == _IDS["pb"]


def test_the_report_moves_only_the_run_down_guard() -> None:
    """The review of 1.1: `compute_report` on a hand-built tie under v4 and v4.1: only the run-down guard (ratio,
    reference statistic, projection, its outcome) and the reported `run_down_references` differ; `full_orders`,
    `worst_fill_ratio` and the units stay."""
    rows = _rows({"pa": 9.0, "pb": 9.0, "pc": 9.0, "pd": 5.0}, {"pa": 300.0, "pb": 200.0, "pc": 250.0, "pd": 10.0},
                 180.0)
    ro, w = _roster(), rows[0].world
    kw = dict(gate_sizes=(12,), world_family={w: "sparse_wide"}, guard_worlds={w})
    r4 = G.compute_report(rows, ro, G.load_side_effect_params(G.PARAMS_V4), "reg", **kw)
    r41 = G.compute_report(rows, ro, G.load_side_effect_params(V41), "reg", **kw)
    (w4,), (w41,) = r4.worlds, r41.worlds
    assert w4.run_down_ratio == pytest.approx(180.0 / 300.0) and w41.run_down_ratio == pytest.approx(180.0 / 200.0)
    assert w4.run_down_references is None and w41.run_down_references == f"{rows[0].episode}:{_IDS['pb']}"
    moved = {k for k, v in w4.to_dict().items() if w41.to_dict().get(k) != v} | (set(w41.to_dict()) - set(w4.to_dict()))
    assert moved <= {"run_down_ratio", "reference_run_down", "reference_projected", "projected_ratio",
                     "run_down_references"}
    assert w4.worst_fill_ratio == w41.worst_fill_ratio and w4.full_order_ratio == w41.full_order_ratio
    (g4,), (g41,) = r4.guards, r41.guards
    assert g4.worst_fill_ratio == g41.worst_fill_ratio and g4.full_orders_ratio == g41.full_orders_ratio
    assert g4.mean_ratio == g41.mean_ratio


def test_the_v4_1_set_is_admitted() -> None:
    from tokenomics.eval import gate_cli as g
    from tokenomics.eval.registry import REGISTRY_V4, load_registry
    from tokenomics.eval.roster import ROSTER_V4, load_roster

    assert g.version_set_problem(load_registry(REGISTRY_V4), load_roster(ROSTER_V4),
                                 G.load_side_effect_params(V41)) is None


def test_an_episode_without_a_measurable_tied_member_is_left_out() -> None:
    """The review of 1.1 (should-fix 1): `buffer_check.episode_references` returns None for the least, the median and
    the most when no tied member is measurable, and the table leaves that episode out of those three columns."""
    from tokenomics.eval import buffer_check as B

    rows = _rows({"pa": 9.0, "pb": 9.0, "pc": 5.0, "pd": 5.0}, {"pa": None, "pb": None, "pc": 1.0, "pd": 1.0}, 1.0)
    refs, n = B.episode_references(rows, _roster())
    assert n == 2 and refs["least"] is None and refs["median"] is None and refs["most"] is None
    assert refs["harness"] is None and refs["least_tied"] is None
