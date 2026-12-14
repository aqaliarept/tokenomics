"""Reference rows and the overlap worlds in the gate report (add-gate-v4 D4, D7, task 1.6): a reference subject
(`reference:<name>`, the stage-B planner) is listed apart and never moves the verdict; a development report of the
rebuilt subject names the overlap worlds and gives each cell with and without them; a reference merged into a dry
report recomputes MATCH."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from tokenomics.eval import gate as G
from tokenomics.eval import gate_cli as g
from tokenomics.eval import registry as R
from tokenomics.eval.roster import Roster, RosterMember, load_roster

ONE = Roster(name="t-roster", replicates=1, members=(
    RosterMember("entity_planner_buyahead_k5_rf5_ex", "makeable_split", "joint_stack", False),))
MEMBER = ONE.member_ids[0]
PLANNER = G.REFERENCE_PREFIX + "planner"
WORLDS = (("w-calm-a", "calm"), ("w-calm-b", "calm"), ("w-shocked", "shocked"))


def _params() -> G.SideEffectParams:
    return G.SideEffectParams(x=None, y=None, version="t", name="side-effect-params-v4", screened_on="0" * 64,
                              families=(("ws_loaded", 0.5, 0.5),), run_down_margin=0.95, worst_fill_margin=0.95)


def _row(world: str, regime: str, subject: str, units: float, digest: str = "d") -> G.EpisodeRow:
    return G.EpisodeRow(world=world, size=12, regime=regime, episode=0, subject=subject, replicate=0, units=units,
                        dead=False, demand_digest=digest, r_start=1.0, r_end=0.9, consumer_fill_rate={"c0": 0.9})


def _rows() -> list[G.EpisodeRow]:
    cand = {"w-calm-a": 120.0, "w-calm-b": 90.0, "w-shocked": 100.0}
    return [r for w, reg in WORLDS for r in (_row(w, reg, G.CANDIDATE, cand[w]), _row(w, reg, MEMBER, 100.0))]


def _report(rows: list[G.EpisodeRow], overlap: tuple[str, ...] = ()) -> G.GateReport:
    return G.compute_report(rows, ONE, _params(), "t-registry", gate_sizes=(12,),
                            world_family={w: "ws_loaded" for w, _ in WORLDS}, overlap_worlds=overlap)


def test_reference_rows_never_move_the_verdict() -> None:
    refs = [_row("w-calm-a", "calm", PLANNER, 150.0), _row("w-shocked", "shocked", PLANNER, 80.0)]
    plain, with_refs = _report(_rows()), _report(_rows() + refs)
    assert plain.reference is None and "reference" not in plain.to_dict()
    assert replace(with_refs, reference=None).to_json() == plain.to_json()
    sec = with_refs.reference[PLANNER]  # type: ignore[index]
    a = next(w for w in sec["worlds"] if w["world"] == "w-calm-a")
    assert (a["units"], a["baseline"], a["candidate"], a["over_baseline"]) == (150.0, 100.0, 120.0, 1.5)
    assert a["candidate_over_reference"] == 0.8
    assert [(c["regime"], c["worlds"]) for c in sec["cells"]] == [("calm", 1), ("shocked", 1)]


def test_a_reference_row_off_the_report_or_its_demand_is_refused() -> None:
    with pytest.raises(ValueError, match="not a reported world-episode"):
        _report(_rows() + [replace(_row("w-calm-a", "calm", PLANNER, 1.0), episode=7)])
    with pytest.raises(G.DigestMismatch):
        _report(_rows() + [_row("w-calm-a", "calm", PLANNER, 1.0, digest="other")])


def test_overlap_cells_with_and_without() -> None:
    rep = _report(_rows(), overlap=("w-calm-a", "not-in-report"))
    assert replace(rep, overlap=None).to_json() == _report(_rows()).to_json()  # the verdict is decided with them
    sec = rep.overlap
    assert sec["worlds"] == ["w-calm-a"]  # type: ignore[index]
    (cell,) = sec["cells"]  # type: ignore[index]
    assert (cell["regime"], cell["overlap_worlds"], cell["worlds"]) == ("calm", ["w-calm-a"], 2)
    assert cell["with"]["mean_ratio"] == pytest.approx(1.05) and cell["without"]["mean_ratio"] == pytest.approx(0.9)
    assert _report(_rows(), overlap=("elsewhere",)).overlap is None


def test_only_a_rebuilt_development_report_pins_the_overlap() -> None:
    from tokenomics.eval.gate_rebuilt import OVERLAP_WORLDS

    assert g.overlap_pin(g.REBUILT, g.DEVELOPMENT) == {"overlap_worlds": list(OVERLAP_WORLDS)}
    assert g.overlap_pin("portable", g.DEVELOPMENT) == {} and g.overlap_pin(g.REBUILT, g.SEALED) == {}


def _dry_report(out: Path) -> None:
    reg = R.load_registry(R.REGISTRY_V3)
    roster = load_roster(R.REGISTRY_V3.parent / "roster_v3.json")
    roster = replace(roster, members=roster.members[:1])
    params_path = R.REGISTRY_V3.parent / "side_effect_params_v3.json"
    report, _ = g.run_report(
        out_dir=out, subject="baseline:entity_planner/even_split", split="development", horizon=4, workers=1,
        registry=reg, roster=roster, params=g.load_side_effect_params(params_path),
        params_payload=json.loads(params_path.read_text()), sizes=[12], families=["ws_loaded"], max_worlds=1,
        episodes_per_world=1, dry_run=True, log=lambda s: None)
    assert report is not None


def test_a_merged_reference_recomputes_match(tmp_path: Path) -> None:
    out = tmp_path / "rep"
    _dry_report(out)
    before = (out / "verdict.json").read_text()
    with (out / "episodes.csv").open() as fh:
        member = next(d for d in csv.DictReader(fh) if d["subject"] not in (G.CANDIDATE, G.TWIN))
    ref = tmp_path / "planner.csv"
    with ref.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(member), lineterminator="\n")
        w.writeheader()
        w.writerow(member | {"subject": PLANNER, "units": "1.0"})
    assert g.merge_reference(out, ref, log=lambda s: None) == 0
    after = json.loads((out / "verdict.json").read_text())
    assert after.pop("reference") and json.dumps(after, indent=2, sort_keys=True) + "\n" == before
    assert g.recompute(out)[1] is True
    assert g.merge_reference(out, ref, log=lambda s: None) == 0  # the same file again completes, idempotent
    assert g.recompute(out)[1] is True
    other = tmp_path / "other.csv"
    other.write_text(ref.read_text().replace(",1.0,", ",3.0,"))
    assert g.merge_reference(out, other, log=lambda s: None) == g.CONTRACT_INVALID  # one merge per report
    (out / g.REFERENCE_FILE).write_text((out / g.REFERENCE_FILE).read_text().replace(",1.0,", ",2.0,"))
    with pytest.raises(ValueError, match="not the reference file"):
        g.recompute(out)


def test_a_bad_reference_is_a_logged_refusal_and_its_input_untouched(tmp_path: Path) -> None:
    out = tmp_path / "rep"
    _dry_report(out)
    with (out / "episodes.csv").open() as fh:
        member = next(d for d in csv.DictReader(fh) if d["subject"] not in (G.CANDIDATE, G.TWIN))
    logged: list[str] = []
    for name, cells, tail, word in (("off", {"episode": "7"}, "", "not a reported world-episode"),
                                    ("digest", {"demand_digest": "other"}, "", "demand digest"),
                                    ("torn", {}, "torn,line", "")):
        ref = tmp_path / f"{name}.csv"
        with ref.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(member), lineterminator="\n")
            w.writeheader()
            w.writerow(member | {"subject": PLANNER} | cells)
        ref.write_text(ref.read_text() + tail)  # a torn last line is refused, never trimmed from the caller's file
        before = ref.read_bytes()
        assert g.merge_reference(out, ref, log=logged.append) == g.CONTRACT_INVALID, name
        assert ref.read_bytes() == before and not (out / g.REFERENCE_FILE).exists()
        assert logged[-1].startswith("[gate] reference refused") and word in logged[-1], logged[-1]
