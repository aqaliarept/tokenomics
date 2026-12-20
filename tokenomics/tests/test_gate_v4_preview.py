"""The preview's two report options (add-gate-v4 ruling 2, dry runs only): `--episode-positions` plays a world's
registry episodes at given positions (the 12-producer shocked worlds at 3-5, outside the rebuild's overlap episodes),
and `--event-candidate-sizes` records only the candidate's plays (and its twin's) at a size."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("duckdb")

from tokenomics.eval import gate as G  # noqa: E402
from tokenomics.eval import gate_cli as g  # noqa: E402
from tokenomics.eval import gate_events as ge  # noqa: E402
from tokenomics.eval import registry as R  # noqa: E402
from tokenomics.eval.events import store  # noqa: E402
from tokenomics.eval.roster import load_roster  # noqa: E402


def test_positions_parse_and_apply() -> None:
    pos = g.parse_positions("12:shocked:3-5,42:shocked:0-2")
    assert pos == {(12, "shocked"): (3, 4, 5), (42, "shocked"): (0, 1, 2)}
    for bad in ("12:windy:0-1", "12:shocked:3-1", "12:shocked:0-1,12:shocked:2-3"):
        with pytest.raises(ValueError):
            g.parse_positions(bad)
    reg = R.load_registry(R.REGISTRY_V3)
    calm = next(e for e in reg.entries if e.size == 12 and e.regime == "calm")
    shocked = next(e for e in reg.entries if e.size == 12 and e.regime == "shocked")
    out = g.at_positions([calm, shocked], pos)
    assert out[0] == calm and out[1].episode_seeds == shocked.episode_seeds[3:6]
    with pytest.raises(ValueError, match="no position"):
        g.at_positions([shocked], {(12, "shocked"): (len(shocked.episode_seeds),)})


def _kw(out: Path) -> dict:
    roster = load_roster(R.REGISTRY_V3.parent / "roster_v3.json")
    params_path = R.REGISTRY_V3.parent / "side_effect_params_v3.json"
    return dict(out_dir=out, subject="baseline:entity_planner/even_split", split="development", horizon=4,
                workers=1, registry=R.load_registry(R.REGISTRY_V3), roster=replace(roster, members=roster.members[:1]),
                params=g.load_side_effect_params(params_path), params_payload=json.loads(params_path.read_text()),
                sizes=[12], families=["ws_loaded"], regimes=["shocked"], max_worlds=1, log=lambda s: None)


def test_a_dry_report_at_positions_records_the_candidate_only(tmp_path: Path) -> None:
    out = tmp_path / "rep"
    report, _ = g.run_report(**_kw(out), episode_positions="12:shocked:3-5", record_events=True, event_sizes=[],
                             event_candidate_sizes=[12], dry_run=True)
    assert report is not None
    rows = g.read_rows(out / "episodes.csv")
    entry = next(e for e in R.load_registry(R.REGISTRY_V3).entries if e.id == rows[0].world)
    assert sorted({r.episode for r in rows}) == sorted(entry.episode_seeds[3:6])
    spec = json.loads((out / "spec.json").read_text())
    assert spec["pins"]["events"] == {"dataset": out.name, "sizes": [], "candidate_sizes": [12]}
    con = store.connect()
    assert ge.verify(out, con) == []
    assert ge.missing_episodes(out, con, g._row_keys(rows), out.name, [], [12]) == []
    recorded = [r for r in g._row_keys(rows) if r["subject"] in (G.CANDIDATE, G.TWIN)]
    assert len(ge.episode_ids(out, con)) == len(recorded) == 6  # 3 candidate plays + 3 twins, no member
    import csv

    with (out / g.JOB_SECONDS_FILE).open() as fh:
        secs = list(csv.DictReader(fh))
    assert len(secs) == len(rows) and all(float(d["seconds"]) > 0 for d in secs)
    assert {d["subject"] for d in secs if d["recorded"] == "true"} == {G.CANDIDATE, G.TWIN}


def test_a_real_report_refuses_the_preview_options(tmp_path: Path) -> None:
    """`--episode-positions` stays a dry-run option; the candidate's recording at a size is admitted in a real report
    since ruling 20 (9.4), so it no longer reads as a filter."""
    kw = _kw(tmp_path / "rep") | dict(sizes=None, families=None, regimes=None, max_worlds=None)
    with pytest.raises(ValueError, match="filters are set"):
        g.run_report(**kw, episode_positions="12:shocked:3-5", source_commit="0" * 40)
    with pytest.raises(ValueError, match="source commit") as e:  # refused only for the missing commit, not as a filter
        g.run_report(**kw, event_candidate_sizes=[42], record_events=True, source_commit="")
    assert "filters are set" not in str(e.value)


def test_candidate_recording_needs_record_events_and_explicit_event_sizes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs --record-events"):
        g.run_report(**_kw(tmp_path / "a"), event_candidate_sizes=[12], dry_run=True)
    with pytest.raises(SystemExit):
        g.main(["--mode", "report", "--dry-run", "--subject", "baseline:entity_planner/even_split", "--params", "x",
                "--record-events", "--event-candidate-sizes", "42", "--out-dir", str(tmp_path / "b")])


def test_a_resumed_report_never_doubles_a_seconds_line(tmp_path: Path) -> None:
    import csv

    out = tmp_path / "rep"
    g.run_report(**_kw(out), episode_positions="12:shocked:3-3", dry_run=True)
    lines = (out / g.JOB_SECONDS_FILE).read_text().splitlines()
    g.run_report(**_kw(out), episode_positions="12:shocked:3-3", dry_run=True)  # a resume: every job done
    assert (out / g.JOB_SECONDS_FILE).read_text().splitlines() == lines
    with (out / "episodes.csv").open() as fh:
        assert len(lines) - 1 == len(list(csv.DictReader(fh)))
