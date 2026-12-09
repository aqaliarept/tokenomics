"""The opt-in event record on the gate's job path (`eval/gate_events.py`; add-gate-v4, the events-first rule): a
recorded job's row equals its unrecorded twin's; a recorded re-judging's dataset verifies against its manifest and
holds exactly the recorded rows' episodes; without the flag nothing is marked or written."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("torch")

from tokenomics.eval import gate_cli as g  # noqa: E402
from tokenomics.eval import gate_events as ge  # noqa: E402
from tokenomics.eval import prescreen as p  # noqa: E402
from tokenomics.eval import registry as R  # noqa: E402
from tokenomics.eval.events import record, store  # noqa: E402
from tokenomics.eval.roster import Roster, RosterMember  # noqa: E402

ONE = Roster(name="t-roster", replicates=1, members=(
    RosterMember("entity_planner_buyahead_k5_rf5_ex", "makeable_split", "joint_stack", False),))


def _job(reg: R.Registry) -> dict:
    e = next(x for x in reg.entries if x.size == 12 and x.family == "ws_loaded" and x.status == "gate")
    (job,) = g.build_jobs([replace(e, episode_seeds=e.episode_seeds[:1])], ONE, None)
    return job


@pytest.mark.parametrize("version", [3, 4])
def test_a_recorded_job_row_equals_its_unrecorded_twin(tmp_path: Path, version: int) -> None:
    v3 = R.load_registry(R.REGISTRY_V3)
    reg = v3 if version == 3 else R.draft_worlds_v4(v3)
    g._worker_init(3, None, None)
    job = _job(reg)
    plain = g.run_job(job)
    (marked,) = ge.mark_jobs([job], tmp_path, "t-dataset", (12,))
    assert set(ge.FIELDS) <= set(marked)
    recorded = g.run_job(marked)
    assert "check" not in recorded and recorded == plain
    work = Path(marked["es_work"])
    assert work.is_dir() and any(work.iterdir())


def test_mark_jobs_marks_only_the_recorded_sizes(tmp_path: Path) -> None:
    jobs = [{"world": "w", "episode": 1, "subject": "s", "replicate": 0, "size": 12},
            {"world": "w", "episode": 1, "subject": "s", "replicate": 0, "size": 42}]
    a, b = ge.mark_jobs(jobs, tmp_path, "d", (12,))
    assert a["es_episode_id"] == record.episode_id("d", ge.job_key_text(jobs[0])) and "es_work" not in b


def test_a_recorded_rejudging_verifies_and_holds_its_rows(tmp_path: Path) -> None:
    out = tmp_path / "rj"
    kw = dict(workers=1, horizon=3, dry_run=True, splits=["development"], sizes=[12], regimes=["calm"],
              max_worlds=1, log=lambda s: None)
    assert p.rejudge(out, record_events=True, event_sizes=[12], dataset="t-rj", **kw) == 0  # type: ignore[arg-type]
    con = store.connect()
    assert ge.verify(out, con) == []
    rows = [{"world": r.world, "episode": r.episode, "subject": r.subject, "replicate": r.replicate, "size": r.size}
            for r in g.read_rows(out / "episodes.csv")]
    assert rows and ge.missing_episodes(out, con, rows, "t-rj", [12]) == []
    spec = json.loads((out / "spec.json").read_text())
    assert spec["pins"]["events"] == {"dataset": "t-rj", "sizes": [12]} and spec["events"]["dataset"] == "t-rj"
    plain = tmp_path / "plain"
    assert p.rejudge(plain, **kw) == 0  # type: ignore[arg-type]
    assert not (plain / ge.EVENTS_DIR).exists() and "events" not in json.loads((plain / "spec.json").read_text())
    assert (plain / "episodes.csv").read_text() == (out / "episodes.csv").read_text()


# --- the review of f743fed7: resume with orphans, the marker order, the negative checks, the real run's flag ---

KW = dict(workers=1, horizon=3, dry_run=True, splits=["development"], sizes=[12], regimes=["calm"], max_worlds=1,
          record_events=True, event_sizes=[12], log=lambda s: None)


def _rows(out: Path) -> list[dict]:
    return [{"world": r.world, "episode": r.episode, "subject": r.subject, "replicate": r.replicate, "size": r.size}
            for r in g.read_rows(out / "episodes.csv")]


def test_a_crash_between_the_tables_and_the_row_resumes_with_one_episode_per_row(tmp_path: Path) -> None:
    import gzip

    out = tmp_path / "rj"
    calls: dict = {"n": 0}

    def crashing(job: dict) -> dict:
        row = g.run_job(job)  # records into the job's work directory
        calls["n"] += 1
        if calls["n"] == 2:  # killed after the tables, before the row is saved
            work = calls["orphan"] = Path(job["es_work"])
            victim = sorted(work.glob("*.jsonl.gz"))[0]
            victim.write_bytes(victim.read_bytes()[: max(1, victim.stat().st_size // 2)])  # and mid-write
            raise RuntimeError("simulated kill")
        return row

    with pytest.raises(RuntimeError, match="simulated kill"):
        p.rejudge(out, dataset="t-crash", run_job_fn=crashing, **KW)  # type: ignore[arg-type]
    orphan = calls["orphan"]
    assert orphan.is_dir() and len(list((out / ge.EVENTS_DIR / ge.WORK).iterdir())) == 2  # the first job's too
    with pytest.raises((OSError, EOFError)):
        for f in orphan.glob("*.jsonl.gz"):
            gzip.open(f).read()
    stray = out / ge.EVENTS_DIR / ge.WORK / "12345"  # an orphan no job names
    stray.mkdir()
    (stray / "episodes.jsonl.gz").write_bytes(b"\x1f\x8b broken")
    assert p.rejudge(out, dataset="t-crash", **KW) == 0  # type: ignore[arg-type]
    con = store.connect()
    rows = _rows(out)
    assert ge.missing_episodes(out, con, rows, "t-crash", [12]) == []
    assert len(ge.episode_ids(out, con)) == len(rows) and ge.verify(out, con) == []
    assert not (out / ge.EVENTS_DIR / ge.WORK).exists() or not any((out / ge.EVENTS_DIR / ge.WORK).iterdir())


def test_missing_episodes_names_a_row_without_its_episode_and_an_episode_without_its_row(tmp_path: Path) -> None:
    out = tmp_path / "rj"
    assert p.rejudge(out, dataset="t-neg", **KW) == 0  # type: ignore[arg-type]
    con = store.connect()
    rows = _rows(out)
    extra = rows[0] | {"replicate": 99}
    problems = ge.missing_episodes(out, con, rows[1:] + [extra], "t-neg", [12])
    assert any(x.startswith("not recorded:") and "r99" in x for x in problems)
    assert any(x.startswith("no row: episode") for x in problems) and len(problems) == 2


def test_a_pending_marker_is_kept_only_when_its_merge_finished(tmp_path: Path) -> None:
    from tokenomics.train import m6_event_slice as es
    from tokenomics.train import m6_indep_read as ir

    base = tmp_path / ge.EVENTS_DIR
    seg = base / ir.SEGMENTS
    seg.mkdir(parents=True)
    (base / es.DATASET_DIR / "episodes").mkdir(parents=True)
    (base / es.DATASET_DIR / "episodes" / "seg_0000.parquet").write_bytes(b"x")
    done = seg / "event_0000.jsonl.pending"
    done.write_text(json.dumps({"es_episode_id": "7"}) + "\n")
    torn = seg / "event_0001.jsonl.pending"  # no Parquet for segment 1: its merge did not finish
    torn.write_text(json.dumps({"es_episode_id": "8"}) + "\n")
    ge._settle_pending(base)
    assert (seg / "event_0000.jsonl").exists() and not done.exists() and not torn.exists()
    assert not (seg / "event_0001.jsonl").exists()


def test_a_real_rejudging_must_record_every_play(tmp_path: Path) -> None:
    ref = Path(__file__).resolve().parents[2] / "experiments/EXP-0153-gate-v3-prescreen-r10/artifacts/prescreen/selection.json"
    for kw in ({}, {"record_events": True, "event_sizes": [12]}):
        with pytest.raises(ValueError, match="--record-events"):
            p.rejudge(tmp_path / "r", workers=1, source_commit="a" * 40, reference=ref, **kw)  # type: ignore[arg-type]


def test_a_finished_rejudging_recomputes_match_and_a_changed_row_is_named(tmp_path: Path) -> None:
    out = tmp_path / "rj"
    assert p.rejudge(out, dataset="t-rc", **KW) == 0  # type: ignore[arg-type]
    assert p.recompute_rejudge(out) == []
    import csv

    with (out / "episodes.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows[0] |= {"units": "0.0", "fulfilled_units": "0.0"}  # a row edited after the lock
    with (out / "episodes.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    problems = p.recompute_rejudge(out)
    assert problems and any("not the locked" in x for x in problems), problems



def test_a_rejudging_whose_tail_failed_is_finished_from_its_rows(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """EXP-0180: the plays done, the manifest refused (DuckDB's cap): `finish_rejudge` writes the same tail from the
    rows, plays nothing, and the result recomputes MATCH; a finished directory refuses a second finish."""
    out = tmp_path / "rj"
    real = ge.finish

    def failing(*a: object, **k: object) -> dict:
        raise MemoryError("simulated: the manifest's file hash ran out of memory")

    monkeypatch.setattr(ge, "finish", failing)
    with pytest.raises(MemoryError):
        p.rejudge(out, dataset="t-fin", **KW)  # type: ignore[arg-type]
    assert not (out / p.SELECTION_FILE).exists()
    monkeypatch.setattr(ge, "finish", real)
    played = (out / "episodes.csv").read_text()
    monkeypatch.setattr(g, "run_job", lambda job: pytest.fail("the finish plays nothing"))
    assert p.finish_rejudge(out, reference=None, source_commit="", memory="1GB", log=lambda s: None) == 0
    assert (out / "episodes.csv").read_text() == played
    spec = json.loads((out / "spec.json").read_text())
    assert spec["status"] == "complete" and spec["finished_by"]["mode"] == "rejudge-finish"
    assert p.recompute_rejudge(out) == []
    with pytest.raises(ValueError, match="complete"):
        p.finish_rejudge(out, reference=None, source_commit="", log=lambda s: None)
