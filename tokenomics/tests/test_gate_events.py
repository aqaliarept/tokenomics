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
