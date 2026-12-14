"""add-gate-v4 ruling 4, task 3.4 (`eval/gate_v4_labeller.py`): the labeller's copied play equals
`rb_dagger_level.play_row(stack="labeller")` (rows and recorded tables; the original's source pinned), a configuration
that does not hash to the gate job's is a contract failure, the plan's jobs and order, and a cell with an unplayed
episode reads `undefined`."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("duckdb")

from tokenomics.eval import gate_v4_labeller as M  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
# inputs named literally (the suite selector ships their LFS content to a worker)
REGISTRY = REPO / "experiments/EXP-0180-gate-v4-rejudge/artifacts/worlds_v4_draft.json"
EP12 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts/rep12/episodes.csv"
EP42 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts/rep42/episodes.csv"
SPEC12 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts/rep12/spec.json"
SPEC42 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts/rep42/spec.json"
VERDICT42 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts/rep42/verdict.json"
ROSTER = REPO / "experiments/EXP-0181-gate-v4-preview/inputs/roster_v4_draft.json"
PLAY_ROW_SHA256 = "827e4fa829b245d83f673bae61bf688065ce6c4e6d25f0d71b76df6161965cca"


@pytest.fixture(scope="module", autouse=True)
def _content() -> None:
    for p in (REGISTRY, EP12, EP42):
        if p.read_bytes()[:40].startswith(b"version https://git-lfs"):
            pytest.skip(f"{p.name} is an LFS pointer here")


def test_the_copy_plays_as_play_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.eval.events import rb_record as rr
    from tokenomics.train import rb_dagger_level as L

    assert hashlib.sha256(inspect.getsource(L.play_row).encode()).hexdigest() == PLAY_ROW_SHA256
    job = next(j for j in M.plan(horizon=4) if j["kind"] == "labeller" and j["size"] == 12)
    tables: list[dict[str, Any]] = []
    monkeypatch.setattr(rr, "write_job", lambda work, eid, t, driver=None: tables.append(dict(t)) or {})
    ref = L.play_row(({k: v for k, v in job.items() if k not in ("key", "subject", "kind")}, "labeller",
                      str(tmp_path / "a"), "g"))
    mine = M.play_labeller(job, str(tmp_path / "b"), "t-dataset")
    for k in ("units", "dead", "demand_digest", "shock_digest", "gate_row"):
        assert mine[k] == ref[k], k
    a, b = tables
    assert set(a) == set(b)
    skip = {"episode_id", "job_key", "dataset", "seconds"}
    for t in a:
        strip = lambda rows: [{k: v for k, v in r.items() if k not in skip} for r in rows]  # noqa: E731
        assert strip(a[t]) == strip(b[t]), t


def test_a_world_off_the_gate_job_is_a_contract_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = next(j for j in M.plan(horizon=2) if j["kind"] == "labeller" and j["size"] == 12)
    monkeypatch.setattr(M, "gate_config_digest", lambda e: "0" * 64)
    r = M.play((job, str(tmp_path), "t-dataset"))
    assert r["check"] == "config_digest" and "failure" in r


def test_the_plan() -> None:
    jobs = M.plan()
    kinds = [j["kind"] for j in jobs]
    assert len(jobs) == 45 and kinds.count("member") == 22
    lab12 = [j for j in jobs if j["kind"] == "labeller" and j["size"] == 12]
    lab42 = [j for j in jobs if j["kind"] == "labeller" and j["size"] == 42]
    assert len(lab12) == 12 and len(lab42) == 11
    assert all("slots" not in j for j in lab12) and all(j["slots"] == [1024, 128, 96] for j in lab42)
    secs = [M.expected_seconds(j) for j in jobs]
    assert secs == sorted(secs, reverse=True)
    assert [(j["family"], j["regime"]) for j in jobs[:2]] == [("ws_wide", "shocked")] * 2
    grid = json.loads(SPEC12.read_text())["pins"]["grid"]
    assert {(j["world"], j["episode"]) for j in lab12} == {(w, e) for w, x in grid.items() if x["regime"] == "shocked"
                                                           for e in x["episodes"]}


def test_an_unplayed_episode_leaves_its_cell_undefined(tmp_path: Path) -> None:
    jobs = [j for j in M.plan() if j["kind"] == "labeller" and j["size"] == 12][:2]
    (tmp_path / "plan.json").write_text(json.dumps({"pins": {"jobs": [j["key"] for j in jobs]}}))
    one = jobs[0]
    rows = [{"kind": "labeller", "key": one["key"], "world": one["world"], "episode": one["episode"], "units": 1e9,
             "dead": False, "demand_digest": "x", "shock_digest": "y"}]
    doc = M.reading(tmp_path, rows, horizon=4)
    assert doc["cells"]["12:shocked"]["label"] == "undefined" and doc["unplayed"] == [jobs[1]["key"]]
    rows.append(rows[0] | {"key": jobs[1]["key"], "episode": jobs[1]["episode"]})
    assert M.reading(tmp_path, rows, horizon=4)["cells"]["12:shocked"]["label"] == "teacher_clears"


def test_the_losing_worlds_read_apart_on_the_played_episode(tmp_path: Path) -> None:
    jobs = [j for j in M.plan() if j["kind"] == "labeller" and j["size"] == 42]
    (tmp_path / "plan.json").write_text(json.dumps({"pins": {"jobs": [j["key"] for j in jobs]}}))
    rows = [{"kind": "labeller", "key": j["key"], "world": j["world"], "episode": j["episode"], "units": 1000.0,
             "dead": False, "demand_digest": "x", "shock_digest": "y"} for j in jobs]
    apart = M.reading(tmp_path, rows, horizon=4)["losing_42_calm_apart"]
    assert set(apart) == {"dev-ws_loaded-42-calm-03", "dev-ws_wide-42-calm-00", "dev-ws_wide-42-calm-02"}
    grid = json.loads(SPEC42.read_text())["pins"]["grid"]
    for w, a in apart.items():
        assert a["episode"] == grid[w]["episodes"][0] and a["labeller_units"] == 1000.0 and a["reference_member"]


def test_a_resume_keeps_a_finished_episode_whose_merge_was_cut(tmp_path: Path) -> None:
    from tokenomics.eval import gate_events as ge
    from tokenomics.eval.events import store

    out, kw = tmp_path / "run", dict(horizon=2, limit=1, labeller_sizes=(12,))
    M.run(out, "t-dataset", 1, kw["horizon"], "", True, kw["limit"], kw["labeller_sizes"], log=lambda s: None)
    rows = M._rows(out)
    # cut a merge: a new run directory holding the plan and one row whose episode is still staged
    out2 = tmp_path / "run2"
    out2.mkdir()
    (out2 / "plan.json").write_text((out / "plan.json").read_text().replace(str(out), str(out2)))
    job = next(j for j in M.plan(**kw) if j["kind"] == "labeller")
    r = M.play((job, str(out2), "t-dataset"))
    M._append(out2 / M.ROWS, r)
    assert (out2 / "events" / M.STAGING / r["es_episode_id"]).is_dir()
    M.run(out2, "t-dataset", 1, kw["horizon"], "", True, kw["limit"], kw["labeller_sizes"], log=lambda s: None)
    con = store.connect()
    have = ge.episode_ids(out2, con)
    assert int(r["es_episode_id"]) in have and len(have) == len(rows) == len(M._rows(out2))
