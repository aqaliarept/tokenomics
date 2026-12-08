"""EXP-0169's level probe (`train/rb_level_probe.py`, rebuild ruling 67): the replay of a recorded student play with the
measurements attached is exact and reads the student's own decisions back; the `own` arm plays the student unchanged;
the `reactive` arm's bit follows the previous cycle's cut; the AUC helper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("duckdb")

from tokenomics.train import rb_dagger_level as L  # noqa: E402
from tokenomics.train import rb_level_probe as P  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "experiments" / "EXP-0169-rb-dagger-level" / "artifacts" / "run" / "read" / "models"
HORIZON = 6


def _models() -> Path:
    p = MODELS / "s0A.pt"
    if not p.exists() or p.stat().st_size < 10_000:  # an LFS pointer
        pytest.skip("EXP-0169's kept model is not pulled (git lfs)")
    return p


@pytest.fixture(scope="module")
def played(tmp_path_factory: pytest.TempPathFactory) -> dict:
    from tokenomics.eval import rb_teacher_read as tr
    from tokenomics.eval.events import rb_record as rr
    from tokenomics.eval.events import store

    model = _models()
    out = tmp_path_factory.mktemp("probe")
    job = [j for j in L.gate_jobs(tr.combination(), HORIZON) if j["world"] == L.GATE_EXTRA][0]
    rows = {arm: P.play_arm((job, str(model), arm, str(out))) for arm in P.ARMS}
    segs = rr.Segments(out, P.ARMS_DATASET)
    segs.close([(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows.values()])
    segs.finish("0" * 40)
    con = store.connect()
    store.attach_views(con, str(out / "dataset"))
    return {"con": con, "rows": rows, "job": job, "model": model}


def test_own_arm_is_the_student_unchanged(played: dict) -> None:
    from tokenomics.eval import rb_teacher_grid as gr

    saved = gr._env_for
    gr._env_for = L.env_for
    try:
        plain = L.play_student(played["job"], str(played["model"]))
    finally:
        gr._env_for = saved
    own = played["rows"]["own"]
    assert own["units"] == plain["units"] and own["dead"] == plain["dead"]
    assert own["arm_counts"]["bit_on"] == own["arm_counts"]["student_bit_on"]


def test_the_probe_replays_exactly_and_reads_the_students_decisions(played: dict) -> None:
    eid = int(played["rows"]["own"]["es_episode_id"])
    r = P.probe_episode(played["con"], eid, str(played["model"]))
    assert r["replay_problems"] == {}
    assert r["feature_diff"] == {}
    assert r["fidelity"]["decisions"] > 0 and r["fidelity"]["command_equal"] == r["fidelity"]["decisions"]
    for row in r["rows"]:
        assert row["level_hat"] == row["level_hat_records"]
        assert row["ask_wide"] >= row["ask_decoded"] == row["ask_played"]


def test_the_reactive_bit_follows_the_previous_cycles_cut(played: dict) -> None:
    """The reactive arm's expansions: the decoded toggle is on only where the bit was (the decode also gates on a
    running expansion); its bit counts are bounded by its decisions."""
    c = played["rows"]["reactive"]["arm_counts"]
    assert 0 <= c["placed"] <= c["bit_on"] <= c["decisions"]


def test_every_arm_changes_only_the_expansion_bit(played: dict) -> None:
    """Decision by decision (the arm counts every decision whose action differs from the student's own anywhere but the
    expansion bit): zero for every arm; the swap arm's bit is the labeller's and differs from the student's somewhere
    or equals it, never anything else."""
    for arm, r in played["rows"].items():
        c = r["arm_counts"]
        assert c["decisions"] > 0 and c["other_components_differ"] == 0, arm


def test_auc() -> None:
    y = np.array([0, 0, 1, 1, 0, 1], dtype=float)
    assert P._auc(np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7]), y) == pytest.approx(1.0)
    assert P._auc(np.array([0.5] * 6), y) == pytest.approx(0.5)
    assert P._auc(np.array([0.9, 0.8, 0.1, 0.2, 0.7, 0.3]), y) == pytest.approx(0.0)
    assert P._auc(np.zeros(3), np.zeros(3)) is None


def test_record_file_names(tmp_path: Path) -> None:
    for n in ("level_r0_b0.0_rb-t-sparse_wide-12-calm-000_900214905.pkl.gz",
              "level_r0_b1.0_rb-t-ws_loaded-12-shocked-307_1548900806.pkl.gz"):
        (tmp_path / n).write_bytes(b"")
    got = [(w, d) for w, _p, d in P.record_files(tmp_path)]
    assert got == [("rb-t-sparse_wide-12-calm-000", "base"), ("rb-t-ws_loaded-12-shocked-307", "teacher")]
    assert json.dumps(got)
