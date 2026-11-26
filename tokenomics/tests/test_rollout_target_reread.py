from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tokenomics.eval import rollout_target_reread as rr

FIELDS = ["decision_index", "task_id", "seed", "cycle", "agent", "order_id", "stream_index", "decision_digest",
          "cycle_quartile", "sample_class", "actor_best_producer", "producer_id", "continuation_id", "label"]


def _rows(means: list[float], noise: float, *, actor: int, k: int = 32, tasks: int = 3, seeds: int = 3,
          decisions: int = 6, rng_seed: int = 0) -> list[dict[str, str]]:
    """Synthetic EXP-0040-shaped rows: per decision, candidate p_i's label in each continuation is means[i] plus
    independent Gaussian noise."""
    rng = np.random.default_rng(rng_seed)
    rows: list[dict[str, str]] = []
    digest = 1000
    for t in range(tasks):
        for s in range(seeds):
            for c in range(decisions):
                digest += 1
                producers = [f"p{i}" for i in range(len(means))]
                for cid in range(-1, k):
                    for i, p in enumerate(producers):
                        rows.append({
                            "decision_index": str(digest), "task_id": f"task{t}", "seed": str(10 * t + s),
                            "cycle": str(c), "agent": "order_x", "order_id": f"o{c}", "stream_index": "0",
                            "decision_digest": str(digest), "cycle_quartile": "0", "sample_class": "signal",
                            "actor_best_producer": producers[actor], "producer_id": p, "continuation_id": str(cid),
                            "label": repr(float(means[i] + noise * rng.standard_normal()))})
    return rows


def _read(rows: list[dict[str, str]], repeats: int = 30) -> dict:
    ds, _ = rr.build_decisions(rows)
    sig = [d for d in ds if d.sample_class == "signal"]
    tasks, seeds = rr.cross_half_tables(sig, repeats=repeats)
    return {"tasks": tasks, "seeds": seeds, **rr.apply_rule(tasks, seeds, n_tasks=3)}


def test_flipping_near_equal_winners_beside_a_worse_one_read_usable() -> None:
    out = _read(_rows([10.0, 10.0, 0.0], noise=1.0, actor=2))
    assert out["reading"] == "usable"
    # the old same-winner gate would fail: the winner flips between the two near-equal candidates
    assert all(r["winner_overlap_all"] < 0.8 for r in out["tasks"])
    assert all(r["reduction_vs_actor"] > 0.8 for r in out["tasks"])


def test_noise_only_candidate_means_read_not_usable() -> None:
    out = _read(_rows([0.0, 0.0, 0.0], noise=1.0, actor=0))
    assert out["reading"] == "not_usable"
    assert all(abs(r["reduction_vs_actor"]) < 0.25 for r in out["tasks"])


def test_one_failing_seed_reads_not_usable() -> None:
    tasks = [{"task_id": f"t{i}", "reduction_vs_actor": 0.5} for i in range(3)]
    seeds = [{"task_id": f"t{i}", "seed": s, "reduction_vs_actor": 0.5} for i in range(3) for s in range(3)]
    assert rr.apply_rule(tasks, seeds, n_tasks=3)["reading"] == "usable"
    seeds[4]["reduction_vs_actor"] = 0.09
    assert rr.apply_rule(tasks, seeds, n_tasks=3)["reading"] == "not_usable"
    tasks[1]["reduction_vs_actor"] = 0.24
    seeds[4]["reduction_vs_actor"] = 0.5
    assert rr.apply_rule(tasks, seeds, n_tasks=3)["reading"] == "not_usable"
    assert rr.apply_rule(tasks[:2], seeds, n_tasks=3)["reading"] == "not_usable"


def test_splits_are_deterministic_balanced_and_per_decision() -> None:
    ds, _ = rr.build_decisions(_rows([1.0, 0.0], noise=1.0, actor=0, tasks=1, seeds=1, decisions=2))
    a = rr.balanced_splits(ds[0], 16)
    b = rr.balanced_splits(ds[0], 16)
    assert len(a) == rr.SPLIT_REPEATS
    for (a1, b1), (a2, b2) in zip(a, b):
        assert np.array_equal(a1, a2) and np.array_equal(b1, b2)
        assert len(a1) == len(b1) == 16 and not set(a1) & set(b1)
        assert set(a1) | set(b1) == set(range(32))
    other = rr.balanced_splits(ds[1], 16)
    assert any(not np.array_equal(x[0], y[0]) for x, y in zip(a, other))
    assert not np.array_equal(rr.balanced_splits(ds[0], 16, split_seed="other")[0][0], a[0][0])
    assert rr.decision_cross_half(ds[0], 16) == rr.decision_cross_half(ds[0], 16)


def test_ties_are_winner_sets_scored_by_their_mean() -> None:
    assert list(rr.winner_mask(np.array([1.0, 1.0 + 1e-12, 0.0]))) == [True, True, False]
    # K = 2, half 1: A = one continuation where p0 and p1 tie, B = the other (p0 = 4, p1 = 0, p2 = 1)
    d = rr.Decision(1, "t", 0, 0, "o", "signal", "p2", ["p0", "p1", "p2"],
                    np.array([[3.0, 3.0, 0.0], [4.0, 0.0, 1.0]]), {})
    # A = {0}: the tie set {p0, p1} scored on B: oracle 4 minus (4 + 0) / 2 = 2 (not 0 or 4 from a first-index pick)
    mask = rr.winner_mask(d.values[[0]].mean(axis=0))
    assert list(mask) == [True, True, False]
    assert rr.selector_regret(d.values[[1]], mask) == pytest.approx(2.0)
    # through the split machinery: A = {1} picks p0 (4), scored on continuation 0: 3 - 3 = 0
    splits = rr.balanced_splits(d, 1, repeats=40)
    expected = np.mean([2.0 if int(a[0]) == 0 else 0.0 for a, _ in splits])
    assert {int(a[0]) for a, _ in splits} == {0, 1}
    assert rr.decision_cross_half(d, 1, repeats=40)["cross_half_regret"] == pytest.approx(expected)
    # the actor is scored on the same B (actor p1: regret 0 on continuation 0, 4 on continuation 1)
    d.actor = "p1"
    expected_actor = np.mean([4.0 if int(a[0]) == 0 else 0.0 for a, _ in splits])
    assert expected_actor != pytest.approx(2.0)
    assert rr.decision_cross_half(d, 1, repeats=40)["actor_regret_b"] == pytest.approx(expected_actor)


def test_parity_matches_itself_and_flags_a_1e6_drift() -> None:
    ds, _ = rr.build_decisions(_rows([2.0, 1.0, 0.0], noise=1.0, actor=1, decisions=3))
    rows = rr.parity_metrics(ds)
    ref = tuple((r["task_id"][-3:], r["seed"], r["n_decisions"], r["ensemble_regret"], r["actor_regret"],
                 r["random_regret"], r["regret_reduction_vs_actor"]) for r in rows)
    assert rr.parity_check(rows, ref)["match"]
    bad = list(ref)
    bad[0] = (*bad[0][:3], bad[0][3] + 2e-6, *bad[0][4:])
    assert not rr.parity_check(rows, tuple(bad))["match"]


def test_parity_definition_is_the_archive_regret() -> None:
    # one decision, K = 2: ensemble winner = p0 (means 2.5 / 2 / 0)
    d = rr.Decision(7, "task-s45", 45, 0, "o", "signal", "p1", ["p0", "p1", "p2"],
                    np.array([[3.0, 4.0, 0.0], [2.0, 0.0, 0.0]]), {})
    (task_row, _seed_row) = rr.parity_metrics([d])
    assert task_row["ensemble_regret"] == pytest.approx(((4 - 3) + (2 - 2)) / 2)
    assert task_row["actor_regret"] == pytest.approx(((4 - 4) + (2 - 0)) / 2)
    assert task_row["random_regret"] == pytest.approx(((4 - 7 / 3) + (2 - 2 / 3)) / 2)


def test_build_rejects_duplicates_and_partial_coverage_unless_dry() -> None:
    rows = _rows([1.0, 0.0], noise=1.0, actor=0, tasks=1, seeds=1, decisions=2)
    with pytest.raises(ValueError, match="duplicate"):
        rr.build_decisions(rows + rows[:1])
    partial = rows[:-1]
    with pytest.raises(ValueError, match="coverage"):
        rr.build_decisions(partial)
    ds, info = rr.build_decisions(partial, strict=False)
    assert info["dropped_incomplete"] == 1 and len(ds) == 1


def _write(path: Path, rows: list[dict[str, str]]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def test_dry_run_marks_not_a_reading(tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    rows = _rows([1.0, 0.0], noise=1.0, actor=1, tasks=1, seeds=1, decisions=3, k=8)
    _write(labels, rows)
    out = tmp_path / "out"
    assert rr.run(str(labels), str(out), dry_run=True, max_rows=len(rows) - 5, source_commit="") == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["reading"] == "not a reading" and doc["status"] == "not a reading"
    assert doc["load"]["dropped_incomplete"] == 1 and doc["signal_decisions"] == 2
    assert doc["parity"] is None and "task_pass" not in doc


@pytest.fixture()
def pinned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "prereg.json"
    monkeypatch.setattr(rr, "PREREG_V21_PATH", path)
    sha = rr.freeze()
    monkeypatch.setattr(rr, "PREREG_V21_SHA256", sha)
    return path


def test_real_run_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pinned: Path) -> None:
    labels = tmp_path / "labels.csv"
    _write(labels, _rows([1.0, 0.0], noise=1.0, actor=1, tasks=1, seeds=1, decisions=1, k=4))
    commit = "a" * 40
    # another input hash
    assert rr.run(str(labels), str(tmp_path / "o1"), dry_run=False, max_rows=None, source_commit=commit) == 2
    assert any("SHA-256" in p for p in rr.real_run_problems(str(labels), commit, None))
    sha = hashlib.sha256(labels.read_bytes()).hexdigest()
    monkeypatch.setattr(rr, "INPUT_SHA256", sha)
    monkeypatch.setattr(rr, "PREREG_V21_SHA256", rr.freeze())  # the input hash is part of the pre-registration
    assert rr.real_run_problems(str(labels), commit, None) == []
    assert rr.real_run_problems(str(labels), "abc", None) == ["a real run needs a 40-hex --source-commit"]
    assert rr.real_run_problems(str(labels), commit, 2000) == ["--max-rows needs --dry-run"]
    # no pin / a pin that does not match / a file edited after freezing
    monkeypatch.setattr(rr, "PREREG_V21_SHA256", None)
    assert rr.run(str(labels), str(tmp_path / "o2"), dry_run=False, max_rows=None, source_commit=commit) == 2
    monkeypatch.setattr(rr, "PREREG_V21_SHA256", "0" * 64)
    assert rr.prereg_problems() == ["m6_prereg_v21.json does not match its pinned SHA-256"]
    doc = json.loads(pinned.read_text())
    doc["rule"]["task_reduction"] = 0.2
    pinned.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    monkeypatch.setattr(rr, "PREREG_V21_SHA256", hashlib.sha256(pinned.read_bytes()).hexdigest())
    assert rr.prereg_problems() == ["the v21 pre-registration differs from the code"]
    assert not (tmp_path / "o1").exists() and not (tmp_path / "o2").exists()


def test_parity_mismatch_is_invalid_before_the_new_metric(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         pinned: Path) -> None:
    labels = tmp_path / "labels.csv"
    _write(labels, _rows([1.0, 0.0], noise=1.0, actor=1, tasks=1, seeds=1, decisions=2, k=4))
    monkeypatch.setattr(rr, "INPUT_SHA256", hashlib.sha256(labels.read_bytes()).hexdigest())
    monkeypatch.setattr(rr, "CONTINUATIONS", 4)
    monkeypatch.setattr(rr, "REGISTERED_SEEDS", {"task0": (0,)})
    monkeypatch.setattr(rr, "REGISTERED_SIGNAL", 2)
    monkeypatch.setattr(rr, "registered_prereg_v21", lambda: json.loads(pinned.read_text()))
    out = tmp_path / "out"
    assert rr.run(str(labels), str(out), dry_run=False, max_rows=None, source_commit="b" * 40) == 2
    doc = json.loads((out / "reading.json").read_text())
    assert doc["status"] == "invalid" and doc["reading"] is None and not doc["parity"]["match"]
    assert not (out / "crosshalf_by_task.csv").exists()


def test_registered_prereg_carries_the_d2_rule_and_input_hash() -> None:
    doc = rr.registered_prereg_v21()
    assert doc["input"]["sha256"] == "20aa37136dd8933cac96228540dfa60bafc13dcdc8a30847060231c956c30c9e"
    assert doc["rule"]["task_reduction"] == 0.25 and doc["rule"]["seed_reduction"] == 0.10
    assert doc["splits"]["repeats"] == 100 and doc["splits"]["half"] == 16
    assert len(doc["parity"]["reference"]) == 12


def test_live_pre_registration_is_frozen_and_pinned() -> None:
    assert rr.PREREG_V21_SHA256 is not None
    assert rr.prereg_problems() == []
