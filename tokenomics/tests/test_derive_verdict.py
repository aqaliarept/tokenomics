"""add-run-down-tie-reference 2.1 (D4): a recorded verdict derived again under set v4.1's parameter file from its
recorded rows. EXP-0195's (`s7`) read: the recorded verdict rebuilds under v4 first, the derived guard run-down equals
the pre-stated 0.984 / 0.986 / 0.991 / 0.970, nothing but the run-down guard moves, and a file differing beyond
`run_down_reference` is refused."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tokenomics.eval import derive_verdict as D

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "experiments/EXP-0195-rb-s7-read/artifacts"
V41 = REPO / "openspec/changes/add-run-down-tie-reference/candidate/side_effect_params_v4_1.json"


def _pointer(p: Path) -> bool:
    return not p.is_file() or p.read_bytes()[:3] == b"ver"


def test_s7s_read_under_v4_1(tmp_path: Path) -> None:
    if _pointer(SRC / "rows.jsonl") or _pointer(REPO / "experiments/EXP-0190-gate-v4-report/artifacts/report/episodes.csv"):
        pytest.skip("EXP-0195's or EXP-0190's rows are LFS pointers here")
    doc = D.derive("read", SRC, V41, tmp_path / "v4_1")
    assert doc["overall"] == {"recorded": "accept", "derived": "accept"} and doc["other_values_moved"] == []
    got = [round(doc["run_down_ratio"][f"guard_{c}"]["derived"], 3) for c in ("12_calm", "12_shocked", "42_calm",
                                                                             "42_shocked")]
    assert got == [0.984, 0.986, 0.991, 0.970]
    assert all(doc["run_down_ratio"][f"gate_{c}"]["derived"] == 1.0 for c in ("12_calm", "12_shocked", "42_calm",
                                                                              "42_shocked"))
    assert json.loads((tmp_path / "v4_1" / "verdict.json").read_text())["overall"] == "accept"
    other = json.loads(V41.read_text()) | {"no_regression_margin": 0.97}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(other))
    with pytest.raises(ValueError, match="beyond run_down_reference"):
        D.derive("read", SRC, bad, tmp_path / "bad")
