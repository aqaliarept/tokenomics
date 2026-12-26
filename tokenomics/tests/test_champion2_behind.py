"""add-champion-iteration-2, EXP-0198 (the director's read of EXP-0197, 91136636): the 14 worlds where `s7` is behind,
derived from EXP-0197's reading under the stated rule; 70 recorded jobs on the buffer check's arms and `s7`; the
readings; the price inside the line; a horizon-12 dry run valid with recompute MATCH."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tokenomics.eval import champion2_behind as CB


def _pointer(p: Path) -> bool:
    return not p.is_file() or p.read_bytes()[:3] == b"ver"


def test_the_worlds_follow_the_stated_rule() -> None:
    p = CB.EXP0197 / "reading.json"
    if _pointer(p):
        pytest.skip("EXP-0197's reading is an LFS pointer here")
    assert CB.behind_worlds(json.loads(p.read_text())) == sorted(CB.WORLDS)
    assert len(CB.SURVIVED) == 13 and len(CB.DEAD) == 1


def test_the_jobs() -> None:
    js = CB.jobs()
    assert len(js) == 70 and len({j["key"] for j in js}) == 70
    assert {j["arm"] for j in js} == set(CB.ARMS) and all(j["kind"] == "arm" for j in js)
    assert all(j["accept_slots"] == "256/96/96" and j["warmup_cycles"] == 30 for j in js)


def test_the_price_is_inside_the_line() -> None:
    if _pointer(CB.EXP0197 / "rows.jsonl"):
        pytest.skip("EXP-0197's rows are LFS pointers here")
    sp = CB.price("ccx23")
    assert sp["run"] and sp["estimate_vcpu_h"] <= CB.LINE and sp["stop_vcpu_h"] == pytest.approx(1.5 * sp["estimate_vcpu_h"], abs=1e-2)


def test_a_real_run_refuses_a_filter(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs --dry-run"):
        CB.run(tmp_path / "x", workers=1, type_="ccx23", source_commit="a" * 40, dataset="d", horizon=12,
               log=lambda s: None)


def test_a_dry_run_is_valid_and_recomputes(tmp_path: Path) -> None:
    from tokenomics.eval import champion2_map as M

    if _pointer(M.S7_PT) or _pointer(M.S6) or _pointer(M.HEAD) or _pointer(CB.EXP0197 / "rows.jsonl"):
        pytest.skip("checkpoints or EXP-0197's rows are LFS pointers here")
    out = tmp_path / "b"
    code = CB.run(out, workers=1, type_="ccx23", source_commit="", dataset="c2b-test", dry_run=True, horizon=12,
                  warmup=4, worlds=[CB.SURVIVED[0], CB.DEAD[0]], log=lambda s: None)
    assert code == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["status"] == "valid" and doc["reading"] in ("floor_caused", "inherited", "mixed")
    assert set(doc["worlds"]) == {CB.SURVIVED[0], CB.DEAD[0]} and doc["dead_world"]["world"] == CB.DEAD[0]
    assert CB.recompute(out) == []
