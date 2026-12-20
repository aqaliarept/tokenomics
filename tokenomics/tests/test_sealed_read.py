"""add-sealed-read-v4 1.1 (D2, D4): the sealed read's plan (the roster, `s7` and its twins on every sealed world-episode
of set v4.1: 32,576 jobs), a dry run on development worlds valid, a sealed world refused under `--dry-run`, a run
without a pending ledger entry refused before any world is played, a fourth entry refused."""

from __future__ import annotations

import collections
import json
from pathlib import Path

import pytest

from tokenomics.eval import buffer_check as B
from tokenomics.eval import sealed_read as S

REPO = Path(__file__).resolve().parents[2]
S6 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt"
HEAD = REPO / "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt"
V41 = REPO / "openspec/changes/add-run-down-tie-reference/candidate/side_effect_params_v4_1.json"


def _pointer(p: Path) -> bool:
    return not p.is_file() or p.read_bytes()[:3] == b"ver"


def _ledger(tmp: Path, entries: list[dict]) -> Path:
    p = tmp / "ledger.json"
    p.write_text(json.dumps({"format": S.LEDGER_FORMAT, "set": "v4.1", "entries": entries}))
    return p


def test_the_sealed_plan() -> None:
    reg = B.registry()
    jobs = S.plan(reg, "sealed", str(S.S7_PT))
    c = collections.Counter((j["size"], j["kind"], bool(j.get("twin"))) for j in jobs)
    assert len(jobs) == 32576 and len({j["key"] for j in jobs}) == len(jobs)
    assert c[(12, "arm", False)] == c[(42, "arm", False)] == 256 and c[(12, "arm", True)] == c[(42, "arm", True)] == 160
    assert all(reg.entry(j["world"]).split == "sealed" for j in jobs)
    assert not any(j["kind"] == "labeller" for j in jobs)


def test_the_ledger_refusals(tmp_path: Path) -> None:
    ok = {"status": "pending", "candidate_sha256": "c", "preregistration_sha256": "p"}
    assert S.ledger_problems(_ledger(tmp_path, [ok]), "c", "p") == []
    assert S.ledger_problems(_ledger(tmp_path, []), "c", "p")  # no pending entry
    assert S.ledger_problems(_ledger(tmp_path, [ok | {"candidate_sha256": "x"}]), "c", "p")  # another candidate
    closed = {"status": "closed", "candidate_sha256": "c", "preregistration_sha256": "p", "verdict": "reject"}
    fourth = S.ledger_problems(_ledger(tmp_path, [closed, closed, closed, ok]), "c", "p")
    assert any("at most 3" in x for x in fourth)
    assert S.ledger_problems(tmp_path / "missing.json", "c", "p")


def test_a_sealed_world_is_refused_under_dry_run(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="never plays a sealed world"):
        S.run(tmp_path / "x", workers=1, type_="ccx53", source_commit="", s7=str(S.S7_PT), head=str(HEAD),
              s6=str(S6), params=str(V41), prereg=None, manifest=None, dry_run=True, horizon=12,
              filters={"split": "sealed"}, log=lambda s: None)


def test_a_real_read_refuses_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--split needs --dry-run"):
        S.run(tmp_path / "x", workers=1, type_="ccx53", source_commit="a" * 40, s7=str(S.S7_PT), head=str(HEAD),
              s6=str(S6), params=str(V41), prereg=None, manifest=None, filters={"split": "development"},
              log=lambda s: None)
    assert not (tmp_path / "x").exists()


def test_the_check_summary_names_s7_only_where_it_plays() -> None:
    """The review of e9680348: EXP-0193 / EXP-0195's committed `checks` hold no `s7` key; their recomputes compare."""
    assert "s7" not in B.check_problems([], [], False)[1]
    c = {"key": "k", "kind": "check_s7", "world": "w", "episode": 0, "subject": "check:s7", "replicate": 0}
    assert B.check_problems([c], ["k"], False)[1]["s7"] == 1


def test_the_reading_names_no_world() -> None:
    """D4: cells carry counts of worlds below 1.0, failing clauses their cell value, line and count, no world id."""
    from types import SimpleNamespace as N

    reg = B.registry()
    g = next(e for e in reg.entries if e.status == "gate" and e.size == 12 and e.regime == "calm")
    cell = N(size=12, regime="calm", mean_ratio=1.02, worst_fill_ratio=1.0)
    rep = N(regimes=[cell], guards=[], overall="reject",
            worlds=[N(world=g.id, gating=True, ratio=0.97)],
            clauses=[N(clause="no_losing_world", passed=False,
                       failures=[N(world=g.id, size=None, regime=None, detail="d", value=0.97, threshold=1.0)]),
                     N(clause="margin", passed=False,
                       failures=[N(world=None, size=12, regime="calm", detail="d", value=1.02, threshold=1.05)])])
    cells, failing = S.read_cells(rep), S.read_failing(rep)
    assert cells == {"gate_12_calm": {"ratio": 1.02, "worst_fill": 1.0, "worlds_below_1": 1}}
    assert failing["failing"] == {"no_losing_world": {"gate_12_calm": {"value": None, "line": 1.0, "failing_worlds": 1}},
                                  "margin": {"gate_12_calm": {"value": 1.02, "line": 1.05, "failing_worlds": 0}}}
    assert g.id not in json.dumps([cells, failing])


def test_a_real_read_without_a_pending_entry_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if _pointer(S.S7_PT) or _pointer(S6) or _pointer(S.EXP0195_ROWS) or _pointer(B.EXP0190_EPISODES):
        pytest.skip("checkpoints or reference rows are LFS pointers here")
    monkeypatch.setattr(S, "PARAMS_V4_1", V41)  # the packaged file stands in before the freeze
    note, man = tmp_path / "note.md", tmp_path / "manifest.json"
    note.write_text("pre-registration\n")
    man.write_text("{}")
    led = _ledger(tmp_path, [{"status": "closed", "candidate_sha256": S.S7_SHA256,
                              "preregistration_sha256": "p", "verdict": "accept"}])
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="sealed ledger refuses"):
        S.run(out, workers=1, type_="ccx53", source_commit="a" * 40, s7=str(S.S7_PT), head=str(HEAD), s6=str(S6),
              params=str(V41), prereg=str(note), manifest=str(man), ledger=led, log=lambda s: None)
    assert not (out / "plan.json").exists()  # refused before anything is played or written


def test_a_dry_run_on_development_worlds(tmp_path: Path) -> None:
    if _pointer(S6) or _pointer(S.S7_PT):
        pytest.skip("checkpoints are LFS pointers here")
    out = tmp_path / "sr"
    code = S.run(out, workers=1, type_="ccx53", source_commit="", s7=str(S.S7_PT), head=str(HEAD), s6=str(S6),
                 params=str(V41), prereg=None, manifest=None, dataset="sr-test", dry_run=True, horizon=12,
                 filters={"sizes": [12], "families": ["sparse_wide"], "regimes": ["shocked"], "max_worlds": 1,
                          "episodes_per_world": 1, "max_members": 3, "member_checks": 1, "s6_checks": 1,
                          "s7_checks": 1}, log=lambda s: None)
    assert code == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["status"] == "valid" and doc["split"] == "development" and doc["member_rows"] == 3
    assert doc["candidate_rows"] == 2  # the candidate and its twin, recorded
    assert (out / "checks_passed.json").is_file()
    assert S.recompute(out) == []
