"""Retired pre-registrations (adopt-budget-first-fund D1.2, ADR-0068): v35 and v36 pin the planner cap that ADR-0068
removed. Their pin checks pass only through `train/registry/retired.json` (and fail without it); their drivers refuse
a real references / run / recompute and a freeze with a message naming the run commit; only v35 and v36 are retired.
The pins of v21 to v34 are checked by each driver's own test file."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tokenomics.train import m6_fund_budget_first as bf
from tokenomics.train import m6_fund_budget_first_cap as cap
from tokenomics.train import retired as rt

REPO = Path(__file__).resolve().parents[2]
EXP0143 = REPO / "experiments" / "EXP-0143-m6-fund-rule" / "artifacts" / "run"
EXP0144 = REPO / "experiments" / "EXP-0144-m6-fund-budget-first" / "artifacts" / "run"
RECORDED = {"v35": ("EXP-0144", "7a0874a6ec2fc654ee08fc257b3b5f1ea5b09c43", bf.PREREG_V35_SHA256),
            "v36": ("EXP-0145", "417ecd4076251878b1f40c63b9046dcbc8f47783", cap.PREREG_V36_SHA256)}


def test_only_v35_and_v36_are_retired_each_with_its_record() -> None:
    doc = json.loads(rt.RETIRED_PATH.read_text())
    assert doc["format"] == rt.FORMAT and set(doc["versions"]) == {"v35", "v36"}
    for v, (exp, commit, sha) in RECORDED.items():
        rec = rt.record(v)
        assert rec is not None and (rec["experiment"], rec["run_commit"], rec["prereg_sha256"]) == (exp, commit, sha)
        assert rec["decision"] == "ADR-0068"
    assert rt.record("v34") is None


def test_the_pin_checks_pass_with_the_record() -> None:
    assert bf.prereg_problems() == [] and cap.prereg_problems() == []


def test_the_pin_checks_fail_without_the_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = tmp_path / "retired.json"
    empty.write_text(json.dumps({"format": rt.FORMAT, "versions": {}}))
    monkeypatch.setattr(rt, "RETIRED_PATH", empty)
    assert bf.prereg_problems() and cap.prereg_problems()  # the code no longer matches v35 / v36


def test_a_record_naming_another_sha_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = json.loads(rt.RETIRED_PATH.read_text())
    doc["versions"]["v35"]["prereg_sha256"] = "0" * 64
    bad = tmp_path / "retired.json"
    bad.write_text(json.dumps(doc))
    monkeypatch.setattr(rt, "RETIRED_PATH", bad)
    assert any("retirement record names" in p for p in bf.prereg_problems())
    assert cap.prereg_problems() == []


def test_the_retired_v35_driver_refuses_a_real_run_and_a_freeze(tmp_path: Path,
                                                                  capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "o"
    code = bf.main(["--mode", "run", "--exp0143", str(EXP0143), "--out-dir", str(out), "--source-commit", "x"])
    msg = rt.refusal("v35")
    assert code == bf.INVALID_EXIT and msg in capsys.readouterr().err
    assert "7a0874a6ec2fc654ee08fc257b3b5f1ea5b09c43" in msg and "ADR-0068" in msg and "EXP-0144" in msg
    assert json.loads((out / "run.exit").read_text())["error"] == f"refused: {msg}"
    for mode in ("references",):
        assert bf.main(["--mode", mode, "--exp0143", str(EXP0143), "--out-dir", str(out)]) == bf.INVALID_EXIT
    with pytest.raises(ValueError, match="never re-frozen"):
        bf.freeze(EXP0143, "", "")
    bf.retired_refusal(dry_run=True)  # dry runs stay


def test_the_retired_v35_driver_refuses_a_real_recompute(tmp_path: Path) -> None:
    out = tmp_path / "o"
    out.mkdir()
    (out / bf.READING_FILE).write_text("{}")
    (out / bf.RUN_FILE).write_text(json.dumps({"dry_run": False}))
    with pytest.raises(ValueError, match="v35 is retired"):
        bf.recompute(out, exp0143=EXP0143)


def test_the_retired_v36_driver_refuses_every_mode(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    msg = rt.refusal("v36")
    assert "417ecd4076251878b1f40c63b9046dcbc8f47783" in msg and "EXP-0145" in msg
    for mode in ("references", "run", "recompute"):
        out = tmp_path / mode
        code = cap.main(["--mode", mode, "--exp0144", str(EXP0144), "--exp0143", str(EXP0143), "--out-dir", str(out),
                         *(["--dry-run"] if mode != "recompute" else [])])
        assert code == cap.INVALID_EXIT and msg in capsys.readouterr().err, mode
        assert json.loads((out / f"{mode}.exit").read_text())["error"] == f"refused: {msg}"
    assert cap.main(["--mode", "freeze", "--exp0144", str(EXP0144), "--exp0143", str(EXP0143)]) == cap.INVALID_EXIT
