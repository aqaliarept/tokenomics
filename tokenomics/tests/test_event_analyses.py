"""Fund accounting from the store (add-event-store task 2.2, design.md D8): `fund_accounting.sql` equals
`eval/fund_trace.FundObserver` (budget, asked, granted, unmet, unspent) and, under a fund rule, the rule observer's
stage 2 and extra, cell by cell on recorded episodes (plain auction and producer turns, horizon 12, 12 producers)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tokenomics.eval.events import record, store
from tokenomics.eval.events.slice import FUND_SQL, Case

pytest.importorskip("duckdb")
from tokenomics.eval.events.slice import run_slice  # noqa: E402

PLAIN = (Case(3, "calm", 1, False), Case(4, "shocked", 1, True), Case(3, "calm", 2, True), Case(4, "shocked", 2, False))
RULED = (Case(3, "calm", 1, False, None, "cutoff_spill"), Case(4, "shocked", 1, True, None, "cutoff_spill"),
         Case(3, "calm", 2, True, None, "all_asks"), Case(4, "shocked", 2, False, None, "all_asks"))


@pytest.fixture(scope="module", params=["plain", "rule"])
def report(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp(request.param)
    rep = run_slice(out, PLAIN if request.param == "plain" else RULED, horizon=12, repeats=1, log=lambda *_: None)
    rep["out"], rep["kind"] = out, request.param
    return rep


def test_fund_sql_equals_the_observers_cell_by_cell(report: dict) -> None:
    parity = report["fund_parity"]
    assert parity["equal"], parity["mismatches"][:3]
    # 4 episodes x (ALL + 3 roles) x fields: 7 on today's rule, 5 under a rule
    assert parity["cells"] == 4 * 4 * (7 if report["kind"] == "plain" else 5)
    assert all(e["fund_observer_problems"] == 0 and e["fund_identity_misses"] == 0 for e in report["episodes"])


def test_the_equality_is_not_all_zero(report: dict) -> None:
    con = store.connect()
    store.attach_views(con, report["out"] / "parquet")
    q = f"SELECT sum(budget), sum(asked), sum(granted), sum(stage2), sum(extra) FROM ({FUND_SQL.read_text().rstrip().rstrip(';')}) WHERE role = 'ALL'"
    budget, asked, granted, stage2, extra = con.execute(q).fetchone()
    assert budget > 0 and asked > 0 and granted > 0 and stage2 > 0
    assert granted == stage2 + extra
    if report["kind"] == "plain":
        assert extra == 0
    else:
        assert extra > 0  # a rule adds tokens stage 2 left ungranted (or, for the ceiling, beyond the fund)


def test_the_sql_notices_a_changed_grant(report: dict, tmp_path: Path) -> None:
    con = store.connect()
    store.attach_views(con, report["out"] / "parquet")
    con.execute("CREATE OR REPLACE VIEW fund_grant AS SELECT * REPLACE (granted + 1 AS granted) FROM "
                f"read_parquet('{report['out'] / 'parquet' / 'fund_grant'}/*.parquet')")
    # an observer sum from the unchanged data no longer matches
    base = store.connect()
    store.attach_views(base, report["out"] / "parquet")
    rows = {int(e): (b, a, g) for e, role, b, a, g, *_ in base.execute(FUND_SQL.read_text()).fetchall()
            if role == "ALL"}
    changed = {int(e): (b, a, g) for e, role, b, a, g, *_ in con.execute(FUND_SQL.read_text()).fetchall()
               if role == "ALL"}
    assert rows != changed


# --- the slice driver (task 2.2) ---

EXP0139 = Path(__file__).resolve().parents[2] / "experiments/EXP-0139-m6-ttl-read/artifacts/run"
needs_exp0139 = pytest.mark.skipif(not (EXP0139 / "selection.json").exists() or (EXP0139 / "selection.json").stat().st_size < 10_000,
                                   reason="EXP-0139's run files are not checked out (git lfs pull)")


@needs_exp0139
def test_slice_jobs_are_the_registered_grid(tmp_path: Path) -> None:
    from tokenomics.train import m6_event_slice as es
    from tokenomics.train import m6_slack_read as sr

    jobs = es.slice_jobs(sr.load_selection(EXP0139 / "selection.json"), EXP0139 / "selection.json", tmp_path, "", "")
    by_size = {s: [j for j in jobs if int(j["size"]) == s] for s in (12, 42)}
    assert len(by_size[12]) == 48 * 2 * 2 * 2 and len(by_size[42]) == 4 * 1 * 1 * 2  # worlds x episodes x reps x arms
    assert {j["arm"] for j in jobs} == {"k5_rf5", "f40_v15"}
    assert {j["order_ttl"] for j in jobs} == {2} and {int(j["horizon"]) for j in by_size[12]} == {100}
    ids = [j["es_episode_id"] for j in jobs]
    assert len(set(ids)) == len(ids) and all(0 <= i < 2**64 for i in ids)  # unique 64-bit hashes
    assert ids == [record.episode_id("slice", json.dumps(list(es.tr.key(j)))) for j in jobs]
    assert {j["es_dataset"] for j in jobs} == {"slice"}
    assert sum(bool(j["es_twin"]) for j in jobs) == 4  # the overhead sample: first job per size and arm
    assert {j["es_reference"] for j in jobs} == {"exp0139"}


@needs_exp0139
def test_dry_run_ends_valid_and_recompute_matches(tmp_path: Path) -> None:
    from tokenomics.train import m6_event_slice as es

    out = tmp_path / "slice"
    common = ["--exp0139", str(EXP0139), "--out-dir", str(out)]
    code = es.main(["--mode", "run", "--dry-run", "--worlds", "12:2", "--horizon", "12", "--episodes", "1",
                    "--arms", "k5_rf5", "--workers", "1", *common])
    assert code == 0
    marker = json.loads((out / "run.exit").read_text())
    assert marker["exit_code"] == 0 and marker["format"] == "m6-event-slice-exit-v1"
    rep = json.loads((out / "report.json").read_text())
    assert rep["status"] == "valid" and rep["checks"]["problems"] == []
    assert rep["checks"]["neutrality"] == {"against_exp0139": 0, "against_twin": 4}  # off the registered horizon
    assert rep["checks"]["fund"]["sql_vs_observer_cells"] == 4 * 4 * 5  # 4 episodes x 4 scopes x 5 fields
    assert all(r["exact"] for r in rep["checks"]["replay"]) and len(rep["checks"]["replay"]) == 2
    assert rep["bytes_per_episode_total"] > 0 and "12/k5_rf5" in rep["overhead_per_size_arm"]
    assert es.main(["--mode", "recompute", *common]) == 0
    assert json.loads((out / "recompute.exit").read_text())["exit_code"] == 0
    # a changed dataset file is a MISMATCH
    victim = out / "dataset" / "episodes" / "seg_0000.parquet"
    victim.write_bytes(b"x" + victim.read_bytes())
    assert es.main(["--mode", "recompute", *common]) == 2


@needs_exp0139
def test_a_real_run_refuses_without_the_pins(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from tokenomics.train import m6_event_slice as es

    out = tmp_path / "refused"
    assert es.main(["--mode", "run", "--exp0139", str(EXP0139), "--out-dir", str(out)]) == 2
    err = capsys.readouterr().err
    assert "40-hex" in err and "--turn-models missing" in err
    marker = json.loads((out / "run.exit").read_text())
    assert marker["exit_code"] == 2 and marker["error"].startswith("refused")
    assert not (out / "episode_rows.jsonl").exists()


def test_a_real_run_refuses_a_host_that_is_not_x86(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.train import m6_event_slice as es
    from tokenomics.train import m6_slack_read as sr

    monkeypatch.setattr(sr, "host_arch", lambda: "aarch64")
    p = es.real_problems(EXP0139, "", "", "a" * 40, {})
    assert any("not x86" in x for x in p)
    p = es.real_problems(EXP0139, "", "", "a" * 40, {"worlds": [(12, 2)], "horizon": None})
    assert any("filter" in x for x in p)
