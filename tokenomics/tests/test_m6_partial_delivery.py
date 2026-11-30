"""The partial-delivery read's driver (add-partial-delivery task 1.3; design.md D5, D6; pre-registration v38)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tokenomics.train import m6_partial_delivery as m
from tokenomics.train import m6_slack_read as sr

REPO = Path(__file__).resolve().parents[2]
EXP0144 = REPO / "experiments" / "EXP-0144-m6-fund-budget-first" / "artifacts" / "run"
EXP0146 = REPO / "experiments" / "EXP-0146-m6-ttl-budget-first" / "artifacts" / "run"
HAVE = (EXP0144 / m.SELECTION_FILE).exists() and (EXP0146 / m.ROWS).exists() and (
    EXP0146 / m.ROWS).stat().st_size > 1_000_000


def _doc() -> Any:
    return sr.load_selection(EXP0144 / m.SELECTION_FILE)


def test_the_v38_pin_holds() -> None:
    assert m.prereg_problems() == []


@pytest.mark.parametrize("module,name", [("tokenomics.eval.baselines", "ordering_even_split"),
                                         ("tokenomics.eval.baselines", "ordering_proportional"),
                                         ("tokenomics.train.m6_fund_confirm", "_recording")])
def test_v38_notices_a_changed_helper(module: str, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review fix 1: the splitting orderers and the recording seam are hashed; another body voids v38."""
    import importlib

    def other(*args: Any, **kwargs: Any) -> None:  # a different source
        return None

    monkeypatch.setattr(importlib.import_module(module), name, other)
    assert any("code_fingerprints.rule" in p for p in m.prereg_problems())


@pytest.mark.skipif(not HAVE, reason="EXP-0144 / EXP-0146 run files are not lfs-pulled")
def test_the_full_job_list_and_its_cuts() -> None:
    """D5 / sizing.md: 12 producers 768 (MWWk 192 x 2 rules, each splitting orderer 96 x 2 rules), 42 producers 288,
    the learned stack's 8 neutrality jobs; the cuts drop 42's second splitting orderer, then 42 whole."""
    jobs = m.read_jobs(_doc(), EXP0144 / m.SELECTION_FILE, dict(m.HORIZONS), "t", "s")
    count: dict[tuple[int, str], int] = {}
    for j in jobs:
        c = (int(j["size"]), str(j[m.ORDERER_FIELD]))
        count[c] = count.get(c, 0) + 1
    assert count == {(12, m.MWWK): 384, (12, m.EVEN): 192, (12, m.PROP): 192, (42, m.MWWK): 96, (42, m.EVEN): 96,
                     (42, m.PROP): 96, (12, m.LEARNED): 8}
    assert len({m.key(j) for j in jobs}) == len(jobs) == 1064
    assert all(j[m.RULE_FIELD] == m.BY_PART and j["arm"] == m.V15 for j in jobs if j[m.ORDERER_FIELD] == m.LEARNED)
    assert all(int(j["replicate"]) == 0 for j in jobs if j[m.ORDERER_FIELD] in m.SPLITTERS)
    cut1 = m.read_jobs(_doc(), EXP0144 / m.SELECTION_FILE, dict(m.HORIZONS), "t", "s", cuts=["42:proportional"])
    assert len(cut1) == 1064 - 96
    cut2 = m.read_jobs(_doc(), EXP0144 / m.SELECTION_FILE, dict(m.HORIZONS), "t", "s", cuts=list(m.CUTS))
    assert len(cut2) == 768 + 8 and {int(j["size"]) for j in cut2} == {12}


def _timing(secs: float) -> dict[str, Any]:
    cells = {m.cell_name(s, o, r): {"recorded_s": secs * (4 if s == 42 else 1), "plain_s": secs}
             for s in m.SIZES for o in m.ORDERERS for r in m.RULES}
    cells[m.cell_name(12, m.LEARNED, m.BY_PART)] = {"recorded_s": secs, "plain_s": secs}
    return {"cells": cells}


@pytest.mark.skipif(not HAVE, reason="EXP-0144's selection is not lfs-pulled")
def test_the_size_rule_cuts_in_order_and_refuses_below_the_floor() -> None:
    def jobs_for(cuts: Any) -> Any:
        return m.read_jobs(_doc(), EXP0144 / m.SELECTION_FILE, dict(m.HORIZONS), "", "", cuts=cuts)

    small = m.size_plan(_timing(1.0), 0.0, 32, jobs_for)
    assert small["run"] and small["cuts"] == []
    # CPU-s per unit of job cost: 2,032 uncut, 1,632 without 42's proportional, 832 with 12 producers only; the run
    # fits when 1.5 x (CPU-s + 32 x 145 s) / 3600 <= 15, i.e. CPU-s <= 31,360
    one = m.size_plan(_timing(17.0), 0.0, 32, jobs_for)
    assert one["run"] and one["cuts"] == ["42:proportional"]
    two = m.size_plan(_timing(30.0), 0.0, 32, jobs_for)
    assert two["run"] and two["cuts"] == ["42:proportional", "42:whole"]
    assert m.size_plan(_timing(1.0), 14.9, 32, jobs_for)["run"] is False  # the tranche is nearly spent
    big = m.size_plan(_timing(600.0), 0.0, 32, jobs_for)
    assert not big["run"] and len(big["tried"]) == len(m.CUTS) + 1
    gap = _timing(1.0)
    del gap["cells"][m.cell_name(42, m.EVEN, m.BY_PART)]
    assert m.size_plan(gap, 0.0, 32, jobs_for)["run"] is False


def _row(job: dict[str, Any], **kw: Any) -> dict[str, Any]:
    r = {"world": job["world"], "episode": str(job["episode"]), "replicate": str(job["replicate"]), "arm": job["arm"],
         m.TTL_FIELD: "2", m.MECH_FIELD: m.MECHANISM, m.ORDERER_FIELD: job[m.ORDERER_FIELD],
         m.RULE_FIELD: job[m.RULE_FIELD], "horizon": str(job["horizon"]), "bf_twin": "false",
         m.RULE_IN_FORCE: job[m.RULE_FIELD], "bf_mechanism_in_force": m.MECHANISM, "demand_digest": "d",
         "shock_digest": "s"}
    return {**r, **kw}


@pytest.mark.skipif(not HAVE, reason="EXP-0144's selection is not lfs-pulled")
def test_a_play_under_another_rule_than_its_job_is_invalid() -> None:
    """Ruling 2c: the rule in force, read from the system at reset, must be the job's."""
    jobs = [{**j, "bf_twin": False} for j in m.read_jobs(
        _doc(), EXP0144 / m.SELECTION_FILE, {12: 12, 42: 12}, "", "", worlds={12: 1}, episodes=1, replicates=[0],
        orderers=[m.EVEN], learned=False)]
    rows = [_row(j) for j in jobs]
    red = m.reduce_rows(rows, jobs)
    assert not any("another rule" in p for p in red.problems())
    rows[0] = {**rows[0], m.RULE_IN_FORCE: m.ALL_OR_NOTHING if rows[0][m.RULE_FIELD] == m.BY_PART else m.BY_PART}
    assert any("another rule than their job (ruling 2c)" in p for p in m.reduce_rows(rows, jobs).problems())


@pytest.mark.skipif(not HAVE, reason="EXP-0144's selection is not lfs-pulled")
def test_mwwk_rows_must_agree_between_the_rules() -> None:
    jobs = [{**j, "bf_twin": False} for j in m.read_jobs(
        _doc(), EXP0144 / m.SELECTION_FILE, {12: 12, 42: 12}, "", "", worlds={12: 1}, episodes=1, replicates=[0],
        orderers=[m.MWWK], learned=False)]
    rows = [_row(j, units="5.0") for j in jobs]
    red = m.reduce_rows(rows, jobs)
    assert red.neutral["mww_pairs"] == 1 and not any("between the two rules" in p for p in red.problems())
    rows[1] = {**rows[1], "units": "6.0"}
    assert any("MWWk rows that differ between the two rules" in p for p in m.reduce_rows(rows, jobs).problems())


@pytest.mark.skipif(not HAVE, reason="EXP-0144 / EXP-0146 run files are not lfs-pulled")
def test_an_mwwk_job_under_the_rule_equals_its_exp0146_row(tmp_path: Path) -> None:
    """D5 neutrality at the registered horizon: the hand-written stack routes whole, so under by_part its row equals
    its EXP-0146 TTL-2 row (timing and the drivers' own fields aside); the rule in force is by_part."""
    pytest.importorskip("duckdb")
    jobs = m.with_ids(m.read_jobs(_doc(), EXP0144 / m.SELECTION_FILE, dict(m.HORIZONS), "", "", worlds={12: 1},
                                  episodes=1, replicates=[0], orderers=[m.MWWK], rules=[m.BY_PART], learned=False),
                      tmp_path, "t")
    job = {**jobs[0], "bf_twin": False}
    row = m.play_job(job)
    assert row[m.RULE_IN_FORCE] == m.BY_PART and row["bf_mechanism_in_force"] == m.MECHANISM
    ref = m.load_references(EXP0146, {m.ref_key(job)})[m.ref_key(job)]
    assert m.row_diff(row, ref) == []


@pytest.mark.skipif(not HAVE, reason="EXP-0144 / EXP-0146 run files are not lfs-pulled")
def test_a_dry_run_is_valid_the_splitting_orderers_split_and_recompute_matches(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    out = tmp_path / "run"
    kw: dict[str, Any] = dict(exp0144=EXP0144, exp0146=EXP0146, turn_models="", start_models="", workers=1,
                              dry_run=True, worlds={12: 1}, horizon=8, episodes=1, no_learned=True)
    assert m.run(out, upload=str(tmp_path / "bucket" / "pd"), segment_rows=4, log=lambda s: None, **kw) == 0
    doc = json.loads((out / m.READING_FILE).read_text())
    assert doc["status"] == "valid" and doc["dry_run"] and doc["note"] == "dry run: not a reading"
    assert doc["neutrality"]["mww_pairs"] == 2
    rows = [json.loads(x) for x in (out / m.ROWS_FILE).read_text().splitlines() if x.strip()]
    assert all(r[m.RULE_IN_FORCE] == r[m.RULE_FIELD] for r in rows)
    split = [r for r in rows if r[m.ORDERER_FIELD] in m.SPLITTERS]
    assert split and all(float(r["trace_split_share_consumer"]) > 0.5 for r in split)
    assert all(float(r["pd_wasted_units_consumer"]) == 0 for r in split if r[m.RULE_FIELD] == m.BY_PART)
    assert m.recompute(out, exp0144=EXP0144, exp0146=EXP0146, log=lambda s: None) == 0
    assert (out / "RESULT.md").read_text().splitlines()[0] == m.RESULT_MARKER


@pytest.mark.skipif(not HAVE, reason="EXP-0144 / EXP-0146 run files are not lfs-pulled")
def test_a_real_run_refuses_without_sizes_or_with_a_filter(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "o"
    code = m.main(["--mode", "run", "--exp0144", str(EXP0144), "--exp0146", str(EXP0146), "--out-dir", str(out),
                   "--source-commit", "0" * 40, "--dataset", "x", "--horizon", "12"])
    err = capsys.readouterr().err
    assert code == m.INVALID_EXIT and "a real run needs --sizes" in err and "a filter is set" in err
    assert json.loads((out / "run.exit").read_text())["exit_code"] == m.INVALID_EXIT
