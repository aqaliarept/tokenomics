"""add-gate-v4 9.4c (ruling 20; `eval/reference_v4.py`): the labeller's reference rows on set v4 by D4's cut (every
gate world's episodes at 12, the first episode at 42), the job's rules (the set's partial delivery and accept slots),
the price and the line (15), and a one-play dry run whose row carries the after-W and block cells, passes the dataset
checks and recomputes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from tokenomics.eval import reference_v4 as R


def test_d4s_cut_on_set_v4() -> None:
    reg = R.registry()
    jobs = R.plan(reg)
    gates = [e for e in reg.entries if e.split == "development" and e.status == "gate"]
    want = sum(len(e.episode_seeds) for e in gates if e.size == 12) + sum(1 for e in gates if e.size == 42)
    assert len(jobs) == want and len({j["key"] for j in jobs}) == len(jobs)
    assert {j["world"] for j in jobs} == {e.id for e in gates}  # gate worlds only, no guard
    for j in jobs:
        e = R._entry(j["world"])
        assert j["entry"]["partial_delivery"] == e.config().partial_delivery == "by_part"
        assert j["slots"] == list(e.accept_slots) and j["subject"] == R.LABELLER
    assert len(R.timing_keys(jobs)) == 4  # one per size x regime


def test_the_price_and_the_line() -> None:
    jobs = [{"key": f"k{i}", "size": 42, "regime": "calm"} for i in range(12)]
    sp = R.price(jobs, {(42, "calm"): 1000.0}, "ccx33", done_cpu=1000.0, done_keys=["k0"])
    assert sp["cpu_s"] == 12000.0 and sp["longest_s"] == 2600.0 and R.LINE == 15.0 == sp["line"]
    wall = max(12000 / 8, 2600) * R.MARGIN + R.SETUP_S + R.TAIL_S
    assert abs(sp["estimate_vcpu_h"] - wall * 8 / 3600) < 2e-3 and sp["run"]
    assert not R.price(jobs, {(42, "calm"): 1000.0}, "ccx53")["run"]  # 32 vCPU over the longest play: over 15
    assert not R.price(jobs, {}, "ccx33")["run"]


def test_a_one_play_dry_run(tmp_path: Path) -> None:
    out = tmp_path / "ref"
    code = R.run(out, workers=1, type_="ccx33", source_commit="", dataset="ref-test", dry_run=True, horizon=35,
                 filters={"sizes": [12], "regimes": ["shocked"], "episodes_per_world": 1, "max_jobs": 1},
                 log=lambda s: None)
    assert code == 0, (out / "run_report.json").read_text()
    assert json.loads((out / "run_report.json").read_text())["status"] == "valid"
    (row,) = list(csv.DictReader((out / R.REFERENCE).open()))
    assert row["subject"] == R.LABELLER and row["warmup_cycles"] == "30" and row["b31_50_units"] != ""
    assert R.recompute(out) == []


def test_the_reference_row_merges_into_a_v4_report(tmp_path: Path) -> None:
    """`gate --mode reference` on a dry v4 report of the same world-episode: the report reads every row after W,
    references included, so the labeller's row carries the after-W and block cells (`gate.after_warmup`); the
    decision is unchanged and the verdict gains the `reference` section."""
    from tokenomics.eval import gate_cli as g
    from tokenomics.eval import report_v4 as V

    filters = {"sizes": [12], "families": ["ws_heavy"], "regimes": ["shocked"], "max_worlds": 1,
               "episodes_per_world": 1}
    rep = tmp_path / "rv4"
    assert V.run(rep, workers=1, type_="ccx33", source_commit="", dataset="rv4-test", dry_run=True, horizon=35,
                 filters=filters, subject="baseline:entity_planner/even_split", log=lambda s: None) == 0
    ref = tmp_path / "ref"
    assert R.run(ref, workers=1, type_="ccx33", source_commit="", dataset="ref-test", dry_run=True, horizon=35,
                 filters={"sizes": [12], "regimes": ["shocked"], "episodes_per_world": 1, "max_jobs": 1},
                 log=lambda s: None) == 0
    assert g.merge_reference(rep / V.REPORT, ref / R.REFERENCE, log=lambda s: None) == 0
    assert set(json.loads((rep / V.REPORT / "verdict.json").read_text())["reference"]) == {R.LABELLER}
