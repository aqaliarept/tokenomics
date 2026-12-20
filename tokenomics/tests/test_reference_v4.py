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
    """The 9.4c review: the 42 plays in rounds of max(the slowest timing play at 42 x 2.25, 2,670 s); the 12 plays at
    their measured seconds over the workers; plus the timing round's wall."""
    import math

    jobs = [{"key": f"a{i}", "size": 42, "regime": "calm"} for i in range(12)] + [
        {"key": f"b{i}", "size": 12, "regime": "calm"} for i in range(64)]
    secs = {(42, "calm"): 1000.0, (12, "calm"): 14.0}
    sp = R.price(jobs, secs, "ccx33", done_cpu=1014.0, done_keys=["a0", "b0"], timing_wall_s=1000.0)
    assert sp["plays42_rest"] == 11 and sp["rounds42"] == math.ceil(11 / 8) == 2
    assert sp["round42_s"] == 2670.0  # 1,000 x 2.25 = 2,250 < EXP-0182's slowest
    wall = (1000 + 2 * 2670 + 63 * 14 / 8) * R.MARGIN + R.SETUP_S + R.TAIL_S
    assert abs(sp["estimate_vcpu_h"] - wall * 8 / 3600) < 2e-3 and R.LINE == 25.0 == sp["line"]  # ruling 22
    slow = R.price(jobs, {(42, "calm"): 2000.0, (12, "calm"): 14.0}, "ccx33", done_keys=["a0"])
    assert slow["round42_s"] == 4500.0  # a slow timing play x 2.25 sets the round
    assert not R.price(jobs, secs, "ccx53", timing_wall_s=1000.0)["run"]  # 32 vCPU pay for the long rounds: over 25
    at = 25.0 * 3600 / 8 - R.SETUP_S - R.TAIL_S  # the wall that bills exactly the line on a ccx33
    one = [{"key": "k", "size": 12, "regime": "calm"}]
    assert not R.price(one, {(12, "calm"): 1.0}, "ccx33", timing_wall_s=at / R.MARGIN + 10)["run"]  # just over 25
    assert R.price(one, {(12, "calm"): 1.0}, "ccx33", timing_wall_s=at / R.MARGIN - 10)["run"]
    assert not R.price(jobs, {}, "ccx33")["run"]


def test_the_copied_play_is_pinned_to_its_original() -> None:
    """The 9.4c review: `play_reference` is `gate_v4_labeller.play_labeller` plus the observer and the v4 entry; an edit
    of the original fails here until the copy is reviewed against it."""
    import hashlib
    import inspect

    from tokenomics.eval import gate_v4_labeller as LB

    assert hashlib.sha256(inspect.getsource(LB.play_labeller).encode()).hexdigest() == PLAY_LABELLER_SHA256


PLAY_LABELLER_SHA256 = "d6ff06b1a9c8a382ebad70034718d8c25338330a93078c3d81bee9e0a7a0bd17"  # gate_v4_labeller at 0a88560d


def test_a_real_run_refuses_a_short_commit_and_recompute_without_rows(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(ValueError, match="40-hex"):
        R.run(tmp_path / "x", workers=1, type_="ccx33", source_commit="abc", log=lambda s: None)
    assert not (tmp_path / "x").exists()
    out = tmp_path / "empty"
    out.mkdir()
    (out / "plan.json").write_text(json.dumps({"pins": {"jobs": ["k"], "dataset": "d"}}))
    assert R.recompute(out) == ["no rows"]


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
