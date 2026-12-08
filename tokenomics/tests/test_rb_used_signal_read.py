"""The use-factor read (rebuild ruling 58, EXP-0167): jobs and the neutrality sample, the reading's naming, a play's
signal check and a tiny dry run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tokenomics.eval import rb_used_signal_read as us


def test_jobs_both_variants_and_the_neutrality_sample() -> None:
    js = us.jobs(us.HORIZON, None)
    var = [j for j in js if j["signal"] in us.VARIANTS]
    rec = [j for j in js if j["signal"] == us.RECEIPTS]
    assert len(var) == 3 * 6 * 83 and all(j["mechanism"] == us.RECEIPTS for j in js)
    keys = us.neutral_keys([j for j in var if j["signal"] == "asked"])
    assert len(rec) == 6 * len(keys) and {us._key(j) for j in rec} == set(keys)
    fam = {f"{j['family']}/{j['regime']}" for j in var}
    assert len(keys) >= len(fam)
    assert len({j["job_id"] for j in js}) == len(js)


def _r(arm: str, w: str, units: float, signal: str, dead: bool = False, stack: str = "present") -> dict:
    return {"job_id": f"{signal}|{arm}|{w}|1", "arm": arm, "world": w, "episode": 1, "family": "ws_loaded",
            "regime": "calm", "units": units, "dead": dead, "stack": stack, "size": 12, "signal": signal,
            "signal_in_force": signal, "reported": {"cap_end": 100}, "full_share": 0.9, "worst_fill": 0.8}


def test_against_receipts_reads_variant_minus_receipts() -> None:
    rec = {f"w{i}|1": _r("p", f"w{i}", 1000.0, us.RECEIPTS) for i in range(4)}
    var = {f"w{i}|1": _r("p", f"w{i}", 1000.0 - d, "asked", dead=(i == 0)) for i, d in enumerate((100, 120, 90, 110))}
    a = us.against_receipts(rec, var, sorted(rec))
    assert a["label"] == "loses" and a["d"] == pytest.approx(-105.0)
    assert a["deaths"]["dead_under_variant_only"] == ["w0|1"]
    assert a["ratio_variant_over_receipts"]["units"] == pytest.approx(3580 / 4000)


def test_a_row_under_another_signal_is_invalid() -> None:
    row = _r("p", "w0", 10.0, "asked") | {"signal_in_force": us.RECEIPTS}
    plan = [{k: row[k] for k in ("job_id", "arm", "stack", "signal", "size", "world", "episode", "family", "regime")}]
    rd = us.reading([row], plan, check_neutral=False)
    assert rd["status"] == "invalid" and "ran under" in rd["invalid"][0]


def test_a_tiny_dry_run_reads_valid(tmp_path: Path) -> None:
    assert us.main(["--mode", "run", "--dry-run", "--worlds-12", "1", "--horizon", "3", "--out-dir", str(tmp_path)]) == 0
    rd = json.loads((tmp_path / "reading.json").read_text())
    assert rd["status"] == "valid" and set(rd["cells"]) == set(us.VARIANTS)
    rows = [json.loads(x) for x in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert {r["signal_in_force"] for r in rows} == set(us.SIGNALS)
    assert all("raw" in r["tiers"] and "asks" in r["restoration"] and r["burn"]["budget"] > 0 for r in rows)
    assert all(0 <= r["burn"]["burnt"] for r in rows) and "burnt_share" in rd["fund_tables"]["present/burnt"]["risk"]
    assert us.main(["--mode", "recompute", "--out-dir", str(tmp_path)]) == 0


def test_the_size_prices_each_job_at_its_own_exp0165_play() -> None:
    js = us.jobs(us.HORIZON, None)
    pr = us.job_prices()
    p = us.size_plan(js, "ccx23", pr)
    assert p["jobs"] == len(js) == 3 * 6 * 83 + 30 and p["guard_vcpu_h"] <= us.ALLOWANCE and p["run"]
    assert not us.size_plan(js[:1], "ccx23", {})["run"]
