"""The fund signal read (rebuild ruling 56; EXP-0165): paired reading, R, fund tables, size cut order, a dry run."""

from __future__ import annotations

import json

import pytest

from tokenomics.eval import rb_fund_signal_read as fs


def _row(world: str, units: float, dead: bool = False, cap: float = 100.0, arm: str = fs.PRESENT) -> dict:
    return {"world": world, "episode": 1, "arm": arm, "units": units, "dead": dead, "reported": {"cap_end": cap},
            "full_share": 0.9, "worst_fill": 0.8}


def test_paired_signal_labels_and_ratios() -> None:
    keys = [f"w{i}|1" for i in range(5)]
    cut = {k: _row(k[:2], 1000) for k in keys}
    rec = {k: _row(k[:2], 1100 + i, cap=120) for i, k in enumerate(keys)}
    r = fs.paired_signal(cut, rec, keys)
    assert r["label"] == "gains" and r["ratio_receipts_over_cutoff"]["cap_end"] == pytest.approx(1.2)
    rec2 = dict(rec) | {keys[0]: _row("w0", 10, dead=True)}
    r2 = fs.paired_signal(cut, rec2, keys)
    assert r2["deaths"]["dead_under_receipts_only"] == [keys[0]]
    assert fs.paired_signal(cut, {k: _row(k[:2], 1000 + (1 if i % 2 else -1)) for i, k in enumerate(keys)},
                            keys)["label"] == "level"
    assert fs.paired_signal(cut, rec, keys[:1])["label"] == "undefined"


def test_r_is_the_best_member_ties_to_the_smallest_arm() -> None:
    rows = [_row("w", 10, arm="ref:b"), _row("w", 12, arm="ref:c"), _row("w", 12, arm="ref:a")]
    assert fs._r_of(rows)["arm"] == "ref:a"


def test_the_fund_table_counts_starved_intermediates() -> None:
    q = {"raw": 0.6, "intermediate": 0.03, "final": 0.37, "raw_cutoff": 5.0}
    ok = dict(q, intermediate=0.2, raw=0.43)
    def r(last):  # type: ignore[no-untyped-def]
        return {"fund": {"quarters": [ok, ok, ok, last], "unspent": {"raw": 0.5, "intermediate": 0.0, "final": 0.0},
                         "input_units": 10, "input_units_unfunded": 2, "investment_asks": 3,
                         "investment_asks_unfunded": 1, "intermediates_last_quarter": last["intermediate"]}}
    t = fs.fund_table([r(q), r(ok)])
    assert t["intermediates_starved"] == 1 and t["input_units_unfunded"] == 4 and t["unspent_by_tier"]["raw"] == 0.5


def test_the_size_cuts_42_first_and_never_12() -> None:
    js = [{"size": 12, "stack": "member", "job_id": f"a{i}"} for i in range(10)] + \
        [{"size": 42, "stack": "stage_b", "job_id": "b"}, {"size": 42, "stack": "present", "job_id": "c"}]
    pr = {"12/member": 10.0, "42/stage_b": 1e6, "42/present": 10.0}
    p = fs.size_plan(js, "ccx23", pr)
    assert p["cuts"] == ["42:stage_b"] and p["run"] and "c" in p["job_ids"] and "b" not in p["job_ids"]
    p2 = fs.size_plan(js, "ccx23", pr | {"42/present": 1e6})
    assert p2["cuts"] == ["42:stage_b", "42:all"] and all(j.startswith("a") for j in p2["job_ids"])


def test_a_dry_run_and_its_recompute(tmp_path) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("scipy")
    pytest.importorskip("torch")
    if not (fs.ATT4 / "grid" / "choice.json").exists():
        pytest.skip("EXP-0159 attempt 4's records are not present (git lfs pull)")
    out = tmp_path / "dry"
    assert fs.main(["--mode", "run", "--dry-run", "--worlds-12", "1", "--worlds-42", "0", "--horizon", "12",
                    "--out-dir", str(out)]) == 0
    d = json.loads((out / "reading.json").read_text())
    assert d["status"] == "valid" and set(d["cells"]) == {"R", "present", "stage_b"}
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert {r["mechanism"] for r in rows} == set(fs.MECHS) and all("fund" in r for r in rows)
    assert fs.main(["--mode", "recompute", "--out-dir", str(out)]) == 0
