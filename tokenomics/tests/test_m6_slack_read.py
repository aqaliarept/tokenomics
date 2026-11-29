"""The capacity slack read's driver (add-capacity-slack-read tasks 1.3 and 1.4): readings on synthetic rows, validity (D8),
the size rule, the refusals, the jobs on EXP-0139's selection, a dry run end to end with an injected job (no torch;
the real replay is the early check in notes/1.3.md), and the pinned pre-registration v30 with its refusals (1.4)."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tokenomics.eval import slack_trace as stc
from tokenomics.eval.routing_trace import LOSS_REASONS
from tokenomics.train import m6_slack_read as sr
from tokenomics.train import m6_ttl_read as tr

REPO = Path(__file__).resolve().parents[2]
EXP0139 = REPO / "experiments/EXP-0139-m6-ttl-read/artifacts/run"


def _lfs(p: Path) -> bool:
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


needs_exp0139 = pytest.mark.skipif(not all(_lfs(EXP0139 / f) for f in (sr.SELECTION_FILE, sr.LOCK_FILE,
                                                                       sr.REFERENCE_FILE)),
                                   reason="EXP-0139 records absent")

CAP = {"capacity": {"all": {"all": {"max": 10, "cap": 8, "worked_consumer": 3, "worked_input": 2,
                                    "worked_investment": 1, "held": 1, "free": 1, "degraded": 2}}},
       "producers": {"final": 1, "upstream": 0}, "stranded_input_units": 0, "stranded_input_capacity": 0}


def _row(world: str, arm: str, a: float, b: float, c: float, d: float, e: float, *, units: float = 1000.0,
         episode: str = "1", rep: str = "0", bounds: bool = True) -> dict[str, str]:
    lost = a + b + c + d + e
    fa, fb, fc, fd = a, a + b, a + b + c, a + b + c + d
    r = {"world": world, "episode": episode, "replicate": rep, "arm": arm, "order_ttl": "2", "units": repr(units),
         "slack_bounds": "true" if bounds else "false", "slack_lost": repr(lost), "slack_partial_units": "0",
         "slack_capacity": json.dumps(CAP)}
    if bounds:
        r.update({f"slack_class_{k}": repr(float(v)) for k, v in zip("ABCDE", (a, b, c, d, e))})
        r.update({f"slack_{n}": repr(float(v)) for n, v in zip(stc.BOUNDS, (fa, fb, fc, fd))})
    return r


def _meta(n: int, size: int = 12) -> dict[str, dict[str, Any]]:
    return {f"w{i}": {"size": size, "index": i, "regime": "calm" if i % 2 else "shocked", "rho": 0.3 + 0.01 * i}
            for i in range(n)}


def _both(worlds: int, classes: tuple[float, ...], **kw: Any) -> list[dict[str, str]]:
    return [_row(f"w{i}", arm, *classes, **kw) for i in range(worlds) for arm in sr.ARMS]


def _read(rows: list[dict[str, str]], n: int) -> dict[str, Any]:
    return sr.build_reading(rows, _meta(n), sizes=(12,))


# --- readings (D6) ---


def test_coordination_reading_and_leading_class() -> None:
    out = _read(_both(6, (50, 20, 10, 10, 10)), 6)
    x = out["per_size"]["12"]["stacks"][sr.DECIDING]
    assert out["readings"]["12"][sr.DECIDING] == {"reading": sr.COORDINATION, "unstable": False, "leading": "A"}
    assert x["coordination_share"] == pytest.approx(0.8) and x["capacity_share"] == pytest.approx(0.2)
    assert x["prize"]["F_A"] == pytest.approx(50 / 1000) and x["prize"]["F_C"] == pytest.approx(80 / 1000)
    assert out["readings"]["42"][sr.BAR]["reading"] == sr.NOT_PLAYED


def test_capacity_reading() -> None:
    out = _read(_both(6, (5, 5, 5, 25, 60)), 6)
    assert out["readings"]["12"][sr.BAR] == {"reading": sr.CAPACITY, "unstable": False, "leading": "E"}


def test_mixed_reading_with_no_leading_class() -> None:
    out = _read(_both(6, (30, 10, 10, 25, 25)), 6)
    assert out["readings"]["12"][sr.DECIDING] == {"reading": sr.MIXED, "unstable": False, "leading": sr.NONE}


def test_the_leading_class_needs_a_lead_of_0_10() -> None:
    assert _read(_both(4, (50, 40, 5, 3, 2)), 4)["readings"]["12"][sr.BAR]["leading"] == "A"  # lead 0.10
    assert _read(_both(4, (45, 36, 9, 5, 5)), 4)["readings"]["12"][sr.BAR]["leading"] == sr.NONE  # lead 0.09


def test_a_share_whose_interval_crosses_0_60_is_unstable() -> None:
    rows = [_row(f"w{i}", arm, *((100, 0, 0, 0, 0) if i < 13 else (0, 0, 0, 0, 100)))
            for i in range(20) for arm in sr.ARMS]
    out = _read(rows, 20)
    x = out["per_size"]["12"]["stacks"][sr.DECIDING]
    assert x["coordination_share"] == pytest.approx(0.65) and x["reading"] == sr.COORDINATION
    assert x["interval"][0] < sr.THRESHOLD <= x["interval"][1] and x["unstable"] is True
    again = _read(rows, 20)["per_size"]["12"]["stacks"][sr.DECIDING]["interval"]
    assert again == x["interval"]  # seeded


def test_a_mixed_reading_is_unstable_when_its_larger_share_can_reach_0_60() -> None:
    rows = [_row(f"w{i}", arm, *((100, 0, 0, 0, 0) if i < 11 else (0, 0, 0, 0, 100)))
            for i in range(20) for arm in sr.ARMS]
    x = _read(rows, 20)["per_size"]["12"]["stacks"][sr.BAR]
    assert x["reading"] == sr.MIXED and x["unstable"] is True and x["deciding_share"] == pytest.approx(0.55)


def test_one_world_or_no_loss_is_undefined() -> None:
    assert _read(_both(1, (50, 20, 10, 10, 10)), 1)["readings"]["12"][sr.BAR]["reading"] == sr.UNDEFINED
    assert _read(_both(3, (0, 0, 0, 0, 0)), 3)["readings"]["12"][sr.BAR]["reading"] == sr.UNDEFINED


def test_readings_pool_only_over_episodes_with_bounds() -> None:
    rows = _both(6, (50, 20, 10, 10, 10)) + _both(6, (0, 0, 0, 0, 100), rep="1", bounds=False)
    out = _read(rows, 6)
    assert out["readings"]["12"][sr.BAR]["reading"] == sr.COORDINATION
    assert out["per_size"]["12"]["bound_set"] == {"episodes": 12, "worlds": 6, "replicates": [0],
                                                  "episodes_played": 24}


def test_no_reported_table_changes_a_reading() -> None:
    rows = [_row(f"w{i}", arm, 40 + i, 20, 5 + i, 10, 15 + 2 * i) for i in range(8) for arm in sr.ARMS]
    base = sr.build_reading(rows, _meta(8), sizes=(12,))
    other_cap = {"capacity": {"all": {"all": {"max": 99, "cap": 1, "worked_consumer": 0, "worked_input": 0,
                                              "worked_investment": 0, "held": 0, "free": 1, "degraded": 98}}},
                 "producers": {"final": 3, "upstream": 9}, "stranded_input_units": 7, "stranded_input_capacity": 70}
    changed = [{**r, "slack_capacity": json.dumps(other_cap), "slack_partial_units": "123"} for r in rows]
    meta = {w: {**m, "regime": "x", "rho": 1.0 - m["rho"]} for w, m in _meta(8).items()}
    alt = sr.build_reading(changed, meta, sizes=(12,))
    assert alt["readings"] == base["readings"]
    for a in sr.ARMS:
        assert alt["per_size"]["12"]["stacks"][a] == base["per_size"]["12"]["stacks"][a]
    assert alt["per_size"]["12"]["capacity"] != base["per_size"]["12"]["capacity"]  # the tables did change
    assert alt["per_size"]["12"]["by_axis"] != base["per_size"]["12"]["by_axis"]


def test_paired_differences_per_class() -> None:
    rows = [_row(f"w{i}", sr.DECIDING, 10, 0, 0, 0, 5) for i in range(4)]
    rows += [_row(f"w{i}", sr.BAR, 30, 0, 0, 0, 5) for i in range(4)]
    d = _read(rows, 4)["per_size"]["12"]["paired_differences"]
    assert d["A"]["mean"] == pytest.approx(-20.0) and d["E"]["mean"] == pytest.approx(0.0) and d["worlds"] == 4


# --- a hand-built trace (one producer, one primal product, 3 free per cycle, 4 units lost in cycles 1..2) ---

LOST = 4
TRACE: dict[str, Any] = {
    "format": stc.TRACE_FORMAT, "ttl": 2, "cycles": 2,
    "producers": {"p0": {"produces": [1], "sheets": [[1, {"c": 1}, []]]}},
    "capacity_columns": list(stc.CAPACITY_COLUMNS),
    "capacity": [[t, "p0", "c", 5, 5, 2, 0, 0, 0, 3, False] for t in (1, 2)],
    "producer_cycle_columns": list(stc.PRODUCER_CYCLE_COLUMNS),
    "producer_cycles": [[t, "p0", stc.AUCTION, False, 10, 0, 0] for t in (1, 2)],
    "stock_columns": list(stc.STOCK_COLUMNS), "stock": [], "completed_columns": list(stc.COMPLETED_COLUMNS),
    "completed": [[1, "p0", 1, stc.CONSUMER, 2]], "lost_columns": list(stc.LOST_COLUMNS),
    "lost": [[7, 1, 1, 2, LOST, LOST]], "demand_columns": list(stc.DEMAND_COLUMNS), "demand": [[1, 1, 6]],
    "delivered_columns": list(stc.DELIVERED_COLUMNS), "delivered": [[1, 2], [2, 0]],
    "deliveries_columns": list(stc.DELIVERIES_COLUMNS), "deliveries": [],
    "end_stock_columns": list(stc.END_STOCK_COLUMNS), "end_stock": [], "problems": []}


def _played_row(job: dict[str, Any], lost: int = LOST) -> dict[str, str]:
    row = {f: "1" for f in tr.ROW_FIELDS}
    row.update({f"trace_lost_units_consumer_{r}": "0" for r in LOSS_REASONS})
    row.update(world=str(job["world"]), episode=str(job["episode"]), replicate=str(job["replicate"]),
               arm=str(job["arm"]), horizon=str(job["horizon"]), order_ttl="2", units="2", beyond_k="0",
               demand_digest="d", shock_digest="s", seconds="0.1", trace_lost_units_consumer_ttl=str(lost))
    return row


def fake_job(job: dict[str, Any]) -> dict[str, str]:
    """An injected job: a synthetic played row, the real slack cells on the hand-built trace."""
    row = _played_row(job)
    return {**row, **sr.slack_cells(job, row, TRACE), "slack_play_seconds": "0.1", "slack_plain_diff": "[]"}


def _job(tmp: Path, bounds: bool = True) -> dict[str, Any]:
    return {"world": "w0", "episode": 1, "replicate": 0, "arm": sr.BAR, "size": 12, "horizon": 12, "order_ttl": 2,
            "slack_bounds": bounds, "slack_trace_dir": str(tmp)}


def test_slack_cells_on_the_hand_built_trace(tmp_path: Path) -> None:
    job = _job(tmp_path)
    cells = sr.slack_cells(job, _played_row(job), TRACE)
    assert json.loads(cells["slack_problems"]) == [] and cells["slack_lost"] == "4"
    assert float(cells["slack_F_A"]) == pytest.approx(4.0) and float(cells["slack_class_A"]) == pytest.approx(4.0)
    assert all(cells[f"slack_{n}_status"] == stc.OPTIMAL for n in stc.BOUNDS)
    acc = json.loads(cells["slack_capacity"])
    assert acc["capacity"]["all"]["final"]["free"] == 6 and acc["capacity"]["lost_cycles"]["all"]["max"] == 10
    trace, bad = sr.read_trace(tmp_path, cells)
    assert bad is None and trace == json.loads(json.dumps(TRACE))
    no = sr.slack_cells(_job(tmp_path, bounds=False), _played_row(job), TRACE)
    assert no["slack_bounds"] == "false" and "slack_F_A" not in no


def test_an_identity_miss_is_recorded_and_makes_the_run_invalid(tmp_path: Path) -> None:
    job = _job(tmp_path)
    lost_off = sr.slack_cells(job, _played_row(job, lost=5), TRACE)  # routing tracer says 5, the trace 4
    assert any("routing tracer" in p for p in json.loads(lost_off["slack_problems"]))
    units_off = sr.slack_cells(job, {**_played_row(job), "units": "3"}, TRACE)
    assert any("delivered" in p for p in json.loads(units_off["slack_problems"]))
    broken = copy.deepcopy(TRACE)
    broken["capacity"][0][stc.CAPACITY_COLUMNS.index("free")] = 4  # 2 + 0 + 4 != 5
    cap_off = sr.slack_cells(job, _played_row(job), broken)
    assert json.loads(cap_off["slack_problems"])
    for cells in (lost_off, units_off, cap_off):
        assert sr.identity_row_problems([{**_played_row(job), **cells}])


def test_trace_problems_catch_a_changed_trace(tmp_path: Path) -> None:
    job = _job(tmp_path)
    row = {**_played_row(job), **sr.slack_cells(job, _played_row(job), TRACE)}
    assert sr.trace_problems(tmp_path, [row]) == []
    assert sr.trace_problems(tmp_path, [{**row, "slack_trace_sha256": "0" * 64}])
    assert sr.trace_problems(tmp_path, [{**row, "slack_capacity": json.dumps(CAP)}])  # D5 differs from the trace
    assert sr.trace_problems(tmp_path, [{**row, "trace_lost_units_consumer_ttl": "9"}])  # lost units identity
    broken = copy.deepcopy(TRACE)
    broken["capacity"][0][stc.CAPACITY_COLUMNS.index("free")] = 4
    sha, _ = sr.write_trace(tmp_path, row["slack_trace"], broken)
    assert sr.trace_problems(tmp_path, [{**row, "slack_trace_sha256": sha}])  # capacity identity on the file
    (tmp_path / row["slack_trace"]).unlink()
    assert sr.trace_problems(tmp_path, [row])


# --- neutrality and the bound set (D2, D8) ---


def test_neutrality_ignores_only_timing_and_own_fields() -> None:
    ref = {"world": "w0", "episode": "1", "replicate": "0", "arm": sr.BAR, "order_ttl": "2", "units": "7",
           "demand_digest": "d", "shock_digest": "s", "seconds": "1.0", "finished_at": "5"}
    reference = {tr.key(ref): ref}
    same = {**ref, "seconds": "2.0", "finished_at": "9", "slack_lost": "3"}
    assert sr.neutrality_problems([same], reference) == []
    p = sr.neutrality_problems([{**same, "units": "8"}], reference)
    assert len(p) == 1 and "units" in p[0]
    p = sr.neutrality_problems([{**same, "demand_digest": "x"}], reference)
    assert any("digest" in x for x in p)
    assert sr.neutrality_problems([{**same, "extra": "1"}], reference)  # a field the reference lacks
    assert sr.neutrality_problems([{**same, "episode": "2"}], reference)  # no reference row
    assert sr.neutrality_problems([{**same, "slack_plain_diff": '["units"]'}], None, sr.PLAIN)
    assert sr.neutrality_problems([{**same, "slack_plain_diff": "[]"}], None, sr.PLAIN) == []


def test_bound_problems() -> None:
    r = _row("w0", sr.BAR, 1, 1, 1, 1, 1)
    good = {**r, **{f"slack_{n}_status": stc.OPTIMAL for n in stc.BOUNDS}, "slack_bound_problems": "[]"}
    k = tr.key(good)
    assert sr.bound_problems([good], {k}) == []
    assert sr.bound_problems([{**good, "slack_F_C_status": stc.UNSOLVED}], {k})
    assert sr.bound_problems([{**good, "slack_bound_problems": '["does not nest"]'}], {k})
    assert sr.bound_problems([{**good, "slack_class_E": ""}], {k})
    assert sr.bound_problems([{**good, "slack_bounds": "false"}], {k})  # in the set without bounds
    assert sr.bound_problems([good], set())  # bounds outside the set


# --- the size rule (sizing.md) ---


def _timing(rep12: float, b12: float, rep42: float, b42: float) -> dict[str, Any]:
    return {"format": sr.TIMING_FORMAT, "dry_run": False, "invalid": [],
            "seconds": {"12": {a: {"replay": rep12, "bounds": b12} for a in sr.ARMS},
                        "42": {a: {"replay": rep42, "bounds": b42} for a in sr.ARMS}}}


def test_the_size_rule_cuts_the_bound_set_in_order_down_to_the_floor() -> None:
    t = _timing(10.0, 2.0, 60.0, 460.0)
    cfg = sr.SizeConfig(setup_seconds=0.0)
    e = {name: sr.estimate(t, p, cfg)["billed_vcpu_h"]
         for name, p in (("default", sr.default_plan()), ("cut1", sr.apply_cut(sr.default_plan(), sr.SIZE_CUTS[0])),
                         ("floor", sr.floor_plan()))}
    assert e["default"] > e["cut1"] > e["floor"]
    for budget, cuts, run in ((e["default"] * 1.5 + 1e-6, [], True), (e["cut1"] * 1.5 + 1e-6, sr.SIZE_CUTS[:1], True),
                              (e["floor"] * 1.5 + 1e-6, list(sr.SIZE_CUTS), True),
                              (e["floor"] * 1.5 - 1e-3, list(sr.SIZE_CUTS), False)):
        out = sr.size_rule(t, 0.0, sr.SizeConfig(tranche_vcpu_h=budget, setup_seconds=0.0))
        assert out["cuts"] == list(cuts) and out["run"] is run, budget
        assert sr.plan_problems(sr.BoundPlan.from_dict(out["plan"])) == []
        assert out["estimate"]["episodes"]["replay"] == {"12": 384, "42": 192}  # replays never cut
        if out["cuts"] == list(cuts) == list(sr.SIZE_CUTS[:1]):  # sizing.md's order: first 16 worlds at 42
            assert out["plan"] == {"worlds": {"12": 48, "42": 16}, "replicates": {"12": [0, 1], "42": [0]}}
    assert sr.SIZE_CUTS == ("bounds@42:first16", "bounds@12:replicate0")
    assert sr.size_rule({**t, "invalid": ["x"]}, 0.0)["run"] is False


def test_plan_problems_accept_only_the_rules_plans() -> None:
    assert sr.plan_problems(sr.default_plan()) == [] and sr.plan_problems(sr.floor_plan()) == []
    assert sr.plan_problems(sr.BoundPlan({12: 48, 42: 10}, {12: [0], 42: [0]}))
    assert sr.plan_problems(sr.BoundPlan({12: 48, 42: 24}, {12: [0, 1], 42: [0, 1]}))


def test_a_dry_sizes_file_is_refused_for_a_real_run() -> None:
    assert sr.sizes_problems({"format": sr.SIZES_FORMAT, "dry_run": True})
    assert sr.sizes_problems({"format": sr.SIZES_FORMAT, "dry_run": False, "billed_so_far": 0.0,
                              "timing": _timing(1, 1, 1, 1)})  # not under the pin


# --- refusals ---


def test_real_runs_refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sr, "PREREG_V30_SHA256", None)  # the unpinned case (v30 is pinned since task 1.4)
    p = sr.real_problems(tmp_path, "", "", "abc", {"horizon": 12})
    text = " ".join(p)
    for want in ("no pinned m6_prereg_v30", "selection.json", "episode_rows.jsonl", "--turn-models", "40-hex",
                 "a filter is set"):
        assert want in text, want
    monkeypatch.setattr(sr.platform, "machine", lambda: "aarch64")
    assert any("not x86" in x for x in sr.real_problems(tmp_path, "", "", "a" * 40, {}))
    monkeypatch.setattr(sr.platform, "machine", lambda: "x86_64")
    assert sr.arch_problems() == []
    with pytest.raises(ValueError, match="no pinned m6_prereg_v30"):
        sr.run(tmp_path / "out", exp0139=tmp_path, turn_models="", start_models="")
    with pytest.raises(ValueError, match="no pinned m6_prereg_v30"):
        sr.run_timing(tmp_path / "out", exp0139=tmp_path, turn_models="", start_models="")
    assert sr.main(["--mode", "run", "--exp0139", str(tmp_path), "--out-dir", str(tmp_path / "o")]) == 2


def test_a_pinned_v30_that_differs_from_the_code_names_its_sections(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "v30.json"
    sha = sr.write_prereg(path)
    monkeypatch.setattr(sr, "PREREG_V30_PATH", path)
    monkeypatch.setattr(sr, "PREREG_V30_SHA256", sha)
    assert sr.prereg_problems() == []
    monkeypatch.setattr(sr, "THRESHOLD", 0.5)
    monkeypatch.setattr(sr, "READING_RULE", sr.READING_RULE + " changed")
    assert any("reading.rule" in x for x in sr.prereg_problems())
    monkeypatch.setattr(sr, "PREREG_V30_SHA256", "0" * 64)
    assert sr.prereg_problems() == ["m6_prereg_v30.json does not match its pinned SHA-256"]


@needs_exp0139
def test_inputs_verify_by_hash() -> None:
    assert sr.input_problems(EXP0139) == []


# --- the jobs on EXP-0139's selection (D1) ---


@needs_exp0139
def test_replay_jobs_are_the_ttl_reads_jobs_at_ttl_2_flagged_by_the_plan() -> None:
    doc = sr.load_selection(EXP0139 / sr.SELECTION_FILE)
    jobs = sr.replay_jobs(doc, EXP0139 / sr.SELECTION_FILE, sr.default_plan(), sr.HORIZONS, "T", "S")
    assert len(jobs) == 576 and {j[sr.TTL_FIELD] for j in jobs} == {2}
    assert {j["stage"] for j in jobs} == {"m6-ttl-read"}
    ref = tr.read_jobs(EXP0139 / sr.SELECTION_FILE, sr.SELECTION_SHA256,
                       tr.Plan({12: [2], 42: [2]}, dict(sr.KEPT)), sr.HORIZONS, "T", "S")
    strip = [{k: v for k, v in j.items() if k not in sr.JOB_EXTRA} for j in jobs]
    assert sorted(map(json.dumps, strip)) == sorted(map(json.dumps, ref))  # EXP-0139's jobs, unchanged
    assert len(sr.bound_keys(jobs)) == 384 + 96
    assert all(int(j["size"]) == 42 for j in jobs[:192]) and all(j["slack_bounds"] for j in jobs[:96])
    assert all(j["replicate"] == 0 for j in jobs if j["size"] == 42 and j["slack_bounds"])
    floor = sr.replay_jobs(doc, EXP0139 / sr.SELECTION_FILE, sr.floor_plan(), sr.HORIZONS, "T", "S")
    assert len(floor) == 576 and len(sr.bound_keys(floor)) == 192 + 64
    ref_rows = sr.load_reference(EXP0139 / sr.REFERENCE_FILE)
    assert {tr.key(j) for j in jobs} == set(ref_rows)  # every job has its EXP-0139 TTL-2 row


# --- a dry run end to end (injected job) ---


@needs_exp0139
def test_dry_run_end_to_end_resume_and_recompute(tmp_path: Path) -> None:
    out = tmp_path / "run"
    kw = dict(exp0139=EXP0139, turn_models="", start_models="", dry_run=True, worlds={12: 2}, horizon=12,
              episodes=1, replicates=[0], job_fn=fake_job, log=lambda s: None)
    assert sr.run(out, **kw) == 0
    reading = json.loads((out / sr.READING_FILE).read_text())
    assert reading["reading"] == "valid" and reading["dry_run"] and reading["neutrality"] == sr.PLAIN
    assert reading["per_size"]["12"]["bound_set"]["episodes"] == 4
    assert "not a ceiling" in (out / "RESULT.md").read_text()
    assert "Dry run: not a reading" in (out / "RESULT.md").read_text()
    assert len(list((out / sr.TRACE_DIR / "12").glob("*.json.gz"))) == 4
    assert sr.run(out, **kw) == 0  # resume: every row saved, nothing played
    assert sr.recompute(out, exp0139=EXP0139, log=lambda s: None) == 0
    # a re-solve that disagrees with the row -> MISMATCH
    rows = [json.loads(x) for x in (out / sr.ROWS_FILE).read_text().splitlines()]
    rows[0]["slack_F_D"] = repr(float(rows[0]["slack_F_D"]) + 0.0)
    rows[0]["slack_class_A"] = repr(float(rows[0]["slack_class_A"]) - 1.0)
    rows[0]["slack_class_E"] = repr(float(rows[0]["slack_class_E"]) + 1.0)
    again = [sr.resolve_job({"root": str(out), "row": r}) for r in rows]
    bad = sr.resolve_problems(rows, again)
    assert len(bad) == 1 and "slack_class_A" in bad[0] and "slack_class_E" in bad[0]
    (out / sr.ROWS_FILE).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    assert sr.recompute(out, exp0139=EXP0139, log=lambda s: None) == 2


@needs_exp0139
def test_the_recompute_sample_is_registered_and_seeded() -> None:
    doc = sr.load_selection(EXP0139 / sr.SELECTION_FILE)
    size_of = {w: int(m["size"]) for w, m in sr.world_meta(doc).items()}
    jobs = sr.replay_jobs(doc, EXP0139 / sr.SELECTION_FILE, sr.default_plan(), sr.HORIZONS, "", "")
    rows = [{**j, "slack_bounds": "true" if j["slack_bounds"] else "false", "order_ttl": "2"} for j in jobs]
    s1 = sr.resolve_sample(rows, size_of)
    assert [tr.key(r) for r in s1] == [tr.key(r) for r in sr.resolve_sample(list(reversed(rows)), size_of)]
    assert len(s1) == 2 * (sr.RESOLVE_SAMPLE[12] + sr.RESOLVE_SAMPLE[42])
    assert all(r["slack_bounds"] == "true" for r in s1)
    assert sum(1 for r in s1 if size_of[r["world"]] == 42 and r["arm"] == sr.BAR) == sr.RESOLVE_SAMPLE[42]


def plain_diff_job(job: dict[str, Any]) -> dict[str, str]:
    return {**fake_job(job), "slack_plain_diff": '["units"]'}


@needs_exp0139
def test_a_neutrality_difference_makes_the_run_invalid(tmp_path: Path) -> None:
    out = tmp_path / "run"
    assert sr.run(out, exp0139=EXP0139, turn_models="", start_models="", dry_run=True, worlds={12: 1}, horizon=12,
                  episodes=1, replicates=[0], job_fn=plain_diff_job, log=lambda s: None) == 2
    reading = json.loads((out / sr.READING_FILE).read_text())
    assert reading["reading"] == sr.INVALID and any("unobserved" in p for p in reading["invalid"])
    assert "invalid" in (out / "RESULT.md").read_text()


# --- review round 1 ---


def test_the_threshold_holds_at_exactly_0_60() -> None:
    assert _read(_both(4, (30, 20, 10, 20, 20)), 4)["readings"]["12"][sr.DECIDING]["reading"] == sr.COORDINATION
    assert _read(_both(4, (10, 20, 10, 30, 30)), 4)["readings"]["12"][sr.BAR]["reading"] == sr.CAPACITY


def test_the_size_rules_arithmetic_is_pinned() -> None:
    t = _timing(10.0, 2.0, 60.0, 460.0)
    e = sr.estimate(t, sr.default_plan(), sr.SizeConfig(setup_seconds=600.0))
    # replays: every kept world x 2 episodes x 2 replicates x both arms; bounds: the plan's episodes
    cpu = 48 * 4 * 20.0 + 24 * 4 * 120.0 + 48 * 4 * 4.0 + 24 * 2 * 920.0
    assert e["cpu_seconds_total"] == pytest.approx(cpu)
    assert e["billed_vcpu_h"] == pytest.approx((cpu / 8 + 600.0) * 8 / 3600)
    floor = sr.estimate(t, sr.floor_plan(), sr.SizeConfig(setup_seconds=600.0))
    assert floor["cpu_seconds"]["replay"] == e["cpu_seconds"]["replay"]  # replays never cut, in seconds too
    assert floor["cpu_seconds"]["bounds"] == {"12": 48 * 2 * 4.0, "42": 16 * 2 * 920.0}
    out = sr.size_rule(t, 5.0)
    assert out["limit_vcpu_h"] == pytest.approx((36.0 - 5.0) / 1.5)
    assert out["stop_vcpu_h"] == pytest.approx(min(1.5 * out["estimate"]["billed_vcpu_h"], 31.0))


def _failure(job: dict[str, Any]) -> dict[str, str]:
    return {"scope": "job", "check": "action_space", "subject": str(job["arm"]), "world": str(job["world"]),
            "episode": str(job["episode"]), "replicate": str(job["replicate"]), "order_ttl": "2",
            "error": "action outside its space"}


@needs_exp0139
def test_the_run_level_d8_cases(tmp_path: Path) -> None:
    doc = sr.load_selection(EXP0139 / sr.SELECTION_FILE)
    jobs = sr.replay_jobs(doc, EXP0139 / sr.SELECTION_FILE, sr.default_plan(), {12: 12, 42: 12}, "", "",
                          worlds={12: 1}, episodes=1, replicates=[0])
    jobs = [{**j, "slack_trace_dir": str(tmp_path), "slack_plain": True} for j in jobs]
    rows = [fake_job(j) for j in jobs]
    assert len(rows) == 2 and sr.read_problems(rows, jobs, None, tmp_path, sr.PLAIN) == []
    cases = {
        "missing": rows[:1],
        "doubled": rows + rows[:1],
        "contract failure": [rows[0], _failure(jobs[1])],
        "foreign": rows + [{**rows[0], "episode": "999"}],
        "another horizon": [rows[0], {**rows[1], "horizon": "100"}],
        "digest across arms": [rows[0], {**rows[1], "demand_digest": "other"}],
    }
    for name, rs in cases.items():
        assert sr.read_problems(rs, jobs, None, tmp_path, sr.PLAIN), name


def failing_bar_job(job: dict[str, Any]) -> dict[str, str]:
    return _failure(job) if job["arm"] == sr.BAR else fake_job(job)


@needs_exp0139
def test_a_failed_job_makes_the_run_invalid(tmp_path: Path) -> None:
    out = tmp_path / "run"
    assert sr.run(out, exp0139=EXP0139, turn_models="", start_models="", dry_run=True, worlds={12: 1}, horizon=12,
                  episodes=1, replicates=[0], job_fn=failing_bar_job, log=lambda s: None) == 2
    reading = json.loads((out / sr.READING_FILE).read_text())
    assert reading["reading"] == sr.INVALID and any("failed jobs" in p for p in reading["invalid"])


@needs_exp0139
def test_only_the_re_solve_catches_a_wrong_recorded_bound(tmp_path: Path) -> None:
    out = tmp_path / "run"
    assert sr.run(out, exp0139=EXP0139, turn_models="", start_models="", dry_run=True, worlds={12: 2}, horizon=12,
                  episodes=1, replicates=[0], job_fn=fake_job, log=lambda s: None) == 0
    rows = [json.loads(x) for x in (out / sr.ROWS_FILE).read_text().splitlines()]
    for r in rows:  # F_D enters no reading: only the re-solve can see it
        r["slack_F_D"] = repr(float(r["slack_F_D"]) + 0.5)
    (out / sr.ROWS_FILE).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    assert sr.recompute(out, exp0139=EXP0139, log=lambda s: None) == 2


def test_resolve_problems_flag_an_unsolved_re_solve() -> None:
    r = {**_row("w0", sr.BAR, 1, 1, 1, 1, 1), **{f"slack_{n}_status": stc.OPTIMAL for n in stc.BOUNDS}}
    again = {"key": json.dumps(list(tr.key(r))), **{k: v for k, v in r.items() if k.startswith("slack_")}}
    assert sr.resolve_problems([r], [again]) == []
    assert any("not optimal" in p for p in sr.resolve_problems([r], [{**again, "slack_F_B_status": stc.UNSOLVED}]))
    assert sr.resolve_problems([r], [{**again, "slack_F_D": repr(4.5)}])
    assert sr.resolve_problems([r], [{**again, "problem": "no trace file"}])


@needs_exp0139
def test_the_registered_recompute_sample_size() -> None:
    assert sr.RESOLVE_SAMPLE == {12: 4, 42: 1} and sr.RESOLVE_TOL == 1e-6
    doc = sr.load_selection(EXP0139 / sr.SELECTION_FILE)
    size_of = {w: int(m["size"]) for w, m in sr.world_meta(doc).items()}
    jobs = sr.replay_jobs(doc, EXP0139 / sr.SELECTION_FILE, sr.default_plan(), sr.HORIZONS, "", "")
    rows = [{**j, "slack_bounds": "true" if j["slack_bounds"] else "false", "order_ttl": "2"} for j in jobs]
    assert len(sr.resolve_sample(rows, size_of)) == 10


# --- task 1.4: the pinned pre-registration v30 and its refusals ---

TURN = str(REPO / "experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt")
START = str(REPO / "experiments/EXP-0110-m6-stage0/artifacts/start_models.pt")
needs_models = pytest.mark.skipif(not (_lfs(Path(TURN)) and _lfs(Path(START))),
                                  reason="EXP-0126 / EXP-0110 checkpoints not pulled (git lfs)")
CHANGE_DIR = REPO / "openspec/changes/archive/2026-11-29-add-capacity-slack-read"


def test_prereg_v30_is_pinned_and_holds_the_registered_values() -> None:
    """The pinned file equals the code's document and holds design.md's, sizing.md's and the decision notes' values."""
    from tokenomics.eval.provenance import sha256_file

    assert sr.PREREG_V30_SHA256 and sha256_file(str(sr.PREREG_V30_PATH)) == sr.PREREG_V30_SHA256
    assert sr.prereg_problems() == []
    d = json.loads(sr.PREREG_V30_PATH.read_text())
    assert d["format"] == "m6-prereg-v30" and d["change"] == "add-capacity-slack-read"
    assert d["inputs_sha256"] == {
        "EXP-0139 artifacts/run/selection.json": "a898dd354ae8c69b715ede95d2d4db9df3f0e4960e67f6875954ae67b388eafe",
        "EXP-0139 artifacts/run/selection_lock.json": "6ed85782b062c1046d3260a8d17d998ed6fd120aad36381f954f3391d52458b4",
        "EXP-0139 artifacts/run/episode_rows.jsonl": "93413026657723cbc72d94ea7801b0bc9c7e095220ef022026ad561be08f9c2e"}
    assert sorted(d["checkpoints_sha256"].values()) == sorted([tr.TURN_MODELS_SHA256, tr.START_MODELS_SHA256])
    assert tr.TURN_MODELS_SHA256.startswith("c62a3ce8") and tr.START_MODELS_SHA256.startswith("697d94c0")
    sm = d["sample"]
    assert (sm["kept"], sm["arms"], sm["ttl"], sm["episodes_per_world"], sm["replicates"], sm["horizons"],
            sm["replays"]) == ({"12": 48, "42": 24}, ["f40_v15", "k5_rf5"], 2, 2, [0, 1], {"12": 100, "42": 200}, 576)
    assert d["neutrality"]["timing_fields"] == ["seconds", "finished_at"] and d["neutrality"]["hosts"] == [
        "x86_64", "amd64"]
    assert len(d["observer"]["identities"]) == 4 and d["observer"]["trace_format"] == "slack-trace-v1"
    b = d["bounds"]
    assert b["order"] == ["F_A", "F_B", "F_C", "F_D"] and b["classes"] == list("ABCDE")
    assert b["offer"] == {"F_A": "free", "F_B": "free", "F_C": "free+held", "F_D": "max-worked"}
    assert b["extra_inputs"] == {"F_A": False, "F_B": True, "F_C": True, "F_D": True}
    assert (b["nest_tol"], b["solver"], len(b["details"])) == (1e-6, "highs-ipm", 9)
    bs = d["bound_set"]
    assert bs["default"] == {"worlds": {"12": 48, "42": 24}, "replicates": {"12": [0, 1], "42": [0]}}
    assert bs["floor"] == {"worlds": {"12": 48, "42": 16}, "replicates": {"12": [0], "42": [0]}}
    assert bs["cuts"] == ["bounds@42:first16", "bounds@12:replicate0"]
    r = d["reading"]
    assert (r["threshold"], r["lead_margin"], r["coordination"], r["capacity"], r["prize_bounds"]) == (
        0.6, 0.1, ["A", "B", "C"], ["D", "E"], ["F_A", "F_B", "F_C"])
    assert (r["bootstrap"]["draws"], r["bootstrap"]["interval"]) == (10_000, [0.025, 0.975])
    assert r["rule"] == sr.READING_RULE and r["not_a_ceiling"] == sr.NOT_A_CEILING and r["d5_note"] == sr.D5_NOTE
    cfg = d["size_rule"]["config"]
    assert (cfg["tranche_vcpu_h"], cfg["stop_factor"], cfg["workers"], cfg["setup_seconds"], cfg["plan"]) == (
        36.0, 1.5, 8, 145.0, bs["default"])
    assert d["size_rule"]["per_run_limit_vcpu_h"] == 40.0 and "x86 only" in d["size_rule"]["machine"]["architecture"]
    assert (d["recompute"]["sample"], d["recompute"]["tolerance"]) == ({"12": 4, "42": 1}, 1e-6)
    assert set(d["code_fingerprints"]) == {"jobs", "observer", "bounds", "validity", "size_rule", "readings"}
    # the planning assumptions as written in notes/user-decisions.md; the approved decisions
    notes = " ".join((CHANGE_DIR / "notes/user-decisions.md").read_text().split())
    assert len(d["planning_assumptions"]) == 4 and all(a in notes for a in d["planning_assumptions"])
    assert set(d["decisions"]) == {"user_2026-11-29_choice", "director_2026-11-29_tranche",
                                   "director_2026-11-29_bound_set", "supervisor_2026-11-29_unstable_mixed",
                                   "supervisor_2026-11-29_prize", "supervisor_2026-11-29_setup",
                                   "supervisor_2026-11-29_traces", "supervisor_2026-11-29_recompute",
                                   "supervisor_2026-11-29_recompute_cost", "supervisor_2026-11-29_d5"}
    assert "not in the size estimate" in d["decisions"]["supervisor_2026-11-29_recompute_cost"]


def _other_source(*_a: Any, **_k: Any) -> Any:  # a stand-in with another source than any registered function
    raise AssertionError("never called")


@dataclass
class _TrancheTwenty(sr.SizeConfig):
    tranche_vcpu_h: float = 20.0


@pytest.mark.parametrize("mod,attr,val,section", [
    (sr, "SELECTION_SHA256", "f" * 64, "inputs_sha256"), (tr, "TURN_MODELS_SHA256", "f" * 64, "checkpoints_sha256"),
    (sr, "ARMS", ("f40_v15",), "sample.arms"), (sr, "TTL", 3, "sample.ttl"),
    (sr, "X86", ("x86_64",), "neutrality.hosts"), (sr, "TIMING_FIELDS", ("seconds",), "neutrality.timing_fields"),
    (stc, "KIND_OF_ORDER", {}, "observer.kind_of_order"), (stc, "BOUNDS", ("F_B", "F_A", "F_C", "F_D"), "bounds.order"),
    (stc, "OFFER", {}, "bounds.offer"), (stc, "NEST_TOL", 1e-5, "bounds.nest_tol"),
    (stc, "SOLVER", "highs-ds", "bounds.solver"), (sr, "BOUND_DETAILS", (), "bounds.details"),
    (sr, "SIZE_CUTS", ("bounds@12:replicate0", "bounds@42:first16"), "bound_set.cuts"),
    (sr, "THRESHOLD", 0.5, "reading.threshold"), (sr, "LEAD_MARGIN", 0.05, "reading.lead_margin"),
    (sr, "BOOTSTRAP_DRAWS", 1000, "reading.bootstrap"), (sr, "STOP_RULE", "", "size_rule.stop"),
    (sr, "RESOLVE_SAMPLE", {12: 1, 42: 1}, "recompute.sample"), (sr, "RESOLVE_TOL", 1e-3, "recompute.tolerance"),
    (sr, "PLANNING_ASSUMPTIONS", (), "planning_assumptions"), (sr, "DECISIONS_V30", {}, "decisions"),
    (sr, "stack_reading", _other_source, "code_fingerprints.readings"),
    (sr, "neutrality_problems", _other_source, "code_fingerprints.validity"),
    (sr, "estimate", _other_source, "code_fingerprints.size_rule"),
    (sr, "play_slack_job", _other_source, "code_fingerprints.jobs"),
    (tr, "play_ttl_job", _other_source, "code_fingerprints.jobs"),
    (stc, "SlackObserver", _other_source, "code_fingerprints.observer"),
    (stc, "_program", _other_source, "code_fingerprints.bounds"),
    (sr, "SizeConfig", _TrancheTwenty, "size_rule.config")])
def test_prereg_v30_refuses_a_change_naming_the_section(monkeypatch: pytest.MonkeyPatch, mod: Any, attr: str,
                                                        val: Any, section: str) -> None:
    monkeypatch.setattr(mod, attr, val)
    p = sr.prereg_problems()
    assert len(p) == 1 and "differs from the code" in p[0] and section in p[0], p


def test_an_edited_v30_file_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unpinned edit -> the pin; re-pinned -> the section; another format."""
    from tokenomics.eval.provenance import sha256_file

    pre = tmp_path / "v30.json"
    doc = json.loads(sr.PREREG_V30_PATH.read_text())
    monkeypatch.setattr(sr, "PREREG_V30_PATH", pre)
    pre.write_text(json.dumps({**doc, "reading": {**doc["reading"], "threshold": 0.5}}, indent=1, sort_keys=True))
    assert sr.prereg_problems() == ["m6_prereg_v30.json does not match its pinned SHA-256"]
    monkeypatch.setattr(sr, "PREREG_V30_SHA256", sha256_file(str(pre)))
    assert sr.prereg_problems() == ["the v30 pre-registration differs from the code in ['reading.threshold']"]
    pre.write_text(json.dumps({**doc, "format": "m6-prereg-v29"}))
    monkeypatch.setattr(sr, "PREREG_V30_SHA256", sha256_file(str(pre)))
    assert "not a m6-prereg-v30" in sr.prereg_problems()[0]


@needs_exp0139
@needs_models
def test_freeze_reproduces_the_pinned_file_and_refuses_wrong_inputs(tmp_path: Path) -> None:
    out = tmp_path / "v30.json"
    assert sr.freeze(EXP0139, TURN, START, path=out) == sr.PREREG_V30_SHA256
    assert out.read_bytes() == sr.PREREG_V30_PATH.read_bytes()
    with pytest.raises(ValueError, match="cannot freeze v30"):
        sr.freeze(EXP0139, START, START, path=tmp_path / "x.json")
    with pytest.raises(ValueError, match="cannot freeze v30"):
        sr.freeze(tmp_path, TURN, START, path=tmp_path / "x.json")
    assert not (tmp_path / "x.json").exists()


@needs_exp0139
def test_an_input_whose_hash_differs_refuses(tmp_path: Path) -> None:
    for name in (sr.SELECTION_FILE, sr.LOCK_FILE):
        (tmp_path / name).symlink_to(EXP0139 / name)
    (tmp_path / sr.REFERENCE_FILE).write_text("{}\n")
    p = sr.input_problems(tmp_path)
    assert len(p) == 1 and p[0].startswith("episode_rows.jsonl: SHA-256") and "differs from the registered" in p[0]


@pytest.fixture
def no_real_play(monkeypatch: pytest.MonkeyPatch) -> None:
    """For CLI tests of non-dry modes: if a refusal regressed, fail in seconds instead of playing on this box. Only the
    worker pool is replaced (every job is played through it); it is outside v30's code fingerprints."""

    def stop(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("a test reached a real run")

    monkeypatch.setattr(sr.ir, "WorkerPool", stop)


@needs_exp0139
@needs_models
def test_the_cli_refuses_real_modes(tmp_path: Path, no_real_play: None, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture[str]) -> None:
    from tokenomics.eval.provenance import sha256_file

    pinned = sha256_file(str(sr.PREREG_V30_PATH))
    base = ["--exp0139", str(EXP0139), "--turn-models", TURN, "--start-models", START, "--workers", "1"]
    commit = ["--source-commit", "a" * 40]
    assert sr.main(["--mode", "timing", *base, "--out-dir", str(tmp_path / "t")]) == sr.INVALID_EXIT
    assert "40-hex" in capsys.readouterr().err and not (tmp_path / "t").exists()
    assert sr.main(["--mode", "run", *base, *commit, "--out-dir", str(tmp_path / "r")]) == sr.INVALID_EXIT
    assert "--sizes" in capsys.readouterr().err and not (tmp_path / "r").exists()
    assert sr.main(["--mode", "run", *base, *commit, "--horizon", "12", "--out-dir", str(tmp_path / "r")]) == 2
    assert "filter" in capsys.readouterr().err and not (tmp_path / "r").exists()
    assert sr.main(["--mode", "timing", *base, *commit, "--worlds", "12:1", "--out-dir", str(tmp_path / "t")]) == 2
    assert "filter" in capsys.readouterr().err
    dry = tmp_path / "timing.json"
    dry.write_text(json.dumps({"format": sr.TIMING_FORMAT, "dry_run": True}))
    assert sr.main(["--mode", "size", "--timing", str(dry), "--out-dir", str(tmp_path / "s")]) == 2
    assert "not a dry run" in capsys.readouterr().err and not (tmp_path / "s" / "sizes.json").exists()
    with monkeypatch.context() as mp:
        mp.setattr(sr.platform, "machine", lambda: "aarch64")
        assert sr.main(["--mode", "timing", *base, *commit, "--out-dir", str(tmp_path / "t")]) == 2
        assert "not x86" in capsys.readouterr().err
    with monkeypatch.context() as mp:
        mp.setattr(sr, "THRESHOLD", 0.5)
        assert sr.main(["--mode", "timing", *base, *commit, "--out-dir", str(tmp_path / "t")]) == 2
        assert "reading.threshold" in capsys.readouterr().err
    with monkeypatch.context() as mp:  # a regressed dry-freeze refusal must never rewrite the registered v30
        mp.setattr(sr, "PREREG_V30_PATH", tmp_path / "v30_scratch.json")
        assert sr.main(["--mode", "freeze", "--dry-run", *base]) == 2
        assert "no dry run" in capsys.readouterr().err and not (tmp_path / "v30_scratch.json").exists()
    # the guard itself: past every refusal, a real timing would reach the worker pool and fail here, never play
    with pytest.raises(AssertionError, match="a test reached a real run"):
        sr.main(["--mode", "timing", *base, *commit, "--out-dir", str(tmp_path / "t")])
    assert sha256_file(str(sr.PREREG_V30_PATH)) == pinned == sr.PREREG_V30_SHA256  # the registry file untouched
