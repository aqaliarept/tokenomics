"""The input-timing read driver (add-input-timing-split tasks 1.2, 1.3) on a synthetic EXP-0140 directory built from
the hand-built traces of test_slack_timing.py, and its readings on synthetic world sums."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("scipy")

from test_slack_timing import trace_b1, trace_b2, trace_b2x, trace_b3, trace_b4  # noqa: E402

from tokenomics.eval import slack_timing as stm  # noqa: E402
from tokenomics.eval import slack_trace as stc  # noqa: E402
from tokenomics.train import m6_input_timing as mit  # noqa: E402
from tokenomics.train import m6_slack_read as sr  # noqa: E402

# world -> (trace builder, regime, rho); all at 12 producers
WORLDS = {"w0": (trace_b1, "calm", 0.30), "w1": (trace_b2x, "shocked", 0.40), "w2": (trace_b3, "calm", 0.50),
          "w3": (trace_b4, "shocked", 0.60), "w4": (trace_b2, "calm", 0.70)}
EPISODE = "101"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_rows(d: Path, rows: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    (d / mit.ROWS_IN).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    monkeypatch.setattr(mit, "EXP0140_ROWS_SHA256", _sha(d / mit.ROWS_IN))


def make_exp0140(d: Path, monkeypatch: pytest.MonkeyPatch, worlds: dict[str, Any] = WORLDS) -> list[dict[str, Any]]:
    """EXP-0140's layout: traces/ (by hash in the row), episode_rows.jsonl (bound rows with recorded F_A / F_B / class
    B from slack_trace), selection.json (kept worlds with regime and rho); registered hashes patched to these files."""
    rows = []
    for w, (build, regime, _rho) in worlds.items():
        tr = build()
        tr["demand"] = [[int(x[2]), int(x[1]), int(x[4])] for x in tr["lost"]]  # placement, product, units
        ref = stc.slack_bounds(tr)
        assert ref.classes is not None
        for arm in mit.ARMS:
            job = {"size": 12, "world": w, "episode": EPISODE, "replicate": 0, "arm": arm}
            name = sr.trace_name(job)
            sha, size = sr.write_trace(d, name, tr)
            rows.append({"world": w, "episode": EPISODE, "replicate": "0", "arm": arm, "size": "12",
                         "regime": regime, "units": "10", "slack_bounds": "true", "slack_lost": str(stc.lost_units(tr)),
                         **{f"slack_{n}": repr(float(b.value)) for n, b in ref.bounds.items()},
                         **{f"slack_{n}_status": b.status for n, b in ref.bounds.items()},
                         **{f"slack_class_{k}": repr(float(v)) for k, v in ref.classes.items()},
                         "slack_bound_problems": "[]", "slack_trace": name, "slack_trace_sha256": sha,
                         "slack_lp": json.dumps({n: [b.variables, b.rows, b.nonzeros, 0.01]
                                                 for n, b in ref.bounds.items()})})
    write_rows(d, rows, monkeypatch)
    sel = {"sizes": {"12": {"kept": list(worlds), "worlds": [{"world": w, "rho": rho, "entry": {"regime": rg}}
                                                            for w, (_, rg, rho) in worlds.items()]},
                     "42": {"kept": [], "worlds": []}}}
    (d / mit.SELECTION_FILE).write_text(json.dumps(sel))
    monkeypatch.setattr(mit, "SELECTION_SHA256", _sha(d / mit.SELECTION_FILE))
    return rows


@pytest.fixture
def exp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "exp0140"
    d.mkdir()
    make_exp0140(d, monkeypatch)
    return d


def quiet(_: str) -> None:
    pass


def reading(out: Path) -> dict[str, Any]:
    return json.loads((out / mit.READING_FILE).read_text())


# --- the dry run end to end ---


def test_a_dry_run_reproduces_the_recorded_bounds_and_reads(exp: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert mit.run(out, exp0140=exp, dry_run=True, log=quiet) == 0
    doc = reading(out)
    assert doc["reading"] == "valid" and doc["note"] == "dry run: not a reading" and doc["invalid"] == []
    rows = [json.loads(x) for x in (out / mit.ROWS_FILE).read_text().splitlines()]
    assert len(rows) == 2 * len(WORLDS)
    for r in rows:
        assert json.loads(r["it_problems"]) == []
        assert sum(float(r[f"it_sub_{c}"]) for c in stm.SUB_CLASSES) == pytest.approx(float(r["it_recorded_B"]))
        assert float(r["it_F_A"]) == float(r["it_recorded_F_A"]) and float(r["it_F_B"]) == float(r["it_recorded_F_B"])
    st = doc["per_size"]["12"]["stacks"][mit.DECIDING]
    # B1 4, B2x 3, B3 4, B4 4, B2 4 over the five worlds; w = 11 / 19 (deciding), r = 8 / 19 (reported)
    assert st["sub_class_units"] == {"B1": 4.0, "B2": 4.0, "B2x": 3.0, "B3": 4.0, "B4": 4.0}
    assert st["w"] == pytest.approx(11 / 19) and "r" not in st
    assert doc["readings"]["12"][mit.DECIDING]["w"] == pytest.approx(11 / 19)
    assert "r" not in doc["readings"]["12"][mit.DECIDING]
    ps = doc["per_size"]["12"]
    assert ps["reactive_under_today"][mit.DECIDING]["r"] == pytest.approx(8 / 19)
    assert ps["reactive_under_today"]["fact"] == mit.STRUCTURAL_FACT
    assert set(ps["recipe_depth"][mit.DECIDING]["units"]) <= {"1", "2", "3"}
    assert st["prize_units"] == {"F_R1": 4.0, "F_R": 8.0, "F_RX": 11.0, "F_L": 15.0}
    assert st["prize"]["F_R"] == pytest.approx(8 / 50)
    assert doc["readings"]["42"][mit.DECIDING]["reading"] == mit.NOT_PLAYED and "42" not in doc["per_size"]
    text = (out / "RESULT.md").read_text()
    assert text.startswith(mit.RESULT_MARKER) and "Dry run: not a reading" in text
    for c in stm.SUB_CLASSES:
        assert f"**{c}**" in text
    assert "ProductRow.open_demand_qty" in text and "undercounted" in text and "decision-time rule" in text
    assert "never units a policy has recovered or will recover" in text
    assert "Two candidates follow, and neither is a claim" in text and "EXP-0139" in text
    assert "recipe depth" in text and "reactive" not in doc["readings"]["12"][mit.DECIDING]["reading"]
    assert mit.recompute(out, exp0140=exp, log=quiet) == 0


def test_dry_run_filters_pick_worlds_episodes_and_arms(exp: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert mit.run(out, exp0140=exp, dry_run=True, worlds={12: 2}, arms=[mit.BAR], log=quiet) == 0
    rows = [json.loads(x) for x in (out / mit.ROWS_FILE).read_text().splitlines()]
    assert sorted((r["world"], r["arm"]) for r in rows) == [("w0", mit.BAR), ("w1", mit.BAR)]
    assert mit.recompute(out, exp0140=exp, log=quiet) == 0


# --- D3: every miss is invalid, exit 2 ---


def test_a_trace_whose_hash_differs_is_refused_and_the_run_invalid(exp: Path, tmp_path: Path) -> None:
    rows = [json.loads(x) for x in (exp / mit.ROWS_IN).read_text().splitlines()]
    p = exp / rows[0]["slack_trace"]
    sr.write_trace(exp, rows[0]["slack_trace"], {**trace_b2(), "extra": 1})
    assert _sha(p) != rows[0]["slack_trace_sha256"]
    out = tmp_path / "out"
    assert mit.run(out, exp0140=exp, dry_run=True, log=quiet) == mit.INVALID_EXIT
    doc = reading(out)
    assert doc["reading"] == mit.INVALID and "readings" not in doc
    assert any("SHA-256 differs" in x for x in doc["invalid"])
    assert "**invalid**" in (out / "RESULT.md").read_text()


def test_a_recorded_bound_not_reproduced_makes_the_run_invalid(exp: Path, tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [json.loads(x) for x in (exp / mit.ROWS_IN).read_text().splitlines()]
    rows[0]["slack_F_B"] = repr(float(rows[0]["slack_F_B"]) - 1.0)
    write_rows(exp, rows, monkeypatch)
    out = tmp_path / "out"
    assert mit.run(out, exp0140=exp, dry_run=True, log=quiet) == mit.INVALID_EXIT
    assert any("not reproduced" in x for x in reading(out)["invalid"])


def test_a_chain_that_does_not_nest_makes_the_run_invalid(exp: Path, tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    solve = stm.solve

    def low_f_l(trace: Any, name: str) -> stc.BoundResult:
        b = solve(trace, name)
        if name == stm.F_L and b.value is not None:
            return stc.BoundResult(b.name, b.value - 2.0, b.status, b.message, b.variables, b.rows, b.nonzeros,
                                   b.seconds)
        return b

    monkeypatch.setattr(stm, "solve", low_f_l)
    out = tmp_path / "out"
    assert mit.run(out, exp0140=exp, dry_run=True, log=quiet) == mit.INVALID_EXIT
    assert any("does not nest" in x for x in reading(out)["invalid"])


def test_value_problems_recheck_d3_from_a_rows_values() -> None:
    r = {"lost": "10", "it_recorded_F_A": "1.0", "it_recorded_F_B": "6.0", "it_recorded_B": "5.0",
         **{f"it_{n}_status": stc.OPTIMAL for n in stm.CHAIN},
         **{f"it_{n}": repr(v) for n, v in zip(stm.CHAIN, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))},
         **{f"it_sub_{c}": "1.0" for c in stm.SUB_CLASSES}}
    assert mit.value_problems(r) == []
    assert any("does not nest" in p for p in mit.value_problems({**r, "it_F_RX": "2.5", "it_F_L": "2.0"}))
    assert mit.value_problems({**r, "it_F_A": "0.5"}) == ["F_A not reproduced"]
    assert mit.value_problems({**r, "it_sub_B2x": "1.5"}) == ["sub-classes off the recorded class B"]
    assert mit.value_problems({**r, "it_F_R_status": stc.UNSOLVED}) == ["a bound is not optimal"]


def test_missing_doubled_and_foreign_rows_are_invalid(exp: Path) -> None:
    src_rows, meta = mit.load_source(exp)
    jobs = mit.jobs_for(src_rows, meta, exp, mit.default_plan())
    src = {mit.key(r): r for r in mit.bound_rows(src_rows)}
    rows = [mit.timing_job(j) for j in jobs]
    assert mit.row_problems(rows, jobs, src) == []
    assert any("no row" in p for p in mit.row_problems(rows[1:], jobs, src))
    assert any("doubled" in p for p in mit.row_problems(rows + rows[:1], jobs, src))
    assert any("outside the plan" in p for p in mit.row_problems(rows, jobs[1:], src))


def test_recompute_detects_an_edited_reading_or_row(exp: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert mit.run(out, exp0140=exp, dry_run=True, log=quiet) == 0
    doc = reading(out)
    doc["rows"] = 999
    (out / mit.READING_FILE).write_text(json.dumps(doc))
    assert mit.recompute(out, exp0140=exp, log=quiet) == mit.INVALID_EXIT
    assert mit.run(tmp_path / "o2", exp0140=exp, dry_run=True, log=quiet) == 0
    lines = (tmp_path / "o2" / mit.ROWS_FILE).read_text().splitlines()
    r = json.loads(lines[0])
    r["it_persistence_covered"] = "999.0"
    (tmp_path / "o2" / mit.ROWS_FILE).write_text("\n".join([json.dumps(r), *lines[1:]]) + "\n")
    assert mit.recompute(tmp_path / "o2", exp0140=exp, log=quiet) == mit.INVALID_EXIT


def test_the_recompute_sample_is_registered_and_seeded(exp: Path) -> None:
    src_rows, meta = mit.load_source(exp)
    rows = [mit.timing_job(j) for j in mit.jobs_for(src_rows, meta, exp, mit.default_plan())]
    s1 = mit.resolve_sample(rows, meta)
    assert [mit.key(r) for r in s1] == [mit.key(r) for r in mit.resolve_sample(list(reversed(rows)), meta)]
    assert len(s1) == 2 * mit.RESOLVE_SAMPLE[12]


# --- segments and resume ---


def test_segments_are_saved_and_a_resume_solves_only_what_is_left(exp: Path, tmp_path: Path) -> None:
    calls: list[Any] = []

    def counting(job: Any) -> dict[str, str]:
        calls.append(mit.key(job["src"]))
        return mit.timing_job(job)

    out = tmp_path / "out"
    assert mit.run(out, exp0140=exp, dry_run=True, job_fn=counting, segment_rows=3, log=quiet) == 0
    segs = sorted((out / "segments").glob("read_*.jsonl"))
    assert len(segs) == 4 and len(calls) == 10
    segs[-1].unlink()  # the last segment lost: only its episode is solved again
    calls.clear()
    assert mit.run(out, exp0140=exp, dry_run=True, job_fn=counting, segment_rows=3, log=quiet) == 0
    assert len(calls) == 1
    with pytest.raises(ValueError, match="resume"):
        mit.run(out, exp0140=exp, dry_run=True, job_fn=counting, arms=[mit.BAR], log=quiet)


# --- readings (D4) on synthetic world sums ---


def ws(*worlds: dict[str, float]) -> dict[str, dict[str, float]]:
    out = {}
    for i, w in enumerate(worlds):
        subs = {c: float(w.get(c, 0.0)) for c in stm.SUB_CLASSES}
        out[f"w{i}"] = {**subs, "B": sum(subs.values()), "lost": sum(subs.values()) + 1.0, "units": 100.0,
                        "episodes": 1.0, "persistence_covered": 1.0, "persistence_demand": 2.0}
    return out


def test_within_window_when_the_interval_is_above_the_line() -> None:
    x = mit.stack_reading(ws({"B2x": 8, "B3": 2}, {"B2": 9, "B4": 1}, {"B1": 7, "B2x": 3}), "12|a")
    assert x["reading"] == mit.WITHIN_WINDOW_READING and x["interval"][0] > mit.LINE


def test_within_window_counts_b2x_where_r_would_be_near_zero() -> None:
    # the structural case: nearly all of class B is B2x; w is high, r is 0
    x = mit.stack_reading(ws({"B2x": 9, "B3": 1}, {"B2x": 8, "B3": 2}, {"B2x": 9, "B4": 1}), "12|a")
    assert x["reading"] == mit.WITHIN_WINDOW_READING and x["leading"] == "B2x"
    assert mit.reactive_table(ws({"B2x": 9, "B3": 1}, {"B2x": 8, "B3": 2}))["r"] == 0.0


def test_made_ahead_when_the_interval_is_below_the_line() -> None:
    x = mit.stack_reading(ws({"B3": 8, "B1": 2}, {"B4": 9, "B2x": 1}, {"B3": 7, "B2": 3}), "12|a")
    assert x["reading"] == mit.MADE_AHEAD_READING and x["interval"][1] < mit.LINE


def test_mixed_when_the_interval_crosses_the_line() -> None:
    x = mit.stack_reading(ws({"B1": 10}, {"B3": 10}, {"B2x": 10}, {"B4": 10}), "12|a")
    assert x["reading"] == mit.MIXED and x["interval"][0] <= mit.LINE <= x["interval"][1]
    assert x["w"] == pytest.approx(0.5)


def test_no_reactive_or_beyond_reactive_label_is_left() -> None:
    labels = {mit.WITHIN_WINDOW_READING, mit.MADE_AHEAD_READING, mit.MIXED, mit.UNDEFINED}
    assert labels == {"within_window", "made_ahead", "mixed", "undefined"}
    assert not hasattr(mit, "REACTIVE_READING") and not hasattr(mit, "BEYOND_REACTIVE_READING")
    assert not hasattr(stm, "BEYOND_REACTIVE") and stm.WITHIN_WINDOW == ("B1", "B2", "B2x")
    assert set(mit.registered_prereg_v31()["reading"]["labels"]) == labels


def test_undefined_with_fewer_than_two_worlds_or_no_class_b() -> None:
    assert mit.stack_reading(ws({"B1": 10}), "k")["reading"] == mit.UNDEFINED
    x = mit.stack_reading(ws({}, {}), "k")
    assert x["reading"] == mit.UNDEFINED and x["leading"] is None and x["note"] == "no class B unit"


def test_the_leading_sub_class_among_the_five_and_its_none_case() -> None:
    x = mit.stack_reading(ws({"B2x": 6, "B1": 2, "B3": 2}, {"B2x": 6, "B1": 2, "B3": 2}), "k")
    assert x["leading"] == "B2x"
    y = mit.stack_reading(ws({"B2x": 5, "B3": 4.5, "B1": 0.5}, {"B2x": 5, "B3": 4.5, "B1": 0.5}), "k")
    assert y["leading"] == mit.NONE  # 0.50 vs 0.45: below the 0.10 margin
    z = mit.stack_reading(ws({"B4": 6, "B3": 4}, {"B4": 6, "B3": 4}), "k")
    assert z["leading"] == "B4"  # exactly 0.10 ahead leads


def test_the_bootstrap_is_seeded_and_resamples_worlds() -> None:
    w = ws(*({"B1": float(i), "B3": float(10 - i), "B4": float(i % 3)} for i in range(1, 10)))
    assert mit.bootstrap_interval(w, "12|a") == mit.bootstrap_interval(dict(reversed(list(w.items()))), "12|a")
    assert mit.bootstrap_interval(w, "12|a") != mit.bootstrap_interval(w, "42|a")


def test_no_reported_table_changes_a_reading(exp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src_rows, meta = mit.load_source(exp)
    rows = [mit.timing_job(j) for j in mit.jobs_for(src_rows, meta, exp, mit.default_plan())]
    base = mit.build_reading(rows, meta)["readings"]
    # every reported input changed at once: regimes, rho, demand persistence, recorded stock over its limit, an extra
    # bound, the trace path; the readings stay identical
    meta2 = {w: {**m, "regime": "other", "rho": 1.0 - float(m["rho"])} for w, m in meta.items()}
    rows2 = [{**r, "it_persistence_covered": "7.0", "it_persistence_demand": "9.0", "it_limit_excess": "5",
              "it_extra_probe": "3.0", "regime": "x"} for r in rows]
    monkeypatch.setitem(mit.EXTRA_BOUNDS, "probe", lambda tr: stc.BoundResult("probe", 3.0, stc.OPTIMAL, "", 0, 0, 0,
                                                                             0.0))
    other = mit.build_reading(rows2, meta2)
    assert other["readings"] == base
    assert other["per_size"]["12"]["extra"][mit.DECIDING]["probe"]["units"] == pytest.approx(15.0)


def test_r_and_the_recipe_depth_never_change_a_reading(exp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src_rows, meta = mit.load_source(exp)
    rows = [mit.timing_job(j) for j in mit.jobs_for(src_rows, meta, exp, mit.default_plan())]
    base = mit.build_reading(rows, meta)
    rows2 = [{**r, "it_demand_by_depth": json.dumps({"1": 5.0, "unknown": 2.0})} for r in rows]
    monkeypatch.setattr(stm, "REACTIVE", ("B4",))  # r redefined: the reported r moves, no reading does
    other = mit.build_reading(rows2, meta)
    assert other["readings"] == base["readings"]
    r0 = base["per_size"]["12"]["reactive_under_today"][mit.DECIDING]["r"]
    r1 = other["per_size"]["12"]["reactive_under_today"][mit.DECIDING]["r"]
    assert r0 != r1
    assert other["per_size"]["12"]["recipe_depth"][mit.DECIDING]["units"] == {"1": 25.0, "unknown": 10.0}


def test_recipe_depth_from_the_process_sheets() -> None:
    tr = trace_b2x()  # products 4 = 1 x 5, 5 = 1 x 6, 6 primal; 2 = 1 x 3
    d = mit.recipe_depths(tr)
    assert (d[6], d[5], d[4], d[2], d[1]) == (1, 2, 3, 2, 1)
    tr["demand"] = [[1, 4, 3], [2, 4, 2], [2, 2, 1], [3, 99, 4]]
    assert mit.demand_by_depth(tr) == {"2": 1.0, "3": 5.0, "unknown": 4.0}
    cyc = {"producers": {"p": {"produces": [1], "sheets": [[1, {"c": 1}, [[2, 1]]], [2, {"c": 1}, [[1, 1]]]]}},
           "demand": [[1, 1, 2]]}
    assert mit.recipe_depths(cyc) == {1: None, 2: None} and mit.demand_by_depth(cyc) == {"unknown": 2.0}


def test_an_extra_bound_is_solved_per_episode_and_reported_only(exp: Path, tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(mit.EXTRA_BOUNDS, "fa_again", lambda tr: stm.solve(tr, stm.F_A))
    out = tmp_path / "out"
    assert mit.run(out, exp0140=exp, dry_run=True, log=quiet) == 0
    rows = [json.loads(x) for x in (out / mit.ROWS_FILE).read_text().splitlines()]
    assert all(r["it_extra_fa_again_status"] == stc.OPTIMAL for r in rows)


def test_demand_persistence_counts_what_the_previous_cycle_already_covered() -> None:
    tr = trace_b1()
    tr["demand"] = [[1, 2, 4], [2, 2, 2], [3, 2, 6], [3, 1, 3], [4, 1, 3]]
    # t = 2: min(4, 2) = 2 of 2; t = 3: product 2 min(2, 6) = 2 of 6, product 1 0 of 3; t = 4: product 1 3 of 3
    assert mit.demand_persistence(tr) == {"covered": 7.0, "demand": 14.0}
    pt = mit.persistence_table({"a": {**ws({"B3": 3, "B1": 1})["w0"], "persistence_covered": 1.0,
                                      "persistence_demand": 4.0}})
    assert pt["per_world"]["a"] == {"persistence": 0.25, "anticipation_share": 0.75} and pt["correlation"] is None
    assert mit.pearson([(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)]) == pytest.approx(1.0)


# --- refusals ---


def test_every_real_mode_refuses_while_v31_is_not_pinned(exp: Path, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mit, "PREREG_V31_SHA256", None)  # the unpinned case (v31 is pinned since task 1.3)
    with pytest.raises(ValueError, match="v31"):
        mit.run(tmp_path / "o", exp0140=exp, source_commit="a" * 40, log=quiet)
    with pytest.raises(ValueError, match="v31"):
        mit.run_timing(tmp_path / "o", exp0140=exp, source_commit="a" * 40, log=quiet)
    t = tmp_path / "timing.json"
    t.write_text(mit.timing_text({"format": mit.TIMING_FORMAT, "dry_run": False, "prereg": None}))
    with pytest.raises(ValueError, match="v31"):
        mit.run_size(t, 0.0, tmp_path, log=quiet)
    assert mit.main(["--mode", "run", "--exp0140", str(exp), "--out-dir", str(tmp_path / "o")]) == mit.INVALID_EXIT


def pin_v31(tmp_path: Path, exp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "m6_prereg_v31.json"
    monkeypatch.setattr(mit, "PREREG_V31_PATH", path)
    monkeypatch.setattr(mit, "PREREG_V31_SHA256", mit.freeze(exp, path))


def test_a_pinned_v31_still_refuses_a_bad_commit_a_filter_or_an_input_hash(exp: Path, tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    pin_v31(tmp_path, exp, monkeypatch)
    assert mit.prereg_problems() == []
    assert mit.real_problems(exp, "a" * 40, {"worlds": None}) == []
    assert mit.real_problems(exp, "abc", {}) == ["a real run needs a 40-hex --source-commit"]
    assert mit.real_problems(exp, "a" * 40, {"worlds": {12: 1}}) == ["a filter is set (['worlds'])"]
    monkeypatch.setattr(mit, "EXP0140_ROWS_SHA256", "0" * 64)
    assert any("episode_rows.jsonl" in p for p in mit.real_problems(exp, "a" * 40, {}))
    monkeypatch.setattr(mit.platform, "machine", lambda: "aarch64")
    assert any("not x86" in p for p in mit.real_problems(exp, "a" * 40, {}))
    monkeypatch.setattr(mit.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(mit, "LINE", 0.6)  # a reading rule edited after the freeze
    monkeypatch.setattr(mit, "READING_RULE", mit.READING_RULE + " edited")
    assert any("reading" in p for p in mit.prereg_problems())


def test_an_edit_to_the_slack_trace_code_under_the_chain_voids_v31(exp: Path, tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """Review round 1: the six programs run on slack_trace's buckets, played cycles, offer, lost units, program
    record and EXTRA_INPUTS. An edit to one (here: lost_buckets' placement moved) changes v31's chain and jobs
    fingerprints and the job fingerprint a resume pins, and a real timing / run refuses on v31 and on v30."""
    pin_v31(tmp_path, exp, monkeypatch)
    assert mit.real_problems(exp, "a" * 40, {}) == []
    before, jobs = mit.code_fingerprints(), mit.job_fingerprint()
    orig = stc.lost_buckets

    def lost_buckets(trace: Any) -> list[stc.LostBucket]:  # placement one cycle later
        return [stc.LostBucket(b.product, b.placement + 1, b.first, b.last, b.lost) for b in orig(trace)]

    monkeypatch.setattr(stc, "lost_buckets", lost_buckets)
    after = mit.code_fingerprints()
    assert after["chain"] != before["chain"] and after["jobs"] != before["jobs"]
    assert mit.job_fingerprint() != jobs
    assert any("v31" in p and "chain" in p for p in mit.prereg_problems())
    problems = mit.real_problems(exp, "a" * 40, {})
    assert any("v31" in p for p in problems) and any("v30" in p for p in problems)
    with pytest.raises(ValueError, match="v31"):
        mit.run_timing(tmp_path / "t", exp0140=exp, source_commit="a" * 40, log=quiet)
    monkeypatch.setattr(stc, "lost_buckets", orig)
    # a constant: EXTRA_INPUTS is not in v30's fingerprints, v31 catches it alone
    monkeypatch.setattr(stc, "EXTRA_INPUTS", {**stc.EXTRA_INPUTS, stc.F_A: True})
    assert mit.code_fingerprints()["chain"] != before["chain"]
    assert any("v31" in p for p in mit.real_problems(exp, "a" * 40, {}))
    monkeypatch.setattr(stc, "EXTRA_INPUTS", {**stc.EXTRA_INPUTS, stc.F_A: False})
    assert mit.code_fingerprints() == before and mit.real_problems(exp, "a" * 40, {}) == []


def test_real_timing_and_run_refuse_a_host_that_is_not_x86(exp: Path, tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    pin_v31(tmp_path, exp, monkeypatch)
    monkeypatch.setattr(mit.platform, "machine", lambda: "aarch64")
    assert mit.arch_problems() and mit.host_arch() == "aarch64"
    with pytest.raises(ValueError, match="not x86"):
        mit.run_timing(tmp_path / "t", exp0140=exp, source_commit="a" * 40, log=quiet)
    assert not (tmp_path / "t").exists()
    assert mit.main(["--mode", "run", "--exp0140", str(exp), "--source-commit", "a" * 40,
                     "--out-dir", str(tmp_path / "r")]) == mit.INVALID_EXIT
    assert "not x86" in capsys.readouterr().err and not (tmp_path / "r").exists()
    # a dry run records the architecture and does not refuse it
    assert mit.run(tmp_path / "d", exp0140=exp, dry_run=True, worlds={12: 1}, log=quiet) == 0
    assert json.loads((tmp_path / "d" / mit.RUN_FILE).read_text())["host_arch"] == "aarch64"
    for m in ("x86_64", "AMD64"):
        monkeypatch.setattr(mit.platform, "machine", lambda m=m: m)
        assert mit.arch_problems() == []
    doc = mit.registered_prereg_v31()
    assert doc["size_rule"]["machine"]["hosts"] == list(mit.X86) and "x86 only" in \
        doc["size_rule"]["machine"]["architecture"]


def test_a_dry_run_refuses_inputs_whose_hash_differs(exp: Path, tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mit, "SELECTION_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="selection.json"):
        mit.run(tmp_path / "o", exp0140=exp, dry_run=True, log=quiet)


def test_a_real_bound_set_must_be_the_registered_one(exp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src_rows, meta = mit.load_source(exp)
    assert mit.source_problems(src_rows, meta, real=False) == []
    assert any("not the registered" in p for p in mit.source_problems(src_rows, meta, real=True))
    # registered counts met (patched to the synthetic set): the trace digest still decides
    monkeypatch.setattr(mit, "BOUND_SET", {12: 10, 42: 0})
    monkeypatch.setattr(mit, "BOUND_REPLICATES", {12: [0], 42: []})
    assert mit.source_problems(src_rows, meta, real=True) == ["the bound set's trace hashes differ from the "
                                                              "registered digest"]
    monkeypatch.setattr(mit, "BOUND_TRACES", 10)
    monkeypatch.setattr(mit, "BOUND_TRACES_SHA256", mit.bound_traces_digest(src_rows)[1])
    assert mit.source_problems(src_rows, meta, real=True) == []
    bad = [{**r, "slack_F_B_status": stc.UNSOLVED} if i == 0 else r for i, r in enumerate(src_rows)]
    assert any("lack optimal" in p for p in mit.source_problems(bad, meta, real=False))


# --- timing and the size rule ---


def test_a_dry_timing_measures_every_bound_of_the_chain(exp: Path, tmp_path: Path) -> None:
    assert mit.run_timing(tmp_path, exp0140=exp, dry_run=True, sizes=[12], log=quiet) == 0
    t = json.loads((tmp_path / "timing.json").read_text())
    for a in mit.ARMS:
        cell = t["seconds"]["12"][a]
        assert set(stm.CHAIN) <= set(cell) and cell["ratio"] == pytest.approx(cell["job"] / 0.02)
    assert len(t["episodes"]) == 2 * len(WORLDS) and t["invalid"] == []


def timing_doc(sec12: float, sec42: float) -> dict[str, Any]:
    """Ratio 2 at 12, 3 at 42; every bound-set episode recorded at sec12 / sec42 F_A + F_B seconds."""
    eps = [[12, i, a, sec12] for i in range(48) for a in mit.ARMS for _ in range(4)]
    eps += [[42, i, a, sec42] for i in range(24) for a in mit.ARMS for _ in range(2)]
    cell = {"12": {"job": 2.0 * sec12, "ratio": 2.0}, "42": {"job": 3.0 * sec42, "ratio": 3.0}}
    return {"format": mit.TIMING_FORMAT, "dry_run": False, "prereg": None, "invalid": [], "episodes": eps,
            "seconds": {s: {a: dict(c) for a in mit.ARMS} for s, c in cell.items()}}


def test_the_size_rule_fits_cuts_42_to_16_worlds_or_refuses() -> None:
    fit = mit.size_rule(timing_doc(1.0, 100.0), 0.0)
    # cpu = 384 x 2 + 96 x 300 = 29568 s; wall 3696 s; billed (3696 + 145) x 8 / 3600 = 8.54 <= 10
    assert fit["run"] and fit["cuts"] == [] and fit["plan"] == {"12": 48, "42": 24}
    assert fit["estimate"]["billed_vcpu_h"] == pytest.approx((29568 / 8 + 145) * 8 / 3600)
    cut = mit.size_rule(timing_doc(1.0, 100.0), 3.0)  # limit (15 - 3) / 1.5 = 8 < 8.54; 64 at 42: 5.87
    assert cut["run"] and cut["cuts"] == ["worlds@42:first16"] and cut["plan"] == {"12": 48, "42": 16}
    assert cut["estimate"]["episodes"] == {"12": 384, "42": 64}
    no = mit.size_rule(timing_doc(1.0, 100.0), 7.0)  # limit 5.33 < 5.87
    assert not no["run"] and no["shortfall"] is not None and no["plan"] == mit.FLOOR
    long_ = mit.size_rule(timing_doc(1.0, 900.0), 0.0)  # the longest episode sets the wall
    assert long_["estimate"]["wall_seconds"] >= 2700.0
    bad = mit.size_rule({**timing_doc(1.0, 20.0), "invalid": ["x"]}, 0.0)
    assert not bad["run"] and bad["reason"] == "timing.json is invalid"


def test_a_dry_size_writes_sizes_json_and_exit_3_when_it_does_not_fit(tmp_path: Path) -> None:
    t = tmp_path / "timing.json"
    t.write_text(mit.timing_text(timing_doc(1.0, 20.0)))
    assert mit.run_size(t, 0.0, tmp_path, dry_run=True, log=quiet) == 0
    doc = json.loads((tmp_path / "sizes.json").read_text())
    assert doc["run"] and doc["timing_sha256"] == _sha(t)
    assert mit.sizes_problems(doc) == ["--sizes is not a real sizes.json"]
    assert mit.run_size(t, 14.0, tmp_path, dry_run=True, log=quiet) == mit.SIZE_EXIT


def test_a_sizes_json_that_says_no_run_stops_the_read(exp: Path, tmp_path: Path) -> None:
    s = tmp_path / "sizes.json"
    s.write_text(json.dumps({"run": False, "reason": "floor", "plan": mit.FLOOR}))
    assert mit.run(tmp_path / "o", exp0140=exp, dry_run=True, sizes_path=s, log=quiet) == mit.SIZE_EXIT


# --- the chain is taken from slack_timing ---


def test_the_driver_follows_slack_timings_chain() -> None:
    assert mit.PRIZE_BOUNDS == stm.CHAIN[1:-1] == ("F_R1", "F_R", "F_RX", "F_L")
    assert stm.SUB_CLASSES == ("B1", "B2", "B2x", "B3", "B4") and stm.REACTIVE == ("B1", "B2")
    doc = mit.registered_prereg_v31()
    assert doc["chain"]["order"] == list(stm.CHAIN) and doc["reading"]["line"] == 0.5
    assert set(doc["code_fingerprints"]) == {"chain", "jobs", "validity", "size_rule", "readings"}


def test_v30_still_matches_its_pin() -> None:
    assert sr.PREREG_V30_SHA256 is not None and sr.prereg_problems() == []
    assert _sha(sr.PREREG_V30_PATH) == sr.PREREG_V30_SHA256


def test_v31_equals_its_pin_and_the_code() -> None:
    assert mit.PREREG_V31_SHA256 is not None and mit.PREREG_V31_PATH.is_file()
    assert _sha(mit.PREREG_V31_PATH) == mit.PREREG_V31_SHA256
    assert mit.prereg_problems() == []
    doc = json.loads(mit.PREREG_V31_PATH.read_text())
    assert doc["reading"]["line"] == 0.5 and doc["reading"]["deciding_share"] == "w = (B1 + B2 + B2x) / B"
    assert doc["inputs_sha256"]["traces"]["bound_set_digest"] == mit.BOUND_TRACES_SHA256
    assert doc["bound_set"]["episodes"] == {"12": 384, "42": 96}


def test_the_registered_bound_set_digest_matches_exp0140_when_present() -> None:
    d = Path(__file__).resolve().parents[2] / "experiments" / "EXP-0140-m6-slack-read" / "artifacts" / "run"
    if mit.input_problems(d):
        pytest.skip("EXP-0140's run files are not lfs-pulled here")
    src_rows, meta = mit.load_source(d)
    assert mit.bound_traces_digest(src_rows) == (mit.BOUND_TRACES, mit.BOUND_TRACES_SHA256)
    assert mit.source_problems(src_rows, meta, real=True) == []
