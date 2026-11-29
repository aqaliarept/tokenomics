"""add-supply-cause-by-ttl task 1.3: the read driver `train/m6_supply_ttl.py` on synthetic rows (no torch): D4's
readings (`leading`, `no_single_cause`, `falls` / `level` / `rises`), D3's arm-level outcome (a required arm failing a
check, `f40_v15` failing consistency or neutrality, a learned arm failing at TTL 10), reported tables never changing a
reading, the plan and size rule (cut order, floor), the real-run refusals, the exit marker, and run -> recompute end
to end with an injected job function."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

import pytest

from tokenomics.eval import chain_timing as ct
from tokenomics.eval import fund_trace as ft
from tokenomics.eval import supply_trace as st
from tokenomics.train import m6_slack_read as sr
from tokenomics.train import m6_supply_ttl as m
from tokenomics.train import m6_ttl_read as tr

REPO = Path(__file__).resolve().parents[2]
EXP0139 = REPO / "experiments/EXP-0139-m6-ttl-read/artifacts/run"


def _lfs_present(p: Path) -> bool:
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


needs_exp0139 = pytest.mark.skipif(
    not all(_lfs_present(EXP0139 / f) for f in (m.SELECTION_FILE, m.LOCK_FILE, m.REFERENCE_FILE)),
    reason="EXP-0139 run files absent (git lfs pull)")


@pytest.fixture(autouse=True)
def _few_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "BOOTSTRAP_DRAWS", 600)


# --- synthetic rows ---

Units = Callable[[int, int, int, str, int], Mapping[str, float]]  # (world index, episode, replicate, arm, ttl)


def _row(world: str, episode: int, replicate: int, arm: str, ttl: int, classes: Mapping[str, float],
         ref: str = m.EXP0139, size: int = 12, units: float = 100.0, horizon: int = 100) -> dict[str, str]:
    """A played row with the registered fields, observer cells that sum per reason, recorder cells and this read's
    own fields (a twin row's hash equals its comparable fields')."""
    r: dict[str, str] = {
        "world": world, "episode": str(episode), "replicate": str(replicate), "arm": arm, "subject": arm,
        "size": str(size), "horizon": str(horizon), tr.TTL_FIELD: str(ttl), "units": repr(float(units)),
        "ordered_units": "200.0", "fulfilled_units": repr(float(units)), "dead": "false", "flag_dead": "false",
        "flag_rundown": "false", "flag_starved": "false", "holding_units_per_cycle": "1.5",
        "demand_digest": f"d-{world}-{episode}", "shock_digest": f"s-{world}-{episode}", "r_start": "1.0",
        "r_end": "0.9", "consumer_fill_rate": "{}", "investment_rejection_rate": "0.1",
        "stage": "m6-ttl-read", "seconds": "1.0"}
    if arm != m.K5:
        r["beyond_k"] = "0"
    by_reason: dict[str, float] = {}
    for k in st.CLASSES:
        v = float(classes.get(k, 0.0))
        r[f"st_{k}"] = repr(v)
        by_reason[st.CLASS_REASON[k]] = by_reason.get(st.CLASS_REASON[k], 0.0) + v
    for reason in tr.LOSS_REASONS:
        r[f"trace_lost_units_consumer_{reason}"] = repr(by_reason.get(reason, 0.0))
        r[f"st_reason_{reason}"] = repr(by_reason.get(reason, 0.0))
    r["trace_ttl_lost_units_consumer_inputs_short"] = "0.0"
    r["trace_ttl_lost_units_consumer_inputs_ok"] = "0.0"
    r["st_lost_consumer_total"] = repr(sum(by_reason.values()))
    for k in (*st.CHECK_COUNTERS, *st.INFO_COUNTERS):
        r[f"st_{k}"] = "0.0"
    r.update({ct.CT_CONSUMER_HELD: '{"0":3}', ct.CT_CONSUMER_RESOLVED: '{"completed":{"1":3},"lost":{},"open":0}',
              ct.CT_INPUT: "{}", ct.CT_B2: '{"units":0}', ct.CT_PLACEMENT_MISMATCH: "0.0",
              ct.CT_B2_UNITS: repr(sum(float(classes.get(k, 0.0)) for k in st.B2))})
    r.update(ft.FundObserver().cells())  # the fund recorder's cells (zero sums, no failed check)
    r.update({"sc_reference": ref, "sc_history": str(st.history_cycles_for(ttl)), "sc_play_seconds": "1.0"})
    if ref == m.TWIN:
        r.update({"sc_twin_seconds": "1.0", "sc_twin_diff": "[]", "sc_twin_sha256": m.comparable_sha(r)})
    return r


def _ref_for(arm: str, ttl: int) -> str:
    return m.TWIN if ttl == m.LIMIT_TTL or arm == m.DEF else m.EXP0139


def _synthetic(units: Units, *, worlds: int = 6, arms: tuple[str, ...] = (m.K5, m.DEF, m.V15),
               ttls: tuple[int, ...] = m.ALL_TTLS) -> tuple[list[dict[str, str]], list[dict[str, Any]],
                                                           dict[tr.Key, dict[str, str]], dict[str, dict[str, Any]]]:
    """(rows, jobs, EXP-0139 reference, meta) of a valid 12-producer run."""
    rows, jobs, ref = [], [], {}
    meta = {}
    for w in range(worlds):
        name = f"w{w:02d}"
        meta[name] = {"size": 12, "index": w, "regime": "calm", "rho": 0.3 + 0.01 * w}
        for ep in (0, 1):
            for rep in (0, 1):
                for arm in arms:
                    for t in ttls:
                        kind = _ref_for(arm, t)
                        row = _row(name, 100 + ep, rep, arm, t, units(w, ep, rep, arm, t), kind)
                        rows.append(row)
                        jobs.append({"world": name, "episode": 100 + ep, "replicate": rep, "arm": arm, "subject": arm,
                                     "size": 12, "horizon": 100, tr.TTL_FIELD: t, "sc_reference": kind})
                        if kind == m.EXP0139:
                            ref[tr.key(row)] = dict(row)
    return rows, jobs, ref, meta


def _base_units(w: int, ep: int, rep: int, arm: str, t: int) -> dict[str, float]:
    """b2 late leads at TTL 3 in every world; it falls from TTL 2 to 3, displaced rises, a_held stays level."""
    noise = (-1.0, 1.0)[(w + ep + rep) % 2]
    late = {2: 80.0, 3: 60.0, 4: 58.0, 10: 30.0}[t] + noise
    disp = {2: 5.0, 3: 15.0, 4: 15.0, 10: 20.0}[t] + noise
    return {"b2_late": late, "c_displaced": disp, "a_held": 10.0 + noise * (1 if w % 2 else -1), "b1_not_ordered": 3.0}


def _reading(rows: list[dict[str, str]], jobs: list[dict[str, Any]], ref: Mapping, meta: Mapping,
             plan: m.Plan | None = None) -> dict[str, Any]:
    problems, status = m.read_problems(rows, jobs, ref)
    pins = {"dry_run": False, "neutrality": m.EXP0139, "filters": {}}
    return m.reading_doc(pins, problems, status, rows, meta, plan or m.Plan(sizes=[12]), ref)


# --- constants against the observer ---


def test_classes_match_the_observer() -> None:
    assert set(m.CLASS_ORDER) == set(st.GROUPS) and len(m.CLASS_ORDER) == len(st.GROUPS)
    assert m.B2_SUB_ORDER == st.B2_SUBS
    assert m.ARMS == ("k5_rf5", "f40_def", "f40_v15") and m.REQUIRED == ("k5_rf5", "f40_def")


# --- D4: the readings ---


def test_a_leading_class_and_the_changes() -> None:
    rows, jobs, ref, meta = _synthetic(_base_units)
    doc = _reading(rows, jobs, ref, meta)
    assert doc["reading"] == "valid", doc["invalid"]
    for a in m.ARMS:
        x = doc["readings"][a]
        assert x["status"] == m.READ
        assert x["cause_at_ttl3"] == {"reading": m.LEADING, "class": "b2_not_delivered",
                                      "top_two": ["b2_not_delivered", "c_outbid"]}
        assert x["change"]["2_3"]["b2_not_delivered"] == m.FALLS
        assert x["change"]["2_3"]["c_outbid"] == m.RISES
        assert x["change"]["2_3"]["a_capacity"] == m.LEVEL
        assert x["change"]["3_4"]["c_outbid"] == m.LEVEL
    sub = doc["detail"][m.K5]["cause_at_ttl3_detail"]["b2_sub_cause"]
    assert sub["reading"] == m.LEADING and sub["class"] == "late"


def test_no_single_cause_when_two_classes_are_close() -> None:
    def units(w: int, ep: int, rep: int, arm: str, t: int) -> dict[str, float]:
        flip = 1.0 if (w + ep) % 2 else -1.0
        return {"a_held": 40.0 + 3 * flip, "c_displaced": 38.0 - 3 * flip, "b1_not_ordered": 5.0}

    rows, jobs, ref, meta = _synthetic(units)
    doc = _reading(rows, jobs, ref, meta)
    c = doc["readings"][m.K5]["cause_at_ttl3"]
    assert c["reading"] == m.NO_SINGLE_CAUSE and c["class"] is None
    assert c["top_two"] == ["a_capacity", "c_outbid"]


def test_lead_margin_alone_is_not_enough() -> None:
    """Largest in every draw but within 0.10 of the runner-up: no_single_cause."""
    def units(w: int, ep: int, rep: int, arm: str, t: int) -> dict[str, float]:
        return {"b2_late": 45.0, "c_displaced": 40.0, "a_held": 15.0}

    rows, jobs, ref, meta = _synthetic(units)
    detail = _reading(rows, jobs, ref, meta)["detail"][m.K5]["cause_at_ttl3_detail"]
    assert detail["top_frequency"]["b2_not_delivered"] == 1.0
    assert detail["reading"] == m.NO_SINGLE_CAUSE


def test_change_labels() -> None:
    a = [{"world": f"w{w}", "episode": "1", "replicate": "0", "v": 10.0} for w in range(5)]
    up = [{**r, "v": 10.0 + 5 + (w % 2)} for w, r in enumerate(a)]
    flat = [{**r, "v": 10.0 + (1 if w % 2 else -1)} for w, r in enumerate(a)]
    down = [{**r, "v": 10.0 - 5 - (w % 2)} for w, r in enumerate(a)]
    v: Callable[[Mapping[str, Any]], float] = lambda r: float(r["v"])  # noqa: E731
    assert m.paired_change(a, up, v)["reading"] == m.RISES
    assert m.paired_change(a, down, v)["reading"] == m.FALLS
    assert m.paired_change(a, flat, v)["reading"] == m.LEVEL
    assert m.paired_change(a[:1], up[:1], v)["reading"] == m.UNDEFINED


def test_undefined_without_lost_units() -> None:
    rows, jobs, ref, meta = _synthetic(lambda *_: {})
    doc = _reading(rows, jobs, ref, meta)
    assert doc["readings"][m.K5]["cause_at_ttl3"]["reading"] == m.UNDEFINED


# --- D3: the arm-level outcome ---


def _break_consistency(row: dict[str, str]) -> None:
    row["st_a_held"] = repr(float(row["st_a_held"]) + 7)  # the classes no longer sum to the traced no_fit units


def test_required_arm_failing_consistency_is_invalid() -> None:
    rows, jobs, ref, meta = _synthetic(_base_units)
    _break_consistency(next(r for r in rows if r["arm"] == m.DEF and r[tr.TTL_FIELD] == "3"))
    doc = _reading(rows, jobs, ref, meta)
    assert doc["reading"] == m.INVALID
    assert any("required arm f40_def: consistency" in p for p in doc["invalid"])


def test_required_arm_failing_neutrality_is_invalid() -> None:
    rows, jobs, ref, meta = _synthetic(_base_units)
    k = next(k for k in ref if k[3] == m.K5)
    ref[k] = {**ref[k], "units": "999.0"}
    doc = _reading(rows, jobs, ref, meta)
    assert doc["reading"] == m.INVALID and any("required arm k5_rf5: neutrality" in p for p in doc["invalid"])


def test_twin_difference_on_a_required_arm_is_invalid() -> None:
    rows, jobs, ref, meta = _synthetic(_base_units)
    r = next(r for r in rows if r["arm"] == m.DEF and r["sc_reference"] == m.TWIN)
    r["sc_twin_diff"] = '["units"]'
    assert _reading(rows, jobs, ref, meta)["reading"] == m.INVALID
    rows2, jobs2, ref2, meta2 = _synthetic(_base_units)
    r2 = next(r for r in rows2 if r["arm"] == m.DEF and r["sc_reference"] == m.TWIN)
    r2["units"] = "1.0"  # the stored row no longer hashes to its twin
    assert _reading(rows2, jobs2, ref2, meta2)["reading"] == m.INVALID


def test_v15_failing_consistency_is_not_read_and_the_run_stays_valid() -> None:
    rows, jobs, ref, meta = _synthetic(_base_units)
    for r in rows:
        if r["arm"] == m.V15 and r[tr.TTL_FIELD] == "2":
            r["st_history_missing"] = "2.0"  # an observer check counter
    doc = _reading(rows, jobs, ref, meta)
    assert doc["reading"] == "valid", doc["invalid"]
    assert doc["readings"][m.V15]["status"] == m.NOT_READ
    assert "consistency" in doc["readings"][m.V15]["failing"]
    assert doc["readings"][m.K5]["status"] == m.READ and doc["readings"][m.DEF]["status"] == m.READ


def test_v15_failing_neutrality_is_invalid() -> None:
    rows, jobs, ref, meta = _synthetic(_base_units)
    k = next(k for k in ref if k[3] == m.V15)
    ref[k] = {**ref[k], "demand_digest": "other"}
    doc = _reading(rows, jobs, ref, meta)
    assert doc["reading"] == m.INVALID and any(p.startswith("f40_v15: neutrality") for p in doc["invalid"])


def _fail(row: Mapping[str, str], twin: str | None = None) -> dict[str, str]:
    """A job's failure row; `twin` = what its unobserved twin did (`TWIN_FAILED` / `TWIN_PLAYED`; None: no twin)."""
    r = {"scope": "job", "check": "observation_space", "error_type": "ContractViolation", "message": "out of space",
         "world": row["world"], "episode": row["episode"], "subject": row["arm"], "replicate": row["replicate"],
         tr.TTL_FIELD: row[tr.TTL_FIELD]}
    if twin is not None:
        r.update({"sc_reference": m.TWIN, m.TWIN_STATUS: twin})
    return r


@pytest.mark.parametrize("arm", [m.DEF, m.V15])
def test_learned_arm_failing_at_ttl10_in_both_plays_is_not_played_there(arm: str) -> None:
    rows, jobs, ref, meta = _synthetic(_base_units)
    i = next(i for i, r in enumerate(rows) if r["arm"] == arm and r[tr.TTL_FIELD] == "10")
    rows[i] = _fail(rows[i], m.TWIN_FAILED)
    doc = _reading(rows, jobs, ref, meta)
    assert doc["reading"] == "valid", doc["invalid"]
    assert doc["arms"][arm]["ttl10"] == m.NOT_PLAYED and doc["readings"][arm]["status"] == m.READ
    assert "10" not in doc["reported"]["12"]["side_effects"][arm]


@pytest.mark.parametrize("arm", [m.K5, m.DEF, m.V15])
def test_observer_only_failure_at_ttl10_is_a_neutrality_difference(arm: str) -> None:
    """Review round 1: the observed play failed while its unobserved twin played -> invalid, never "not played"."""
    rows, jobs, ref, meta = _synthetic(_base_units)
    i = next(i for i, r in enumerate(rows) if r["arm"] == arm and r[tr.TTL_FIELD] == "10")
    rows[i] = _fail(rows[i], m.TWIN_PLAYED)
    doc = _reading(rows, jobs, ref, meta)
    assert doc["reading"] == m.INVALID
    assert any("neutrality" in p and "twin played" in p for p in doc["invalid"]), doc["invalid"]
    problems, status = m.read_problems(rows, jobs, ref)
    assert status[arm]["ttl10_failures"] == [] and "neutrality" in status[arm]["failing"]


def test_a_failure_without_its_twin_status_is_no_not_played() -> None:
    """Only a failure the twin shows too means "not played": a failed TTL-10 row that does not say so is a failure."""
    rows, jobs, ref, meta = _synthetic(_base_units)
    i = next(i for i, r in enumerate(rows) if r["arm"] == m.DEF and r[tr.TTL_FIELD] == "10")
    rows[i] = _fail(rows[i])
    assert _reading(rows, jobs, ref, meta)["reading"] == m.INVALID


def test_bar_failing_at_ttl10_or_a_job_elsewhere_is_invalid() -> None:
    for twin in (m.TWIN_FAILED, m.TWIN_PLAYED):  # the bar failing at TTL 10 is invalid whatever its twin did
        rows, jobs, ref, meta = _synthetic(_base_units)
        i = next(i for i, r in enumerate(rows) if r["arm"] == m.K5 and r[tr.TTL_FIELD] == "10")
        rows[i] = _fail(rows[i], twin)
        doc = _reading(rows, jobs, ref, meta)
        assert doc["reading"] == m.INVALID and doc["arms"][m.K5]["ttl10_failures"] == []
    rows, jobs, ref, meta = _synthetic(_base_units)
    i = next(i for i, r in enumerate(rows) if r["arm"] == m.V15 and r[tr.TTL_FIELD] == "3")
    rows[i] = _fail(rows[i])
    assert _reading(rows, jobs, ref, meta)["reading"] == m.INVALID


def test_missing_or_doubled_row_is_invalid() -> None:
    rows, jobs, ref, meta = _synthetic(_base_units)
    assert _reading(rows[1:], jobs, ref, meta)["reading"] == m.INVALID
    assert _reading(rows + rows[:1], jobs, ref, meta)["reading"] == m.INVALID


def test_a_failing_recorder_check_drops_only_that_arms_timing_tables() -> None:
    """Director ruling 3: the recorder's own checks are not D3 consistency."""
    rows, jobs, ref, meta = _synthetic(_base_units)
    before = _reading(rows, jobs, ref, meta)
    r = next(r for r in rows if r["arm"] == m.K5 and r[tr.TTL_FIELD] == "3")
    r[ct.CT_PLACEMENT_MISMATCH] = "1.0"
    ref[tr.key(r)] = dict(r)
    doc = _reading(rows, jobs, ref, meta)
    assert doc["reading"] == "valid", doc["invalid"]
    assert doc["readings"] == before["readings"] and doc["readings"][m.K5]["status"] == m.READ
    st_ = doc["arms"][m.K5]
    assert st_["timing_tables"] == "dropped" and "ct_placement_mismatch" in st_["timing_failing"][0]
    assert st_["dropped_cells"] == {} and st_["failing"] == {}
    timing = doc["reported"]["12"]["chain_timing"]
    assert timing[m.K5] == {"dropped": st_["timing_failing"]}
    assert set(timing[m.DEF]) == {"2", "3", "4", "10"} and doc["arms"][m.DEF]["timing_tables"] == "kept"
    assert doc["reported"]["12"]["side_effects"] == before["reported"]["12"]["side_effects"]
    r[ct.CT_B2_UNITS] = "999.0"  # the other recorder check: b2 units timed differ from the observer's
    r[ct.CT_PLACEMENT_MISMATCH] = "0.0"
    ref[tr.key(r)] = dict(r)
    doc = _reading(rows, jobs, ref, meta)
    assert doc["reading"] == "valid" and doc["arms"][m.K5]["timing_tables"] == "dropped"
    assert "b2 timed 999.0" in doc["arms"][m.K5]["timing_failing"][0]
    text = m.result_skeleton(doc)
    assert "dropped (" in text


def _with_42(rows: list[dict[str, str]], jobs: list[dict[str, Any]], ref: dict, meta: dict) -> dict:
    """Add a reported 42-producer part (2 worlds, k5_rf5 and f40_def, TTL 2 / 3, replicate 0); returns the meta."""
    meta42 = dict(meta, **{"x00": {"size": 42, "index": 0, "regime": "calm", "rho": 0.5},
                           "x01": {"size": 42, "index": 1, "regime": "calm", "rho": 0.6}})
    for w in ("x00", "x01"):
        for ep in (0, 1):
            for arm in (m.K5, m.DEF):
                for t in (2, 3):
                    kind = m.EXP0139 if arm == m.K5 else m.TWIN
                    row = _row(w, 200 + ep, 0, arm, t, {"a_held": 99.0}, kind, size=42, horizon=200)
                    rows.append(row)
                    jobs.append({"world": w, "episode": 200 + ep, "replicate": 0, "arm": arm, "subject": arm,
                                 "size": 42, "horizon": 200, tr.TTL_FIELD: t, "sc_reference": kind})
                    if kind == m.EXP0139:
                        ref[tr.key(row)] = dict(row)
    return meta42


def test_neutrality_failure_on_a_reported_only_cell_is_invalid() -> None:
    """Director ruling 4: a neutrality difference on any cell of any arm keeps the run invalid."""
    for arm in m.ARMS:  # TTL 10 (twin reference), every arm
        rows, jobs, ref, meta = _synthetic(_base_units)
        r = next(r for r in rows if r["arm"] == arm and r[tr.TTL_FIELD] == "10")
        r["sc_twin_diff"] = '["units"]'
        doc = _reading(rows, jobs, ref, meta)
        assert doc["reading"] == m.INVALID and any("neutrality" in p for p in doc["invalid"]), arm
    for arm in (m.K5, m.DEF):  # 42 producers: EXP-0139's row (bar) or the twin (f40_def)
        rows, jobs, ref, meta = _synthetic(_base_units)
        meta42 = _with_42(rows, jobs, ref, meta)
        r = next(r for r in rows if r["arm"] == arm and r["size"] == "42")
        if arm == m.K5:
            ref[tr.key(r)] = {**ref[tr.key(r)], "units": "1.0"}
        else:
            r["sc_twin_diff"] = '["demand_digest"]'
        doc = _reading(rows, jobs, ref, meta42, m.Plan())
        assert doc["reading"] == m.INVALID and any(f"{arm}: neutrality" in p for p in doc["invalid"]), arm


def test_consistency_failure_on_a_reported_only_cell_drops_only_that_cell() -> None:
    """Director ruling 4: a consistency failure at TTL 10 or at 42 producers drops that cell's tables, names the
    check, and leaves validity and the 12-producer TTL 2-4 reading alone, for every arm."""
    rows, jobs, ref, meta = _synthetic(_base_units)
    meta42 = _with_42(rows, jobs, ref, meta)
    before = _reading(rows, jobs, ref, meta42, m.Plan())
    assert before["reading"] == "valid", before["invalid"]
    for r in rows:
        if (r["arm"] == m.K5 and r[tr.TTL_FIELD] == "10") or (r["arm"] == m.DEF and r[tr.TTL_FIELD] == "10" and
                                                                r["world"] == "w00"):
            _break_consistency(r)
        if r["arm"] == m.K5 and r["size"] == "42" and r[tr.TTL_FIELD] == "2":
            r["st_qty_mismatch"] = "1.0"  # an observer check counter
            ref[tr.key(r)] = dict(r)
    for r in rows:  # a twin row's stored hash is of its comparable fields (own st_ fields aside: unchanged)
        assert r.get("sc_reference") != m.TWIN or r["sc_twin_sha256"] == m.comparable_sha(r)
    doc = _reading(rows, jobs, ref, meta42, m.Plan())
    assert doc["reading"] == "valid", doc["invalid"]
    assert doc["readings"] == before["readings"]
    assert doc["detail"] == before["detail"]
    assert set(doc["arms"][m.K5]["dropped_cells"]) == {"12:ttl10", "42:ttl2"}
    assert "rows fail a check" in doc["arms"][m.K5]["dropped_cells"]["12:ttl10"][0]
    assert set(doc["arms"][m.DEF]["dropped_cells"]) == {"12:ttl10"}
    assert doc["arms"][m.V15]["dropped_cells"] == {}
    rep12, rep42 = doc["reported"]["12"], doc["reported"]["42"]
    for table in ("cause", "side_effects", "chain_timing", "per_world", "against_exp0139", "units_vs_ttl2"):
        assert "10" not in rep12[table][m.K5] and "10" not in rep12[table][m.DEF], table
        assert "10" in rep12[table][m.V15], table
    assert "4_10" not in rep12["change"][m.K5] and "4_10" in rep12["change"][m.V15]
    assert "2" not in rep42["cause"][m.K5] and "3" in rep42["cause"][m.K5] and "2" in rep42["cause"][m.DEF]
    assert "2_3" not in rep42["change"][m.K5] and "2_3" in rep42["change"][m.DEF]
    assert doc["arms"][m.K5]["status"] == m.READ and doc["arms"][m.K5]["failing"] == {}
    assert "12:ttl10" in m.result_skeleton(doc)


def test_v15_judged_on_deciding_cells_only() -> None:
    """Director ruling 5: f40_v15 failing consistency at TTL 10 loses only its TTL-10 tables; it is still read."""
    rows, jobs, ref, meta = _synthetic(_base_units)
    before = _reading(rows, jobs, ref, meta)
    for r in rows:
        if r["arm"] == m.V15 and r[tr.TTL_FIELD] == "10":
            r["st_history_missing"] = "1.0"
    doc = _reading(rows, jobs, ref, meta)
    assert doc["reading"] == "valid", doc["invalid"]
    assert doc["readings"][m.V15]["status"] == m.READ and doc["readings"] == before["readings"]
    assert set(doc["arms"][m.V15]["dropped_cells"]) == {"12:ttl10"}
    assert "10" not in doc["reported"]["12"]["side_effects"][m.V15]
    assert "4" in doc["reported"]["12"]["side_effects"][m.V15]
    assert "10" not in doc["reported"]["12"]["f40_def_minus_f40_v15"]
    assert "10" in doc["reported"]["12"]["side_effects"][m.DEF]
    # failing at a deciding TTL instead: not read, its failing cell dropped, its consistent cells still reported
    rows, jobs, ref, meta = _synthetic(_base_units)
    for r in rows:
        if r["arm"] == m.V15 and r[tr.TTL_FIELD] == "4":
            r["st_history_missing"] = "1.0"
            ref[tr.key(r)] = dict(r)
    doc = _reading(rows, jobs, ref, meta)
    assert doc["reading"] == "valid" and doc["readings"][m.V15]["status"] == m.NOT_READ
    assert set(doc["arms"][m.V15]["dropped_cells"]) == {"12:ttl4"}
    assert "4" not in doc["reported"]["12"]["side_effects"][m.V15]
    assert "2" in doc["reported"]["12"]["side_effects"][m.V15]


def test_never_bid_is_a_ninth_class_that_can_lead() -> None:
    """Director ruling 1: never_bid stays a ninth top-level class; the nine shares sum to one."""
    def units(w: int, ep: int, rep: int, arm: str, t: int) -> dict[str, float]:
        return {"never_bid": 60.0 + w, "b2_late": 20.0, "c_displaced": 10.0}

    rows, jobs, ref, meta = _synthetic(units)
    doc = _reading(rows, jobs, ref, meta)
    c = doc["readings"][m.K5]["cause_at_ttl3"]
    assert c["reading"] == m.LEADING and c["class"] == "never_bid"
    shares = doc["detail"][m.K5]["cause_at_ttl3_detail"]["shares"]
    assert set(shares) == set(m.CLASS_ORDER) and len(shares) == 9
    assert sum(shares.values()) == pytest.approx(1.0)
    assert m.registered_prereg_v32()["reading"]["classes"][-1] == "never_bid"
    assert "ninth" in m.registered_prereg_v32()["reading"]["ninth_class"]


def test_a_tied_bootstrap_draw_counts_for_neither_class() -> None:
    """Director ruling 2: two classes tied for the largest share in every draw: frequency 0 for both."""
    ws = {f"w{i}": {"x": 5.0, "y": 5.0, "z": 1.0 + i, "lost": 11.0 + i, "episodes": 1.0} for i in range(4)}
    freq = m.top_frequency(ws, ("x", "y", "z"), "lost", "tie")
    assert freq["x"] == 0.0 and freq["y"] == 0.0
    out = m.leading_rule(ws, ("x", "y", "z"), "lost", "tie")
    assert out["reading"] == m.NO_SINGLE_CAUSE and out["lead"] == 0.0
    assert "counts for none" in m.registered_prereg_v32()["reading"]["tie_rule"]


def test_result_skeleton_units_fill_table_funding_and_caveats() -> None:
    rows, jobs, ref, meta = _synthetic(_base_units)
    text = m.result_skeleton(_reading(rows, jobs, ref, meta))
    assert "## Leading cause and deliveries per TTL (12 producers)" in text
    assert "| arm | TTL | cause | delivered units / episode | fill rate |" in text
    for a in m.ARMS:
        for t in m.ALL_TTLS:
            assert any(line.startswith(f"| {a} | {t} | ") and line.endswith(" | 0.500 |") for line in
                       text.splitlines()), (a, t)
    assert "| k5_rf5 | 3 | leading b2_not_delivered | 100.0 | 0.500 |" in text
    assert m.FUNDING_LAG in text and "funded in its first cycle or it expires" in text
    for c in m.TIMING_CAVEATS:
        assert c in text


# --- reported tables never change a reading ---


def test_no_reported_table_changes_a_reading() -> None:
    rows, jobs, ref, meta = _synthetic(_base_units)
    before = _reading(rows, jobs, ref, meta)
    busy = ft.FundObserver()  # the fund recorder's cells (task 1.4b): reported only
    busy.glob.update(fund=100.0, budget=99.0, granted=50.0, asked=80.0, unmet=30.0, unspent=49.0, overlap=30.0)
    for r in rows:  # everything only reported tables read: timing cells, units, flags, holding, TTL 10's classes
        r[ct.CT_CONSUMER_HELD] = '{"2":3}'
        r[ft.FT_FUND] = busy.cells()[ft.FT_FUND]
        r["holding_units_per_cycle"] = "9.0"
        r["flag_dead"] = "true"
        r["investment_rejection_rate"] = "0.9"
        r["beyond_k"] = "4" if r["arm"] != m.K5 else r.get("beyond_k", "")
        if r[tr.TTL_FIELD] == "10":
            _scale_classes(r, 3.0)
    for r in rows:
        if r["sc_reference"] == m.TWIN:
            r["sc_twin_sha256"] = m.comparable_sha(r)
    ref = {k: next(r for r in rows if tr.key(r) == k) for k in ref}
    after = _reading(rows, jobs, ref, meta)
    assert after["reading"] == "valid", after["invalid"]
    assert after["readings"] == before["readings"]
    assert after["reported"] != before["reported"]
    assert after["detail"] == before["detail"]


def _scale_classes(r: dict[str, str], f: float) -> None:
    for k in [k for k in r if k.startswith(("st_", "trace_lost_units_consumer_")) and not k.startswith(
            ("st_producer", "st_history", "st_unregistered", "st_qty", "st_multi"))]:
        try:
            r[k] = repr(float(r[k]) * f)
        except ValueError:
            pass
    r[ct.CT_B2_UNITS] = repr(sum(float(r[f"st_{k}"]) for k in st.B2))


def test_42_rows_never_enter_the_readings() -> None:
    rows, jobs, ref, meta = _synthetic(_base_units)
    before = _reading(rows, jobs, ref, meta)["readings"]
    meta42 = dict(meta, **{"x00": {"size": 42, "index": 0, "regime": "calm", "rho": 0.5},
                           "x01": {"size": 42, "index": 1, "regime": "calm", "rho": 0.6}})
    for w in ("x00", "x01"):
        for ep in (0, 1):
            for arm in (m.K5, m.DEF):
                for t in (2, 3):
                    kind = m.EXP0139 if arm == m.K5 else m.TWIN
                    row = _row(w, 200 + ep, 0, arm, t, {"a_held": 99.0}, kind, size=42, horizon=200)
                    rows.append(row)
                    jobs.append({"world": w, "episode": 200 + ep, "replicate": 0, "arm": arm, "subject": arm,
                                 "size": 42, "horizon": 200, tr.TTL_FIELD: t, "sc_reference": kind})
                    if kind == m.EXP0139:
                        ref[tr.key(row)] = dict(row)
    doc = _reading(rows, jobs, ref, meta42, m.Plan())
    assert doc["reading"] == "valid", doc["invalid"]
    assert doc["readings"] == before
    assert doc["reported"]["42"]["cause"][m.K5]["2"]["shares"]["a_capacity"] == 1.0


# --- the plan, the jobs and the size rule ---


def test_plan_cuts_in_order_and_floor() -> None:
    p = m.Plan()
    assert m.plan_problems(p) == []
    seq = []
    for c in m.SIZE_CUTS:
        p = m.apply_cut(p, c)
        seq.append(p.to_dict())
        assert m.plan_problems(p) == []
    assert seq[0]["sizes"] == [12] and seq[1]["v15"] is False
    assert seq[2]["ttl10_replicates"] == [0] and seq[3]["twin_replicates"] == [0]
    assert p.to_dict() == m.floor_plan().to_dict()
    bad = m.Plan(v15=False)  # f40_v15 cut while 42 is kept: not in the rule's order
    assert m.plan_problems(bad)
    assert m.plan_problems(m.Plan(ttl10_arms=[m.DEF]))


def test_planned_references() -> None:
    p = m.Plan()
    assert m.planned(p, 12, 0, m.K5, 3, 1) == m.EXP0139
    assert m.planned(p, 12, 0, m.V15, 4, 0) == m.EXP0139
    assert m.planned(p, 12, 5, m.DEF, 2, 1) == m.TWIN
    assert m.planned(p, 12, 5, m.V15, 10, 1) == m.TWIN
    assert m.planned(p, 42, 0, m.DEF, 3, 0) == m.TWIN and m.planned(p, 42, 1, m.DEF, 3, 0) == m.NONE
    assert m.planned(p, 42, 0, m.V15, 2, 0) is None and m.planned(p, 42, 0, m.K5, 4, 0) is None
    assert m.planned(p, 42, 0, m.K5, 2, 1) is None
    f = m.floor_plan()
    assert m.planned(f, 12, 0, m.DEF, 2, 1) == m.NONE and m.planned(f, 12, 0, m.DEF, 10, 1) is None
    assert m.planned(f, 42, 0, m.K5, 2, 0) is None and m.planned(f, 12, 0, m.V15, 3, 0) is None


@needs_exp0139
def test_read_jobs_on_the_selection() -> None:
    doc = sr.load_selection(EXP0139 / m.SELECTION_FILE)
    jobs = m.read_jobs(doc, EXP0139 / m.SELECTION_FILE, m.Plan(), dict(m.HORIZONS), "T", "S")
    n12 = [j for j in jobs if j["size"] == 12]
    n42 = [j for j in jobs if j["size"] == 42]
    assert len(n12) == 48 * 2 * 2 * 3 * 4 and len(n42) == 24 * 2 * 1 * 2 * 2
    assert sum(j["sc_reference"] == m.TWIN for j in n12) == 48 * 2 * 2 * (3 + 3)  # f40_def at TTL 2-4, every arm at TTL 10
    assert sum(j["sc_reference"] == m.TWIN for j in n42) == 4
    assert len({tr.key(j) for j in jobs}) == len(jobs)
    assert all(j["sc_history"] == (12 if j[tr.TTL_FIELD] == 10 else 8) for j in jobs)
    assert jobs[0]["size"] == 42 and jobs[0]["sc_reference"] == m.TWIN  # longest first
    # the reference rows cover every exp0139 job
    ref = m.load_reference(EXP0139 / m.REFERENCE_FILE)
    assert all(tr.key(j) in ref for j in jobs if j["sc_reference"] == m.EXP0139)
    dry = m.read_jobs(doc, EXP0139 / m.SELECTION_FILE, m.Plan(), {12: 12, 42: 12}, "T", "S", worlds={12: 2},
                      episodes=1, arms=[m.K5, m.DEF], ttls=[2, 3], all_twin=True)
    assert len(dry) == 2 * 1 * 2 * 2 * 2 and all(j["sc_reference"] == m.TWIN for j in dry)


def _timing(obs12: float = 10.0, obs42: float = 130.0, ttl10_arms: tuple[str, ...] = m.ARMS) -> dict[str, Any]:
    sec: dict[str, Any] = {"12": {}, "42": {}}
    for a in m.ARMS:
        base = 2.0 if a == m.K5 else obs12
        sec["12"][a] = {str(t): {"observed": base * (2 if t == 10 else 1), "plain": base * 0.9 * (2 if t == 10 else 1)}
                        for t in (2, 4, 10)}
    for a in (m.K5, m.DEF):
        base = 34.0 if a == m.K5 else obs42
        sec["42"][a] = {str(t): {"observed": base, "plain": base * 0.9} for t in (2, 4)}
    return {"format": m.TIMING_FORMAT, "dry_run": True, "prereg": m.PREREG_V32_SHA256, "seconds": sec,
            "ttl10_arms": list(ttl10_arms), "invalid": []}


def test_size_rule_fits_cuts_and_refuses_below_the_floor() -> None:
    t = _timing()
    full = m.size_rule(t, 0.5)
    assert full["run"] and full["cuts"] == [] and full["plan"] == m.Plan().to_dict()
    assert full["limit_vcpu_h"] == pytest.approx((30 - 0.5) / 1.5)
    est = full["estimate"]
    assert est["episodes"]["12/f40_def/3"] == 192 * 2 and est["episodes"]["12/k5_rf5/3"] == 192
    assert est["episodes"]["12/k5_rf5/10"] == 192 * 2 and est["episodes"]["42/f40_def/2"] == 48 + 2
    # a tight tranche: the 42 part goes first, then f40_v15, ...
    cut = m.size_rule(t, 30 - 1.5 * (full["default_estimate"]["billed_vcpu_h"] - 0.5))
    assert cut["run"] and cut["cuts"][:1] == ["42:whole"]
    none = m.size_rule(t, 29.9)
    assert not none["run"] and none["cuts"] == list(m.SIZE_CUTS) and none["plan"] == m.floor_plan().to_dict()
    assert none["shortfall"]["vcpu_h_over_limit"] > 0
    assert not m.size_rule({**t, "invalid": ["x"]}, 0.0)["run"]
    def_no10 = m.size_rule(_timing(ttl10_arms=(m.K5, m.V15)), 0.5)
    assert def_no10["plan"]["ttl10_arms"] == [m.K5, m.V15]
    assert "12/f40_def/10" not in def_no10["estimate"]["episodes"]


def test_ttl3_priced_as_the_mean_of_2_and_4() -> None:
    t = _timing()
    t["seconds"]["12"][m.DEF]["4"] = {"observed": 20.0, "plain": 18.0}
    assert m.job_seconds(t, 12, m.DEF, 3) == (15.0, 13.5)  # TTL 2: 10.0 / 9.0


# --- refusals and the pin ---


def test_empty_pin_refuses_every_real_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "PREREG_V32_SHA256", "")  # the unpinned case (v32 is pinned since task 1.4)
    assert m.prereg_problems() == ["no pinned m6_prereg_v32.json (task 1.4: freeze and pin it)"]
    with pytest.raises(ValueError, match="no pinned m6_prereg_v32"):
        m.run(tmp_path / "r", exp0139=tmp_path, turn_models="", start_models="", source_commit="a" * 40)
    with pytest.raises(ValueError, match="no pinned m6_prereg_v32"):
        m.run_timing(tmp_path / "t", exp0139=tmp_path, turn_models="", start_models="", source_commit="a" * 40)
    tp = tmp_path / "timing.json"
    tp.write_text(json.dumps(_timing()))
    with pytest.raises(ValueError, match="no pinned m6_prereg_v32"):
        m.run_size(tp, 0.0, tmp_path / "s")
    assert "--sizes was not sized under the pinned v32" in m.sizes_problems(
        {"format": m.SIZES_FORMAT, "dry_run": False, "timing": {}, "billed_so_far": 0.0})


def test_real_problems_name_every_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "PREREG_V32_SHA256", "")  # the unpinned case names itself too
    monkeypatch.setattr(sr, "host_arch", lambda: "aarch64")
    p = m.real_problems(tmp_path, "", "", "abc", {"worlds": None, "arms": ["k5_rf5"]})
    text = " | ".join(p)
    for want in ("no pinned m6_prereg_v32", "selection.json: SHA-256", "--turn-models missing",
                 "40-hex --source-commit", "not x86", "a filter is set (['arms'])"):
        assert want in text, (want, text)
    monkeypatch.setattr(sr, "host_arch", lambda: "x86_64")
    assert not any("x86" in x for x in m.real_problems(tmp_path, "", "", "a" * 40, {}))


def test_pinned_prereg_checked_against_the_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "v32.json"
    path.write_text(json.dumps(m.registered_prereg_v32(), indent=1, sort_keys=True) + "\n")
    monkeypatch.setattr(m, "PREREG_V32_PATH", path)
    monkeypatch.setattr(m, "PREREG_V32_SHA256", sr._sha(path))
    assert m.prereg_problems() == []
    doc = json.loads(path.read_text())
    doc["reading"]["lead_margin"] = 0.05
    path.write_text(json.dumps(doc))
    assert m.prereg_problems() == ["m6_prereg_v32.json does not match its pinned SHA-256"]
    monkeypatch.setattr(m, "PREREG_V32_SHA256", sr._sha(path))
    assert m.prereg_problems() == ["the v32 pre-registration differs from the code in ['reading.lead_margin']"]


# --- the exit marker ---


def test_exit_marker_on_refusal_and_on_success(tmp_path: Path) -> None:
    out = tmp_path / "run"
    (out).mkdir()
    (out / "run.exit").write_text("stale")
    code = m.main(["--mode", "run", "--exp0139", str(tmp_path), "--out-dir", str(out)])
    assert code == m.INVALID_EXIT
    mk = json.loads((out / "run.exit").read_text())
    assert mk["format"] == m.EXIT_FORMAT and mk["mode"] == "run" and mk["exit_code"] == 2
    assert mk["error"].startswith("refused:")
    tp = tmp_path / "timing.json"
    tp.write_text(json.dumps(_timing()))
    code = m.main(["--mode", "size", "--dry-run", "--timing", str(tp), "--billed-vcpu-h", "0.5", "--out-dir",
                   str(tmp_path / "s")])
    mk = json.loads((tmp_path / "s" / "size.exit").read_text())
    assert code == 0 and mk["exit_code"] == 0 and mk["error"] is None
    assert json.loads((tmp_path / "s" / "sizes.json").read_text())["run"] is True


def test_exit_marker_on_an_argument_error(tmp_path: Path) -> None:
    """Review round 1: an argument error once --mode and --out-dir are known still leaves `<mode>.exit` (exit 2)."""
    out = tmp_path / "t"
    with pytest.raises(SystemExit) as e:
        m.main(["--mode", "timing", "--out-dir", str(out)])  # no --exp0139
    assert e.value.code == 2
    mk = json.loads((out / "timing.exit").read_text())
    assert mk["exit_code"] == 2 and mk["mode"] == "timing" and "needs --exp0139" in mk["error"]
    with pytest.raises(SystemExit):
        m.main(["--mode", "run", "--exp0139", str(tmp_path), "--out-dir", str(out), "--arms", "nope"])
    assert "--arms: unknown" in json.loads((out / "run.exit").read_text())["error"]
    with pytest.raises(SystemExit):
        m.main(["--mode", "run", "--exp0139", str(tmp_path), "--out-dir", str(out), "--ttls", "x"])
    assert json.loads((out / "run.exit").read_text())["error"].startswith("argument error: --worlds / --ttls")


# --- one job: the observed play failing while its twin played (review round 1) ---


class _FakeObserver:
    def __init__(self, raise_cells: bool) -> None:
        self.raise_cells = raise_cells

    def cells(self) -> dict[str, str]:
        if self.raise_cells:
            raise RuntimeError("observer broke")
        return {"st_x": "1.0"}


def _play_with(monkeypatch: pytest.MonkeyPatch, *, twin_fails: bool, observed_fails: bool,
               cells_raise: bool = False, ref: str = m.TWIN) -> dict[str, str]:
    import contextlib

    state = {"observed": False}
    job = {"world": "w00", "episode": 100, "subject": m.DEF, "arm": m.DEF, "replicate": 0, "size": 12,
           "horizon": 100, tr.TTL_FIELD: 10, "sc_reference": ref, "sc_history": 12}

    def play(j: Mapping[str, Any]) -> dict[str, str]:
        assert "sc_reference" not in j and "sc_history" not in j  # this read's fields are stripped
        r = _row("w00", 100, 0, m.DEF, 10, {"b2_late": 5.0}, ref)
        r = {k: v for k, v in r.items() if not k.startswith(m.OWN_PREFIXES)}
        if state["observed"] and observed_fails or not state["observed"] and twin_fails:
            return _fail(r)
        return r

    @contextlib.contextmanager
    def observed(observers: list[Any], history: int) -> Any:
        state["observed"] = True
        observers.append(_FakeObserver(cells_raise))
        try:
            yield
        finally:
            state["observed"] = False

    monkeypatch.setattr(tr, "play_ttl_job", play)
    monkeypatch.setattr(m, "_observed", observed)
    return m.play_supply_job(job)


def test_play_supply_job_keeps_whether_the_twin_failed_too(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _play_with(monkeypatch, twin_fails=False, observed_fails=True)
    assert m.ir.is_failure(r) and r[m.TWIN_STATUS] == m.TWIN_PLAYED and r["sc_reference"] == m.TWIN
    r = _play_with(monkeypatch, twin_fails=False, observed_fails=False, cells_raise=True)
    assert m.ir.is_failure(r) and r[m.TWIN_STATUS] == m.TWIN_PLAYED and "observer broke" in r["message"]
    r = _play_with(monkeypatch, twin_fails=True, observed_fails=True)
    assert m.ir.is_failure(r) and r[m.TWIN_STATUS] == m.TWIN_FAILED
    assert m.ttl10_unplayable({**r, "subject": m.DEF})
    r = _play_with(monkeypatch, twin_fails=False, observed_fails=True, ref=m.EXP0139)  # no twin: nothing to keep
    assert m.ir.is_failure(r) and m.TWIN_STATUS not in r
    r = _play_with(monkeypatch, twin_fails=False, observed_fails=False)
    assert not m.ir.is_failure(r) and json.loads(r["sc_twin_diff"]) == []


@needs_exp0139
@pytest.mark.parametrize(("arm", "twin", "code", "plays10"), [
    (m.DEF, m.TWIN_PLAYED, m.INVALID_EXIT, True),  # observer-only failure: a neutrality difference
    (m.V15, m.TWIN_PLAYED, m.INVALID_EXIT, True),
    (m.DEF, m.TWIN_FAILED, 0, False),  # both failed: the learned arm does not play TTL 10
    (m.K5, m.TWIN_FAILED, m.INVALID_EXIT, True),  # the bar failing: invalid
])
def test_timing_ttl10_failure_rule(tmp_path: Path, arm: str, twin: str, code: int, plays10: bool) -> None:
    def job(j: Mapping[str, Any]) -> dict[str, str]:
        r = _fake_job(j)
        if j["arm"] == arm and int(j[tr.TTL_FIELD]) == m.LIMIT_TTL:
            return _fail(r, twin)
        return r

    got = m.run_timing(tmp_path, exp0139=EXP0139, turn_models="T", start_models="S", dry_run=True, horizon=12,
                       sizes=[12], job_fn=job, log=lambda s: None)
    doc = json.loads((tmp_path / "timing.json").read_text())
    assert got == code, doc["invalid"]
    assert (arm in doc["ttl10_arms"]) is plays10
    if twin == m.TWIN_PLAYED:
        assert any("neutrality" in p and "twin played" in p for p in doc["invalid"]), doc["invalid"]


# --- run -> resume -> recompute end to end (injected job function, dry run) ---


def _fake_job(job: Mapping[str, Any]) -> dict[str, str]:
    w = int(str(job["world"]).rsplit("-", 1)[-1]) % 7
    units = _base_units(w, int(job["episode"]) % 2, int(job["replicate"]), str(job["arm"]), int(job[tr.TTL_FIELD]))
    r = _row(str(job["world"]), int(job["episode"]), int(job["replicate"]), str(job["arm"]), int(job[tr.TTL_FIELD]),
             units, str(job["sc_reference"]), size=int(job["size"]), horizon=int(job["horizon"]))
    r.pop("stage")  # the pool stamps the job's stage
    return r


@needs_exp0139
def test_run_resume_and_recompute(tmp_path: Path) -> None:
    out = tmp_path / "dry"
    kw: dict[str, Any] = dict(exp0139=EXP0139, turn_models="T", start_models="S", dry_run=True,
                              worlds={12: 3}, horizon=12, episodes=1, arms=[m.K5, m.DEF], ttls=[2, 3, 4],
                              job_fn=_fake_job, segment_rows=5, log=lambda s: None)
    assert m.run(out, **kw) == 0
    reading = json.loads((out / m.READING_FILE).read_text())
    assert reading["reading"] == "valid" and reading["note"] == "dry run: not a reading"
    assert reading["readings"][m.K5]["cause_at_ttl3"]["class"] == "b2_not_delivered"
    assert reading["readings"][m.V15]["status"] == m.NOT_PLAYED
    assert len(list((out / "segments").glob("read_*.jsonl"))) >= 2
    text = (out / "RESULT.md").read_text()
    assert "Dry run: not a reading" in text and "built at TTL 2" in text and "No fix was tested" in text
    assert "re-order placed later wins the latest link" in text
    assert m.run(out, **kw) == 0  # resume: nothing left to play
    assert m.recompute(out, exp0139=EXP0139, job_fn=_fake_job, log=lambda s: None) == 0
    with pytest.raises(ValueError, match="resume"):
        m.run(out, **{**kw, "ttls": [2, 3]})
    rows = [json.loads(x) for x in (out / m.ROWS_FILE).read_text().splitlines()]
    rows[0]["st_a_held"] = "77.0"
    (out / m.ROWS_FILE).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    assert m.recompute(out, exp0139=EXP0139, job_fn=_fake_job, log=lambda s: None) == m.INVALID_EXIT


# --- the frozen pre-registration (task 1.4) ---


def test_v32_equals_its_pin_and_the_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "BOOTSTRAP_DRAWS", 10_000)  # the registered value (the autouse fixture lowers it)
    assert len(m.PREREG_V32_SHA256) == 64 and m.PREREG_V32_PATH.is_file()
    assert sr._sha(m.PREREG_V32_PATH) == m.PREREG_V32_SHA256
    assert m.prereg_problems() == []
    doc = json.loads(m.PREREG_V32_PATH.read_text())
    assert doc["format"] == m.PREREG_FORMAT
    assert doc["sample"]["required"] == ["k5_rf5", "f40_def"] and set(doc["sample"]["paths"]) == set(m.ARMS)
    assert doc["sample"]["limit_ttl"]["reported_only"] is True and doc["sample"]["limit_ttl"]["must_play"] == m.K5
    assert doc["sample"]["limit_ttl"]["learned_arms"] == [m.DEF, m.V15] == list(m.LEARNED)
    assert any("observed play only while the twin played" in x for x in doc["checks"])
    assert doc["reading"]["classes"] == list(m.CLASS_ORDER) and len(doc["reading"]["classes"]) == 9
    assert (doc["reading"]["top_frequency"], doc["reading"]["lead_margin"], doc["reading"]["floor_se"]) == (
        0.90, 0.10, 3.0)
    assert doc["checkpoints_sha256"] == {"turn_models (EXP-0126 artifacts/models.pt)": tr.TURN_MODELS_SHA256,
                                         "start_models (EXP-0110 artifacts/start_models.pt)": tr.START_MODELS_SHA256}
    assert tr.TURN_MODELS_SHA256.startswith("c62a3ce8") and tr.START_MODELS_SHA256.startswith("697d94c0")
    assert doc["domain"]["max_order_ttl"] == 10
    assert set(doc["code_fingerprints"]) == {"jobs", "observer", "chain_timing", "fund_trace", "validity", "size_rule",
                                             "readings", "reported"}
    assert doc["observer"]["fund_recorder"]["columns"] == list(ft.FT_COLUMNS)
    assert any("fund recorder's own checks" in x and "not consistency" in x for x in doc["checks"])
    assert any("neutrality on every cell" in x for x in doc["checks"])
    assert any("recorder's own checks" in x and "not consistency" in x for x in doc["checks"])


def test_v32_names_an_edit_of_the_observer_or_the_recorder(monkeypatch: pytest.MonkeyPatch) -> None:
    """The imported code the read runs on is fingerprinted: a changed observer constant or recorder file shows."""
    monkeypatch.setattr(m, "BOOTSTRAP_DRAWS", 10_000)
    assert m.prereg_problems() == []
    monkeypatch.setattr(st, "PC_FIELDS", (*st.PC_FIELDS, "new_field"))
    assert m.prereg_problems() == ["the v32 pre-registration differs from the code in ['code_fingerprints.observer']"]
    monkeypatch.setattr(st, "PC_FIELDS", st.PC_FIELDS[:-1])
    assert m.prereg_problems() == []
    monkeypatch.setattr(st, "LATE_HB", "st_b2_other")  # review round 1: the constants the observer uses
    assert m.prereg_problems() == ["the v32 pre-registration differs from the code in ['code_fingerprints.observer']"]
    monkeypatch.undo()
    monkeypatch.setattr(m, "BOOTSTRAP_DRAWS", 10_000)
    monkeypatch.setattr(m, "LEARNED", (m.DEF,))  # the learned set is in the document
    assert m.prereg_problems() == ["the v32 pre-registration differs from the code in ['sample.limit_ttl']"]
    monkeypatch.setattr(m, "LEARNED", (m.DEF, m.V15))
    monkeypatch.setattr(m, "chain_timing_fingerprint", lambda: "0" * 64)
    assert m.prereg_problems() == [
        "the v32 pre-registration differs from the code in ['code_fingerprints.chain_timing']"]


def test_v32_names_an_edit_of_the_fund_recorder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Task 1.4b: the fund recorder (its module and the domain code it reads) is fingerprinted in v32."""
    from tokenomics.domain import system as ds

    monkeypatch.setattr(m, "BOOTSTRAP_DRAWS", 10_000)
    assert m.prereg_problems() == []
    monkeypatch.setattr(m, "fund_trace_fingerprint", lambda: "0" * 64)
    assert m.prereg_problems() == ["the v32 pre-registration differs from the code in ['code_fingerprints.fund_trace']"]
    monkeypatch.undo()
    monkeypatch.setattr(m, "BOOTSTRAP_DRAWS", 10_000)
    real = m.ir._sources

    def changed(fns: Any) -> str:  # an edit of the fund's stage 1 shows as the fund recorder's section
        return real([f for f in fns if f is not ds._stage1]) if ds._stage1 in fns else real(fns)

    monkeypatch.setattr(m.ir, "_sources", changed)
    assert "code_fingerprints.fund_trace" in m.prereg_problems()[0]


def test_a_failing_fund_recorder_check_drops_only_that_arms_fund_tables() -> None:
    """Task 1.4b: the fund recorder's own checks are reported only, as the timing recorder's."""
    rows, jobs, ref, meta = _synthetic(_base_units)
    before = _reading(rows, jobs, ref, meta)
    assert before["arms"][m.DEF]["fund_tables"] == "kept"
    assert set(before["reported"]["12"]["fund"][m.DEF]) == {"2", "3", "4", "10"}
    r = next(r for r in rows if r["arm"] == m.DEF and r[tr.TTL_FIELD] == "2")
    r[ft.FT_PROBLEMS], r[ft.FT_PROBLEM_TEXT] = "2.0", json.dumps(["cycle 3 P: cut-off 7.0 != the setting bid's 1.0"])
    r["sc_twin_sha256"] = m.comparable_sha(r)  # own fields: the twin hash is unchanged anyway
    doc = _reading(rows, jobs, ref, meta)
    assert doc["reading"] == "valid", doc["invalid"]
    assert doc["readings"] == before["readings"]
    st_ = doc["arms"][m.DEF]
    assert st_["fund_tables"] == "dropped" and "fund recorder check" in st_["fund_failing"][0]
    assert st_["timing_tables"] == "kept" and st_["failing"] == {} and st_["dropped_cells"] == {}
    assert doc["reported"]["12"]["fund"][m.DEF] == {"dropped": st_["fund_failing"]}
    assert doc["reported"]["12"]["fund"][m.K5] == before["reported"]["12"]["fund"][m.K5]
    assert doc["reported"]["12"]["chain_timing"] == before["reported"]["12"]["chain_timing"]
    text = m.result_skeleton(doc)
    assert "## Fund accounting (reported, never deciding)" in text and m.FUND_CAUTION in text
    assert "dropped: " in text and "| fund tables |" in text


def test_earlier_preregistrations_stay_on_their_pins() -> None:
    from tokenomics.train import m6_input_timing as mit

    assert tr.PREREG_V29_SHA256 and sr._sha(tr.PREREG_V29_PATH) == tr.PREREG_V29_SHA256
    assert sr.PREREG_V30_SHA256 and sr._sha(sr.PREREG_V30_PATH) == sr.PREREG_V30_SHA256
    assert mit.PREREG_V31_SHA256 and sr._sha(mit.PREREG_V31_PATH) == mit.PREREG_V31_SHA256
    assert sr.prereg_problems() == [] and mit.prereg_problems() == []
