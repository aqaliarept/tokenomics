"""add-fund-rule-confirmation task 1.1: the read driver (train/m6_fund_confirm.py) on synthetic rows: each value of the
reading, the bar harmful blocking `confirmed`, a size stopped below its floor, each invalidity of D4 (rows, screening
rows, the dataset's fund identities and files), the `events` cut path of the size rule, the sealed-world refusal, and
that no reported table changes a reading; plus the refusals, the exit marker, the reserved seeds and v29's check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

import pytest

from tokenomics.train import m6_fund_confirm as m
from tokenomics.train import m6_fund_rule as fr
from tokenomics.train import m6_ttl_read as tr

Units = Callable[[int, int, int, int, str, str], float]  # (size, world, episode, replicate, arm, rule) -> units


# --- synthetic rows ---


def _row(world: str, size: int, episode: int, replicate: int, arm: str, rule: str, *, units: float = 100.0,
         part: str = m.FRESH, twin: bool = False, dead: bool = False, rundown: bool = False,
         stage: str = "m6-fund-read-dry") -> dict[str, str]:
    r: dict[str, str] = {
        "world": world, "episode": str(episode), "replicate": str(replicate), "arm": arm, "subject": arm,
        "size": str(size), "horizon": "12", tr.TTL_FIELD: "2", m.RULE_FIELD: rule, m.PART_FIELD: part,
        "units": repr(float(units)), "ordered_units": "200.0", "fulfilled_units": repr(float(units)),
        "dead": str(dead).lower(), "flag_dead": str(dead).lower(), "flag_rundown": str(rundown).lower(),
        "flag_starved": "false", "holding_units_per_cycle": "1.5", "demand_digest": f"d-{world}-{episode}",
        "shock_digest": f"s-{world}-{episode}", "r_start": "1.0", "r_end": "0.1" if rundown else "0.9",
        "consumer_fill_rate": "{}", "investment_rejection_rate": "0.1", "stage": stage, "seconds": "1.0",
        "finished_at": "100.0", m.RULE_IN_FORCE: fr.expected_in_force(rule), "fc_record": "true",
        "es_episode_id": "0", "es_seconds": "1.0"}
    if arm != m.K5:
        r["beyond_k"] = "0"
    for f in tr.LOSS_FIELDS:
        r[f] = "0.0"
    if twin:
        r.update({"es_plain_seconds": "0.9", "fc_twin_diff": "[]", "fc_twin_ok": "true",
                  m.TWIN_RULE_IN_FORCE: fr.expected_in_force(rule)})
        r["fc_twin_sha256"] = m.comparable_sha(r)
    return r


def _job(r: Mapping[str, str]) -> dict[str, Any]:
    return {"world": r["world"], "episode": int(r["episode"]), "replicate": int(r["replicate"]), "arm": r["arm"],
            "subject": r["arm"], tr.TTL_FIELD: 2, m.RULE_FIELD: r[m.RULE_FIELD], "size": int(r["size"]),
            "horizon": 12, m.PART_FIELD: r[m.PART_FIELD], "fc_twin": "fc_twin_diff" in r, "fc_record": True,
            "es_episode_id": 0}


def _synthetic(units: Units, *, worlds: int = 6, sizes: tuple[int, ...] = (12, 42),
               dead: Callable[..., bool] | None = None, rundown: Callable[..., bool] | None = None
               ) -> tuple[list[dict[str, str]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows = []
    for s in sizes:
        for w in range(worlds):
            for ep in (0, 1):
                for rep in (0, 1):
                    for a in m.ARMS:
                        for rule in m.RULES:
                            rows.append(_row(f"w{s}-{w}", s, ep, rep, a, rule, units=units(s, w, ep, rep, a, rule),
                                             twin=rep == 0, dead=bool(dead and dead(s, w, ep, rep, a, rule)),
                                             rundown=bool(rundown and rundown(s, w, ep, rep, a, rule))))
    meta = {f"w{s}-{w}": {"size": s, "index": w, "regime": "calm" if w % 2 else "shocked", "rho": 0.3 + 0.01 * w,
                          "part": m.FRESH} for s in sizes for w in range(worlds)}
    return rows, [_job(r) for r in rows], meta


def _noise(w: int, ep: int, rep: int) -> float:
    return ((w * 7 + ep * 3 + rep * 5) % 5) - 2.0


def _units(gain: Mapping[tuple[int, str], float]) -> Units:
    """Spill adds gain[(size, arm)] (+ noise) over a cutoff base of 100 + 3w."""

    def f(s: int, w: int, ep: int, rep: int, a: str, rule: str) -> float:
        base = 100.0 + 3 * w
        return base if rule == m.CUTOFF else base + gain[(s, a)] + _noise(w, ep, rep)

    return f


PINS = {"dry_run": True, "plan": m.Plan().to_dict(), "dataset": "t"}


def _doc(rows: list[dict[str, str]], jobs: list[dict[str, Any]], meta: Mapping[str, Any],
         stopped: tuple[int, ...] = (), pins: Mapping[str, Any] = PINS) -> dict[str, Any]:
    red = m.reduce_rows(rows, jobs, None, None)
    assert red.problems() == []
    return m.reading_doc(pins, red.problems(), red.rows, meta, None, list(stopped), {})


def _gains(v12: float, v42: float, b12: float, b42: float) -> Units:
    return _units({(12, m.V15): v12, (42, m.V15): v42, (12, m.K5): b12, (42, m.K5): b42})


# --- the reading (D5) ---


@pytest.mark.parametrize("gains, want", [
    ((30.0, 30.0, 30.0, 30.0), m.CONFIRMED),
    ((30.0, 0.0, 30.0, 30.0), m.CONFIRMED_12),
    ((0.0, 30.0, 30.0, 30.0), m.CONFIRMED_42),
    ((0.0, 0.0, 30.0, 30.0), m.NOT_CONFIRMED),
    ((-30.0, -30.0, 0.0, 0.0), m.NOT_CONFIRMED),
])
def test_each_value_of_the_reading(gains: tuple[float, float, float, float], want: str) -> None:
    rows, jobs, meta = _synthetic(_gains(*gains))
    d = _doc(rows, jobs, meta)
    assert d["status"] == "valid" and d["reading"] == want
    assert d["leads_to"] == m.D7[want]


def test_the_bar_harmful_blocks_confirmed() -> None:
    rows, jobs, meta = _synthetic(_gains(30.0, 30.0, 30.0, -30.0))
    d = _doc(rows, jobs, meta)
    assert d["readings"]["42"][m.K5]["label"] == m.HARMFUL and d["readings"]["42"][m.V15]["label"] == m.LEVER
    assert d["reading"] == m.CONFIRMED_12 and d["per_size"]["42"]["size"] == "fails"
    rows, jobs, meta = _synthetic(_gains(30.0, 30.0, -30.0, -30.0))
    assert _doc(rows, jobs, meta)["reading"] == m.NOT_CONFIRMED


def test_a_minor_gain_is_not_a_lever() -> None:
    """A gain below 5% of delivered units (relative 2 / ~110) reads minor and does not confirm."""
    rows, jobs, meta = _synthetic(_gains(2.0, 30.0, 0.0, 0.0), worlds=8)
    d = _doc(rows, jobs, meta)
    assert d["readings"]["12"][m.V15]["label"] == fr.MINOR and d["reading"] == m.CONFIRMED_42


def test_a_guard_worse_makes_minor() -> None:
    rows, jobs, meta = _synthetic(_gains(30.0, 30.0, 0.0, 0.0),
                                  rundown=lambda s, w, ep, rep, a, rule: s == 12 and a == m.V15 and rule == m.SPILL)
    d = _doc(rows, jobs, meta)
    assert d["readings"]["12"][m.V15]["label"] == fr.MINOR
    assert "rundown_share" in d["readings"]["12"][m.V15]["guards"]["worse"]
    assert d["reading"] == m.CONFIRMED_42


def test_a_size_stopped_below_its_floor_reads_undefined() -> None:
    rows, jobs, meta = _synthetic(_gains(30.0, 30.0, 30.0, 30.0), sizes=(12,))
    d = _doc(rows, jobs, meta, stopped=(42,))
    assert d["reading"] == m.UNDEFINED and d["per_size"]["42"]["stopped_below_floor"] is True
    assert d["leads_to"] == m.D7[m.UNDEFINED]
    rows, jobs, meta = _synthetic(_gains(30.0, 30.0, 30.0, 30.0), worlds=1)  # one world: no floor
    assert _doc(rows, jobs, meta)["reading"] == m.UNDEFINED


def test_gate_rows_never_enter_the_reading() -> None:
    rows, jobs, meta = _synthetic(_gains(30.0, 30.0, 30.0, 30.0))
    gate = [_row(f"dev-g{w}", 12, ep, 0, a, rule, units=1000.0 if rule == m.CUTOFF else 1.0, part=m.GATE,
                 stage=m.GATE_STAGE) for w in range(3) for ep in (0, 1) for a in m.ARMS for rule in m.RULES]
    meta.update({f"dev-g{w}": {"size": 12, "regime": "calm", "rho": None, "part": m.GATE} for w in range(3)})
    d = _doc(rows + gate, jobs + [_job(r) for r in gate], meta)
    assert d["reading"] == m.CONFIRMED
    assert d["reported"]["gate:12"]["prize"][m.V15]["label"] == m.HARMFUL  # reported apart, never deciding


def test_no_reported_table_changes_a_reading() -> None:
    rows, jobs, meta = _synthetic(_gains(30.0, 0.0, 30.0, 30.0))
    a = _doc(rows, jobs, meta)
    for i, r in enumerate(rows):  # every reported-only field moved
        r.update({"holding_units_per_cycle": str(50.0 + i), "investment_rejection_rate": "0.9",
                  "ordered_units": "999.0", "trace_lost_units_consumer_no_fit": str(float(i)), "es_seconds": "9.0"})
        if "fc_twin_sha256" in r:
            r["fc_twin_sha256"] = m.comparable_sha(r)
    red = m.reduce_rows(rows, jobs, None, None)
    tables = {0: {"ALL": {f: 7.0 for f in m.TABLE_FIELDS}}}
    b = m.reading_doc(PINS, red.problems(), red.rows, meta, tables, [], {"overhead": {"x": 1}})
    for k in ("reading", "readings", "per_size", "leads_to"):
        assert a[k] == b[k]
    assert a["reported"] != b["reported"]


# --- validity (D4) ---


def _base() -> tuple[list[dict[str, str]], list[dict[str, Any]], dict[str, Any]]:
    rows, jobs, meta = _synthetic(_gains(30.0, 30.0, 30.0, 30.0), worlds=2, sizes=(12,))
    doc = {"inputs": {"stage": "m6-fund-read-dry"},
           "sizes": {"12": {"worlds": [{"world": "w12-0", "screen_episodes": [7]}, {"world": "w12-1"}]}}}
    return rows, jobs, doc


def _problems(rows: list[dict[str, str]], jobs: list[dict[str, Any]], doc: Mapping[str, Any],
              lock: Mapping[str, Any] | None = None) -> list[str]:
    return m.reduce_rows(rows, jobs, doc, lock).problems()


def test_valid_rows_have_no_problem() -> None:
    rows, jobs, doc = _base()
    assert _problems(rows, jobs, doc, {"locked": 50.0}) == []


@pytest.mark.parametrize("case, needle", [
    ("failed", "failed jobs"), ("recording_failed", "recording failed"), ("duplicate", "duplicate rows"),
    ("foreign", "not jobs of this read"), ("missing", "have no row"), ("horizon", "another horizon"),
    ("stage", "another stage"), ("on_screen", "screening episode"), ("before_lock", "before the selection lock"),
    ("twin_diff", "unrecorded twin"), ("twin_hash", "unrecorded twin"), ("rule_in_force", "another fund rule"),
    ("twin_rule_in_force", "another fund rule"), ("digest", "digests differ"), ("lacking", "lack registered fields"),
])
def test_each_row_invalidity(case: str, needle: str) -> None:
    rows, jobs, doc = _base()
    lock = {"locked": 50.0}
    r0 = rows[0]
    if case == "failed":
        rows[0] = {"world": r0["world"], "episode": r0["episode"], "replicate": r0["replicate"], "subject": r0["arm"],
                   "scope": "job", "check": "raised", "error_type": "RuntimeError", "message": "x",
                   tr.TTL_FIELD: "2", m.RULE_FIELD: r0[m.RULE_FIELD]}
    elif case == "recording_failed":
        rows[0] = {"world": r0["world"], "episode": r0["episode"], "replicate": r0["replicate"], "subject": r0["arm"],
                   "scope": "job", "check": "raised", "error_type": "RuntimeError", "message": "x",
                   tr.TTL_FIELD: "2", m.RULE_FIELD: r0[m.RULE_FIELD], "fc_recording_failed": "true"}
    elif case == "duplicate":
        rows.append(dict(r0))
    elif case == "foreign":
        rows.append({**r0, "world": "elsewhere"})
    elif case == "missing":
        rows.pop()
    elif case == "horizon":
        r0["horizon"] = "100"
    elif case == "stage":
        r0["stage"] = "m6-fund-screen-dry"
    elif case == "on_screen":
        rows.append({**r0, "episode": "7"})
        jobs.append({**jobs[0], "episode": 7})
    elif case == "before_lock":
        lock = {"locked": 200.0}
    elif case == "twin_diff":
        r0["fc_twin_diff"] = '["units"]'
    elif case == "twin_hash":
        r0["units"] = "1.0"
    elif case == "rule_in_force":
        r0[m.RULE_IN_FORCE] = m.SPILL if r0[m.RULE_FIELD] == m.CUTOFF else fr.UNSET
    elif case == "twin_rule_in_force":
        r0[m.TWIN_RULE_IN_FORCE] = "mixed"
        r0["fc_twin_sha256"] = m.comparable_sha(r0)
    elif case == "digest":
        r0["demand_digest"] = "other"
    elif case == "lacking":
        r0["r_end"] = ""
    p = _problems(rows, jobs, doc, lock)
    assert p and any(needle in x for x in p), p


def test_screening_rows_are_the_bar_under_todays_rule() -> None:
    ok = _row("w", 12, 1, 0, m.K5, m.CUTOFF, stage="m6-fund-screen-dry")
    assert m.screen_problems([ok], True) == []
    for bad in ({"arm": m.V15}, {m.RULE_FIELD: m.SPILL}, {m.RULE_IN_FORCE: m.SPILL}, {tr.TTL_FIELD: "3"},
                {"stage": "m6-fund-read-dry"}):
        assert m.screen_problems([{**ok, **bad}], True), bad


# --- the dataset: the fund identities (D4.5), the rule recorded (D4.4), the files (D4.7) ---

duckdb = pytest.importorskip("duckdb")


def _con(grants: list[tuple[Any, ...]], budgets: list[tuple[Any, ...]], rule: str | None) -> Any:
    con = duckdb.connect()
    con.execute("CREATE TABLE episodes (episode_id UBIGINT, fund_rule VARCHAR, dataset VARCHAR)")
    con.execute("INSERT INTO episodes VALUES (1, ?, 't')", [rule])
    con.execute("CREATE TABLE fund_budget (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, "
                "fund BIGINT, budget BIGINT, cut_off_price FLOAT, n_asks INTEGER)")
    con.execute("CREATE TABLE fund_grant (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, "
                "order_id VARCHAR, kind VARCHAR, slot INTEGER, asked BIGINT, granted BIGINT, stage2 BIGINT, "
                "extra BIGINT)")
    for b in budgets:
        con.execute("INSERT INTO fund_budget VALUES (1, ?, 0, ?, ?, ?, 1.0, 1)", list(b))
    for g in grants:
        con.execute("INSERT INTO fund_grant VALUES (1, ?, 0, ?, ?, 'replenishment', 0, ?, ?, ?, ?)", list(g))
    return con


def _misses(con: Any) -> list[str]:
    cur = con.execute(m.IDENTITY_SQL.read_text())
    cols = [d[0] for d in cur.description]
    return [x for v in cur.fetchall() for x in m.identity_misses(dict(zip(cols, v)))]


# grant rows: (cycle, producer, order, asked, granted, stage2, extra); budget rows: (cycle, producer, fund, budget)
OK_BUDGETS = [(1, "p1", 100, 40), (1, "p2", 100, 60)]


def test_identities_hold_on_good_grants() -> None:
    assert _misses(_con([(1, "p1", "o1", 50, 40, 40, 0), (1, "p2", "o2", 30, 30, 30, 0)], OK_BUDGETS, None)) == []
    assert _misses(_con([(1, "p1", "o1", 50, 50, 40, 10), (1, "p2", "o2", 30, 30, 30, 0)], OK_BUDGETS,
                        m.SPILL)) == []


@pytest.mark.parametrize("rule, grants, budgets, needle", [
    (None, [(1, "p1", "o1", 50, 45, 45, 0)], OK_BUDGETS, "stage2_over_budget"),
    (m.SPILL, [(1, "p1", "o1", 50, 45, 45, 0)], OK_BUDGETS, "stage2_over_budget"),
    (None, [(1, "p3", "o1", 50, 10, 10, 0)], OK_BUDGETS, "no_budget"),
    (None, [(1, "p1", "o1", 50, 30, 20, 0)], OK_BUDGETS, "split_mismatch"),
    (None, [(1, "p1", "o1", 50, 40, 30, 10)], OK_BUDGETS, "extra_any"),
    (m.SPILL, [(1, "p1", "o1", 200, 120, 40, 80)], OK_BUDGETS, "over_fund"),
    (m.SPILL, [(1, "p1", "o1", 50, 60, 40, 20)], OK_BUDGETS, "above_target"),
    (m.SPILL, [(1, "p1", "o1", 40, 50, 40, 10)], OK_BUDGETS, "extra_not_below"),
    (m.SPILL, [(1, "p1", "o1", None, 50, 40, 10)], OK_BUDGETS, "extra_not_below"),
    ("all_asks", [(1, "p1", "o1", 50, 40, 40, 0)], OK_BUDGETS, "not a rule of this read"),
])
def test_each_identity_miss(rule: str | None, grants: list[tuple[Any, ...]], budgets: list[tuple[Any, ...]],
                            needle: str) -> None:
    got = _misses(_con(grants, budgets, rule))
    assert any(needle in x for x in got), got


def test_dataset_checks_on_a_written_dataset(tmp_path: Path) -> None:
    """A tiny dataset through the store's writer: valid; then a rule that differs from its job's, a missing and a
    foreign episode, and a file that differs from the manifest."""
    from tokenomics.eval.events import store

    seg = tmp_path / "seg"
    w = store.SegmentWriter(seg)
    w.write("episodes", 1, [{"cycle": 0, "dataset": "t", "fund_rule": m.SPILL, "replayable": True}])
    w.write("fund_budget", 1, [{"cycle": 1, "producer": "p1", "fund": 100, "budget": 40, "n_asks": 1}])
    w.write("fund_grant", 1, [{"cycle": 1, "producer": "p1", "order_id": "o1", "kind": "replenishment", "slot": 0,
                               "asked": 50, "granted": 50, "stage2": 40, "extra": 10}])
    w.write_digest_keyed("world_config", [{"config_digest": "x", "config": "{}"}])
    w.close()
    con = store.connect()
    ds = tmp_path / "dataset"
    store.convert(seg, ds, con, 0)
    man = store.build_manifest(con, ds, source_commit="0" * 40, name="t")
    p, _ = m.dataset_checks(store.connect(), ds, man, {1: {m.RULE_FIELD: m.SPILL, "world": "w"}})
    assert p == []
    p, _ = m.dataset_checks(store.connect(), ds, man, {1: {m.RULE_FIELD: m.CUTOFF, "world": "w"}})
    assert any("another fund rule" in x for x in p)
    p, _ = m.dataset_checks(store.connect(), ds, man, {2: {m.RULE_FIELD: m.SPILL, "world": "w"}})
    assert any("have no episode" in x for x in p) and any("no job of this read" in x for x in p)
    (ds / "fund_grant" / "seg_0000.parquet").write_bytes(b"x")
    p, _ = m.dataset_checks(store.connect(), ds, man, {1: {m.RULE_FIELD: m.SPILL, "world": "w"}})
    assert any(x.startswith("manifest:") for x in p)


# --- the size rule: the events cut, the order of cuts, the floor (sizing.md) ---


def _timing(*, recording_ok: bool = True, rec: float = 1.0, plain: float = 1.0, scale42: float = 10.0
            ) -> dict[str, Any]:
    sec = {str(s): {p: {a: {r: {"recorded": rec * (scale42 if s == 42 else 1), "plain": plain * (scale42 if s == 42
                                                                                                else 1)}
                            for r in m.RULES} for a in m.ARMS} for p in (m.FRESH, m.GATE)} for s in m.SIZES}
    return {"format": m.TIMING_FORMAT, "dry_run": False, "seconds": sec,
            "load_filter": {"12": {"pass_rho": 80}, "42": {"pass_rho": 40}},
            "recording": {"ok": recording_ok, "problems": [] if recording_ok else ["twin difference"]},
            "invalid": []}


def test_the_size_rule_runs_the_whole_read_when_it_fits() -> None:
    d = m.size_rule(_timing(), 0.0)
    assert d["run"] and d["cuts"] == [] and d["plan"] == m.Plan().to_dict()


def test_a_recording_problem_cuts_events_first_and_the_read_runs_without_it() -> None:
    d = m.size_rule(_timing(recording_ok=False), 0.0)
    assert d["cuts"][0] == "events" and d["plan"]["events"] is False and d["run"]
    jobs = m.fresh_jobs(_doc_with_kept(), m.Plan.from_dict(d["plan"]), {12: 12, 42: 12}, "", "")
    assert jobs and not any(j["fc_twin"] or j["fc_record"] for j in jobs)
    pins = {**PINS, "plan": d["plan"]}
    rows, jobs2, meta = _synthetic(_gains(30.0, 30.0, 30.0, 30.0))
    doc = _doc(rows, jobs2, meta, pins=pins)
    assert doc["events"] is False and doc["checks_dropped"] == list(m.DROPPED_WITHOUT_EVENTS)
    assert doc["reported"]["fresh:12"]["cells"][f"{m.V15}:{m.SPILL}"]["fund"] == {"dropped": doc["events_note"]}
    assert doc["reading"] == m.CONFIRMED


def test_without_a_recording_problem_events_are_never_cut_for_cost() -> None:
    d = m.size_rule(_timing(rec=40.0, plain=40.0), 0.0)
    assert "events" not in d["cuts"] and d["plan"]["events"] is True


def test_cuts_come_in_order_down_to_the_floor_then_no_run() -> None:
    cuts = []
    for rec in (6.0, 10.0, 14.0, 20.0, 400.0):
        d = m.size_rule(_timing(rec=rec, plain=rec), 0.0)
        cuts.append((d["cuts"], d["run"]))
        assert m.plan_problems(m.Plan.from_dict(d["plan"])) == []
    seq = ["gate@42", "fresh@42:replicate1", "gate@12"]
    for c, _ in cuts:
        named = [x for x in c if not x.startswith("fresh@42:worlds")]
        assert named == seq[:len(named)]
    assert cuts[-1][1] is False and m.size_rule(_timing(rec=400.0, plain=400.0), 0.0)["plan"]["worlds"]["42"] == 16


def test_plan_problems_refuse_a_plan_the_rule_cannot_give() -> None:
    assert m.plan_problems(m.Plan()) == []
    assert m.plan_problems(m.floor_plan()) == []
    assert m.plan_problems(m.Plan(gate=[42], replicates={12: [0, 1], 42: [0, 1]}))  # gate@12 cut before gate@42
    assert m.plan_problems(m.Plan(worlds={12: 40, 42: 24}))
    assert m.plan_problems(m.Plan(worlds={12: 48, 42: 10}, gate=[], replicates={12: [0, 1], 42: [0]}))


def _doc_with_kept() -> dict[str, Any]:
    ent = {"id": "ws-x", "size": 12, "regime": "calm", "world_seed": 1, "episode_seeds": [11, 12], "generator": {}}
    return {"inputs": {"stage": "m6-fund-read"},
            "sizes": {"12": {"status": "complete", "kept": ["ws-x"], "worlds": [{"world": "ws-x", "entry": ent}]}}}


def test_twins_follow_design_d3() -> None:
    doc = _doc_with_kept()
    jobs = m.fresh_jobs(doc, m.Plan(), {12: 100, 42: 200}, "", "")
    assert len(jobs) == 2 * 2 * 2 * 2  # episodes x replicates x arms x rules
    assert all(j["fc_twin"] == (j["replicate"] == 0) for j in jobs)
    assert [m.fresh_twin(42, i, r) for i, r in ((7, 0), (8, 0), (0, 1))] == [True, False, False]
    reg = m.registry_v2()
    ids = [w for s in m.SIZES for w in m.gate_world_ids(reg, s)]
    assert len(ids) == 24 and all(reg.entry(w).split == "development" and reg.entry(w).status == "gate" for w in ids)
    assert m.gate_twin_worlds(reg, ids) == {"dev-sparse_wide-12-calm-00", "dev-sparse_wide-12-shocked-00",
                                            "dev-sparse_wide-42-calm-00", "dev-sparse_wide-42-shocked-00"}


# --- sealed worlds are never played ---


def _sealed_id() -> str:
    return next(e.id for e in m.registry_v2().entries if e.split == "sealed")


def test_a_job_naming_a_sealed_world_is_refused() -> None:
    reg = m.registry_v2()
    sealed = _sealed_id()
    assert m.sealed_problems([sealed], reg)
    with pytest.raises(ValueError, match="sealed"):
        m.gate_jobs(reg, [sealed], m.Plan(), 12, "", "")
    reserve = next(e.id for e in reg.entries if e.split == "development" and e.status == "reserve")
    assert m.sealed_problems([reserve], reg)


def test_a_run_naming_a_sealed_world_refuses_and_writes_the_marker(tmp_path: Path) -> None:
    out = tmp_path / "run"
    code = m.main(["--mode", "run", "--dry-run", "--pools", "12:1", "--targets", "12:1", "--floors", "12:1",
                   "--gate-ids", _sealed_id(), "--out-dir", str(out)])
    assert code == m.INVALID_EXIT
    mk = json.loads((out / "run.exit").read_text())
    assert mk["exit_code"] == 2 and "sealed" in mk["error"]
    assert not (out / m.RUN_FILE).exists()  # nothing played


# --- refusals and the exit marker ---


def test_real_modes_refuse_without_the_v34_pin(tmp_path: Path) -> None:
    assert m.PREREG_V34_SHA256 == ""
    assert m.prereg_problems() == ["no pinned m6_prereg_v34.json (task 1.2: freeze and pin it)"]
    p = m.real_problems("", "", "abc", {"pools": None, "horizon": 12})
    assert any("v34" in x for x in p) and any("40-hex" in x for x in p) and any("filter" in x for x in p)
    assert any("checkpoint" in x or "--turn-models" in x for x in p)
    code = m.main(["--mode", "run", "--out-dir", str(tmp_path)])
    assert code == m.INVALID_EXIT and "v34" in json.loads((tmp_path / "run.exit").read_text())["error"]


def test_a_store_refusal_with_a_message_exits_2_with_its_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                                                ) -> None:
    def refuse(*a: Any, **k: Any) -> int:
        raise SystemExit("s3.env must be mode 600")

    monkeypatch.setattr(m, "run", refuse)
    assert m.main(["--mode", "run", "--dry-run", "--out-dir", str(tmp_path)]) == 2
    mk = json.loads((tmp_path / "run.exit").read_text())
    assert mk["exit_code"] == 2 and "mode 600" in mk["error"]


def test_the_engine_version_is_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    assert m.engine_problems() == []
    monkeypatch.setattr(duckdb, "__version__", "1.4.0")
    assert m.engine_problems() and "1.5.6" in m.engine_problems()[0]


def test_a_non_x86_host_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.train import m6_slack_read as sr

    monkeypatch.setattr(sr, "host_arch", lambda: "aarch64")
    assert any("x86" in x for x in m.real_problems("", "", "0" * 40, {}))


# --- the reserved seeds and the earlier pre-registrations ---


def test_the_read_seeds_are_disjoint_from_the_earlier_sets() -> None:
    from tokenomics.train import m6_indep_read as ir

    own = m.fund_read_seeds()
    assert len(own) > 1000
    assert not own & tr.ttl_read_seeds() and not own & ir.confirmation_seeds()


def test_training_reservation_is_named_until_the_source_exists() -> None:
    from tokenomics.train import order_es_worlds as oew

    if m.RESERVED_SOURCE in oew.all_reserved_seeds():
        assert m.training_reservation_problems() == []
    else:
        assert "not reserved for training" in m.training_reservation_problems()[0]


def test_v29_check_holds_and_reproduces_v29s_fingerprint() -> None:
    doc = json.loads(tr.PREREG_V29_PATH.read_text())
    assert m._v29_draws_fingerprint() == doc["code_fingerprints"]["draws_and_reserved"]
    assert m.v29_problems() == []
    assert fr.prereg_problems() == []
