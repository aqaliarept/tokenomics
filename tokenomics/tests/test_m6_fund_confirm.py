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
    # ruling 6: total <= fund and grant <= target decide under cutoff too
    (None, [(1, "p1", "o1", 50, 40, 40, 0), (1, "p2", "o2", 80, 60, 60, 0)], [(1, "p1", 90, 40), (1, "p2", 90, 60)],
     "over_fund"),
    (None, [(1, "p1", "o1", 30, 40, 40, 0)], OK_BUDGETS, "above_target"),
    (m.SPILL, [(1, "p1", "o1", 40, 50, 40, 10)], OK_BUDGETS, "extra_not_below"),
    (m.SPILL, [(1, "p1", "o1", None, 50, 40, 10)], OK_BUDGETS, "extra_not_below"),
    ("all_asks", [(1, "p1", "o1", 50, 40, 40, 0)], OK_BUDGETS, "not a rule of this read"),
])
def test_each_identity_miss(rule: str | None, grants: list[tuple[Any, ...]], budgets: list[tuple[Any, ...]],
                            needle: str) -> None:
    got = _misses(_con(grants, budgets, rule))
    assert any(needle in x for x in got), got


def test_identities_decide_under_both_rules() -> None:
    """Ruling 6: stage-2 <= budget, total <= fund and grant <= target are misses under either rule; extra grants are
    a miss under cutoff and allowed below target under cutoff_spill."""
    assert set(m.IDENTITY_BOTH) >= {"stage2_over_budget", "over_fund", "above_target"}
    assert m.IDENTITY_RULE == {m.SPILL: ("extra_not_below",), m.CUTOFF: ("extra_any",)}
    row = {k: 0 for k in (*m.IDENTITY_BOTH, "extra_not_below", "extra_any")}
    for rule in m.RULES:
        for n in ("over_fund", "above_target", "stage2_over_budget"):
            assert m.identity_misses({**row, "rule": rule, n: 1}) == [f"{n} 1"]
    assert m.identity_misses({**row, "rule": m.CUTOFF, "extra_not_below": 2}) == []  # extra_any counts it there
    assert m.identity_misses({**row, "rule": m.SPILL, "extra_any": 3}) == []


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
    gate = m.gate_jobs(reg, ids, m.Plan(), 100, "", "")  # ruling 2: first three episode seeds, replicate 0
    assert len(gate) == 288 and {j["replicate"] for j in gate} == {0} and {j["horizon"] for j in gate} == {100}
    for w in ids:
        assert sorted({int(j["episode"]) for j in gate if j["world"] == w}) == \
            sorted(int(x) for x in reg.entry(w).episode_seeds[:3])
    assert all(n == 3 for s in m.SIZES for _, n, _ in m.gate_layout(reg, s))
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


def test_real_modes_refuse_without_the_v34_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "PREREG_V34_SHA256", "")
    assert m.prereg_problems() == ["no pinned m6_prereg_v34.json (task 1.2: freeze and pin it)"]
    p = m.real_problems("", "", "abc", {"pools": None, "horizon": 12})
    assert any("v34" in x for x in p) and any("40-hex" in x for x in p) and any("filter" in x for x in p)
    assert any("checkpoint" in x or "--turn-models" in x for x in p)
    code = m.main(["--mode", "run", "--out-dir", str(tmp_path)])
    assert code == m.INVALID_EXIT and "v34" in json.loads((tmp_path / "run.exit").read_text())["error"]
    monkeypatch.setattr(m, "PREREG_V34_SHA256", "0" * 64)
    assert m.prereg_problems() == ["m6_prereg_v34.json does not match its pinned SHA-256"]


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


def test_the_read_seeds_sit_in_the_post_v29_tier_and_the_training_union() -> None:
    """Ruling 1: this read's seeds are the third tier's `m6_fund` source; the closed and later tiers (what v27-v29
    rebuild and fingerprint) are unchanged; every training draw's union holds them."""
    from tokenomics.train import m6_indep_read as ir
    from tokenomics.train import order_es_worlds as oew

    own = m.fund_read_seeds()
    assert len(own) == 1472
    assert oew.post_v29_reserved_seeds()[m.RESERVED_SOURCE] == own  # later reads add their own sources here
    assert set(oew.post_v29_reserved_seeds()) == {m.RESERVED_SOURCE, "gate_v3_prescreen", "rb_validation",
                                                  "gate_v3_registry", "rb_train_extension",  # rebuild ruling 24
                                                  "gate_v4_probe",  # add-gate-v4 D10, ruling 11 (the probe at 12)
                                                  "gate_v4_heavy",  # add-gate-v4 D11, ruling 13 (ws_heavy)
                                                  "gate_v4_prescreen",  # add-gate-v4 D12, ruling 16
                                                  "gate_v4_registry",  # add-gate-v4 9.3, ruling 20 (set v4 frozen)
                                                  "rb_s7_train",  # rebuild ruling 88 (3c208570): s7's round
                                                  "champion2_map"}  # add-champion-iteration-2 D2: the champion's map
    assert set(oew.reserved_seeds()) == {"atlas_world", "atlas_screen_episode", "atlas_confirm_episode", "exp0050",
                                         "registry", ir.RESERVED_SOURCE}
    assert oew.later_reserved_seeds() == {tr.RESERVED_SOURCE: tr.ttl_read_seeds()}
    assert m.RESERVED_SOURCE not in oew.all_reserved_seeds() and not own <= oew.reserved_union()
    assert oew.every_reserved_seeds() == {**oew.all_reserved_seeds(), **oew.post_v29_reserved_seeds()}
    assert oew.training_reserved_union() == oew.reserved_union().union(*oew.post_v29_reserved_seeds().values())
    assert own <= oew.training_reserved_union()
    assert m.training_reservation_problems() == []
    assert f"order_es:{m.RESERVED_SOURCE}" not in m.reserved_seeds()  # this read's own set leaves its source out


def test_training_reservation_is_named_when_the_source_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.train import order_es_worlds as oew

    monkeypatch.setattr(oew, "post_v29_reserved_seeds", lambda: {})
    assert "not reserved for training" in m.training_reservation_problems()[0]
    monkeypatch.setattr(oew, "post_v29_reserved_seeds", lambda: {m.RESERVED_SOURCE: {1, 2}})
    assert any("differs from fund_read_seeds" in x for x in m.training_reservation_problems())


@pytest.mark.parametrize("name", ["registry", tr.RESERVED_SOURCE])
def test_a_post_v29_source_reusing_an_earlier_name_is_refused(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    from tokenomics.train import order_es_worlds as oew

    monkeypatch.setattr(oew, "post_v29_reserved_seeds", lambda: {name: {1}})
    with pytest.raises(ValueError, match="reuses an earlier name"):
        oew.every_reserved_seeds()
    with pytest.raises(ValueError, match="reuses an earlier name"):
        oew.training_reserved_union()


def test_a_training_draw_on_a_post_v29_seed_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Training draws (`order_es_worlds.run_bar` passes `training_reserved_union` to `fresh_candidates`) skip a world
    or an episode seed of the post-v29 tier; the next draw is unchanged."""
    import inspect

    from tokenomics.train import order_es_worlds as oew

    assert "reserved = training_reserved_union()" in inspect.getsource(oew.run_bar)
    real = m.fund_read_seeds()
    fresh = oew.fresh_candidates(23, pool=4, reserved=oew.training_reserved_union())
    assert not {s for c in fresh for s in (c.point.seed, *c.episodes)} & real
    for seed in (fresh[0].point.seed, fresh[0].episodes[1]):  # a world seed, an episode seed
        monkeypatch.setattr(m, "fund_read_seeds", lambda s=seed: real | {int(s)})
        again = oew.fresh_candidates(23, pool=4, reserved=oew.training_reserved_union())
        assert again[0].screened == oew.SKIPPED_SEED and again[1].world == fresh[1].world
        assert again[1].screened == fresh[1].screened


def test_v29_check_holds() -> None:
    assert m.v29_problems() == [] and tr.prereg_problems() == []
    assert fr.prereg_problems() == []


PINNED = [("v21", "tokenomics.eval.rollout_target_reread", "prereg_problems"),
          ("v22", "tokenomics.train.m6_e5", "prereg_problems"),
          ("v23", "tokenomics.train.m6_fork_audit", "prereg_problems"),
          ("v24", "tokenomics.train.m6_credit_horizon", "prereg_problems"),
          ("v25", "tokenomics.train.m6_credit_horizon", "prereg_v25_problems"),
          ("v26", "tokenomics.train.m6_credit_horizon", "prereg_v26_problems"),
          ("v27", "tokenomics.train.m6_indep_read", "prereg_problems"),
          ("v28", "tokenomics.train.m6_signal_terms", "prereg_problems"),
          ("v29", "tokenomics.train.m6_ttl_read", "prereg_problems"),
          ("v30", "tokenomics.train.m6_slack_read", "prereg_problems"),
          ("v31", "tokenomics.train.m6_input_timing", "prereg_problems"),
          ("v32", "tokenomics.train.m6_supply_ttl", "prereg_problems"),
          ("v33", "tokenomics.train.m6_fund_rule", "prereg_problems")]


def test_prereg_v34_is_pinned_and_equals_the_code() -> None:
    """Task 1.2: v34 frozen, on its pin, rebuilt from the code equal to the file; it pins the post-v29 tier's m6_fund
    source by content and the rulings."""
    from tokenomics.eval.provenance import sha256_file

    assert m.PREREG_V34_SHA256 and sha256_file(str(m.PREREG_V34_PATH)) == m.PREREG_V34_SHA256
    assert m.prereg_problems() == []
    doc = json.loads(m.PREREG_V34_PATH.read_text())
    assert doc["seeds"]["source"] == m.RESERVED_SOURCE and doc["seeds"]["sha256"] == m.fund_seeds_digest()
    assert doc["gate"]["episodes_total"] == 288 and doc["gate"]["horizon"] == 100
    assert doc["fund_identities"]["both"] == list(m.IDENTITY_BOTH)
    assert doc["earlier_pins"] == {"v29": tr.PREREG_V29_SHA256, "v33": fr.PREREG_V33_SHA256}
    assert set(doc["rulings"]) >= {"1_reserved_seeds", "2_gate_sample", "6_fund_identities", "7_gate_horizon"}
    assert {"driver", "recording", "analyses", "fund_rule_domain"} <= set(doc["code_fingerprints"])


@pytest.mark.parametrize("version, module, fn", PINNED)
def test_earlier_preregistrations_stay_on_their_pins(version: str, module: str, fn: str) -> None:
    """Ruling 1: the post-v29 tier leaves v21-v33 exactly as frozen."""
    import importlib

    assert getattr(importlib.import_module(module), fn)() == [], version


# --- review round 1: run_timing's classification end to end into the size rule; the stale marker; the orphan ---


_TIMING_CACHE: dict[str, Any] = {}


def _timing_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit: Callable[[dict[str, Any], dict[str, str]],
                                                                                   dict[str, str]],
                *, record: bool = False) -> tuple[int, dict[str, Any]]:
    """`run_timing` (dry, 12 producers, horizon 12) with an injected job function returning synthetic rows that `edit`
    may change; the pools are built once per module (small pools, no reserved set)."""
    real_pools, real_draw = m.build_pools, m.timing_draw

    def pools(**kw: Any) -> Any:
        if "pools" not in _TIMING_CACHE:
            _TIMING_CACHE["pools"] = real_pools(**{**kw, "pools": {12: 4}})
        return _TIMING_CACHE["pools"]

    def draw(size: int, **kw: Any) -> Any:
        if "draw" not in _TIMING_CACHE:
            _TIMING_CACHE["draw"] = real_draw(size, **kw)
        return _TIMING_CACHE["draw"]

    monkeypatch.setattr(m, "build_pools", pools)
    monkeypatch.setattr(m, "timing_draw", draw)

    def job_fn(job: dict[str, Any]) -> dict[str, str]:
        r = {k: str(job[k]) for k in ("world", "episode", "replicate", "arm", "subject", "size", "horizon",
                                      tr.TTL_FIELD, m.RULE_FIELD, m.PART_FIELD)}
        r.update({"demand_digest": f"d-{job['world']}-{job['episode']}", "shock_digest": "s", "units": "10.0"})
        if job.get(m.KIND_FIELD) == m.COPY_KIND:
            r.update({m.KIND_FIELD: m.COPY_KIND, "fd_copy_diff": "[]", m.RULE_IN_FORCE: m.UNSET})
        else:
            want = fr.expected_in_force(str(job[m.RULE_FIELD]))
            r.update({m.RULE_IN_FORCE: want, m.TWIN_RULE_IN_FORCE: want, "fc_twin_ok": "true", "fc_twin_diff": "[]",
                      "es_seconds": "2.0", "es_plain_seconds": "1.0", "fc_record": str(record).lower(),
                      "es_episode_id": str(job["es_episode_id"]), "es_work": str(job["es_work"])})
        return edit(job, r)

    out = tmp_path / "timing"
    code = m.run_timing(out, turn_models="", start_models="", dry_run=True, horizon=12, sizes=[12], reserved={},
                        job_fn=job_fn, log=lambda _: None)
    return code, json.loads((out / "timing.json").read_text())


def _first(kind: str | None = None) -> Callable[[dict[str, Any]], bool]:
    seen: list[bool] = []

    def hit(job: dict[str, Any]) -> bool:
        """The first job of `kind` on the learned arm (a play: under the spill rule, the fresh part)."""
        if seen or job.get(m.KIND_FIELD) != kind or job["arm"] != m.V15:
            return False
        if kind is None and (job[m.RULE_FIELD] != m.SPILL or job[m.PART_FIELD] != m.FRESH):
            return False
        seen.append(True)
        return True

    return hit


def _sized(timing: dict[str, Any]) -> dict[str, Any]:
    d = m.size_rule(timing, 0.0)
    assert d["run"] is True and d["cuts"][0] == "events" and d["plan"]["events"] is False, d
    return d


def test_timing_a_copy_difference_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hit = _first(m.COPY_KIND)

    def edit(job: dict[str, Any], r: dict[str, str]) -> dict[str, str]:
        return {**r, "fd_copy_diff": '["units"]'} if hit(job) else r

    code, t = _timing_run(tmp_path, monkeypatch, edit)
    assert code == m.INVALID_EXIT and any("copy check (D4.6)" in p for p in t["invalid"])
    assert m.size_rule(t, 0.0)["run"] is False


def test_timing_a_rule_in_force_difference_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hit = _first()

    def edit(job: dict[str, Any], r: dict[str, str]) -> dict[str, str]:
        return {**r, m.RULE_IN_FORCE: m.UNSET} if hit(job) else r

    code, t = _timing_run(tmp_path, monkeypatch, edit)
    assert code == m.INVALID_EXIT and any("ran under" in p for p in t["invalid"])


def test_timing_a_recording_failure_keeps_the_plain_seconds_and_the_size_step_cuts_events(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hit = _first()

    def edit(job: dict[str, Any], r: dict[str, str]) -> dict[str, str]:
        if not hit(job):
            return r
        keep = {k: r[k] for k in ("world", "episode", "replicate", "arm", "subject", "size", "horizon", tr.TTL_FIELD,
                                  m.RULE_FIELD, m.PART_FIELD, "es_plain_seconds", "fc_twin_ok", m.TWIN_RULE_IN_FORCE)}
        return {**keep, "scope": "job", "check": "exception", "message": "boom", "fc_recording_failed": "true"}

    code, t = _timing_run(tmp_path, monkeypatch, edit)
    assert code == 0 and t["invalid"] == [] and t["recording"]["ok"] is False
    assert any("recording failed" in p for p in t["recording"]["problems"])
    assert t["seconds"]["12"][m.FRESH][m.V15][m.SPILL] == {"recorded": None, "plain": 1.0}
    _sized(t)  # before review round 1: KeyError in cost()


def test_timing_a_twin_difference_cuts_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hit = _first()

    def edit(job: dict[str, Any], r: dict[str, str]) -> dict[str, str]:
        return {**r, "fc_twin_diff": '["units"]'} if hit(job) else r

    code, t = _timing_run(tmp_path, monkeypatch, edit)
    assert code == 0 and t["recording"]["ok"] is False
    assert any("twin difference" in p for p in t["recording"]["problems"])
    _sized(t)


def test_timing_a_dataset_problem_cuts_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("duckdb")
    from tokenomics.train import m6_event_slice as es

    def broken(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("convert failed")

    monkeypatch.setattr(es, "close_segment", broken)
    code, t = _timing_run(tmp_path, monkeypatch, lambda _j, r: r, record=True)
    assert code == 0 and t["recording"]["ok"] is False
    assert any(p.startswith("dataset: RuntimeError") for p in t["recording"]["problems"])
    _sized(t)


def test_a_clean_timing_sizes_with_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, t = _timing_run(tmp_path, monkeypatch, lambda _j, r: r)
    assert code == 0 and t["recording"]["ok"] is True
    d = m.size_rule(t, 0.0)
    assert d["run"] is True and "events" not in d["cuts"] and d["estimate"]["missing_cells"] == []


def test_the_size_rule_never_raises_on_a_missing_cell() -> None:
    t = _timing()
    del t["seconds"]["42"][m.GATE][m.V15][m.SPILL]
    d = m.size_rule(t, 0.0)
    assert d["run"] is False and "lacks cells" in d["reason"]
    t = _timing()
    t["seconds"]["12"][m.FRESH][m.K5][m.CUTOFF]["recorded"] = None
    d = m.size_rule(t, 0.0)  # events stay on (recording ok), so the null recorded cell is needed
    assert d["run"] is False and "12/fresh/k5_rf5/cutoff/recorded" in d["reason"]
    t = _timing()
    del t["seconds"]["42"]
    d = m.size_rule(t, 0.0)
    assert d["run"] is False and "no seconds at this size" in d["reason"]
    assert m.sizes_problems({"format": m.SIZES_FORMAT, "dry_run": False}) != []


def test_an_argparse_error_replaces_a_stale_marker(tmp_path: Path) -> None:
    (tmp_path / "run.exit").write_text(json.dumps({"exit_code": 0}) + "\n")
    with pytest.raises(SystemExit) as exc:
        m.main(["--mode", "run", "--out-dir", str(tmp_path), "--workers", "two"])
    assert exc.value.code == 2
    mk = json.loads((tmp_path / "run.exit").read_text())
    assert mk["exit_code"] == m.INVALID_EXIT and "argument error" in mk["error"]
    (tmp_path / "timing.exit").write_text(json.dumps({"exit_code": 0}) + "\n")
    with pytest.raises(SystemExit):
        m.main([f"--out-dir={tmp_path}", "--mode=timing", "--horizon", "x"])
    assert json.loads((tmp_path / "timing.exit").read_text())["exit_code"] == m.INVALID_EXIT


def test_a_crash_after_upload_before_the_segment_stats_resumes_on_the_bucket(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The rows are saved before their dataset segment closes; a crash after its upload leaves an orphan the resume
    re-closes from the same work directories: equal objects, the stand-in bucket verifies against the manifest."""
    pytest.importorskip("duckdb")
    from tokenomics.eval.events import store

    real_upload, calls = store.upload, []

    def crash_on_last_segment(*a: Any, **k: Any) -> Any:  # the last row segment's upload, never world_config's
        res = real_upload(*a, **k)
        calls.append(1)
        if len(calls) == len(list((out / "segments").glob("event_*.jsonl"))) == 2:
            raise KeyboardInterrupt("killed after the upload")
        return res

    out, bucket = tmp_path / "run", tmp_path / "bucket" / "fc"
    kw: dict[str, Any] = dict(turn_models="", start_models="", dry_run=True, pools={12: 2}, targets={12: 2},
                              floors={12: 1}, horizon=12, episodes=1, arms=[m.K5], rules=[m.CUTOFF], gate={},
                              upload=str(bucket), reserved={}, segment_rows=1, log=lambda _: None)
    monkeypatch.setattr(store, "upload", crash_on_last_segment)
    with pytest.raises(KeyboardInterrupt):
        m.run(out, **kw)
    assert len(m.orphan_rows(out)) == 1 and len(calls) == 2
    monkeypatch.setattr(store, "upload", real_upload)
    assert m.run(out, **kw) == 0
    assert m.orphan_rows(out) == []
    man = json.loads((out / m.MANIFEST_FILE).read_text())
    assert store.verify(store.connect(), bucket, man) == []
    assert json.loads((out / m.READING_FILE).read_text())["status"] == "valid"
