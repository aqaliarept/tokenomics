"""The order lifetime under the budget-first fund (add-ttl-under-budget-first task 1.1): each label and each value of
the reading on synthetic rows (design.md D3), D5's branches, each invalidity of D2 (rows, the mechanism and the
lifetime in force, twins, digests, the dataset's lifetimes), the jobs, the refusals and the exit marker, v37 pinned;
the TTL-2 rows at the registered horizon equal to EXP-0145's (hand-written stack) and EXP-0144's (learned stack);
one small dry run end to end with `--mode recompute` MATCH."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from tokenomics.train import m6_fund_budget_first as bf
from tokenomics.train import m6_slack_read as sr
from tokenomics.train import m6_ttl_budget_first as m
from tokenomics.train import m6_ttl_read as tr

REPO = Path(__file__).resolve().parents[2]
EXP0144 = REPO / "experiments" / "EXP-0144-m6-fund-budget-first" / "artifacts" / "run"
EXP0145 = REPO / "experiments" / "EXP-0145-m6-fund-budget-first-cap" / "artifacts" / "run"
TURN = REPO / "experiments" / "EXP-0126-m6-turn-imitation-v15" / "artifacts" / "models.pt"
START = REPO / "experiments" / "EXP-0110-m6-stage0" / "artifacts" / "start_models.pt"
HAVE_ROWS = (EXP0144 / m.ROWS).exists() and (EXP0145 / m.ROWS).exists()
SIZE_OF = {f"w{i}": 12 for i in range(6)} | {f"x{i}": 42 for i in range(6)}
BASE = {f"w{i}": 100.0 + 10 * i for i in range(6)}
BASE42 = {f"x{i}": 1000.0 + 50 * i for i in range(6)}


def _row(world: str, episode: int, replicate: int, arm: str, ttl: int, *, units: float = 100.0,
         rundown: bool = False) -> dict[str, str]:
    r: dict[str, str] = {
        "world": world, "episode": str(episode), "replicate": str(replicate), "arm": arm, "subject": arm,
        "size": str(SIZE_OF.get(world, 12)), "horizon": "100", tr.TTL_FIELD: str(ttl), m.MECH_FIELD: m.MECHANISM,
        m.KIND_FIELD: m.READ_KIND, "units": repr(float(units)), "ordered_units": "200.0",
        "fulfilled_units": repr(float(units)), "dead": "false", "flag_dead": "false",
        "flag_rundown": str(rundown).lower(), "flag_starved": "false", "holding_units_per_cycle": "1.5",
        "demand_digest": f"d-{world}-{episode}", "shock_digest": f"s-{world}-{episode}", "r_start": "1.0",
        "r_end": "0.1" if rundown else "0.9", "consumer_fill_rate": "{}", "investment_rejection_rate": "0.1",
        "stage": "m6-ttl-read", "seconds": "1.0", "beyond_k": "0"}
    for f in tr.LOSS_FIELDS:
        r[f] = "0.0"
    return r


def _cell(arm: str, ttl: int, units: dict[str, float], *, seed: int = 0, noise: float = 1.0,
          **flags: Any) -> list[dict[str, str]]:
    rng = random.Random(seed)
    return [_row(w, ep, rep, arm, ttl, units=u + rng.uniform(-noise, noise), **flags)
            for w, u in units.items() for ep in (1, 2) for rep in (0, 1)]


def _up(base: dict[str, float], d: float) -> dict[str, float]:
    return {w: u + d for w, u in base.items()}


def _stacks(gain_bar: float, gain_learned: float, *, base: dict[str, float] = BASE, gain4: float | None = None,
            seed: int = 0, **flags: Any) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for i, (a, g) in enumerate(((m.K5, gain_bar), (m.V15, gain_learned))):
        rows += _cell(a, 2, base, seed=seed + 10 * i)
        rows += _cell(a, 3, _up(base, g), seed=seed + 10 * i + 1, **flags)
        rows += _cell(a, 4, _up(base, g if gain4 is None else gain4), seed=seed + 10 * i + 2)
    return rows


def _read(rows: list[dict[str, str]], size: int = 12) -> dict[str, Any]:
    return m.size_reading(rows, SIZE_OF, size)


# --- D3: labels and the reading ---


@pytest.mark.parametrize("gain, label", [(20.0, m.LEVER), (2.0, m.MINOR), (0.0, m.NONE_READING), (-20.0, m.HARMFUL)])
def test_each_label_at_ttl3(gain: float, label: str) -> None:
    """2.0 with little noise: a clear gain below the 0.05 relative line."""
    noise = 0.1 if gain == 2.0 else 1.0
    rows: list[dict[str, str]] = []
    for i, a in enumerate((m.K5, m.V15)):
        rows += _cell(a, 2, BASE, seed=i, noise=noise) + _cell(a, 3, _up(BASE, gain), seed=i + 5, noise=noise)
        rows += _cell(a, 4, BASE, seed=i + 7, noise=noise)
    x = _read(rows)["arms"][m.K5]["by_ttl"]["3"]
    assert x["reading"] == label, x
    if label == m.MINOR:
        assert any("relative price" in f for f in x["failing"])


def test_a_guard_worse_than_at_ttl2_makes_minor() -> None:
    rows = _stacks(20.0, 20.0, rundown=True)
    x = _read(rows)["arms"][m.K5]["by_ttl"]["3"]
    assert x["reading"] == m.MINOR and any("rundown_share" in f and "TTL 2" in f for f in x["failing"])


@pytest.mark.parametrize("bar, learned, want", [
    (20.0, 20.0, m.LEVER_BOTH), (20.0, 0.0, m.LEVER_HAND_WRITTEN_ONLY), (0.0, 20.0, m.LEVER_LEARNED_ONLY),
    (0.0, 0.0, m.NO_LEVER), (20.0, -20.0, m.HARMFUL), (-20.0, 20.0, m.HARMFUL)])
def test_each_value_of_the_reading(bar: float, learned: float, want: str) -> None:
    assert _read(_stacks(bar, learned))["reading"] == want


def test_undefined_with_one_world_or_a_stack_not_played() -> None:
    one = {"w0": 100.0}
    assert _read(_stacks(20.0, 20.0, base=one))["reading"] == m.UNDEFINED
    rows = [r for r in _stacks(20.0, 20.0) if r["arm"] == m.K5]
    assert _read(rows)["reading"] == m.UNDEFINED
    assert m.combine(m.LEVER, m.NOT_PLAYED) == m.UNDEFINED and m.combine(m.HARMFUL, m.UNDEFINED) == m.UNDEFINED


def test_the_difference_ttl4_minus_ttl3_is_reported() -> None:
    x = _read(_stacks(20.0, 20.0, gain4=40.0))["arms"][m.K5]["ttl4_minus_ttl3"]
    assert x["reading"] == m.GAINS and x["difference"].startswith("units at TTL 4")
    assert _read(_stacks(20.0, 20.0))["arms"][m.V15]["ttl4_minus_ttl3"]["reading"] == m.LEVEL


# --- D5 ---


def _per(r12: list[dict[str, str]], r42: list[dict[str, str]] | None) -> dict[str, Any]:
    out = {"12": _read(r12)}
    out["42"] = _read(r42, 42) if r42 is not None else {"reading": m.NOT_PLAYED}
    return out


def test_d5_branches() -> None:
    both42 = _stacks(100.0, 100.0, base=BASE42)
    b = m.d5_branch(_per(_stacks(20.0, 20.0), both42))
    assert b["branch"] == m.PROPOSE_TTL and b["proposed_ttl"] == 3
    b = m.d5_branch(_per(_stacks(20.0, 20.0, gain4=40.0), both42))
    assert b["branch"] == m.PROPOSE_TTL and b["proposed_ttl"] == 4
    assert m.d5_branch(_per(_stacks(20.0, 20.0), _stacks(0.0, 0.0, base=BASE42)))["branch"] == m.TO_USER
    assert m.d5_branch(_per(_stacks(20.0, 20.0), None))["branch"] == m.TO_USER
    assert m.d5_branch(_per(_stacks(20.0, 0.0), both42))["branch"] == m.TO_USER
    assert m.d5_branch(_per(_stacks(0.0, 0.0), both42))["branch"] == m.TTL2_DIAGNOSE_EXPIRED
    assert m.d5_branch(_per(_stacks(-20.0, 20.0), both42))["branch"] == m.TTL2_DIAGNOSE_SIDE_EFFECT
    one = {"w0": 100.0}
    b = m.d5_branch(_per(_stacks(20.0, 20.0, base=one), both42))
    assert b["branch"] == m.NO_BRANCH and b["proposal_only"] is True


# --- D2: invalidities ---


def _job(r: dict[str, str], twin: bool = False) -> dict[str, Any]:
    j = {k: r[k] for k in ("world", "episode", "replicate", "arm", "subject", "size", "horizon")}
    return {**j, tr.TTL_FIELD: int(r[tr.TTL_FIELD]), m.MECH_FIELD: m.MECHANISM, m.KIND_FIELD: m.READ_KIND,
            "bf_twin": twin, "bf_record": twin}


def _good(twin: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = [{**r, bf.MECH_IN_FORCE: m.MECHANISM, m.TTL_IN_FORCE: r[tr.TTL_FIELD]}
            for r in _stacks(20.0, 20.0)]
    if twin:
        rows = [{**r, "bf_twin": "true", "bf_record": "true", bf.TWIN_MECH_IN_FORCE: m.MECHANISM,
                 "bf_twin_diff": "[]", "bf_twin_sha256": bf.comparable_sha(r)} for r in rows]
    return rows, [_job(r, twin) for r in rows]


def _problems(rows: list[dict[str, Any]], jobs: list[dict[str, Any]]) -> str:
    return " | ".join(m.reduce_rows(rows, jobs).problems())


def test_a_clean_run_has_no_problem() -> None:
    assert _problems(*_good()) == "" and _problems(*_good(twin=True)) == ""


def test_failed_duplicate_foreign_missing_and_other_horizon_rows() -> None:
    rows, jobs = _good()
    fail = {**rows[1], "scope": "job", "check": "job", "error_type": "RuntimeError", "message": "boom"}
    p = _problems([rows[0], rows[0], fail, {**rows[2], "world": "zz"}, {**rows[3], "horizon": "12"}, *rows[4:-1]],
                  jobs)
    for text in ("failed jobs", "duplicate rows", "not jobs of this read", "jobs have no row", "another horizon"):
        assert text in p


def test_the_mechanism_in_force_must_be_spend_cutoff() -> None:
    rows, jobs = _good(twin=True)
    assert "another mechanism" in _problems([{**rows[0], bf.MECH_IN_FORCE: bf.UNSET}, *rows[1:]], jobs)
    assert "another mechanism" in _problems([{**rows[0], bf.TWIN_MECH_IN_FORCE: "spend_receipts"}, *rows[1:]], jobs)


def test_the_lifetime_in_force_must_be_the_jobs() -> None:
    rows, jobs = _good()
    i = next(i for i, r in enumerate(rows) if r[tr.TTL_FIELD] == "3")
    bad = [*rows[:i], {**rows[i], m.TTL_IN_FORCE: "2"}, *rows[i + 1:]]
    assert "another lifetime" in _problems(bad, jobs)
    bad = [*rows[:i], {**rows[i], m.TTL_IN_FORCE: "mixed:['2', '3']"}, *rows[i + 1:]]
    assert "another lifetime" in _problems(bad, jobs)


def test_an_unrecorded_twin_that_differs_or_a_recording_failure_is_invalid() -> None:
    """Ruling 4: no recording cut, so no branch where the difference is dropped."""
    rows, jobs = _good(twin=True)
    assert "unrecorded twins that differ" in _problems([{**rows[0], "bf_twin_diff": '["units"]'}, *rows[1:]], jobs)
    assert "unrecorded twins that differ" in _problems([{**rows[0], "bf_recording_failed": "true"}, *rows[1:]], jobs)


def test_digests_must_be_equal_across_arms_lifetimes_and_replicates() -> None:
    rows, jobs = _good()
    i = next(i for i, r in enumerate(rows) if r[tr.TTL_FIELD] == "4")
    assert "different demand or shock" in _problems([*rows[:i], {**rows[i], "demand_digest": "x"}, *rows[i + 1:]],
                                                    jobs)


def test_the_datasets_orders_must_carry_the_jobs_lifetime() -> None:
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    con.execute("CREATE TABLE order_placed (episode_id UBIGINT, cycle USMALLINT, order_id VARCHAR, kind VARCHAR, "
                "ttl INTEGER)")
    con.execute("CREATE TABLE delivery (episode_id UBIGINT, cycle USMALLINT, order_id VARCHAR)")
    con.execute("CREATE TABLE order_resolved (episode_id UBIGINT, cycle USMALLINT, order_id VARCHAR, kind VARCHAR, "
                "outcome VARCHAR)")
    con.execute("INSERT INTO order_placed VALUES (1, 1, 'a', 'replenishment', 3), (1, 1, 'b', 'replenishment', 3), "
                "(1, 2, 'c', 'consumer', 3), (2, 1, 'a', 'replenishment', 2)")
    con.execute("INSERT INTO delivery VALUES (1, 3, 'a'), (2, 1, 'a')")
    con.execute("INSERT INTO order_resolved VALUES (1, 3, 'a', 'replenishment', 'completed'), "
                "(1, 4, 'b', 'replenishment', 'rejected'), (2, 1, 'a', 'replenishment', 'completed')")
    p, eps = m.delivery_checks(con, {1: {tr.TTL_FIELD: 3}, 2: {tr.TTL_FIELD: 3}, 3: {tr.TTL_FIELD: 3}})
    assert len(p) == 2 and "another lifetime" in p[0] and "[2]" in p[0]
    assert "placed no order" in p[1] and "[3]" in p[1]  # review fix 3: a recorded episode with no order rows
    e1 = eps[1]
    assert e1["delivered"] + e1["not_delivered"] + e1["open_at_end"] == e1["input_orders"]  # review fix 4: disjoint
    assert (e1["input_orders"], e1["delivered"], e1["not_delivered"], e1["open_at_end"], e1["delay_2"]) == (2, 1, 1,
                                                                                                         0, 1)
    t = m.delivery_table(eps, [1])
    assert t["mean_delay_cycles"] == 2.0 and t["share_never_delivered"] == 0.5 and t["share_delivered_late"] == 1.0


# --- the jobs ---


def test_jobs_every_lifetime_both_arms_twins_on_four_worlds() -> None:
    doc = sr.load_selection(EXP0144 / m.SELECTION_FILE)
    jobs = m.read_jobs(doc, EXP0144 / m.SELECTION_FILE, dict(m.HORIZONS), "t.pt", "s.pt")
    assert len(jobs) == 3 * (384 + 96) and {j[tr.TTL_FIELD] for j in jobs} == {2, 3, 4}
    assert {j["arm"] for j in jobs} == set(m.ARMS) and {j[m.MECH_FIELD] for j in jobs} == {m.MECHANISM}
    twins = [j for j in jobs if j["bf_twin"]]
    assert len(twins) == 3 * 2 * 2 * (4 * 2) and {int(j["replicate"]) for j in twins} == {0}
    assert {j["world"] for j in twins} == {str(e["id"]) for s in m.SIZES for e in m.ir.kept_entries(doc, s)[:4]}
    assert len({m.key(j) for j in jobs}) == len(jobs)
    ided = bf.with_ids(jobs, Path("/var/tmp/x"), "ds")
    assert all(j["bf_twin"] for j in ided[:len(twins)]) and len({j["es_episode_id"] for j in ided}) == len(jobs)
    cut = m.read_jobs(doc, EXP0144 / m.SELECTION_FILE, dict(m.HORIZONS), "t.pt", "s.pt", record=False)
    assert not any(j["bf_twin"] or j["bf_record"] for j in cut)


# --- refusals, the CLI, v37 ---


def test_a_real_run_refuses_a_filter_a_short_commit_and_no_dataset() -> None:
    p = " | ".join(m.real_problems(EXP0144, EXP0145, "", "", "abc", {"ttls": [2, 3]}, None, True))
    assert "a filter is set" in p and "40-hex --source-commit" in p and "--dataset" in p
    assert any("SHA-256" in x for x in m.input_problems(EXP0145, EXP0144))


def test_the_cli_writes_its_exit_marker_on_a_refusal_and_an_argument_error(tmp_path: Path) -> None:
    out = tmp_path / "o"
    args = ["--mode", "run", "--exp0144", str(EXP0144), "--exp0145", str(EXP0145), "--out-dir", str(out)]
    assert m.main([*args, "--source-commit", "x"]) == m.INVALID_EXIT
    doc = json.loads((out / "run.exit").read_text())
    assert doc["exit_code"] == m.INVALID_EXIT and "refused" in doc["error"] and doc["format"] == m.EXIT_FORMAT
    with pytest.raises(SystemExit):
        m.main([*args, "--ttls", "3,4"])  # TTL 2 must be played
    assert json.loads((out / "run.exit").read_text())["exit_code"] == m.INVALID_EXIT


def test_v37_is_pinned_equals_the_code_and_freeze_reproduces_it(tmp_path: Path) -> None:
    from tokenomics.eval.provenance import sha256_file

    assert m.PREREG_V37_SHA256 and sha256_file(str(m.PREREG_V37_PATH)) == m.PREREG_V37_SHA256
    assert m.prereg_problems() == [] and m.earlier_pin_problems() == []
    assert m.freeze(path=tmp_path / "v37.json") == m.PREREG_V37_SHA256
    text = m.PREREG_V37_PATH.read_text()
    assert "ccx" not in text and '"workers"' not in text and "setup" not in text
    doc = json.loads(text)
    assert doc["sample"]["ttls"] == [2, 3, 4] and doc["sample"]["mechanism"] == "spend_cutoff"
    assert doc["reading"]["readings"] == list(m.READINGS) and doc["host"]["arch"] == list(sr.X86)


def test_an_edit_voids_v37(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "TWIN_WORLDS", 8)
    assert m.prereg_problems() and "twins" in m.prereg_problems()[0]


# --- on EXP-0139's worlds ---


@pytest.mark.skipif(not HAVE_ROWS, reason="EXP-0144's / EXP-0145's rows are not lfs-pulled")
def test_the_hand_written_stacks_ttl2_row_equals_exp0145(tmp_path: Path) -> None:
    """D1: one TTL-2 job of the hand-written stack at the registered horizon 100 (12 producers) through this driver's
    path equals its EXP-0145 row (the uncapped planner) on every compared field."""
    doc = sr.load_selection(EXP0144 / m.SELECTION_FILE)
    job = next(j for j in m.read_jobs(doc, EXP0144 / m.SELECTION_FILE, dict(m.HORIZONS), "", "", record=False,
                                      worlds={12: 1}, episodes=1, replicates=[0], arms=[m.K5], ttls=[2]))
    row = m.play_job(job)
    ref = m.load_ttl2_references(EXP0144, EXP0145, {m.key(job)})[m.key(job)]
    assert row[m.TTL_IN_FORCE] == "2" and bf.row_diff(row, ref) == []


@pytest.mark.skipif(not (HAVE_ROWS and TURN.exists() and START.exists()), reason="rows or checkpoints not pulled")
def test_the_learned_stacks_ttl2_row_equals_exp0144() -> None:
    pytest.importorskip("torch")
    doc = sr.load_selection(EXP0144 / m.SELECTION_FILE)
    job = next(j for j in m.read_jobs(doc, EXP0144 / m.SELECTION_FILE, dict(m.HORIZONS), str(TURN), str(START),
                                      record=False, worlds={12: 1}, episodes=1, replicates=[0], arms=[m.V15],
                                      ttls=[2]))
    row = m.play_job(job)
    ref = m.load_ttl2_references(EXP0144, EXP0145, {m.key(job)})[m.key(job)]
    assert bf.row_diff(row, ref) == []


@pytest.mark.skipif(not HAVE_ROWS, reason="EXP-0144's / EXP-0145's rows are not lfs-pulled")
def test_a_dry_run_is_valid_and_recompute_matches(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    out = tmp_path / "run"
    kw: dict[str, Any] = dict(exp0144=EXP0144, exp0145=EXP0145, turn_models="", start_models="", workers=1,
                              dry_run=True, worlds={12: 1}, horizon=8, episodes=1, arms=[m.K5], ttls=[2, 3])
    assert m.run(out, upload=str(tmp_path / "bucket" / "tb-dry"), segment_rows=4, **kw) == 0
    doc = json.loads((out / m.READING_FILE).read_text())
    assert doc["status"] == "valid" and "ruling 4" in doc["recording"] and doc["ttl2_against_exp0144_exp0145"]["skipped"]
    rows = [json.loads(x) for x in (out / m.ROWS_FILE).read_text().splitlines()]
    assert len(rows) == 4 and all(r[m.TTL_IN_FORCE] == str(r[tr.TTL_FIELD]) for r in rows)
    cell = doc["reported"]["12"]["cells"][f"{m.K5}:ttl3"]["input_delivery"]
    assert cell["episodes"] == 2 and cell["per_episode"]["input_orders"] > 0
    assert m.recompute(out, exp0144=EXP0144, exp0145=EXP0145) == 0


def test_v37_fingerprints_an_imported_helpers_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review fix 1: editing an imported helper (not a constant) voids v37: here the store's segment closer, the rule
    reader's text and one of the retired driver's helpers."""
    from tokenomics.train import m6_event_slice as es
    from tokenomics.train import m6_fund_rule as fr

    def edited(*args: Any, **kwargs: Any) -> Any:  # another source
        return None

    for mod, name in ((es, "close_segment"), (fr, "seen_text"), (bf, "twin_problems")):
        with monkeypatch.context() as mp:
            mp.setattr(mod, name, edited)
            assert m.prereg_problems() and "code_fingerprints" in m.prereg_problems()[0], name
    doc = m.registered_prereg_v37()
    assert {"v35_driver", "store_segments"} <= set(doc["code_fingerprints"])
    assert doc["earlier_pins"]["v34"] and doc["unrecorded_twins"]["recording_cut"] is False


def test_ruling_5_a_missing_label_gives_undefined_never_an_only_reading() -> None:
    """Ruling 5: when either stack's label at TTL 3 is undefined, the combined reading is undefined (before harmful)."""
    for hw, le in ((m.LEVER, m.UNDEFINED), (m.UNDEFINED, m.LEVER), (m.HARMFUL, m.UNDEFINED), (m.UNDEFINED, m.HARMFUL)):
        assert m.combine(hw, le) == m.UNDEFINED, (hw, le)
    rows = [r for r in _stacks(20.0, 20.0) if r["arm"] == m.K5 or r["world"] == "w0"]  # the learned stack: one world
    x = _read(rows)
    assert x["labels_at_ttl3"] == {m.K5: m.LEVER, m.V15: m.UNDEFINED} and x["reading"] == m.UNDEFINED


@pytest.mark.skipif(not HAVE_ROWS, reason="EXP-0144's / EXP-0145's rows are not lfs-pulled")
def test_ruling_4_the_first_difference_stops_the_run_invalid(tmp_path: Path) -> None:
    """Ruling 4: the jobs with an unrecorded twin play first; the first difference stops the run (its segment saved):
    `invalid`, exit 2, the evidence in `stopped.json`, no other job played; a resume stays stopped; the CLI writes the
    exit marker with code 2."""
    pytest.importorskip("duckdb")

    def corrupt(job: dict[str, Any]) -> dict[str, str]:
        row = m.play_job(job)
        return {**row, "bf_twin_diff": '["units"]'} if job.get("bf_twin") else row

    out = tmp_path / "run"
    kw: dict[str, Any] = dict(exp0144=EXP0144, exp0145=EXP0145, turn_models="", start_models="", workers=1,
                              dry_run=True, worlds={12: 1}, horizon=8, episodes=1, arms=[m.K5], ttls=[2, 3],
                              upload=str(tmp_path / "bucket" / "tb-stop"), job_fn=corrupt)
    assert m.run(out, **kw) == m.INVALID_EXIT
    assert json.loads((out / m.STOPPED_FILE).read_text())["reasons"]
    rows = [json.loads(x) for x in (out / m.ROWS_FILE).read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["bf_twin"] == "true"  # stopped at the first one, nothing else played
    doc = json.loads((out / m.READING_FILE).read_text())
    assert doc["status"] == m.INVALID and any("stopped at the first difference" in p for p in doc["invalid"])
    assert m.run(out, **kw) == m.INVALID_EXIT and len((out / m.ROWS_FILE).read_text().splitlines()) == 1
