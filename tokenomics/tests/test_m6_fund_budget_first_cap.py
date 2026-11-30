"""The stop's diagnosis (add-budget-first-fund-diagnostic task 3.1, design.md D9): the cap switch (swapped, counted,
restored), each verdict on synthetic rows, each invalidity (rows, the cap state, capped replays, digests, the
mechanism in force, twins), the jobs (the bar, twins on the first 4 kept worlds, two capped replays first), the
refusals and the exit marker, v36 pinned; one capped replay at the registered horizon equal to EXP-0144, and one
small dry run end to end with `--mode recompute` MATCH."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from tokenomics.eval import baselines as bl
from tokenomics.train import m6_fund_budget_first as bf
from tokenomics.train import m6_fund_budget_first_cap as c
from tokenomics.train import m6_fund_rule as fr
from tokenomics.train import m6_slack_read as sr
from tokenomics.train import m6_ttl_read as tr

REPO = Path(__file__).resolve().parents[2]
EXP0144 = REPO / "experiments" / "EXP-0144-m6-fund-budget-first" / "artifacts" / "run"
EXP0143 = REPO / "experiments" / "EXP-0143-m6-fund-rule" / "artifacts" / "run"
HAVE_ROWS = (EXP0144 / c.ROWS).exists() and (EXP0143 / c.ROWS).exists()
SIZE_OF = {f"w{i}": 12 for i in range(6)}
BASE = {f"w{i}": 100.0 + 10 * i for i in range(6)}


def _row(world: str, episode: int, replicate: int, mech: str, *, units: float = 100.0, rundown: bool = False,
         rule: str | None = None) -> dict[str, str]:
    r: dict[str, str] = {
        "world": world, "episode": str(episode), "replicate": str(replicate), "arm": c.K5, "subject": c.K5,
        "size": "12", "horizon": "100", tr.TTL_FIELD: "2", c.MECH_FIELD: mech, "units": repr(float(units)),
        "ordered_units": "200.0", "fulfilled_units": repr(float(units)), "dead": "false", "flag_dead": "false",
        "flag_rundown": str(rundown).lower(), "flag_starved": "false", "holding_units_per_cycle": "1.5",
        "demand_digest": f"d-{world}-{episode}", "shock_digest": f"s-{world}-{episode}", "r_start": "1.0",
        "r_end": "0.1" if rundown else "0.9", "consumer_fill_rate": "{}", "investment_rejection_rate": "0.1",
        "stage": "m6-ttl-read", "seconds": "1.0"}
    for f in tr.LOSS_FIELDS:
        r[f] = "0.0"
    if rule is not None:
        r["fd_rule"] = rule
    else:
        r[c.KIND_FIELD] = c.READ_KIND
    return r


def _cell(mech: str, units: dict[str, float], *, rule: str | None = None, seed: int = 0, noise: float = 1.0,
          **flags: Any) -> list[dict[str, str]]:
    rng = random.Random(seed)
    return [_row(w, ep, rep, mech, units=u + rng.uniform(-noise, noise), rule=rule, **flags)
            for w, u in units.items() for ep in (1, 2) for rep in (0, 1)]


def _up(d: float) -> dict[str, float]:
    return {w: u + d for w, u in BASE.items()}


def _refs(spill_up: float = 20.0, **flags: Any) -> list[dict[str, str]]:
    return _cell("ref", BASE, rule=c.CUTOFF, seed=1, **flags) + _cell("ref", _up(spill_up), rule=c.SPILL, seed=2)


def _verdict(uncapped: list[dict[str, str]], capped: list[dict[str, str]], refs: list[dict[str, str]]
             ) -> dict[str, Any]:
    return c.build_readings(uncapped, capped, refs, SIZE_OF)


# --- the cap switch ---


def test_the_cap_off_swaps_both_functions_counts_and_restores_them_after_an_error() -> None:
    budget, fit = bl.planner_funding_budget, bl.fit_investments

    class S:
        investment_fund = 777

        def producer_budget(self, pid: str) -> int:
            return 5

    with pytest.raises(RuntimeError), c._capped(c.OFF) as calls:
        assert bl.planner_funding_budget(S(), "p") == 777  # the whole fund, not the budget
        assert bl.fit_investments(S(), "p", "cmd", None) == "cmd"  # the identity
        assert calls == {c.BUDGET_OFF: 1, c.FIT_OFF: 1, c.BUDGET_ON: 0, c.FIT_ON: 0} and c.cap_seen(calls) == c.OFF
        raise RuntimeError("the job fails")
    assert (bl.planner_funding_budget, bl.fit_investments) == (budget, fit)
    with c._capped(c.ON) as calls:
        assert bl.planner_funding_budget(S(), "p") == 5  # the cap as EXP-0144 played it
    assert c.cap_seen(calls) == "invalid"  # only one original called: not proven on
    with c._capped(c.ON) as calls:
        bl.planner_funding_budget(S(), "p")
        bl.fit_investments(object(), "p", "cmd", None)  # no producer_budget: returned as is
    assert c.cap_seen(calls) == c.ON and (bl.planner_funding_budget, bl.fit_investments) == (budget, fit)
    assert c.cap_seen(dict.fromkeys(c.CALL_NAMES, 0)) == "invalid"
    with pytest.raises(ValueError):
        with c._capped("maybe"):
            pass


def test_a_job_with_only_one_function_swapped_is_invalid() -> None:
    """Review 3.1 fix 1: the budget replaced but `fit_investments` left as the original (as a policy holding a
    reference to it would call it): the row is not proven off, and the reducer rejects it."""
    original_fit = bl.fit_investments

    class S:
        investment_fund = 9

    with c._capped(c.OFF) as calls:
        bl.fit_investments = original_fit  # the second swap undone
        bl.planner_funding_budget(S(), "p")
        bl.fit_investments(S(), "p", "cmd", None)
    assert calls[c.BUDGET_OFF] == 1 and calls[c.FIT_OFF] == 0 and c.cap_seen(calls) == "invalid"
    assert bl.fit_investments is original_fit
    rows, jobs, capped, rules = _good()
    assert "cap state is not their job's" in _problems([{**rows[0], c.CAP_FIELD: c.cap_seen(calls)}, *rows[1:]], jobs,
                                                       capped, rules)


# --- the verdict (D9) ---


def test_cap_is_cause() -> None:
    d = _verdict(_cell(c.SPEND_CUTOFF, _up(20), seed=3), _cell(c.SPEND_CUTOFF, BASE, seed=4), _refs())
    x = d["readings"]["12"][c.SPEND_CUTOFF]
    assert x["cap_effect"]["reading"] == c.GAINS and x["against_today"]["reading"] == c.LEVER
    assert x["against_patch"]["reading"] == c.MATCHES_PATCH and d["verdict"] == c.CAP_IS_CAUSE
    assert d["leads_to"] == c.LEADS[c.CAP_IS_CAUSE] and x["decides"] is True


def test_cap_is_cause_above_the_patch() -> None:
    d = _verdict(_cell(c.SPEND_CUTOFF, _up(40), seed=3), _cell(c.SPEND_CUTOFF, BASE, seed=4), _refs())
    assert d["readings"]["12"][c.SPEND_CUTOFF]["against_patch"]["reading"] == c.ABOVE_PATCH
    assert d["verdict"] == c.CAP_IS_CAUSE


def test_cap_partial_below_the_patch() -> None:
    d = _verdict(_cell(c.SPEND_CUTOFF, _up(10), seed=3), _cell(c.SPEND_CUTOFF, BASE, seed=4), _refs(spill_up=30))
    x = d["readings"]["12"][c.SPEND_CUTOFF]
    assert x["cap_effect"]["reading"] == c.GAINS and x["against_patch"]["reading"] == c.BELOW_PATCH
    assert d["verdict"] == c.CAP_PARTIAL


def test_cap_partial_on_a_guard_worse_than_under_cutoff() -> None:
    d = _verdict(_cell(c.SPEND_CUTOFF, _up(20), seed=3, rundown=True), _cell(c.SPEND_CUTOFF, BASE, seed=4), _refs())
    x = d["readings"]["12"][c.SPEND_CUTOFF]
    assert x["against_patch"]["reading"] == c.MATCHES_PATCH and "rundown_share" in x["guards_worse_than_cutoff"]
    assert d["verdict"] == c.CAP_PARTIAL


@pytest.mark.parametrize("effect", [0.0, -20.0])
def test_cap_not_cause_when_the_cap_effect_is_level_or_loses(effect: float) -> None:
    capped = _cell(c.SPEND_CUTOFF, _up(20), seed=4)
    d = _verdict(_cell(c.SPEND_CUTOFF, _up(20 + effect), seed=3), capped, _refs())
    assert d["readings"]["12"][c.SPEND_CUTOFF]["cap_effect"]["reading"] == (c.LEVEL if effect == 0 else c.LOSES)
    assert d["verdict"] == c.CAP_NOT_CAUSE and d["leads_to"] == c.LEADS[c.CAP_NOT_CAUSE]


def test_a_level_cap_effect_is_cap_not_cause_even_when_another_reading_is_undefined() -> None:
    """Review 3.1 fix 2: reading 1 level or loses decides `cap_not_cause` before any undefined check."""
    today = {"reading": c.UNDEFINED, "guards": {"worse": []}}
    assert c.verdict(c.LEVEL, today, c.UNDEFINED)["verdict"] == c.CAP_NOT_CAUSE
    assert c.verdict(c.LOSES, today, c.NOT_PLAYED)["verdict"] == c.CAP_NOT_CAUSE
    assert c.verdict(c.GAINS, today, c.MATCHES_PATCH)["verdict"] == c.UNDEFINED
    assert c.verdict(c.UNDEFINED, {"reading": c.LEVER, "guards": {"worse": []}}, c.MATCHES_PATCH)["verdict"] == (
        c.UNDEFINED)


def test_fewer_than_two_worlds_is_undefined_and_spend_receipts_never_decides() -> None:
    one = {"w0": 100.0}
    d = _verdict(_cell(c.SPEND_CUTOFF, one, seed=3), _cell(c.SPEND_CUTOFF, one, seed=4),
                 _cell("ref", one, rule=c.CUTOFF) + _cell("ref", one, rule=c.SPILL))
    assert d["verdict"] == c.UNDEFINED and d["leads_to"] == c.LEADS[c.UNDEFINED]
    d = _verdict(_cell(c.SPEND_RECEIPTS, _up(20), seed=3), _cell(c.SPEND_RECEIPTS, BASE, seed=4), _refs())
    assert d["readings"]["12"][c.SPEND_RECEIPTS]["verdict"] == c.CAP_IS_CAUSE
    assert d["readings"]["12"][c.SPEND_RECEIPTS]["decides"] is False and d["verdict"] == c.UNDEFINED
    assert d["readings"]["42"][c.SPEND_CUTOFF]["status"] == c.NOT_PLAYED


# --- validity: each invalidity ---


def _job(r: dict[str, str], twin: bool = False, role: str = "read") -> dict[str, Any]:
    j = {k: r[k] for k in ("world", "episode", "replicate", "arm", "subject", "size", "horizon")}
    return {**j, tr.TTL_FIELD: 2, c.MECH_FIELD: r[c.MECH_FIELD], c.KIND_FIELD: r.get(c.KIND_FIELD, c.READ_KIND),
            "bf_twin": twin, "bf_record": twin, c.ROLE_FIELD: role, c.CAP_FIELD: c.OFF if role == "read" else c.ON}


def _good(twin: bool = False) -> tuple[list[dict[str, str]], list[dict[str, Any]], dict, dict]:
    m = c.SPEND_CUTOFF
    rows = [{**r, bf.MECH_IN_FORCE: m, c.CAP_FIELD: c.OFF, c.ROLE_FIELD: "read"} for r in _cell(m, BASE, seed=13)]
    capped = {c.key(r): {**r, "units": "1.0"} for r in _cell(m, BASE, seed=14)}
    rules = {fr.key(r): r for r in _refs()}
    if twin:
        rows = [{**r, "bf_twin": "true", "bf_record": "true", bf.TWIN_MECH_IN_FORCE: m, "bf_twin_diff": "[]",
                 "bf_twin_sha256": bf.comparable_sha(r)} for r in rows]
    return rows, [_job(r, twin) for r in rows], capped, rules


def _problems(rows: list[dict[str, Any]], jobs: list[dict[str, Any]], capped: dict, rules: dict,
              events: bool = True) -> str:
    return " | ".join(c.reduce_rows(rows, jobs, capped, rules, events).problems())


def test_a_clean_run_has_no_problem() -> None:
    assert _problems(*_good()) == "" and _problems(*_good(twin=True)) == ""


def test_failed_duplicate_foreign_missing_and_other_horizon_rows() -> None:
    rows, jobs, capped, rules = _good()
    fail = {**rows[1], "scope": "job", "check": "job", "error_type": "RuntimeError", "message": "boom"}
    p = _problems([rows[0], rows[0], fail, {**rows[2], "world": "zz"}, {**rows[3], "horizon": "12"}, *rows[4:-1]],
                  jobs, capped, rules)
    for text in ("failed jobs", "duplicate rows", "not jobs of this read", "jobs have no row", "another horizon"):
        assert text in p


def test_a_reading_row_whose_cap_was_not_off_is_invalid() -> None:
    rows, jobs, capped, rules = _good()
    for state in (c.ON, "invalid"):
        assert "cap state is not their job's" in _problems([{**rows[0], c.CAP_FIELD: state}, *rows[1:]], jobs, capped,
                                                           rules)


def test_a_capped_replay_must_be_capped_and_equal_its_exp0144_row() -> None:
    _, _, capped, rules = _good()
    src = next(iter(capped.values()))
    replay = {**src, c.MECH_FIELD: c.CAPPED_PREFIX + c.SPEND_CUTOFF, c.KIND_FIELD: c.REF_KIND, c.ROLE_FIELD: "capped",
              c.CAP_FIELD: c.ON, bf.MECH_IN_FORCE: c.SPEND_CUTOFF, "seconds": "9.9",
              c.CALL_FIELDS[c.BUDGET_ON]: "144", c.CALL_FIELDS[c.FIT_ON]: "144"}
    job = {**_job(replay, role="capped")}
    assert _problems([replay], [job], capped, rules) == ""
    assert "capped replays that differ" in _problems([{**replay, "units": "2.0"}], [job], capped, rules)
    assert "cap state is not their job's" in _problems([{**replay, c.CAP_FIELD: c.OFF}], [job], capped, rules)
    assert "another mechanism" in _problems([{**replay, bf.MECH_IN_FORCE: bf.UNSET}], [job], capped, rules)
    assert "capped replays that differ" in _problems([replay], [job], {}, rules)  # no EXP-0144 row


def test_digests_must_equal_the_capped_cutoff_and_spill_rows() -> None:
    rows, jobs, capped, rules = _good()
    assert "digests differ" in _problems([{**rows[0], "demand_digest": "x"}, *rows[1:]], jobs, capped, rules)
    k = c.key(rows[0])
    assert "no capped reference" in _problems(rows, jobs, {x: v for x, v in capped.items() if x != k}, rules)
    k2 = bf.ref_key(rows[0], c.SPILL)
    assert "no cutoff_spill reference" in _problems(rows, jobs, capped, {x: v for x, v in rules.items() if x != k2})


def test_the_mechanism_in_force_must_be_the_jobs_also_for_the_twin() -> None:
    rows, jobs, capped, rules = _good(twin=True)
    assert "another mechanism" in _problems([{**rows[0], bf.MECH_IN_FORCE: bf.UNSET}, *rows[1:]], jobs, capped,
                                            rules)
    assert "another mechanism" in _problems([{**rows[0], bf.TWIN_MECH_IN_FORCE: c.SPEND_RECEIPTS}, *rows[1:]], jobs,
                                            capped, rules)


def test_a_twin_that_differs_is_invalid_unless_recording_was_cut() -> None:
    rows, jobs, capped, rules = _good(twin=True)
    bad = [{**rows[0], "bf_twin_diff": '["units"]'}, *rows[1:]]
    assert "twins that differ" in _problems(bad, jobs, capped, rules)
    assert _problems(bad, jobs, capped, rules, events=False) == ""


def test_a_rule_replay_must_run_under_its_rule_and_no_mechanism() -> None:
    _, _, capped, rules = _good()
    src = next(r for r in rules.values() if r["fd_rule"] == c.SPILL)
    replay = {**{k: v for k, v in src.items() if k != "fd_rule"}, c.MECH_FIELD: bf.REF_PREFIX + c.SPILL,
              bf.RULE_FIELD: c.SPILL, c.KIND_FIELD: c.REF_KIND, bf.RULE_IN_FORCE: c.SPILL, bf.MECH_IN_FORCE: bf.UNSET}
    job = {**_job(replay, role="rule"), bf.RULE_FIELD: c.SPILL}
    assert _problems([replay], [job], capped, rules) == ""
    assert "another mechanism or rule" in _problems([{**replay, bf.MECH_IN_FORCE: c.SPEND_CUTOFF}], [job], capped,
                                                    rules)


# --- the jobs ---


def test_jobs_the_bar_twins_on_four_worlds_and_two_capped_replays_first() -> None:
    doc = sr.load_selection(EXP0144 / c.SELECTION_FILE)
    reads = c.read_jobs(doc, EXP0144 / c.SELECTION_FILE, dict(c.HORIZONS))
    assert len(reads) == 384 + 96 and {j["arm"] for j in reads} == {c.K5}
    assert all(j[c.CAP_FIELD] == c.OFF and j[c.ROLE_FIELD] == "read" and j["bf_record"] for j in reads)
    twins = [j for j in reads if j["bf_twin"]]
    assert len(twins) == 32 and {int(j["replicate"]) for j in twins} == {0}
    assert {j["world"] for j in twins} == {str(e["id"]) for s in c.SIZES for e in c.ir.kept_entries(doc, s)[:4]}
    refs = c.reference_jobs(reads)
    assert refs == c.reference_jobs(reads) and len(refs) == 2
    assert {(int(j["size"]), j[c.MECH_FIELD], j[c.CAP_FIELD], j["bf_record"]) for j in refs} == {
        (s, c.CAPPED_PREFIX + c.SPEND_CUTOFF, c.ON, False) for s in c.SIZES}
    jobs = bf.with_ids(reads + refs, Path("/var/tmp/x"), "ds")
    assert all(j["bf_twin"] or j[c.KIND_FIELD] == c.REF_KIND for j in jobs[:34]) and not jobs[34]["bf_twin"]
    cut = c.read_jobs(doc, EXP0144 / c.SELECTION_FILE, dict(c.HORIZONS), record=False)
    assert not any(j["bf_twin"] or j["bf_record"] for j in cut)
    local = c.reference_jobs(c.read_jobs(doc, EXP0144 / c.SELECTION_FILE, {12: 8, 42: 8}, worlds={12: 1},
                                         episodes=1), local=True)
    assert sum(j[c.ROLE_FIELD] == "capped" for j in local) == 4 and sum(j[c.ROLE_FIELD] == "rule" for j in local) == 4


# --- refusals, the CLI, v36 ---


def test_a_real_run_refuses_a_filter_and_a_short_commit() -> None:
    text = " | ".join(c.real_problems(EXP0144, EXP0143, "abc", {"worlds": [(12, 1)]}))
    assert "a filter is set" in text and "40-hex --source-commit" in text
    assert any("SHA-256" in p for p in c.input_problems(EXP0144, EXP0144))


def test_the_cli_writes_its_exit_marker_on_a_refusal_and_an_argument_error(tmp_path: Path) -> None:
    out = tmp_path / "o"
    args = ["--mode", "run", "--exp0144", str(EXP0144), "--exp0143", str(EXP0143), "--out-dir", str(out)]
    assert c.main([*args, "--source-commit", "x"]) == c.INVALID_EXIT
    doc = json.loads((out / "run.exit").read_text())
    assert doc["exit_code"] == c.INVALID_EXIT and "refused" in doc["error"] and doc["format"] == c.EXIT_FORMAT
    with pytest.raises(SystemExit):
        c.main([*args, "--mechanisms", "nope"])
    assert json.loads((out / "run.exit").read_text())["exit_code"] == c.INVALID_EXIT


def test_v36_is_pinned_equals_the_code_and_freeze_reproduces_it(tmp_path: Path) -> None:
    from tokenomics.eval.provenance import sha256_file

    assert c.PREREG_V36_SHA256 and sha256_file(str(c.PREREG_V36_PATH)) == c.PREREG_V36_SHA256
    assert c.prereg_problems() == [] and c.earlier_pin_problems() == []
    assert c.freeze(EXP0144, EXP0143, path=tmp_path / "v36.json") == c.PREREG_V36_SHA256
    text = c.PREREG_V36_PATH.read_text()
    assert "ccx" not in text and '"workers"' not in text and "setup" not in text
    doc = json.loads(text)
    assert doc["host"]["arch"] == list(sr.X86) and doc["earlier_pins"]["v35"] == bf.PREREG_V35_SHA256
    assert doc["reading"]["verdicts"] == [c.CAP_IS_CAUSE, c.CAP_PARTIAL, c.CAP_NOT_CAUSE]


def test_an_edit_voids_v36(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(c, "TWIN_WORLDS", 8)
    assert c.prereg_problems() and "twins" in c.prereg_problems()[0]


# --- on EXP-0144's worlds ---


@pytest.mark.skipif(not HAVE_ROWS, reason="EXP-0144's / EXP-0143's rows are not lfs-pulled")
def test_the_capped_replay_at_12_equals_its_exp0144_row(tmp_path: Path) -> None:
    """The one 12-producer capped replay of D9 at the registered horizon 100 (cap on): equal to its EXP-0144 row."""
    out = tmp_path / "refs"
    code = c.main(["--mode", "references", "--exp0144", str(EXP0144), "--exp0143", str(EXP0143), "--out-dir",
                   str(out), "--dry-run", "--worlds", "12:48", "--workers", "1"])
    doc = json.loads((out / c.REFS_FILE).read_text())
    assert code == 0 and doc["equal"] is True and doc["pins"]["references"] == c.EXP0144_REFS
    assert len(doc["rows"]) == 1 and doc["results"][0]["diff"] == [] and doc["results"][0]["cap"] == c.ON


@pytest.mark.skipif(not HAVE_ROWS, reason="EXP-0144's / EXP-0143's rows are not lfs-pulled")
def test_a_dry_run_is_valid_with_the_cap_off_and_recompute_matches(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    out = tmp_path / "run"
    kw: dict[str, Any] = dict(exp0144=EXP0144, exp0143=EXP0143, workers=1, dry_run=True, worlds={12: 1}, horizon=8,
                              episodes=1)
    assert c.run(out, upload=str(tmp_path / "bucket" / "cap-dry"), segment_rows=4, **kw) == 0
    doc = json.loads((out / c.READING_FILE).read_text())
    assert doc["status"] == "valid" and doc["events"] is True and doc["references"] == c.LOCAL_REFS
    rows = [json.loads(x) for x in (out / c.ROWS_FILE).read_text().splitlines()]
    reads = [r for r in rows if r[c.ROLE_FIELD] == "read"]
    assert len(reads) == 4 and all(r[c.CAP_FIELD] == c.OFF and int(r[c.CALL_FIELDS[c.BUDGET_OFF]]) > 0
                                   and int(r[c.CALL_FIELDS[c.FIT_OFF]]) > 0 for r in reads)
    assert all(r[c.CAP_FIELD] == c.ON for r in rows if r[c.ROLE_FIELD] == "capped")
    assert doc["readings"]["12"][c.SPEND_CUTOFF]["status"] == "read"
    assert c.recompute(out, exp0144=EXP0144, exp0143=EXP0143) == 0


@pytest.mark.skipif(not HAVE_ROWS, reason="EXP-0144's / EXP-0143's rows are not lfs-pulled")
def test_a_two_worker_spawned_dry_run_plays_every_reading_job_with_the_cap_off(tmp_path: Path) -> None:
    """Review 3.1 fix 4: the swap runs inside each spawned worker (one job at a time), not only in the parent."""
    pytest.importorskip("duckdb")
    if c.bf.usable_vcpu() < 2:
        pytest.skip("needs 2 usable vCPU")
    out = tmp_path / "run"
    assert c.run(out, exp0144=EXP0144, exp0143=EXP0143, workers=2, dry_run=True, worlds={12: 1}, horizon=4,
                 episodes=1, mechanisms=[c.SPEND_CUTOFF], upload=str(tmp_path / "bucket" / "cap-2w"),
                 segment_rows=2) == 0
    rows = [json.loads(x) for x in (out / c.ROWS_FILE).read_text().splitlines()]
    reads = [r for r in rows if r[c.ROLE_FIELD] == "read"]
    assert len(reads) == 2 and all(r[c.CAP_FIELD] == c.OFF for r in reads)
    assert all(r[c.CAP_FIELD] == c.ON for r in rows if r[c.ROLE_FIELD] == "capped")
    assert json.loads((out / c.READING_FILE).read_text())["status"] == "valid"
