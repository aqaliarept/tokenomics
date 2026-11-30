"""The budget-first read's driver (add-budget-first-fund-diagnostic task 1.2): the readings on synthetic rows (every
label of D5.1 and D5.2, a guard named, the learned stack never deciding, D7's branches), every invalidity of D4 (rows,
reference replays, digests, twins, the mechanism in force, the identities), the jobs (twins and references first, the
sample), the refusals, the exit marker; and one small dry run end to end (the bar, horizon 8, local references,
recording on, then the recording cut), with `--mode recompute` MATCH."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from tokenomics.train import m6_fund_budget_first as m
from tokenomics.train import m6_fund_rule as fr
from tokenomics.train import m6_slack_read as sr
from tokenomics.train import m6_ttl_read as tr

REPO = Path(__file__).resolve().parents[2]
EXP0143 = REPO / "experiments" / "EXP-0143-m6-fund-rule" / "artifacts" / "run"
SIZE_OF = {f"w{i}": 12 for i in range(6)} | {f"x{i}": 42 for i in range(3)}


def _row(world: str, episode: int, replicate: int, arm: str, mech: str, *, units: float = 100.0,
         dead: bool = False, rundown: bool = False, starved: bool = False, rule: str | None = None) -> dict[str, str]:
    r: dict[str, str] = {
        "world": world, "episode": str(episode), "replicate": str(replicate), "arm": arm, "subject": arm,
        "size": str(SIZE_OF.get(world, 12)), "horizon": "100", tr.TTL_FIELD: "2", m.MECH_FIELD: mech,
        "units": repr(float(units)), "ordered_units": "200.0", "fulfilled_units": repr(float(units)),
        "dead": str(dead).lower(), "flag_dead": str(dead).lower(), "flag_rundown": str(rundown).lower(),
        "flag_starved": str(starved).lower(), "holding_units_per_cycle": "1.5",
        "demand_digest": f"d-{world}-{episode}", "shock_digest": f"s-{world}-{episode}", "r_start": "1.0",
        "r_end": "0.1" if rundown else "0.9", "consumer_fill_rate": '{"c1": 0.0}' if starved else "{}",
        "investment_rejection_rate": "0.1", "stage": "m6-ttl-read", "seconds": "1.0"}
    for f in tr.LOSS_FIELDS:
        r[f] = "0.0"
    if arm != m.K5:
        r["beyond_k"] = "0"
    if rule is not None:
        r["fd_rule"] = rule
    else:
        r[m.KIND_FIELD] = m.READ_KIND
    return r


def _cell(arm: str, mech: str, units: dict[str, float], *, rule: str | None = None, noise: float = 1.0,
          seed: int = 0, **flags: Any) -> list[dict[str, str]]:
    """Rows over the six 12-producer worlds, 2 episodes x 2 replicates, units per world + a little noise."""
    rng = random.Random(seed)
    out = []
    for w, u in units.items():
        for ep in (1, 2):
            for rep in (0, 1):
                out.append(_row(w, ep, rep, arm, mech, units=u + rng.uniform(-noise, noise), rule=rule, **flags))
    return out


BASE = {f"w{i}": 100.0 + 10 * i for i in range(6)}


def _refs(arm: str = m.K5, spill_up: float = 20.0) -> list[dict[str, str]]:
    return (_cell(arm, "ref", BASE, rule=m.CUTOFF, seed=1)
            + _cell(arm, "ref", {w: u + spill_up for w, u in BASE.items()}, rule=m.SPILL, seed=2))


def _read(rows: list[dict[str, str]], refs: list[dict[str, str]], arm: str = m.K5) -> dict[str, Any]:
    return m.arm_reading(rows, refs, SIZE_OF, 12, arm)


# --- D5.1 and D5.2 labels ---


@pytest.mark.parametrize("gain, today", [(20.0, m.LEVER), (2.0, m.MINOR), (0.0, m.NONE_READING),
                                         (-20.0, m.HARMFUL)])
def test_each_label_against_todays_rule(gain: float, today: str) -> None:
    rows = _cell(m.K5, m.SPEND_CUTOFF, {w: u + gain for w, u in BASE.items()}, seed=3, noise=0.2 if gain == 2.0 else 1.0)
    r = _read(rows, _refs())["mechanisms"][m.SPEND_CUTOFF]["against_today"]
    assert r["reading"] == today, r
    if today == m.MINOR:
        assert any("relative prize" in f for f in r["failing"])


@pytest.mark.parametrize("gain, patch", [(40.0, m.ABOVE_PATCH), (20.0, m.MATCHES_PATCH), (0.0, m.BELOW_PATCH)])
def test_each_label_against_the_spill_rule(gain: float, patch: str) -> None:
    rows = _cell(m.K5, m.SPEND_CUTOFF, {w: u + gain for w, u in BASE.items()}, seed=4)
    assert _read(rows, _refs(spill_up=20.0))["mechanisms"][m.SPEND_CUTOFF]["against_patch"]["reading"] == patch


def test_a_worse_guard_is_named_and_stops_d7() -> None:
    rows = _cell(m.K5, m.SPEND_CUTOFF, {w: u + 30 for w, u in BASE.items()}, seed=5, rundown=True)
    r = _read(rows, _refs())
    t = r["mechanisms"][m.SPEND_CUTOFF]["against_today"]
    assert t["reading"] == m.MINOR and any("rundown_share" in f for f in t["failing"])
    assert "rundown_share" in r["mechanisms"][m.SPEND_CUTOFF]["against_patch"]["guards_worse_named"]
    b = m.d7_branch(r)
    assert b["branch"] == m.STOP and "rundown_share" in b["guards_worse"]


def test_d7_branches() -> None:
    def branch(gain_cut: float, gain_rec: float, spill_up: float = 20.0) -> dict[str, Any]:
        rows = (_cell(m.K5, m.SPEND_CUTOFF, {w: u + gain_cut for w, u in BASE.items()}, seed=6)
                + _cell(m.K5, m.SPEND_RECEIPTS, {w: u + gain_rec for w, u in BASE.items()}, seed=7))
        return m.d7_branch(_read(rows, _refs(spill_up=spill_up)))

    assert branch(20.0, 20.0)["branch"] == m.ADOPT  # lever, matches the patch
    assert branch(40.0, 0.0)["branch"] == m.ADOPT  # above the patch
    b = branch(10.0, 20.0)  # gains over today's rule, below the patch; spend_receipts matches it
    assert b["branch"] == m.BELOW and b["share_signal_suspect"] is True
    assert branch(10.0, 10.0)["share_signal_suspect"] is False
    assert branch(-20.0, 0.0)["branch"] == m.STOP  # harmful
    assert branch(0.0, 0.0, spill_up=0.0)["branch"] == m.NOT_NAMED  # none against today, matches the patch


def test_the_mechanisms_difference_is_reported_with_its_floor() -> None:
    rows = (_cell(m.K5, m.SPEND_CUTOFF, BASE, seed=8)
            + _cell(m.K5, m.SPEND_RECEIPTS, {w: u + 15 for w, u in BASE.items()}, seed=9))
    d = _read(rows, _refs())["mechanism_difference"]
    assert d["reading"] == m.GAINS and d["floor"] is not None and d["deciding"] is False


def test_fewer_than_two_worlds_is_undefined_and_no_branch() -> None:
    one = {"w0": 100.0}
    rows = _cell(m.K5, m.SPEND_CUTOFF, one, seed=10)
    refs = _cell(m.K5, "ref", one, rule=m.CUTOFF) + _cell(m.K5, "ref", one, rule=m.SPILL)
    r = _read(rows, refs)
    assert r["mechanisms"][m.SPEND_CUTOFF]["against_today"]["reading"] == m.UNDEFINED
    assert m.d7_branch(r)["branch"] == m.NO_BRANCH


def test_the_learned_stack_never_decides() -> None:
    """The bar decides D7 even when the learned stack reads harmful; the learned stack's tables are marked."""
    rows = (_cell(m.K5, m.SPEND_CUTOFF, {w: u + 20 for w, u in BASE.items()}, seed=11)
            + _cell(m.V15, m.SPEND_CUTOFF, {w: u - 30 for w, u in BASE.items()}, seed=12))
    refs = _refs(m.K5) + _refs(m.V15)
    doc = m.build_readings(rows, refs, SIZE_OF)
    v = doc["readings"]["12"][m.V15]
    assert v["outside_training_range"] is True and v["decides"] is False
    assert v["mechanisms"][m.SPEND_CUTOFF]["decides"] is False
    assert v["mechanisms"][m.SPEND_CUTOFF]["against_today"]["reading"] == m.HARMFUL
    assert doc["readings"]["12"][m.K5]["mechanisms"][m.SPEND_CUTOFF]["decides"] is True
    assert doc["readings"]["12"][m.K5]["mechanisms"][m.SPEND_RECEIPTS].get("decides") is False
    assert doc["leads_to"]["branch"] == m.ADOPT and doc["reading"]["against_today"] == m.LEVER
    assert doc["leads_to"]["learned_stack_reported"]["branch"] == m.STOP
    assert doc["readings"]["42"][m.K5]["status"] == m.NOT_PLAYED


# --- D4: invalidities ---


def _jobs(rows: list[dict[str, str]], twin: bool = False) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        j = {k: r[k] for k in ("world", "episode", "replicate", "arm", "subject", "size", "horizon")}
        out.append({**j, tr.TTL_FIELD: 2, m.MECH_FIELD: r[m.MECH_FIELD], m.KIND_FIELD: m.READ_KIND,
                    "bf_twin": twin, "bf_record": twin})
    return out


def _refmap(refs: list[dict[str, str]]) -> dict[tuple[str, ...], dict[str, str]]:
    return {fr.key({**r, "fd_rule": r["fd_rule"]}): r for r in refs}


def _good(mech: str = m.SPEND_CUTOFF) -> tuple[list[dict[str, str]], list[dict[str, Any]], dict]:
    rows = [{**r, m.MECH_IN_FORCE: mech} for r in _cell(m.K5, mech, BASE, seed=13)]
    return rows, _jobs(rows), _refmap(_refs())


def test_a_clean_run_has_no_problem() -> None:
    rows, jobs, refs = _good()
    assert m.reduce_rows(rows, jobs, refs, events=True).problems() == []


def test_rows_failures_duplicates_foreign_and_missing() -> None:
    rows, jobs, refs = _good()
    fail = {**rows[1], "scope": "job", "check": "job", "error_type": "RuntimeError", "message": "boom"}
    foreign = {**rows[2], "world": "zz"}
    p = m.reduce_rows([rows[0], rows[0], fail, foreign, *rows[3:-1]], jobs, refs, events=True).problems()
    text = " | ".join(p)
    assert "failed jobs" in text and "duplicate rows" in text and "not jobs of this read" in text
    assert "jobs have no row" in text


def test_digests_differ_from_a_reference_row() -> None:
    rows, jobs, refs = _good()
    rows[0] = {**rows[0], "demand_digest": "other"}
    assert any("digests differ" in x for x in m.reduce_rows(rows, jobs, refs, events=True).problems())
    k = next(iter(refs))
    del refs[k]
    assert any("no EXP-0143" in x for x in m.reduce_rows(_good()[0], jobs, refs, events=True).problems())


def test_the_mechanism_in_force_must_be_the_jobs() -> None:
    rows, jobs, refs = _good()
    rows[0] = {**rows[0], m.MECH_IN_FORCE: m.UNSET}
    assert any("another mechanism" in x for x in m.reduce_rows(rows, jobs, refs, events=True).problems())


def test_a_twin_that_differs_is_invalid_unless_recording_was_cut() -> None:
    rows, _, refs = _good()
    rows = [{**r, "bf_twin": "true", "bf_record": "true", m.TWIN_MECH_IN_FORCE: m.SPEND_CUTOFF,
             "bf_twin_diff": "[]", "bf_twin_sha256": m.comparable_sha(r)} for r in rows]
    jobs = _jobs(rows, twin=True)
    assert m.reduce_rows(rows, jobs, refs, events=True).problems() == []
    rows[0] = {**rows[0], "bf_twin_diff": '["units"]'}
    assert any("twins that differ" in x for x in m.reduce_rows(rows, jobs, refs, events=True).problems())
    assert m.reduce_rows(rows, jobs, refs, events=False).problems() == []  # D4.3 dropped under the cut
    assert m.cut_reason(rows) and m.cut_reason(rows[1:]) == []
    bad = {**rows[1], "bf_recording_failed": "true"}
    assert m.cut_reason([bad])


def test_a_reference_replay_must_equal_its_exp0143_row() -> None:
    _, _, refs = _good()
    src = next(r for r in refs.values() if r["fd_rule"] == m.SPILL)
    replay = {**{k: v for k, v in src.items() if k != "fd_rule"}, m.MECH_FIELD: m.REF_PREFIX + m.SPILL,
              m.RULE_FIELD: m.SPILL, m.KIND_FIELD: m.REF_KIND, m.RULE_IN_FORCE: m.SPILL, m.MECH_IN_FORCE: m.UNSET,
              "seconds": "9.9", "bf_play_seconds": "3.0"}
    job = {**_jobs([replay])[0], m.KIND_FIELD: m.REF_KIND, m.RULE_FIELD: m.SPILL}
    assert m.reduce_rows([replay], [job], refs, events=True).problems() == []
    p = m.reduce_rows([{**replay, "units": "1.0"}], [job], refs, events=True).problems()
    assert any("reference replays differ" in x and "units" in x for x in p)
    p = m.reduce_rows([{**replay, m.RULE_IN_FORCE: m.UNSET}], [job], refs, events=True).problems()
    assert any("another mechanism or rule" in x for x in p)


def test_identity_misses_name_every_nonzero_count() -> None:
    row = {n: 0 for n in m.IDENTITIES}
    assert m.identity_misses(row) == []
    assert m.identity_misses({**row, "share_miss": 3, "not_whole": 1}) == ["not_whole 1", "share_miss 3"]


def test_a_dataset_that_differs_from_its_manifest_is_invalid(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    from tokenomics.eval.events import store

    con = store.connect()
    (tmp_path / "ds").mkdir()
    p, tables = m.dataset_checks(con, tmp_path / "ds", {"files": [{"path": "episodes/seg_0000.parquet",
                                                                     "sha256": "0" * 64, "bytes": 1, "rows": 1}]}, {})
    assert p and p[0].startswith("manifest:") and tables == {}


# --- the jobs ---


def test_jobs_sample_twins_and_references() -> None:
    doc = sr.load_selection(EXP0143 / m.SELECTION_FILE)
    read = m.read_jobs(doc, EXP0143 / m.SELECTION_FILE, dict(m.HORIZONS), "t.pt", "s.pt")
    assert len(read) == 768 + 192
    assert sum(j["bf_twin"] for j in read) == 128 and all(j["bf_record"] for j in read)
    refs = m.reference_jobs(read)
    assert len(refs) == 8 and {(j["size"], j["arm"], j[m.RULE_FIELD]) for j in refs} == {
        (s, a, r) for s in m.SIZES for a in m.ARMS for r in m.REF_RULES}
    assert refs == m.reference_jobs(read)  # deterministic
    jobs = m.with_ids(read + refs, Path("/var/tmp/x"), "ds")
    first = [m.key(j) for j in jobs[:136]]
    assert all(j["bf_twin"] or j[m.KIND_FIELD] == m.REF_KIND for j in jobs[:136])
    assert len(set(first)) == 136 and int(jobs[136]["size"]) == 42 and jobs[136]["arm"] == m.V15
    ids = [j["es_episode_id"] for j in jobs if j["bf_record"]]
    assert len(set(ids)) == len(ids) == 960 and not any("es_episode_id" in j for j in refs)
    cut = m.read_jobs(doc, EXP0143 / m.SELECTION_FILE, dict(m.HORIZONS), "t.pt", "s.pt", record=False)
    assert not any(j["bf_twin"] or j["bf_record"] for j in cut)
    local = m.reference_jobs(m.read_jobs(doc, EXP0143 / m.SELECTION_FILE, {12: 8, 42: 8}, "t.pt", "s.pt",
                                         worlds={12: 1}, arms=[m.K5]), local=True)
    assert len(local) == 2 * 2 * 2  # 2 episodes x 2 replicates x 2 rules


# --- refusals and the CLI ---


def test_a_real_run_refuses_without_the_pin_and_on_a_filter(tmp_path: Path) -> None:
    p = m.real_problems(EXP0143, "", "", "abc", {"worlds": [(12, 1)]})
    text = " | ".join(p)
    assert "no pinned m6_prereg_v35.json" in text and "a filter is set" in text and "--turn-models missing" in text
    with pytest.raises(ValueError, match="not a valid real run"):
        m.ir.refuse(p)


def test_the_cli_writes_its_exit_marker_on_a_refusal(tmp_path: Path) -> None:
    out = tmp_path / "o"
    code = m.main(["--mode", "run", "--exp0143", str(EXP0143), "--out-dir", str(out), "--source-commit", "x"])
    assert code == m.INVALID_EXIT
    doc = json.loads((out / "run.exit").read_text())
    assert doc["exit_code"] == m.INVALID_EXIT and "refused" in doc["error"] and doc["format"] == m.EXIT_FORMAT
    with pytest.raises(SystemExit):
        m.main(["--mode", "run", "--exp0143", str(EXP0143), "--out-dir", str(out), "--arms", "nope"])
    assert json.loads((out / "run.exit").read_text())["exit_code"] == m.INVALID_EXIT


def test_the_registered_document_carries_the_settled_values() -> None:
    doc = m.registered_prereg_v35()
    assert doc["mechanisms"]["deciding"] == m.SPEND_CUTOFF and doc["arms"]["deciding"] == m.K5
    assert doc["mechanisms"]["receipts_alpha"] == "1/2" and doc["mechanisms"]["receipts_floor"] == "1/10"
    assert doc["reading"]["floor_se"] == 3.0 and doc["reading"]["lever_line"] == 0.05
    assert doc["inputs_sha256"][f"EXP-0143 artifacts/run/{m.REFERENCE_FILE}"] == m.EXP0143_ROWS_SHA256
    assert {"driver", "jobs", "mechanism", "validity", "readings", "analyses"} <= set(doc["code_fingerprints"])
    assert m.PREREG_V35_SHA256 is None  # task 1.3 freezes it


# --- one small dry run end to end ---


def _dry(out: Path, upload: Path, **kw: Any) -> int:
    return m.run(out, exp0143=EXP0143, turn_models="", start_models="", workers=1, dry_run=True, worlds={12: 1},
                 horizon=8, episodes=1, arms=[m.K5], upload=str(upload), segment_rows=4, **kw)


@pytest.mark.skipif(not (EXP0143 / m.REFERENCE_FILE).exists(), reason="EXP-0143's rows are not lfs-pulled")
def test_a_dry_run_is_valid_with_the_identities_and_recompute_matches(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    pytest.importorskip("torch")
    out = tmp_path / "run"
    assert _dry(out, tmp_path / "bucket" / "bf-dry") == 0
    doc = json.loads((out / m.READING_FILE).read_text())
    assert doc["status"] == "valid" and doc["events"] is True and doc["references"] == m.LOCAL_REFS
    rows = [json.loads(x) for x in (out / m.ROWS_FILE).read_text().splitlines()]
    assert sum(r[m.KIND_FIELD] == m.REF_KIND for r in rows) == 4 and sum(r[m.KIND_FIELD] == m.READ_KIND
                                                                           for r in rows) == 4
    assert sum(r.get("bf_twin") == "true" for r in rows if r[m.KIND_FIELD] == m.READ_KIND) == 2  # replicate 0
    cell = doc["reported"]["12"]["cells"][f"{m.K5}:{m.SPEND_CUTOFF}"]["events"]
    assert cell["episodes"] == 2 and abs(sum(cell["budget_share"].values()) - 1) < 1e-9
    assert m.recompute(out, exp0143=EXP0143) == 0


@pytest.mark.skipif(not (EXP0143 / m.REFERENCE_FILE).exists(), reason="EXP-0143's rows are not lfs-pulled")
def test_a_twin_difference_cuts_recording_and_replays_unrecorded(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    pytest.importorskip("torch")

    def corrupt(job: dict[str, Any]) -> dict[str, str]:
        row = m.play_budget_job(job)
        return {**row, "bf_twin_diff": '["units"]'} if job.get("bf_twin") else row

    out = tmp_path / "run"
    assert _dry(out, tmp_path / "bucket" / "bf-cut", job_fn=corrupt) == 0
    doc = json.loads((out / m.READING_FILE).read_text())
    assert doc["status"] == "valid" and doc["events"] is False and doc["checks_dropped"]
    assert (out / m.CUT_FILE).exists()
    rows = [json.loads(x) for x in (out / m.ROWS_FILE).read_text().splitlines()]
    assert all(r["bf_record"] == "false" for r in rows) and len(rows) == 8
