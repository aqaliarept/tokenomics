"""Gate v4's world rule values (add-gate-v4 design.md D1, task 1.1) and the v4 draft registry with the hard families'
re-judging (D2, task 1.4): sets v1 to v3 byte-identical; a v4 world carries and enforces all five values; a value not in
force is a contract failure; the v4 draft holds v3's worlds and seeds entry by entry; the pre-screen re-judges them
under the v4 rules with `r10`, in stages."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Callable

import pytest

from tokenomics.domain.config import DEFAULT_ACCEPT_SLOTS
from tokenomics.eval import gate_cli as g
from tokenomics.eval import prescreen as p
from tokenomics.eval import registry as R
from tokenomics.eval.gate import EpisodeRow, row_to_dict
from tokenomics.eval.roster import Roster, RosterMember
from tokenomics.eval.routing_audit import config_digest

PACKAGED = {1: R.REGISTRY_V1, 2: R.REGISTRY_V2, 3: R.REGISTRY_V3}
REPO = Path(__file__).resolve().parents[2]
# EXP-0153's locked selection and its lock (the reference of the re-judging; one literal per path for the selector)
EXP0153_SELECTION = REPO / "experiments/EXP-0153-gate-v3-prescreen-r10/artifacts/prescreen/selection.json"
EXP0153_LOCK = REPO / "experiments/EXP-0153-gate-v3-prescreen-r10/artifacts/prescreen/selection_lock.json"
EXP0153_FIRST = REPO / "experiments/EXP-0153-gate-v3-prescreen-r10/artifacts/prescreen/selection_a4e5c69469ba.json"
V3_HASH = "9ffec6053fb29422e39be027bec217058fd24751f33f3bdb236d1782720f3d38"
ONE = Roster(name="t-roster", replicates=1, members=(
    RosterMember("entity_planner_buyahead_k5_rf5_ex", "makeable_split", "joint_stack", False),))


@pytest.fixture(scope="module")
def v3() -> R.Registry:
    return R.load_registry(R.REGISTRY_V3)


@pytest.fixture(scope="module")
def v4(v3: R.Registry) -> R.Registry:
    return R.draft_worlds_v4(v3)


# --- v1 to v3 unchanged ---


@pytest.mark.parametrize("tag", [1, 2, 3])
def test_packaged_registries_reserialise_byte_identically(tag: int) -> None:
    path = PACKAGED[tag]
    reg = R.load_registry(path)
    assert reg.to_json() == path.read_text()
    assert all(getattr(reg, f) is None for f in R.RULE_FIELDS[2:])
    assert all(getattr(e, f) is None for e in reg.entries for f in R.RULE_FIELDS[2:])


def test_v3_pins_and_jobs_name_its_two_rules_only(v3: R.Registry) -> None:
    assert v3.version == V3_HASH
    assert g.rule_pin(v3) == {"fund_mechanism": "spend_cutoff", "partial_delivery": "by_part"}
    jobs = g.build_jobs(v3.entries[:3], ONE, None)
    assert jobs and all(set(R.RULE_FIELDS) & set(j) == {"fund_mechanism", "partial_delivery"} for j in jobs)


def test_with_world_rules_without_the_new_values_is_todays(v3: R.Registry) -> None:
    for e in v3.entries[:6]:
        base = R.REPRODUCERS[e.generator["generator"]](e.world_seed, **e.generator.get("params", {}))
        assert config_digest(R.with_world_rules(base, "spend_cutoff", "by_part")) == config_digest(e.config())
        assert R.with_world_rules(base) == base


# --- the v4 draft ---


def test_the_v4_draft_holds_v3s_worlds_and_seeds_entry_by_entry(v3: R.Registry, v4: R.Registry) -> None:
    assert v4.name == "worlds-v4" and v4.version != v3.version
    assert [e.id for e in v4.entries] == [e.id for e in v3.entries]
    for a, b in zip(v3.entries, v4.entries):
        assert (a.split, a.family, a.size, a.regime, a.world_seed, a.episode_seeds, a.generator, a.status,
                a.reserve_position) == (b.split, b.family, b.size, b.regime, b.world_seed, b.episode_seeds,
                                        b.generator, b.status, b.reserve_position)
    assert R.registry_from_dict(json.loads(v4.to_json())).version == v4.version


def test_a_v4_world_records_all_five_values(v4: R.Registry) -> None:
    assert g.rule_pin(v4) == {"fund_mechanism": "spend_receipts", "partial_delivery": "by_part", "fund_use": "asked",
                              "replenish_bound": "headroom",
                              "accept_slots": {"12": "64/48/48", "42": "1024/128/96"}}
    for e in v4.entries:
        assert (e.fund_mechanism, e.partial_delivery, e.fund_use, e.replenish_bound) == (
            "spend_receipts", "by_part", "asked", "headroom")
        assert e.accept_slots == (DEFAULT_ACCEPT_SLOTS if e.size == 12 else (1024, 128, 96))
        cfg = e.config()
        assert (cfg.fund_mechanism, cfg.fund_use, cfg.replenish_bound) == ("spend_receipts", "asked", "headroom")
        assert cfg.accept_slots == (None if e.size == 12 else (1024, 128, 96))  # the default is stored unset
        if e.region is not None:
            rec = e.region["record"]
            assert rec["fund_use"] == "asked" and rec["config_sha256"] == config_digest(cfg)


def test_a_v4_entry_under_another_registrys_rules_is_refused(v3: R.Registry, v4: R.Registry) -> None:
    with pytest.raises(ValueError, match="fund mechanism"):
        R.Registry(name="worlds-v4", seed_ranges=v4.seed_ranges, entries=v3.entries[:4],
                   **R.registry_rules(v4))  # type: ignore[arg-type]


# --- rules applied, read back, and a value not in force ---


def _first(reg: R.Registry, size: int) -> R.WorldEntry:
    e = next(x for x in reg.entries if x.size == size and x.family == "ws_loaded" and x.status == "gate")
    return replace(e, episode_seeds=e.episode_seeds[:1])


@pytest.mark.parametrize("size,slots", [(12, "64/48/48"), (42, "1024/128/96")])
def test_a_v4_job_plays_and_reports_its_rules_in_force(v4: R.Registry, size: int, slots: str) -> None:
    g._worker_init(2, None, None)
    (job,) = g.build_jobs([_first(v4, size)], ONE, None)
    assert job["accept_slots"] == slots and job["fund_use"] == "asked"
    row = g.run_job(job)
    assert "check" not in row, row
    assert {c: row[c] for c in R.RULE_FIELDS} == {"fund_mechanism": "spend_receipts", "partial_delivery": "by_part",
                                                  "fund_use": "asked", "replenish_bound": "headroom",
                                                  "accept_slots": slots}


@pytest.mark.parametrize("rule", ["fund_use", "replenish_bound", "accept_slots"])
def test_a_rule_value_not_in_force_is_a_contract_failure(v4: R.Registry, monkeypatch: pytest.MonkeyPatch,
                                                         rule: str) -> None:
    """A builder that drops one value plays a world without it; the read-back names it. At 42 producers: at 12 a
    dropped slots value cannot be told from the record, since the default slots (64 / 48 / 48) are the set's value
    there and are stored unset."""
    g._worker_init(2, None, None)
    (job,) = g.build_jobs([_first(v4, 42)], ONE, None)
    real = g.job_rules
    monkeypatch.setattr(g, "job_rules", lambda j: real(j) | {rule: None})
    row = g.run_job(job)
    assert (row.get("check"), row.get("error_type")) == (rule, "ContractViolation"), row


def test_rule_problems_reads_the_slots_by_size(tmp_path: Path, v4: R.Registry) -> None:
    pins = json.loads(json.dumps(g.rule_pin(v4)))  # as a spec stores them
    good = {"world": "w", "episode": "1", "subject": "s", "replicate": "0", "size": "42", "fund_mechanism":
            "spend_receipts", "partial_delivery": "by_part", "fund_use": "asked", "replenish_bound": "headroom",
            "accept_slots": "1024/128/96"}
    bad = good | {"size": "12"}
    path = tmp_path / "episodes.csv"
    path.write_text(",".join(good) + "\n" + ",".join(good.values()) + "\n" + ",".join(bad.values()) + "\n")
    problems = g.rule_problems(path, pins)
    assert len(problems) == 1 and "accept_slots" in problems[0] and "64/48/48" in problems[0]


# --- the re-judging (D2) ---


def test_the_rejudging_carries_the_89_hard_family_worlds(v3: R.Registry) -> None:
    cands = p.v4_candidates(v3)
    assert len(cands) == 89
    assert sum(e.split == "development" for e, _, _ in cands) == 35
    for e, c, d in cands:
        assert c.world_seed == e.world_seed and c.generator == e.generator
        assert c.id == p.candidate_id(e.split, e.family, e.size, e.regime, d.candidate)  # type: ignore[arg-type]
        assert c.fund_use == "asked" and c.accept_slots == R.slots_for(R.V4_RULES["accept_slots"], e.size)


def test_the_v3_candidate_entry_is_unchanged() -> None:
    d = p.draws("development", "ws_loaded", 12, "calm")[0]
    e = p.candidate_entry("development", "ws_loaded", 12, "calm", d)
    assert (e.fund_mechanism, e.partial_delivery, e.fund_use, e.replenish_bound, e.accept_slots) == (
        "spend_cutoff", "by_part", None, None, None)


Fill = Callable[[str, str], tuple[float, bool]]  # (candidate id, member) -> (fill, dead)


def _stub(fill: Fill) -> Callable[[dict], dict[str, str]]:
    def run(job: dict) -> dict[str, str]:
        f, dead = fill(job["world"], job["subject"])
        row = row_to_dict(EpisodeRow(
            world=job["world"], size=job["size"], regime=job["regime"], episode=job["episode"],
            subject=job["subject"], replicate=job["replicate"], units=100 * f, dead=dead,
            demand_digest=f"d-{job['world']}-{job['episode']}", r_start=1.0, r_end=0.9,
            consumer_fill_rate={"c0": f}, ordered_units=100.0, fulfilled_units=100.0 * f))
        return {**row, **{c: job[c] for c in R.RULE_FIELDS if c in job}}
    return run


def test_the_carried_worlds_are_exp0153s_and_a_difference_is_named(v3: R.Registry) -> None:
    ref, sha = p.load_selection(EXP0153_SELECTION)
    cands = p.v4_candidates(v3)
    assert p.reference_problems(cands, ref, sha) == []
    e, c, d = cands[0]
    bad = [(e, c, replace(d, seed=d.seed + 1))] + list(cands[1:])
    (problem,) = p.reference_problems(bad, ref, sha)
    assert e.id in problem


def test_a_staged_rejudging_locks_and_drafts(tmp_path: Path, v3: R.Registry) -> None:
    cands = p.v4_candidates(v3, splits=["development"], sizes=[12], regimes=["calm"])
    first, second = cands[0][1].id, cands[1][1].id
    played: list[str] = []

    def fill(world: str, member: str) -> tuple[float, bool]:
        played.append(member)
        if world == first:
            return 0.97, False  # at the line after the first member: dropped in stage 1
        return 0.80, False

    out = tmp_path / "rj"
    assert p.rejudge(out, workers=1, horizon=12, dry_run=True, splits=["development"], sizes=[12],
                     regimes=["calm"], run_job_fn=_stub(fill), log=lambda s: None) == 0
    doc, digest = p.load_selection(out / p.SELECTION_FILE)
    (cell,) = doc["cells"]
    by = {w["candidate_id"]: w for w in cell["worlds"]}
    assert by[first]["decision"] == "line" and by[first]["staged_stop"] is True
    assert by[second]["decision"] == "kept" and by[second]["staged_stop"] is False
    assert cell["carried"] == len(cands) and cell["kept"] == len(cands) - 1
    assert [x["world"] for x in cell["gates"]] == [e.id for e, _, _ in cands[1:cell["target_gates"] + 1]]
    first_reserve = next(e.id for e, _, _ in cands if e.status == "reserve")  # the dropped gate's place
    assert cell["promoted"] == [first_reserve] and doc["promoted"] == [first_reserve]
    assert "kept once" in cell["keep_share_denominator"]
    with pytest.raises(ValueError, match="dry run"):
        p.write_draft_v4(out / p.SELECTION_FILE, tmp_path / "w.json")
    p.write_draft_v4(out / p.SELECTION_FILE, tmp_path / "w.json", allow_dry_run=True)
    w4 = R.load_registry(tmp_path / "w.json")
    gates = {e.id for e in w4.entries if e.family == "ws_loaded" and e.status == "gate"}
    assert cands[0][0].id not in gates and gates == {x["world"] for x in cell["gates"]}
    assert all(e.region["selection"] == digest for e in w4.entries if e.region is not None)
    assert p.rejudge(out, workers=1, horizon=12, dry_run=True, splits=["development"], sizes=[12],
                     regimes=["calm"], run_job_fn=_stub(fill), log=lambda s: None) == 0  # resumes, same lock


def test_a_real_rejudging_refuses_filters_a_missing_commit_and_no_reference(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="filters"):
        p.rejudge(tmp_path / "a", workers=1, sizes=[12])
    with pytest.raises(ValueError, match="source-commit"):
        p.rejudge(tmp_path / "b", workers=1)
    with pytest.raises(ValueError, match="--reference"):
        p.rejudge(tmp_path / "c", workers=1, source_commit="a" * 40)


def test_draft_v4_refuses_a_v3_selection(tmp_path: Path) -> None:
    sel = tmp_path / p.SELECTION_FILE
    sel.write_text(json.dumps({"format": p.FORMAT, "pins": {"dry_run": False}, "cells": []}))
    (tmp_path / p.LOCK_FILE).write_text(json.dumps({"selection_sha256": p.sha256_bytes(sel.read_bytes())}))
    with pytest.raises(ValueError, match="not a v4 re-judging"):
        p.write_draft_v4(sel, tmp_path / "w.json")
