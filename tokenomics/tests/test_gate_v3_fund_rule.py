"""add-gate-v3 14.1 (ADR-0068) and 14.3 (R6, ADR-0069): a registry may record world rules, a fund mechanism and a
partial-delivery rule; registry v3 records `spend_cutoff` and `by_part` and the gate applies both to every job's
rebuilt configuration, reading both back from the played system. Registries v1 / v2 record neither and give
today's rows; the v3 roster draft's buy-ahead members play."""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

import pytest

from tokenomics.eval import gate_cli as g
from tokenomics.eval.contract import is_failure
from tokenomics.eval.registry import (
    V3_FUND_MECHANISM,
    V3_PARTIAL_DELIVERY,
    Registry,
    load_registry,
    registry_from_dict,
    with_fund_mechanism,
)
from tokenomics.eval.roster import V3_EXTRA_PRODUCING, content_hash, load_roster
from tokenomics.eval.routing_audit import config_digest

REPO = Path(__file__).resolve().parents[2]
DRAFTS = REPO / "openspec" / "changes" / "add-gate-v3" / "drafts"
PACKAGED = Path(g.__file__).resolve().parent / "registry"
EXP_0047 = REPO / "experiments" / "EXP-0047-registry-v2-calibration"
V2_WORLD = "dev-sparse_wide-12-calm-00"
V2_MEMBER = "entity_planner/proportional"


def _v3() -> Registry:
    return load_registry(DRAFTS / "worlds_v3_draft.json")


def _v3_calm_region_12() -> g.WorldEntry:
    return next(e for e in _v3().entries
                if e.size == 12 and e.regime == "calm" and e.family in g.REGION_FAMILIES)


@pytest.mark.parametrize("version", [1, 2])
def test_frozen_v1_v2_files_carry_no_mechanism_and_round_trip_byte_identical(version: int) -> None:
    path = PACKAGED / f"worlds_v{version}.json"
    text = path.read_text()
    reg = load_registry(path)
    assert reg.fund_mechanism is None and "fund_mechanism" not in text
    assert reg.partial_delivery is None and "partial_delivery" not in text
    assert all(e.fund_mechanism is None and e.partial_delivery is None for e in reg.entries)
    assert reg.to_json() == text


@pytest.mark.skipif(not (EXP_0047 / "episodes.csv").exists(), reason="EXP-0047 record absent")
def test_a_v2_world_row_equals_its_recorded_row(tmp_path: Path) -> None:
    """A dry-run report on one v2 world (horizon 100, a roster member as the baseline subject)
    gives the EXP-0047 rows byte for byte, with no fund column."""
    reg = load_registry()
    e = next(x for x in reg.entries if x.id == V2_WORLD)
    ep = e.episode_seeds[0]
    with (EXP_0047 / "episodes.csv").open() as f:
        recorded = {r["subject"]: r for r in csv.DictReader(f)
                    if r["world"] == V2_WORLD and r["episode"] == str(ep) and r["replicate"] == "0"}
    out = tmp_path / "rep"
    code = g.main(["--mode", "report", "--dry-run", "--subject", f"baseline:{V2_MEMBER}",
                   "--sizes", "12", "--regimes", "calm", "--max-worlds", "1",
                   "--episodes-per-world", "1", "--max-members", "1", "--horizon", "100",
                   "--workers", "1", "--out-dir", str(out)])
    assert code == 0
    with (out / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert g.FUND_COLUMN not in rows[0] and g.PARTIAL_COLUMN not in rows[0]
    by_subject = {r["subject"]: r for r in rows}
    member = next(m.id for m in load_roster().members)  # --max-members 1: the roster's first
    assert by_subject[member] == recorded[member]
    # candidate rows alone carry the schedule and trace (resilience input); the rest is the member's row
    cand = {**by_subject[g.CANDIDATE], "subject": V2_MEMBER, "shock_schedule": "", "fulfilled_trace": ""}
    assert cand == recorded[V2_MEMBER]


def test_v3_draft_records_spend_cutoff_and_the_region_hashes_carry_it() -> None:
    reg = _v3()
    assert reg.fund_mechanism == V3_FUND_MECHANISM == "spend_cutoff"
    assert json.loads((DRAFTS / "worlds_v3_draft.json").read_text())["fund_mechanism"] == "spend_cutoff"
    assert all(e.fund_mechanism == "spend_cutoff" for e in reg.entries)
    e = _v3_calm_region_12()
    assert e.config().fund_mechanism == "spend_cutoff"
    assert config_digest(e.config()) != config_digest(dataclasses.replace(e.config(), fund_mechanism=None))


def test_v3_draft_records_by_part_and_the_region_hashes_carry_both_rules() -> None:
    """14.3 (R6): the v3 worlds also carry partial delivery, recorded and hashed as the fund mechanism is."""
    reg = _v3()
    assert reg.partial_delivery == V3_PARTIAL_DELIVERY == "by_part"
    assert json.loads((DRAFTS / "worlds_v3_draft.json").read_text())["partial_delivery"] == "by_part"
    assert all(e.partial_delivery == "by_part" for e in reg.entries)
    e = _v3_calm_region_12()
    cfg = e.config()
    assert (cfg.fund_mechanism, cfg.partial_delivery) == ("spend_cutoff", "by_part")
    assert e.region["record"]["partial_delivery"] == "by_part"
    assert config_digest(cfg) == e.region["record"]["config_sha256"]
    assert config_digest(cfg) != config_digest(dataclasses.replace(cfg, partial_delivery=None))


def test_a_derived_registry_must_carry_its_sources_mechanism() -> None:
    reg = _v3()
    with pytest.raises(ValueError, match="fund mechanism"):
        Registry(name="worlds-v3-dry-run", seed_ranges=reg.seed_ranges, entries=reg.entries,
                 saturation_ceiling=reg.saturation_ceiling, shock_profiles=reg.shock_profiles)
    with pytest.raises(ValueError, match="partial-delivery rule"):
        Registry(name="worlds-v3-dry-run", seed_ranges=reg.seed_ranges, entries=reg.entries,
                 saturation_ceiling=reg.saturation_ceiling, shock_profiles=reg.shock_profiles,
                 fund_mechanism=reg.fund_mechanism)
    for key, value in (("fund_mechanism", "spend_everything"), ("partial_delivery", "inside_part")):
        bad = json.loads(reg.to_json())
        bad[key] = value
        with pytest.raises(ValueError):
            registry_from_dict(bad)


def test_a_v3_job_runs_under_spend_cutoff_read_at_reset() -> None:
    e = _v3_calm_region_12()
    roster = load_roster(DRAFTS / "roster_v3_draft.json")
    job = next(j for j in g.build_jobs([e], roster, None, episodes_per_world=1)
               if j["subject"] == "entity_planner/round_robin")
    assert job["fund_mechanism"] == "spend_cutoff" and job["partial_delivery"] == "by_part"
    g._worker_init(12, None, None)
    row = g.run_job(job)
    assert not is_failure(row) and row[g.FUND_COLUMN] == "spend_cutoff"
    assert row[g.PARTIAL_COLUMN] == "by_part"  # read back from the played system (the env applies it at reset)


def test_a_mechanism_not_in_force_is_a_contract_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    e = _v3_calm_region_12()
    roster = load_roster(DRAFTS / "roster_v3_draft.json")
    job = next(j for j in g.build_jobs([e], roster, None, episodes_per_world=1)
               if j["subject"] == "entity_planner/round_robin")
    monkeypatch.setattr(g, "with_world_rules", lambda cfg, fund, partial: cfg)
    g._worker_init(12, None, None)
    row = g.run_job(job)
    assert is_failure(row) and "spend_cutoff" in row["message"]
    assert row["check"] == g.FUND_COLUMN == "fund_mechanism" and row["error_type"] == "ContractViolation"


def test_a_delivery_rule_not_in_force_is_a_contract_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """14.3: a job whose world was rebuilt without its partial-delivery rule fails with check `partial_delivery`."""
    e = _v3_calm_region_12()
    roster = load_roster(DRAFTS / "roster_v3_draft.json")
    job = next(j for j in g.build_jobs([e], roster, None, episodes_per_world=1)
               if j["subject"] == "entity_planner/round_robin")
    monkeypatch.setattr(g, "with_world_rules", lambda cfg, fund, partial: with_fund_mechanism(cfg, fund))
    g._worker_init(12, None, None)
    row = g.run_job(job)
    assert is_failure(row) and row["check"] == g.PARTIAL_COLUMN == "partial_delivery"
    assert row["error_type"] == "ContractViolation" and "by_part" in row["message"]


def _v2_dry_report(out: Path) -> None:
    assert g.main(["--mode", "report", "--dry-run", "--subject", f"baseline:{V2_MEMBER}",
                   "--sizes", "12", "--regimes", "calm", "--max-worlds", "1",
                   "--episodes-per-world", "1", "--max-members", "1", "--horizon", "12",
                   "--workers", "1", "--out-dir", str(out)]) == 0


def _rewrite_rows(path: Path, rule: str, column: str = g.FUND_COLUMN) -> None:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*rows[0], *([column] if column not in rows[0] else [])],
                           lineterminator="\n")
        w.writeheader()
        w.writerows({**r, column: rule} for r in rows)


def test_recompute_is_invalid_when_a_row_is_not_under_the_pinned_rule(tmp_path: Path) -> None:
    """Review fix 3: `row_from_dict` drops the column, so recompute checks it on the raw rows. A
    v1 / v2 run pins no rule: a row carrying one is invalid; a run pinning a rule: a row without
    it is invalid. Both exit 2, never a verdict."""
    out = tmp_path / "rep"
    _v2_dry_report(out)
    spec = json.loads((out / "spec.json").read_text())
    assert g.FUND_COLUMN not in spec["pins"]
    assert g.recompute_details(out).ok
    pinned = tmp_path / "pinned"
    pinned.mkdir()
    for name in ("episodes.csv", "verdict.json", "resilience.csv"):
        if (out / name).exists():
            (pinned / name).write_bytes((out / name).read_bytes())
    spec["pins"][g.FUND_COLUMN] = "spend_cutoff"
    (pinned / "spec.json").write_text(json.dumps(spec))
    r = g.recompute_details(pinned)
    assert r.status == g.INVALID and r.fund_rule_rows == 2 and r.report is None
    assert g.main(["--mode", "recompute", "--out-dir", str(pinned)]) == g.CONTRACT_INVALID
    _rewrite_rows(out / "episodes.csv", "spend_cutoff")  # a rule on rows of an unpinned run
    r = g.recompute_details(out)
    assert r.status == g.INVALID and r.fund_rule_rows == 2
    _rewrite_rows(pinned / "episodes.csv", "spend_cutoff")
    assert g.recompute_details(pinned).fund_rule_rows == 0
    # 14.3: the partial-delivery rule is pinned and checked the same way
    spec["pins"][g.PARTIAL_COLUMN] = "by_part"
    (pinned / "spec.json").write_text(json.dumps(spec))
    assert g.recompute_details(pinned).fund_rule_rows == 2
    _rewrite_rows(pinned / "episodes.csv", "by_part", g.PARTIAL_COLUMN)
    assert g.recompute_details(pinned).fund_rule_rows == 0


def test_a_resume_refuses_rows_not_under_the_pinned_rule(tmp_path: Path) -> None:
    out = tmp_path / "rep"
    _v2_dry_report(out)
    _rewrite_rows(out / "episodes.csv", "spend_cutoff")
    with pytest.raises(ValueError, match="not under the pinned world rules"):
        _v2_dry_report(out)


def test_a_v3_region_record_rebuilds_under_its_rule() -> None:
    """Review fix 4: the record names the rule and `world_space.config_from_record` applies it, so
    every consumer of a region record rebuilds the world the gate plays."""
    from tokenomics.eval.world_space import config_from_record

    e = _v3_calm_region_12()
    rec = e.region["record"]
    assert rec["fund_mechanism"] == "spend_cutoff"
    cfg = config_from_record(rec)
    assert cfg.fund_mechanism == "spend_cutoff" and config_digest(cfg) == rec["config_sha256"]
    assert cfg == e.config()
    with pytest.raises(ValueError, match="rebuilt config sha256"):
        config_from_record({k: v for k, v in rec.items() if k != "fund_mechanism"})
    assert rec["partial_delivery"] == "by_part" and cfg.partial_delivery == "by_part"  # 14.3
    with pytest.raises(ValueError, match="rebuilt config sha256"):
        config_from_record({k: v for k, v in rec.items() if k != "partial_delivery"})
    reg = _v3()
    bad = json.loads(reg.to_json())
    target = next(d for d in bad["entries"] if d["id"] == e.id)
    del target["region"]["record"]["fund_mechanism"]
    bad.pop("content_hash")
    bad["content_hash"] = content_hash(bad)  # a consistent file, so the record check decides
    with pytest.raises(ValueError, match="world record names fund mechanism"):
        registry_from_dict(bad)


def test_buy_ahead_members_play_in_a_dry_run_v3_screen(tmp_path: Path) -> None:
    members = [f"{p}/round_robin" for p in V3_EXTRA_PRODUCING] + ["entity_planner/round_robin"]
    out = tmp_path / "screen"
    code = g.main(["--mode", "screen", "--dry-run", "--member-waves", "v3",
                   "--registry", str(DRAFTS / "worlds_v3_draft.json"),
                   "--roster", str(DRAFTS / "roster_v3_draft.json"), "--members", ",".join(members),
                   "--sizes", "12", "--max-worlds", "1", "--episodes-per-world", "1",
                   "--horizon", "12", "--shock-profile", "shocks-i-smoke", "--reserves", "none",
                   "--workers", "1", "--out-dir", str(out)])
    assert code in (0, g.HEADROOM_FAILED)  # a 12-cycle scope may fail headroom; never a contract failure
    assert not (out / g.FAILURES_FILE).exists() or not g.read_failures(out)
    with (out / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {r["subject"] for r in rows} >= {f"{p}/round_robin" for p in V3_EXTRA_PRODUCING}
    assert {r[g.FUND_COLUMN] for r in rows} == {"spend_cutoff"}
    assert {r[g.PARTIAL_COLUMN] for r in rows} == {"by_part"}  # 14.3: every screen row under both rules


# --- add-gate-v3 14.4 (design R8): consumer order counts in the gate rows ---


def test_a_v3_row_carries_the_four_order_counts() -> None:
    """Under by_part the env writes the cohort's order counts; the gate keeps them on every subject's row."""
    e = _v3_calm_region_12()
    roster = load_roster(DRAFTS / "roster_v3_draft.json")
    jobs = [j for j in g.build_jobs([e], roster, None, episodes_per_world=1)
            if j["subject"] in ("entity_planner/round_robin", "entity_planner/makeable_split")]
    g._worker_init(12, None, None)
    for job in jobs:
        row = g.run_job(job)
        assert not is_failure(row) and list(row)[-6:-2] == list(g.ORDER_COLUMNS)
        n = {c: int(row[c]) for c in g.ORDER_COLUMNS}
        assert n["orders_placed"] > 0 and n["orders_full"] + n["orders_partial"] <= n["orders_placed"]
        assert g.row_to_dict(g.row_from_dict(row)) == {k: v for k, v in row.items() if k not in g.RULE_COLUMNS}


def test_a_world_without_partial_delivery_writes_no_order_counts() -> None:
    """The env computes them under by_part only: a v2 job (no rule) and a v3 world played all-or-nothing give rows
    without the columns, which read back as None."""
    reg = load_registry()
    e = next(x for x in reg.entries if x.id == V2_WORLD)
    job = next(j for j in g.build_jobs([e], load_roster(), None, episodes_per_world=1))
    g._worker_init(12, None, None)
    row = g.run_job(job)
    assert not set(g.ORDER_COLUMNS) & set(row) and list(row) == list(g.CSV_COLUMNS)
    assert g.row_from_dict(row).orders_placed is None
    v3 = next(j for j in g.build_jobs([_v3_calm_region_12()], load_roster(DRAFTS / "roster_v3_draft.json"), None,
                                      episodes_per_world=1) if j["subject"] == "entity_planner/round_robin")
    v3.pop(g.PARTIAL_COLUMN)
    assert not set(g.ORDER_COLUMNS) & set(g.run_job(v3))


def test_order_counts_are_all_or_none_and_consistent() -> None:
    from tokenomics.eval.gate import EpisodeRow, rows_from_csv, rows_to_csv

    base = dict(world="w", size=12, regime="calm", episode=1, subject="m", replicate=0, units=3.0, dead=False,
                demand_digest="d", r_start=1.0, r_end=1.0, consumer_fill_rate={})
    r = EpisodeRow(**base, orders_placed=5, orders_full=3, orders_partial=2, partial_units=4)
    assert rows_from_csv(rows_to_csv([r])) == [r]
    with pytest.raises(ValueError, match="> placed"):
        EpisodeRow(**base, orders_placed=4, orders_full=3, orders_partial=2, partial_units=4)
    with pytest.raises(ValueError, match="must all be ints"):
        EpisodeRow(**base, orders_placed=5, orders_full=None, orders_partial=2, partial_units=4)
    plain = EpisodeRow(**base)
    assert rows_to_csv([plain]).splitlines()[0] == ",".join(g.CSV_COLUMNS)  # v1 / v2 header unchanged


def _count_rows(path: Path, edit: dict[int, dict[str, str]] | None = None) -> None:
    """Give every row order counts (as a by_part run writes them); `edit` changes a row's counts."""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    with path.open("w", newline="") as f:
        cols = [c for c in rows[0] if c not in g.ORDER_COLUMNS]
        w = csv.DictWriter(f, fieldnames=[*g.CSV_COLUMNS, *g.ORDER_COLUMNS, *(c for c in cols if c in g.RULE_COLUMNS)],
                           lineterminator="\n")
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({**r, "orders_placed": "10", "orders_full": "6", "orders_partial": "3", "partial_units": "7",
                        **(edit or {}).get(i, {})})


def test_recompute_catches_a_changed_order_count(tmp_path: Path) -> None:
    """The report carries the order totals per (size, regime, subject) when the rows have counts, so a changed
    count makes recompute MISMATCH; an inconsistent one refuses the rows."""
    out = tmp_path / "rep"
    _v2_dry_report(out)
    assert "orders" not in json.loads((out / "verdict.json").read_text())  # v1 / v2 verdicts unchanged
    _count_rows(out / "episodes.csv")
    r = g.recompute_details(out)
    assert r.status == "valid" and not r.ok  # the recorded verdict has no order totals
    (out / "verdict.json").write_text(r.report.to_json())
    assert g.recompute_details(out).ok and json.loads(r.report.to_json())["orders"][0]["orders_full"] == 6
    _count_rows(out / "episodes.csv", {0: {"orders_full": "5"}})
    assert not g.recompute_details(out).ok
    _count_rows(out / "episodes.csv", {0: {"orders_full": "9"}})  # 9 + 3 > 10
    with pytest.raises(ValueError, match="> placed"):
        g.recompute_details(out)


def test_the_pilot_roster_screens_the_v3_draft_in_one_wave_as_a_dry_run_only(tmp_path: Path) -> None:
    """D3 step 0 (task 6.1): the pilot roster plays one wave on the v3 draft in a dry run; a real screen with it is
    refused, and any other roster on v3 still needs --member-waves v3. Rows carry the rules and the order counts."""
    from tokenomics.eval.roster import build_pilot_roster_v3, build_roster_v3

    reg, pilot = _v3(), build_pilot_roster_v3()
    rows: list[dict] = []

    def run(job: dict) -> dict:
        row = g.run_job(job)
        rows.append(row)
        return row

    g._worker_init(4, None, None)
    out, status = g.run_screen(out_dir=tmp_path / "p", horizon=4, workers=1, registry=reg, roster=pilot,
                               dry_run=True, reserves="none", sizes=[12], families=["ws_loaded"], max_worlds=1,
                               episodes_per_world=1, run_job_fn=run, log=lambda s: None)
    assert status in (0, 3) and len(rows) == 29 and (tmp_path / "p" / "headroom.csv").exists()
    assert (tmp_path / "p" / "contract_failures.csv").read_text().count("\n") == 1  # header only
    assert all(r[g.PARTIAL_COLUMN] == "by_part" and r["orders_placed"] != "" for r in rows)
    with pytest.raises(ValueError, match="pilot roster: a dry run only"):
        g.run_screen(out_dir=tmp_path / "q", horizon=100, workers=1, registry=reg, roster=pilot, dry_run=False,
                     source_commit="0" * 40, log=lambda s: None)
    with pytest.raises(ValueError, match="needs --member-waves v3"):
        g.run_screen(out_dir=tmp_path / "r", horizon=4, workers=1, registry=reg, roster=build_roster_v3(),
                     dry_run=True, reserves="none", log=lambda s: None)
