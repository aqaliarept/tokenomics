"""The gate subject `rebuilt` (add-gate-v4 D6, task 1.5; `eval/gate_rebuilt.py`): `s6` plays through the gate's job
runner as the rebuild played it (equal to `rb_dagger_level_amend.play_labelled` on a V-12 world-episode), a dry report
with it records every 12-producer play and its dataset verifies, a checkpoint pair that does not hash to the pins is a
run-level contract failure and nothing plays, and the `portable` and baseline subjects are unchanged."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("duckdb")

from tokenomics.eval import gate_cli as g  # noqa: E402
from tokenomics.eval import gate_events as ge  # noqa: E402
from tokenomics.eval import gate_rebuilt as grb  # noqa: E402
from tokenomics.eval import registry as R  # noqa: E402
from tokenomics.eval.contract import ContractRunError  # noqa: E402
from tokenomics.eval.events import store  # noqa: E402
from tokenomics.eval.roster import Roster, RosterMember, load_roster  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
# one literal per input path (the suite selector ships their LFS content to a worker)
S6_MODELS = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt"
S6_HEAD = REPO / "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt"
V4_DRAFT = REPO / "experiments/EXP-0180-gate-v4-rejudge/artifacts/worlds_v4_draft.json"
RESILIENCE_ONLY = ("fulfilled_trace", "shock_schedule")
ONE = Roster(name="t-roster", replicates=1, members=(
    RosterMember("entity_planner_buyahead_k5_rf5_ex", "makeable_split", "joint_stack", False),))


def _lfs(p: Path) -> bool:
    return p.read_bytes()[:40].startswith(b"version https://git-lfs")


@pytest.fixture(scope="module", autouse=True)
def _content() -> None:
    for p in (S6_MODELS, S6_HEAD, V4_DRAFT):
        if _lfs(p):
            pytest.skip(f"{p.name} is an LFS pointer here")


def _v12_entry(horizon_job: dict) -> R.WorldEntry:
    """A rebuild V-12 world under the v4 rule values (the rules its validation plays ran under)."""
    e = replace(R.WorldEntry.from_dict(horizon_job["entry"]), episode_seeds=(int(horizon_job["episode"]),))
    return replace(e, fund_mechanism="spend_receipts", partial_delivery="by_part", fund_use="asked",
                   replenish_bound="headroom", accept_slots=(64, 48, 48))


def test_the_subject_plays_as_the_rebuild_played(tmp_path: Path) -> None:
    from tokenomics.train import rb_dagger_42d as R42
    from tokenomics.train import rb_dagger_level as L

    job = dict(L.v12_jobs()[0]) | {"horizon": 12}
    (cand,) = [j for j in g.build_jobs([_v12_entry(job)], ONE, grb.SUBJECT) if j["subject"] == g.CANDIDATE]
    assert (cand["producing"], cand["ordering"]) == (grb.SUBJECT, grb.SUBJECT)
    g._init_worker(12, None, None, (str(S6_MODELS), str(S6_HEAD)))
    row = g.run_job(cand)
    assert "check" not in row, row
    ref = R42.play6((job, str(S6_MODELS), str(S6_HEAD), str(tmp_path), "t"))
    gr_ = ref["gate_row"]
    # every column both rows hold but `subject` (the arm's name there) and the candidate-only resilience inputs, which
    # an arm's row leaves empty
    shared = [k for k in gr_ if k in row and k != "subject" and not (k in RESILIENCE_ONLY and gr_[k] == "")]
    assert len(shared) >= 25
    assert {k: str(row[k]) for k in shared} == {k: str(gr_[k]) for k in shared}
    # the gate job's configuration is the rebuild's (the v4 rule values applied the same way)
    from tokenomics.eval.routing_audit import config_digest

    assert config_digest(g._W["configs"][(cand["world"], False)]) == config_digest(L.env_for(job).config)


def test_the_subject_reads_the_v4_values_back_at_42() -> None:
    reg = R.load_registry(V4_DRAFT)
    e = next(x for x in reg.entries if x.size == 42 and x.family == "ws_loaded" and x.status == "gate")
    (cand,) = [j for j in g.build_jobs([replace(e, episode_seeds=e.episode_seeds[:1])], ONE, grb.SUBJECT)
               if j["subject"] == g.CANDIDATE]
    g._init_worker(2, None, None, (str(S6_MODELS), str(S6_HEAD)))
    row = g.run_job(cand)
    assert "check" not in row, row
    assert {c: row[c] for c in ("accept_slots", "fund_use", "replenish_bound", "fund_mechanism", "partial_delivery")} == {
        "accept_slots": "1024/128/96", "fund_use": "asked", "replenish_bound": "headroom",
        "fund_mechanism": "spend_receipts", "partial_delivery": "by_part"}


def test_a_dry_report_records_every_12_producer_play(tmp_path: Path) -> None:
    reg = R.load_registry(V4_DRAFT)
    roster = load_roster(R.REGISTRY_V3.parent / "roster_v3.json")
    roster = replace(roster, members=roster.members[:1])  # the CLI's --max-members 1
    params_path = R.REGISTRY_V3.parent / "side_effect_params_v3.json"
    out = tmp_path / "rep"
    report, counts = g.run_report(
        out_dir=out, subject=grb.SUBJECT, split="development", horizon=6, workers=1, registry=reg, roster=roster,
        params=g.load_side_effect_params(params_path), params_payload=json.loads(params_path.read_text()),
        rebuilt_models=str(S6_MODELS), rebuilt_head=str(S6_HEAD), record_events=True, sizes=[12],
        families=["ws_loaded"], max_worlds=1, episodes_per_world=1, dry_run=True, log=lambda s: None)
    assert report is not None and counts["jobs"] >= 2
    rows = g.read_rows(out / "episodes.csv")
    assert any(r.subject == g.CANDIDATE for r in rows)
    con = store.connect()
    assert ge.verify(out, con) == []
    assert ge.missing_episodes(out, con, g._row_keys(rows), out.name, [12]) == []
    spec = json.loads((out / "spec.json").read_text())
    assert spec["pins"]["events"] == {"dataset": out.name, "sizes": [12]}
    assert set(spec["pins"]["checkpoints"]) == set(grb.CHECKPOINT_KEYS)


def test_a_pair_off_its_pins_is_a_contract_failure_and_nothing_plays(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    reg = R.load_registry(V4_DRAFT)
    roster = load_roster(R.REGISTRY_V3.parent / "roster_v3.json")
    roster = replace(roster, members=roster.members[:1])  # the CLI's --max-members 1
    params_path = R.REGISTRY_V3.parent / "side_effect_params_v3.json"
    monkeypatch.setattr(g, "run_job", lambda job: pytest.fail("a job played"))
    out = tmp_path / "rep"
    with pytest.raises(ContractRunError):
        g.run_report(out_dir=out, subject=grb.SUBJECT, split="development", horizon=6, workers=1, registry=reg,
                     roster=roster, params=g.load_side_effect_params(params_path),
                     params_payload=json.loads(params_path.read_text()), rebuilt_models=str(S6_HEAD),
                     rebuilt_head=str(S6_HEAD), sizes=[12], max_worlds=1, episodes_per_world=1,
                     dry_run=True, run_job_fn=lambda job: pytest.fail("a job played"), log=lambda s: None)
    failures = (out / g.FAILURES_FILE).read_text()
    assert "rebuilt_models" in failures and "not the pinned" in failures
    assert grb.checkpoint_problems({}, {"rebuilt_models": grb.MODELS_SHA256, "rebuilt_head": "0" * 64}) == [
        f"rebuilt_head: sha256 000000000000 is not the pinned {grb.HEAD_SHA256[:12]}"]


def test_a_missing_pair_is_refused_before_anything() -> None:
    with pytest.raises(ValueError, match="--rebuilt-models and --rebuilt-head"):
        grb.pair_paths(None, str(S6_HEAD))


def test_portable_and_baseline_subjects_are_unchanged() -> None:
    reg = R.load_registry(R.REGISTRY_V3)
    e = reg.entries[0]
    assert g.parse_subject("portable") is None and g.parse_subject(grb.SUBJECT) is None
    (p,) = [j for j in g.build_jobs([replace(e, episode_seeds=e.episode_seeds[:1])], ONE, "portable")
            if j["subject"] == g.CANDIDATE]
    assert (p["producing"], p["ordering"]) == ("portable", "portable")
    (b,) = [j for j in g.build_jobs([replace(e, episode_seeds=e.episode_seeds[:1])], ONE,
                                    "baseline:entity_planner/even_split") if j["subject"] == g.CANDIDATE]
    assert (b["producing"], b["ordering"]) == ("entity_planner", "even_split")
