"""Versioned screen outputs and version pairing (add-shocks-i-drift task 5.5, design D8 + D10
"Versioned screen outputs"; gate-harness "Mixed versions refused").

A screen takes its output tag from the input registry's name. From v2 on, the frozen registry,
roster and side-effect parameters all record `screened_on` = the hash of the registry draft the
screen read, and a real report admits a v2+ set only when the three agree. The screens here are
injected-row dry runs: a stub returns synthetic roster rows, no episode is played."""

from __future__ import annotations

import dataclasses
import functools
import json
from pathlib import Path

import pytest

from tokenomics.eval.gate import (
    PARAMS_V1,
    EpisodeRow,
    SideEffectParams,
    load_side_effect_params,
    params_from_dict,
)
from tokenomics.eval.gate_cli import (
    Job,
    row_to_dict,
    run_report,
    run_screen,
    screen_outcome,
    version_set_problem,
)
from tokenomics.eval.registry import (
    DEVELOPMENT,
    REGISTRY_V1,
    REGISTRY_V2,
    Registry,
    build_worlds_v2,
    load_registry,
    registry_from_dict,
)
from tokenomics.eval.roster import (
    ROSTER_V1,
    ROSTER_V2,
    Roster,
    build_roster_v1,
    build_roster_v2,
    content_hash,
    freeze_roster,
    load_roster,
    name_version_tag,
    roster_from_dict,
)

# The registry v2 draft (task 5.1) the screen reads; its hash is every v2 file's `screened_on`.
# Since task 10.1 the packaged worlds_v2.json / roster_v2.json are EXP-0047's frozen screen of the
# drafts, so the drafts are regenerated here from their builders.
DRAFT_V2 = "3032147f1f17233703f486c66e4c56e006c026399364dd1cbaead5b46bcfceb5"
NAMES = ("worlds_v2.json", "roster_v2.json", "side_effect_params_v2.json")
SUBJECT = "baseline:entity_planner/blend_0.5"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


@functools.cache
def _draft_registry() -> Registry:
    return build_worlds_v2()


@functools.cache
def _draft_roster() -> Roster:
    return build_roster_v2()


def _stub(roster: Roster):  # -> Callable[[Job], dict[str, str]]
    """Synthetic roster rows: member k (by sorted id) delivers 100 - k units at fill 0.5."""
    ids = sorted(roster.member_ids)

    def stub(job: Job) -> dict[str, str]:
        k = ids.index(job["subject"])
        return row_to_dict(EpisodeRow(
            world=job["world"], size=job["size"], regime=job["regime"], episode=job["episode"],
            subject=job["subject"], replicate=job["replicate"], units=100.0 - k, dead=False,
            demand_digest=f"d{job['episode']}", r_start=1.0, r_end=0.9 - k / 100,
            consumer_fill_rate={"c0": 0.8 - k / 100}, ordered_units=100, fulfilled_units=50))

    return stub


def _v2_screen(registry: Registry, out: Path) -> Path:
    roster = _draft_roster()
    _, status = run_screen(out_dir=out, horizon=12, workers=1, registry=registry, roster=roster,
                           episodes_per_world=1, dry_run=True, run_job_fn=_stub(roster),
                           log=lambda s: None)
    assert status == 0
    return out / "frozen"


@pytest.fixture(scope="module")
def v2_screen(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One injected-row v2 screen of the packaged registry v2 / roster v2 drafts."""
    return _v2_screen(_draft_registry(), tmp_path_factory.mktemp("v2") / "screen")


@pytest.fixture(scope="module")
def other_screen(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A second v2 screen of a different draft: same worlds, another saturation ceiling, hence
    another draft hash (`screened_on`)."""
    draft = dataclasses.replace(_draft_registry(), saturation_ceiling=0.94)
    assert draft.version != DRAFT_V2
    return _v2_screen(draft, tmp_path_factory.mktemp("v2b") / "screen")


def _frozen_set(frozen: Path) -> tuple[Registry, Roster, SideEffectParams]:
    return (load_registry(frozen / NAMES[0]), load_roster(frozen / NAMES[1]),
            load_side_effect_params(frozen / NAMES[2]))


# --- the v2 screen writes tagged files that record screened_on ---


def test_drafts_record_no_screened_on() -> None:
    for draft in (_draft_registry(), _draft_roster()):
        assert "screened_on" not in json.loads(draft.to_json()), draft.name
    assert _draft_registry().version == DRAFT_V2
    assert _draft_registry().screened_on is None
    assert _draft_roster().screened_on is None
    # the packaged v2 files are a screen of exactly this draft (task 10.1)
    assert load_registry(REGISTRY_V2).screened_on == load_roster(ROSTER_V2).screened_on == DRAFT_V2


def test_v2_screen_writes_v2_files_with_screened_on(v2_screen: Path) -> None:
    assert sorted(p.name for p in v2_screen.iterdir()) == sorted(NAMES)
    raw = [json.loads((v2_screen / n).read_text()) for n in NAMES]
    assert [d["name"] for d in raw] == ["worlds-v2-dry-run", "roster-v2", "side-effect-params-v2"]
    assert [d["screened_on"] for d in raw] == [DRAFT_V2] * 3
    reg, roster, params = _frozen_set(v2_screen)
    assert (reg.version_tag, roster.version_tag, name_version_tag(params.name)) == (2, 2, 2)
    assert reg.screened_on == roster.screened_on == params.screened_on == DRAFT_V2
    assert reg.screening is not None and roster.frozen
    # the frozen registry's own hash is not the draft's: screening wrote its record into it
    assert reg.version != DRAFT_V2
    spec = json.loads((v2_screen.parent / "spec.json").read_text())
    assert spec["frozen"] == {NAMES[0]: reg.version, NAMES[1]: roster.version,
                              NAMES[2]: params.version}
    assert spec["screened_on"] == DRAFT_V2
    # the parameters' evidence names exactly the frozen files written next to them
    evidence = raw[2]["evidence"]
    assert (evidence["registry_version"], evidence["roster_version"]) == (reg.version,
                                                                          roster.version)


def test_v2_screen_names_an_untagged_roster_roster_v2(tmp_path: Path) -> None:
    """The frozen roster of a v2 screen is named `roster-v2` whatever the input roster's name (a
    dry run may screen an ad-hoc roster), so it can carry `screened_on`."""
    roster = Roster(name="t", replicates=1, members=_draft_roster().members[:2])
    out = tmp_path / "s"
    _, status = run_screen(out_dir=out, horizon=12, workers=1, registry=_draft_registry(),
                           roster=roster, episodes_per_world=1, dry_run=True,
                           run_job_fn=_stub(roster), log=lambda s: None)
    assert status == 0
    frozen = load_roster(out / "frozen" / NAMES[1])
    assert (frozen.name, frozen.screened_on, frozen.member_ids) == (
        "roster-v2", DRAFT_V2, roster.member_ids)


def test_screen_outcome_records_screened_on_exactly_from_v2() -> None:
    with pytest.raises(ValueError, match="screened_on is recorded from tag v2 on"):
        screen_outcome(_draft_registry(), _draft_roster(), [], q=0.05,
                       prune=False, tag=2)
    with pytest.raises(ValueError, match="screened_on is recorded from tag v2 on"):
        screen_outcome(load_registry(REGISTRY_V1), load_roster(ROSTER_V1), [], q=0.05, prune=False,
                       screened_on=DRAFT_V2)


def test_real_v2_screen_refuses_a_v1_roster(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="registry 'worlds-v2' is v2 but roster 'roster-v1' is v1"):
        run_screen(out_dir=tmp_path / "s", horizon=12, workers=1,
                   registry=_draft_registry(), roster=build_roster_v1(),
                   source_commit=COMMIT, run_job_fn=_stub(build_roster_v1()), log=lambda s: None)
    assert not (tmp_path / "s").exists()


# --- admission: a real report pairs only one screen's files ---


class Admitted(BaseException):
    """Raised by the first job of a real report: everything that can refuse already passed."""


def _first_job(job: Job) -> dict[str, str]:
    raise Admitted(job["world"])


def _real_report(out: Path, registry: Registry, roster: Roster, params_path: Path) -> None:
    run_report(out_dir=out, subject=SUBJECT, split=DEVELOPMENT, horizon=12, workers=1,
               registry=registry, roster=roster, params=load_side_effect_params(params_path),
               params_payload=json.loads(params_path.read_text()), source_commit=COMMIT,
               run_job_fn=_first_job, log=lambda s: None)


def test_real_report_admits_the_set_one_v2_screen_wrote(v2_screen: Path, tmp_path: Path) -> None:
    reg, roster, params = _frozen_set(v2_screen)
    assert version_set_problem(reg, roster, params) is None
    assert reg.admission_problems(DEVELOPMENT) == []
    with pytest.raises(Admitted):
        _real_report(tmp_path / "r", reg, roster, v2_screen / NAMES[2])


def test_v1_set_still_pairs() -> None:
    assert version_set_problem(load_registry(REGISTRY_V1), load_roster(ROSTER_V1),
                               load_side_effect_params(PARAMS_V1)) is None


@pytest.mark.parametrize("swap,named", [
    ("roster-v1", "roster 'roster-v1'"),
    ("params-v1", "parameters 'side-effect-params-v1'"),
    ("other-roster", "roster 'roster-v2'"),
    ("other-params", "parameters 'side-effect-params-v2'"),
])
def test_mixed_versions_refused(v2_screen: Path, other_screen: Path, tmp_path: Path, swap: str,
                                named: str) -> None:
    # Scenario "Mixed versions refused": registry v2 with roster v1, with parameters v1, and with
    # a roster (or parameters) v2 from a second screen of a different draft.
    reg, roster = load_registry(v2_screen / NAMES[0]), load_roster(v2_screen / NAMES[1])
    params_path = v2_screen / NAMES[2]
    if swap == "roster-v1":
        roster = load_roster(ROSTER_V1)
    elif swap == "params-v1":
        params_path = PARAMS_V1
    elif swap == "other-roster":
        roster = load_roster(other_screen / NAMES[1])
    else:
        params_path = other_screen / NAMES[2]
    problem = version_set_problem(reg, roster, load_side_effect_params(params_path))
    assert problem is not None and problem.startswith("mixed versions: " + named)
    with pytest.raises(ValueError, match="mixed versions: " + named):
        _real_report(tmp_path / "r", reg, roster, params_path)
    assert not (tmp_path / "r").exists()  # refused before any file is touched


def test_v1_registry_refuses_a_v2_roster(v2_screen: Path) -> None:
    problem = version_set_problem(load_registry(REGISTRY_V1), load_roster(v2_screen / NAMES[1]),
                                  load_side_effect_params(PARAMS_V1))
    assert problem is not None and "roster 'roster-v2'" in problem


def test_v2_registry_without_screened_on_refused_at_admission(v2_screen: Path) -> None:
    reg, roster, params = _frozen_set(v2_screen)
    bare = dataclasses.replace(reg, screened_on=None)  # in memory: the parser would refuse it
    problem = version_set_problem(bare, roster, params)
    assert problem is not None and "records no screened_on" in problem


def test_dry_run_report_skips_the_pairing_check(v2_screen: Path, tmp_path: Path) -> None:
    """Pairing gates real reports only; a smoke run may mix versions (marked not an acceptance
    read), exactly as it may use an unfrozen roster."""
    reg = load_registry(v2_screen / NAMES[0])
    with pytest.raises(Admitted):
        run_report(out_dir=tmp_path / "d", subject=SUBJECT, split=DEVELOPMENT, horizon=12,
                   workers=1, registry=reg, roster=load_roster(ROSTER_V1),
                   params=load_side_effect_params(PARAMS_V1),
                   params_payload=json.loads(PARAMS_V1.read_text()), dry_run=True,
                   max_worlds=1, episodes_per_world=1,
                   run_job_fn=_first_job, log=lambda s: None)


# --- parsers: screened_on optional on v1 files and drafts, required on frozen v2+ files ---


def _rehashed(d: dict) -> dict:
    d = {k: v for k, v in d.items() if k != "content_hash"}
    return d | {"content_hash": content_hash(d)}


@pytest.mark.parametrize("name,parse", [
    (NAMES[0], registry_from_dict), (NAMES[1], roster_from_dict), (NAMES[2], params_from_dict),
])
def test_frozen_v2_file_without_screened_on_refused(v2_screen: Path, name: str,
                                                    parse: object) -> None:
    d = json.loads((v2_screen / name).read_text())
    del d["screened_on"]
    with pytest.raises(ValueError, match="hash|screened_on"):
        parse(d)  # type: ignore[operator]  # removed without a new hash: edited
    with pytest.raises(ValueError, match="screened_on"):
        parse(_rehashed(d))  # type: ignore[operator]  # re-hashed: still no pairing key


def test_screened_on_only_where_a_v2_screen_writes_it(v2_screen: Path) -> None:
    reg, roster, _ = _frozen_set(v2_screen)
    with pytest.raises(ValueError, match="only on a screened v2\\+ registry"):
        dataclasses.replace(_draft_registry(), screened_on=DRAFT_V2)  # unscreened draft
    with pytest.raises(ValueError, match="only on a screened v2\\+ registry"):
        dataclasses.replace(reg, name="worlds-v1", screened_on=DRAFT_V2)
    with pytest.raises(ValueError, match="only on a frozen v2\\+ roster"):
        dataclasses.replace(_draft_roster(), screened_on=DRAFT_V2)  # unfrozen draft
    with pytest.raises(ValueError, match="only on a frozen v2\\+ roster"):
        dataclasses.replace(freeze_roster(build_roster_v1()), screened_on=DRAFT_V2)
    with pytest.raises(ValueError, match="fields"):  # v1 parameters never carry it
        params_from_dict(_rehashed(json.loads(PARAMS_V1.read_text())
                                   | {"screened_on": DRAFT_V2}))
    assert roster.screened_on == DRAFT_V2  # the frozen v2 roster does


def test_name_version_tag() -> None:
    assert [name_version_tag(n) for n in (
        "worlds-v1", "worlds-v2", "worlds-v2-dry-run", "roster-v2", "side-effect-params-v12",
        "fixture", "fixture-v2", "t", "worlds-v2x")] == [1, 2, 2, 2, 12, 1, 2, 1, 1]


# --- review concern 186: screened_on values, not only keys ---


def test_v2_params_with_null_screened_on_refused() -> None:
    """The repro: v1 parameters renamed v2 with a null screened_on and re-hashed used to load and
    pair with the v1 registry and roster."""
    d = json.loads(PARAMS_V1.read_text()) | {"name": "side-effect-params-v2",
                                                   "screened_on": None}
    with pytest.raises(ValueError, match="screened_on is recorded exactly from v2 on"):
        params_from_dict(_rehashed(d))
    with pytest.raises(ValueError, match="screened_on is recorded exactly from v2 on"):
        SideEffectParams(x=0.5, y=0.5, version="v", name="side-effect-params-v2")
    with pytest.raises(ValueError, match="screened_on is recorded exactly from v2 on"):
        SideEffectParams(x=0.5, y=0.5, version="v", name="side-effect-params-v1",
                         screened_on=DRAFT_V2)


@pytest.mark.parametrize("bad", [None, "", "x" * 64, DRAFT_V2.upper(), DRAFT_V2[:-1], 7])
@pytest.mark.parametrize("name,parse", [
    (NAMES[0], registry_from_dict), (NAMES[1], roster_from_dict), (NAMES[2], params_from_dict),
])
def test_malformed_screened_on_refused(v2_screen: Path, name: str, parse: object,
                                       bad: object) -> None:
    d = _rehashed(json.loads((v2_screen / name).read_text()) | {"screened_on": bad})
    # an explicit null is also not canonical for registry/roster (their payload omits None)
    with pytest.raises(ValueError, match="screened_on|not in canonical form"):
        parse(d)  # type: ignore[operator]


def test_in_memory_v2_files_without_screened_on_refused_at_admission(v2_screen: Path) -> None:
    reg, roster, params = _frozen_set(v2_screen)
    problem = version_set_problem(reg, dataclasses.replace(roster, screened_on=None), params)
    assert problem is not None and "roster 'roster-v2'" in problem and "no screened_on" in problem
    # a v1 set with a v2+ roster that lost its key is refused too, not paired as "all None"
    problem = version_set_problem(load_registry(REGISTRY_V1),
                                  dataclasses.replace(roster, screened_on=None),
                                  load_side_effect_params(PARAMS_V1))
    assert problem is not None and "roster 'roster-v2'" in problem


# --- review concern 187: a smoke/probe roster derived from a frozen v2 roster ---


@pytest.mark.parametrize("argv", [
    ["--mode", "report", "--dry-run", "--max-members", "1"],
    ["--mode", "report", "--dry-run", "--replicates", "1"],
    ["--mode", "probe", "--scales", "1.0", "--members", "always_both/blend_0.5"],
], ids=["report-max-members", "report-replicates", "probe-members"])
def test_cli_derives_a_smoke_roster_from_a_frozen_v2_roster(
        v2_screen: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    """`--max-members` / `--replicates` / `--members` derive an unfrozen roster from the loaded
    one; from a frozen v2 roster it must drop `screened_on` (an unfrozen roster carries none)
    and reach the driver."""
    import tokenomics.eval.gate_cli as cli

    frozen = load_roster(v2_screen / NAMES[1])
    assert frozen.frozen and frozen.screened_on == DRAFT_V2
    seen: list[Roster] = []
    monkeypatch.setattr(cli, "_run_mode", lambda args, roster, commit, probe: seen.append(roster)
                        or 0)
    assert cli.main([*argv, "--roster", str(v2_screen / NAMES[1]),
                     "--out-dir", str(tmp_path / "o")]) == 0
    (derived,) = seen
    assert not derived.frozen and derived.screened_on is None and derived.pruning is None
    assert derived.name in ("roster-v2-dry-run", "roster-v2-probe")
    assert set(derived.member_ids) <= set(frozen.member_ids)


# --- per-family side-effect parameters (add-gate-v3 task 2.3, design D4, D6) ---

EXPERIMENTS = Path(__file__).resolve().parents[2] / "experiments"
EXP_0045 = EXPERIMENTS / "EXP-0045-champion-dev-report-12-42"
EXP_0047 = EXPERIMENTS / "EXP-0047-registry-v2-calibration"


@functools.cache
def _draft_v3() -> Registry:
    from tokenomics.eval.registry import build_worlds_v3

    return build_worlds_v3()


def _family_payload(x: float, y: float, run_down_distinct: int = 30,
                    fill_distinct: int = 40) -> dict:
    return {"x": x, "y": y, "evidence": {
        "episodes": 64, "run_down_values": 64, "fill_values": 300, "rows_digest": "r" * 64,
        "bests_digest": "b" * 64, "run_down_distinct": run_down_distinct,
        "fill_distinct": fill_distinct, "x_is_minimum": False, "y_is_minimum": False,
        "small_sample": min(run_down_distinct, fill_distinct) < 20}}


def _v3_params_text(families: dict, screened_on: str | None = None) -> str:
    from tokenomics.eval.gate import side_effect_params_json_v3

    return side_effect_params_json_v3(
        families, 0.05, name="side-effect-params-v3", rule="D4 per family", method="nearest-rank",
        evidence={"roster_version": "r" * 64}, screened_on=screened_on or _draft_v3().version)


V3_FAMILIES = {"sparse_wide": _family_payload(0.7457, 0.758),
               "ws_loaded": _family_payload(0.45, 0.08, 24, 18),
               "ws_wide": _family_payload(0.35, 0.05)}


def test_v3_params_file_round_trips_per_family() -> None:
    p = params_from_dict(json.loads(_v3_params_text(V3_FAMILIES)))
    assert p.per_family and p.x is None and p.y is None
    assert p.values_for("ws_wide") == (0.35, 0.05)
    assert p.values_for("sparse_wide") == (0.7457, 0.758)
    assert json.loads(_v3_params_text(V3_FAMILIES))["families"]["ws_loaded"]["evidence"][
        "small_sample"] is True


@pytest.mark.parametrize("edit, match", [
    (lambda d: d["families"]["ws_wide"]["evidence"].update(small_sample=True), "small_sample"),
    (lambda d: d["families"]["ws_wide"]["evidence"].pop("fill_distinct"), "evidence fields"),
    (lambda d: d["families"]["ws_wide"].pop("y"), "family ws_wide fields"),
    (lambda d: d.update(x=0.5, y=0.5), "fields"),
    (lambda d: d.update(families={}), "non-empty"),
])
def test_malformed_v3_params_file_refused(edit: object, match: str) -> None:
    d = json.loads(_v3_params_text(V3_FAMILIES))
    d.pop("content_hash")
    edit(d)  # type: ignore[operator]
    d["content_hash"] = content_hash(d)
    with pytest.raises(ValueError, match=match):
        params_from_dict(d)


def test_v3_params_missing_a_registry_family_refused(tmp_path: Path) -> None:
    """A v3 file without ws_wide cannot check registry v3: refused before any file is touched,
    also in a dry run. A family whose every entry is excluded is not required."""
    from tokenomics.eval.gate_cli import params_family_problem

    reg = _draft_v3()
    fams = {k: v for k, v in V3_FAMILIES.items() if k != "ws_wide"}
    text = _v3_params_text(fams)
    params = params_from_dict(json.loads(text))
    problem = params_family_problem(reg, params)
    assert problem is not None and "['ws_wide']" in problem
    assert params_family_problem(reg, params_from_dict(json.loads(_v3_params_text(
        V3_FAMILIES)))) is None
    assert params_family_problem(reg, load_side_effect_params(PARAMS_V1)) is None
    with pytest.raises(ValueError, match=r"no X / Y for families \['ws_wide'\]"):
        run_report(out_dir=tmp_path / "d", subject=SUBJECT, split=DEVELOPMENT, horizon=12,
                   workers=1, registry=reg, roster=load_roster(ROSTER_V1), params=params,
                   params_payload=json.loads(text), dry_run=True, max_worlds=1,
                   episodes_per_world=1, run_job_fn=_first_job, log=lambda s: None)
    assert not (tmp_path / "d").exists()
    from tokenomics.eval.gate import Headroom
    from tokenomics.eval.registry import (EXCLUDED, ScreeningRecord, record_exclusions,
                                          record_headroom)

    screened = dataclasses.replace(reg, screened_on=reg.version, screening=ScreeningRecord(
        roster_version="r" * 64, baseline_means=(), replacements=()))
    heads = [Headroom(f, z, 4, 0.96 if f == "ws_wide" else 0.5, 0.95, f != "ws_wide")
             for f, z in (("sparse_wide", 12), ("sparse_wide", 42), ("ws_loaded", 12),
                          ("ws_wide", 42))]
    excluded = record_exclusions(record_headroom(screened, heads))
    assert all(e.status == EXCLUDED for e in excluded.entries if e.family == "ws_wide")
    assert params_family_problem(excluded, params) is None


def _family_stub(roster: Roster):  # -> Callable[[Job], dict[str, str]]
    """Member k delivers 100 - k units; the candidate 120 units with consumer c1 at fill 0.1,
    below sparse_wide's Y and above ws_wide's / ws_loaded's."""
    ids = sorted(roster.member_ids)

    def stub(job: Job) -> dict[str, str]:
        cand = job["subject"] == "candidate"
        k = 0 if cand else ids.index(job["subject"])
        row = row_to_dict(EpisodeRow(
            world=job["world"], size=job["size"], regime=job["regime"], episode=job["episode"],
            subject=job["subject"], replicate=job["replicate"],
            units=120.0 if cand else 100.0 - k, dead=False, demand_digest=f"d{job['episode']}",
            r_start=1.0, r_end=0.9, consumer_fill_rate={"c0": 0.9, "c1": 0.1 if cand else 0.8},
            ordered_units=100, fulfilled_units=50,
            # as `gate_cli._run_job` under partial delivery (task 14.4): the candidate delivers 9 of 10 orders in
            # full, every member all 10
            **({"orders_placed": 10, "orders_full": 9 if cand else 10, "orders_partial": 1 if cand else 0,
                "partial_units": 3 if cand else 0} if job.get("partial_delivery") else {})))
        # as `gate_cli._run_job`: a job of a registry with a fund rule writes it in its row
        return {**row, **{c: job[c] for c in ("fund_mechanism", "partial_delivery") if c in job}}

    return stub


def test_v3_report_checks_each_world_against_its_family_and_recomputes(tmp_path: Path) -> None:
    """A dry-run report on registry v3's calm development worlds under v3 parameters: the grid
    pins each world's family, starvation fails on sparse_wide worlds only, and `--mode recompute`
    rebuilds the identical verdict from the pinned families."""
    from tokenomics.eval.gate_cli import recompute_details

    reg = _draft_v3()
    roster = load_roster(ROSTER_V1)
    text = _v3_params_text(V3_FAMILIES)
    out = tmp_path / "v3"
    report, _ = run_report(out_dir=out, subject=SUBJECT, split=DEVELOPMENT, horizon=12, workers=1,
                           registry=reg, roster=roster, params=params_from_dict(json.loads(text)),
                           params_payload=json.loads(text), dry_run=True, regimes=["calm"],
                           episodes_per_world=1, run_job_fn=_family_stub(roster),
                           log=lambda s: None)
    spec = json.loads((out / "spec.json").read_text())
    grid = spec["pins"]["grid"]
    assert {g["family"] for g in grid.values()} == {"sparse_wide", "ws_loaded", "ws_wide"}
    starving = {f.world for f in report.clause("starvation").failures}
    assert starving == {w for w, g in grid.items() if g["family"] == "sparse_wide"}
    assert {w.family for w in report.worlds} == {"sparse_wide", "ws_loaded", "ws_wide"}
    # R8 (task 14.5): the candidate's full-order share 0.9 against the hindsight baseline's 1.0 fails Z = 0.95
    fo = report.clause("full_orders")
    assert not fo.passed and {(f.size, f.regime) for f in fo.failures if f.value is not None} == {
        (12, "calm"), (42, "calm")}  # the shocked cells have no world here, as the margin clauses say too
    assert all(w.full_order_ratio == pytest.approx(0.9) for w in report.worlds)
    r = recompute_details(out)
    assert r.ok and r.report.to_json() == (out / "verdict.json").read_text()


def test_v2_report_grid_records_no_family(tmp_path: Path) -> None:
    """v1 / v2 parameters leave the pinned grid as it was (no `family` key)."""
    out = tmp_path / "v1"
    roster = load_roster(ROSTER_V1)
    run_report(out_dir=out, subject=SUBJECT, split=DEVELOPMENT, horizon=12, workers=1,
               registry=load_registry(REGISTRY_V1), roster=roster,
               params=load_side_effect_params(PARAMS_V1),
               params_payload=json.loads(PARAMS_V1.read_text()), dry_run=True, regimes=["calm"],
               max_worlds=2, episodes_per_world=1, run_job_fn=_family_stub(roster),
               log=lambda s: None)
    grid = json.loads((out / "spec.json").read_text())["pins"]["grid"]
    assert grid and all("family" not in g for g in grid.values())


@pytest.mark.skipif(not (EXP_0045 / "episodes.csv").exists(), reason="EXP-0045 record absent")
def test_exp0045_recompute_still_matches() -> None:
    """EXP-0045 (a v1 report) recomputes to MATCH, verdict and resilience."""
    from tokenomics.eval.gate_cli import recompute_details

    r = recompute_details(EXP_0045)
    assert r.ok and r.verdict_ok and r.resilience_ok


@pytest.mark.skipif(not (EXP_0047 / "episodes.csv").exists(), reason="EXP-0047 record absent")
def test_exp0047_screen_rederives_its_frozen_files() -> None:
    """EXP-0047 is a screen (no verdict.json): its recorded rows re-derive the frozen v2 registry,
    roster and parameters byte for byte through the pure screen (scalar `calibrate_x_y`)."""
    from tokenomics.eval.gate_cli import read_rows

    reg, roster = _draft_registry(), _draft_roster()
    out = screen_outcome(reg, roster, read_rows(EXP_0047 / "episodes.csv"), q=0.05, prune=True,
                         tag=2, screened_on=reg.version)
    for name, got in (("side_effect_params_v2.json", out.params_json),
                      ("roster_v2.json", out.roster.to_json()),
                      ("worlds_v2.json", out.registry.to_json())):
        assert got == (EXP_0047 / "frozen" / name).read_text(), name


def test_small_sample_boundary_is_twenty_distinct() -> None:
    """Exactly 20 distinct values is not a small sample; 19 is (D4: "fewer than 20")."""
    from tokenomics.eval.gate import SMALL_SAMPLE_DISTINCT, FamilyCalibration

    assert SMALL_SAMPLE_DISTINCT == 20
    for distinct, small in ((20, False), (19, True)):
        fams = dict(V3_FAMILIES, ws_wide=_family_payload(0.35, 0.05, distinct, 40))
        assert fams["ws_wide"]["evidence"]["small_sample"] is small
        params_from_dict(json.loads(_v3_params_text(fams)))  # loads: the flag follows the counts
    cal = FamilyCalibration("ws_wide", None, 20, 20, False, False)  # type: ignore[arg-type]
    assert cal.small_sample is False
    assert dataclasses.replace(cal, fill_distinct=19).small_sample is True


def test_real_report_refuses_v3_params_without_the_paired_margins(v2_screen: Path, tmp_path: Path) -> None:
    """add-gate-v3 R11 ruling 2: a real report refuses a v3 parameter file without both margins (EXP-0154's
    `frozen/side_effect_params_v3.json` as written), before any file is touched; with them the margin problem goes."""
    reg, roster = load_registry(v2_screen / NAMES[0]), load_roster(v2_screen / NAMES[1])
    bare = tmp_path / "bare.json"
    bare.write_text(_v3_params_text(V3_FAMILIES))
    with pytest.raises(ValueError, match="carry no run_down_margin / worst_fill_margin"):
        _real_report(tmp_path / "r", reg, roster, bare)
    assert not (tmp_path / "r").exists()
    from tokenomics.eval.gate import side_effect_params_json_v3

    paired = tmp_path / "paired.json"
    paired.write_text(side_effect_params_json_v3(
        V3_FAMILIES, 0.05, name="side-effect-params-v3", rule="D4 per family", method="nearest-rank",
        evidence={"roster_version": "r" * 64}, screened_on=_draft_v3().version, run_down_margin=0.95,
        worst_fill_margin=0.95))
    with pytest.raises(ValueError) as e:  # still a mixed set here (v2 registry), but no margin problem
        _real_report(tmp_path / "r2", reg, roster, paired)
    assert "run_down_margin" not in str(e.value)


# --- the frozen v3 set, packaged (add-gate-v3 9.1; EXP-0157, the director's decision of 2026-12-01) ---

EXP_0157 = EXPERIMENTS / "EXP-0157-gate-v3-rederive"


def test_the_packaged_v3_files_are_exp0157s_frozen_files_byte_for_byte() -> None:
    from tokenomics.eval.gate import PARAMS_V3
    from tokenomics.eval.registry import REGISTRY_V3
    from tokenomics.eval.roster import ROSTER_V3

    for packaged in (REGISTRY_V3, ROSTER_V3, PARAMS_V3):
        assert packaged.read_bytes() == (EXP_0157 / "frozen" / packaged.name).read_bytes(), packaged.name
    reg, roster, params = load_registry(REGISTRY_V3), load_roster(ROSTER_V3), load_side_effect_params(PARAMS_V3)
    assert reg.version_tag == roster.version_tag == 3 and roster.frozen and params.per_family and params.paired
    assert reg.screened_on == roster.screened_on == params.screened_on
    assert (params.run_down_margin, params.worst_fill_margin, params.full_orders_margin,
            params.no_regression_margin) == (0.95, 0.95, 0.95, 0.98)


def test_version_set_problem_admits_v3_and_refuses_it_mixed() -> None:
    from tokenomics.eval.gate import PARAMS_V2, PARAMS_V3
    from tokenomics.eval.registry import REGISTRY_V3
    from tokenomics.eval.roster import ROSTER_V3

    reg, roster, params = load_registry(REGISTRY_V3), load_roster(ROSTER_V3), load_side_effect_params(PARAMS_V3)
    assert version_set_problem(reg, roster, params) is None
    for other in ((reg, load_roster(ROSTER_V2), params), (reg, roster, load_side_effect_params(PARAMS_V2)),
                  (reg, load_roster(ROSTER_V1), params), (reg, roster, load_side_effect_params(PARAMS_V1)),
                  (load_registry(REGISTRY_V2), roster, params), (load_registry(REGISTRY_V1), roster, params)):
        assert (version_set_problem(*other) or "").startswith("mixed versions"), [o.name for o in other]


def test_the_defaults_stay_v2() -> None:
    from tokenomics.eval.gate import DEFAULT_PARAMS, PARAMS_V2
    from tokenomics.eval.registry import DEFAULT_REGISTRY
    from tokenomics.eval.roster import DEFAULT_ROSTER

    assert (DEFAULT_REGISTRY, DEFAULT_ROSTER, DEFAULT_PARAMS) == (REGISTRY_V2, ROSTER_V2, PARAMS_V2)


def test_drivers_that_load_the_v2_set_still_load_it() -> None:
    """9.1: the import-time and real-run loads of the drivers that read the packaged set are unchanged (they still
    load the v2 parameters and roster), checked without editing them."""
    import inspect

    from tokenomics.eval import atlas, decoder_check, routing_audit, split_need, teacher_audit
    from tokenomics.eval.gate import PARAMS_V2
    from tokenomics.train import order_es, order_es_worlds

    assert order_es_worlds.SIDE_EFFECT_PARAMS.version == load_side_effect_params(PARAMS_V2).version
    assert order_es_worlds.ROSTER_V2 == ROSTER_V2 and order_es_worlds.DEFAULT_ROSTER == ROSTER_V2
    for m in (split_need, teacher_audit, decoder_check, atlas, routing_audit):
        assert m.DEFAULT_ROSTER == ROSTER_V2, m.__name__
    assert routing_audit.DEFAULT_REGISTRY == REGISTRY_V2
    assert "load_roster(ROSTER_V2)" in inspect.getsource(order_es.bar_registration)
    assert order_es.bar_registration()["guards"]["side_effect_params"] == load_side_effect_params(PARAMS_V2).version
