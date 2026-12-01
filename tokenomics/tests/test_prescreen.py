"""Gate v3 pre-screen (add-gate-v3 design.md R9 and its rulings; task 15.1): candidates, the keep rule, filling in
draw order with reserves, the budget, the 42-producer shortfall rule, the lock, the draft and the reserved seeds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pytest

from tokenomics.eval import prescreen as p
from tokenomics.eval.gate import EpisodeRow, row_to_dict
from tokenomics.eval.registry import (
    GATE,
    GUARD,
    R9_POOL,
    RESERVE,
    SPARSE_WIDE,
    WS_LOADED,
    WS_WIDE,
    load_registry,
    selection_seed,
)

Fill = Callable[[str, int, str], tuple[float, bool]]  # (candidate id, candidate index, member) -> (fill, dead)


def _stub(fill: Fill) -> Callable[[dict], dict[str, str]]:
    def run(job: dict) -> dict[str, str]:
        k = int(job["world"].rsplit("-c", 1)[1])
        f, dead = fill(job["world"], k, job["subject"].split("/")[1])
        row = row_to_dict(EpisodeRow(
            world=job["world"], size=job["size"], regime=job["regime"], episode=job["episode"],
            subject=job["subject"], replicate=job["replicate"], units=100 * f, dead=dead,
            demand_digest=f"d-{job['world']}-{job['episode']}", r_start=1.0, r_end=0.9,
            consumer_fill_rate={"c0": f}, ordered_units=100.0, fulfilled_units=100.0 * f))
        return {**row, **{c: job[c] for c in ("fund_mechanism", "partial_delivery") if c in job}}
    return run


def _run(out: Path, fill: Fill, **kw: object) -> dict:
    """A dry pre-screen under the `r9` rule unless `rule` says otherwise (the tests above R10's are r9's)."""
    args = dict(workers=1, horizon=12, dry_run=True, splits=["development"], sizes=[12], regimes=["calm"], scale=8,
                rule="r9")
    args.update(kw)
    assert p.run(out, run_job_fn=_stub(fill), log=lambda s: None, **args) == 0  # type: ignore[arg-type]
    return json.loads((out / p.SELECTION_FILE).read_text())


BY_K = {0: (0.9, True), 1: (0.40, False), 2: (0.95, False), 3: (0.90, False), 4: (0.60, False), 5: (0.70, False)}


def test_the_keep_rule_and_the_fill_order(tmp_path: Path) -> None:
    """Candidate 0 dies, 1 is below the 0.50 floor, 2 is at or above the calm line 0.93; 3 onwards are kept, so 3, 4
    are the cell's gates (2 at scale 8: calm stays twice shocked) and 5, 6 its reserves, in draw order. The better
    member's fill decides."""
    by_k = lambda k: BY_K.get(k, (0.8, False))  # noqa: E731
    doc = _run(tmp_path / "a", lambda w, k, m: by_k(k) if m == "makeable_split" else (by_k(k)[0] - 0.2, False))
    c, = doc["cells"]
    assert [x["candidate"] for x in c["gates"]] == [3, 4] and [x["candidate"] for x in c["reserves"]] == [5, 6]
    assert c["decided"] == {"kept": 4, "line": 1, "fill_floor": 1, "death": 1} and c["candidates_used"] == 7
    assert c["gates"][0]["best_fill"] == pytest.approx(0.9) and c["short_gates"] == c["short_reserves"] == 0
    assert c["gates"][0]["choice"] == "sparse_f4"  # candidate 3 is odd: ws_loaded alternates by candidate index


def test_the_selection_does_not_depend_on_the_wave_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fill = lambda w, k, m: BY_K.get(k, (0.8, False))  # noqa: E731
    a = _run(tmp_path / "a", fill)
    monkeypatch.setattr(p.FamilyCell, "next_batch", lambda self: [] if self.done() else [
        d for d in self.candidates[len(self.prefix()):self.budget] if d.candidate not in self.decisions][:1])
    b = _run(tmp_path / "b", fill)
    assert a["cells"] == b["cells"]


def test_a_cell_is_left_short_after_four_times_its_count(tmp_path: Path) -> None:
    """Nothing passes the floor: the cell plays 4 × (2 gates + 2 reserves) = 16 candidates and stays short."""
    played: set[str] = set()

    def fill(w: str, k: int, m: str) -> tuple[float, bool]:
        played.add(w)
        return 0.3, False

    c, = _run(tmp_path / "s", fill)["cells"]
    assert len(played) == 16 and c["candidates_used"] == 16 and c["budget"] == 16
    assert (c["short_gates"], c["short_reserves"]) == (2, 2) and c["decided"]["fill_floor"] == 16


def test_a_family_shortfall_at_42_passes_to_the_other_family(tmp_path: Path) -> None:
    """Ruling 5: at 42 calm (scale 4: 2 gates, one per family) ws_wide keeps nothing; ws_loaded takes its gate and
    plays on within 4 × (2 + 2) candidates."""
    doc = _run(tmp_path / "f", lambda w, k, m: (0.3, False) if WS_WIDE in w else (0.8, False), sizes=[42], scale=4)
    cells = {c["family"]: c for c in doc["cells"]}
    assert cells[WS_WIDE]["target_gates"] == 0 and cells[WS_WIDE]["candidates_used"] == 12
    assert cells[WS_LOADED]["target_gates"] == 2 and len(cells[WS_LOADED]["gates"]) == 2
    assert len(cells[WS_LOADED]["reserves"]) == 2 and cells[WS_LOADED]["budget"] == 16


def test_ws_wide_is_drawn_at_42_only_and_ws_loaded_at_both_sizes() -> None:
    groups = p.plan_cells(["development"], [12, 42], None, ["calm", "shocked"], 1)
    got = {(c.size, c.regime, c.family): c.target for g in groups for c in g}
    assert got == {(12, "calm", WS_LOADED): 8, (12, "shocked", WS_LOADED): 4,
                   (42, "calm", WS_LOADED): 4, (42, "calm", WS_WIDE): 4,
                   (42, "shocked", WS_LOADED): 2, (42, "shocked", WS_WIDE): 2}


def test_the_lock_a_resume_and_the_draft(tmp_path: Path) -> None:
    """A rerun replays nothing and keeps the hash; the draft is built only from a locked, real selection; its region
    worlds are the kept candidates with registry episode seeds, never the selection seeds; the v2 worlds are guards."""
    out = tmp_path / "l"
    fill = lambda w, k, m: BY_K.get(k, (0.8, False))  # noqa: E731
    doc = _run(out, fill)
    lock = json.loads((out / p.LOCK_FILE).read_text())["selection_sha256"]
    rows = (out / "episodes.csv").read_text()
    assert _run(out, fill) == doc and (out / "episodes.csv").read_text() == rows
    with pytest.raises(ValueError, match="dry run's selection"):
        p.write_draft(out / p.SELECTION_FILE, tmp_path / "d.json")
    p.write_draft(out / p.SELECTION_FILE, tmp_path / "d.json", allow_dry_run=True)
    reg = load_registry(tmp_path / "d.json")
    region = [e for e in reg.entries if e.family == WS_LOADED]
    assert [(e.id, e.status) for e in region] == [("dev-ws_loaded-12-calm-00", GATE),
                                                    ("dev-ws_loaded-12-calm-01", GATE),
                                                    ("dev-ws_loaded-12-calm-r0", RESERVE),
                                                    ("dev-ws_loaded-12-calm-r1", RESERVE)]
    assert {e.region["selection"] for e in region} == {lock} and region[0].region["candidate"] == 3
    sel = {selection_seed(p.stream_of("development", WS_LOADED), 12, e.region["record"]["index"], j)
           for e in region for j in range(3)}
    assert not sel & {s for e in reg.entries for s in e.episode_seeds}
    sw = [e for e in reg.entries if e.family == SPARSE_WIDE]
    assert {e.status for e in sw} == {GUARD, RESERVE} and len(reg.guard_worlds()) == 72
    assert reg.played_worlds("development")[0].status in (GATE, GUARD)
    (out / p.SELECTION_FILE).write_text((out / p.SELECTION_FILE).read_text().replace('"candidate": 3', '"candidate": 7'))
    with pytest.raises(ValueError, match="not the locked"):
        p.write_draft(out / p.SELECTION_FILE, tmp_path / "e.json", allow_dry_run=True)


def test_a_region_entry_out_of_r9_is_refused(tmp_path: Path) -> None:
    from dataclasses import replace

    from tokenomics.eval.registry import Registry

    _run(tmp_path / "x", lambda w, k, m: BY_K.get(k, (0.8, False)))
    p.write_draft(tmp_path / "x" / p.SELECTION_FILE, tmp_path / "d.json", allow_dry_run=True)
    reg = load_registry(tmp_path / "d.json")
    gate = next(e for e in reg.entries if e.status == GATE and e.family == WS_LOADED)
    bad = replace(gate, region={**gate.region, "candidate": 4})  # candidate 4 is dense, the world is sparse_f4
    with pytest.raises(ValueError, match="not R9's"):
        Registry(name=reg.name, seed_ranges=reg.seed_ranges, entries=tuple(
            bad if e.id == gate.id else e for e in reg.entries), saturation_ceiling=reg.saturation_ceiling,
            shock_profiles=reg.shock_profiles, fund_mechanism=reg.fund_mechanism,
            partial_delivery=reg.partial_delivery)
    with pytest.raises(ValueError, match="guard worlds are the v2 sparse_wide"):
        Registry(name=reg.name, seed_ranges=reg.seed_ranges, entries=tuple(
            replace(e, status=GUARD) if e.id == gate.id else e for e in reg.entries),
            saturation_ceiling=reg.saturation_ceiling, shock_profiles=reg.shock_profiles,
            fund_mechanism=reg.fund_mechanism, partial_delivery=reg.partial_delivery)


def test_every_candidate_and_selection_seed_is_reserved_for_training() -> None:
    """Ruling 3: every pool draw's world seed and selection seeds sit in the newest reserved tier, so no training draw
    takes them, and they collide with no other reserved source."""
    from tokenomics.train.order_es_worlds import every_reserved_seeds, post_v29_reserved_seeds, training_reserved_union
    from tokenomics.eval.world_space import world_seed

    seeds = p.reserved_seeds()
    assert post_v29_reserved_seeds()[p.RESERVED_SOURCE] == seeds and seeds <= training_reserved_union()
    assert len(seeds) == 2 * 3 * R9_POOL * 4  # splits × (12 ws_loaded, 42 ws_loaded, 42 ws_wide) × pool × (1 + 3)
    stream = p.stream_of("sealed", WS_WIDE)
    assert world_seed(stream, 42, 511) in seeds and selection_seed(stream, 42, 511, 2) in seeds
    others = set().union(*(v for k, v in every_reserved_seeds().items() if k != p.RESERVED_SOURCE))
    assert not seeds & others


def test_a_real_prescreen_refuses_filters_and_a_missing_commit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="filters need --dry-run"):
        p.run(tmp_path / "r", workers=1, horizon=12, source_commit="0" * 40)
    with pytest.raises(ValueError, match="40-hex"):
        p.run(tmp_path / "r", workers=1)


def test_a_screen_of_the_r9_draft_checks_headroom_on_gate_families_only(tmp_path: Path) -> None:
    """The pilot's one-wave dry-run screen on a draft from a selection plays guard and gate worlds; headroom.csv has
    the gate family only, and the grid pins the guard worlds."""
    from tokenomics.eval.gate_cli import run_screen
    from tokenomics.eval.roster import build_pilot_roster_v3

    _run(tmp_path / "x", lambda w, k, m: BY_K.get(k, (0.8, False)))
    p.write_draft(tmp_path / "x" / p.SELECTION_FILE, tmp_path / "d.json", allow_dry_run=True)
    reg = load_registry(tmp_path / "d.json")

    def run(job: dict) -> dict[str, str]:
        row = row_to_dict(EpisodeRow(
            world=job["world"], size=job["size"], regime=job["regime"], episode=job["episode"],
            subject=job["subject"], replicate=job["replicate"], units=50.0, dead=False,
            demand_digest=f"d-{job['world']}-{job['episode']}", r_start=1.0, r_end=0.9,
            consumer_fill_rate={"c0": 0.5}, ordered_units=100.0, fulfilled_units=50.0))
        return {**row, **{c: job[c] for c in ("fund_mechanism", "partial_delivery") if c in job}}

    out = tmp_path / "screen"
    _, status = run_screen(out_dir=out, horizon=12, workers=1, registry=reg, roster=build_pilot_roster_v3(),
                           dry_run=True, reserves="none", sizes=[12], regimes=["calm"], max_worlds=None,
                           episodes_per_world=1, run_job_fn=run, log=lambda s: None)
    heads = (out / "headroom.csv").read_text().splitlines()
    assert status in (0, 3) and len(heads) == 2 and heads[1].startswith(f"{WS_LOADED},12,")
    grid = json.loads((out / "spec.json").read_text())["pins"]["grid"]
    assert {w for w, g in grid.items() if g.get("status") == GUARD} == {
        e.id for e in reg.guard_worlds("development") if e.size == 12 and e.regime == "calm"}


def _calm_keep(n: int) -> Fill:
    """Calm candidates: only the first `n` pass (later ones fail the floor); shocked candidates all pass."""
    return lambda w, k, m: (0.8, False) if "shocked" in w or k < n else (0.3, False)


def test_a_short_calm_cell_trims_the_shocked_gates_and_the_draft_builds(tmp_path: Path) -> None:
    """Ruling 11: at scale 8 the development 12-producer cells want 2 calm and 1 shocked gate worlds. With no calm
    world kept, the shocked gate is trimmed to the first reserve of its cell (ahead of its 2 reserves, in draw order),
    the calm cell is flagged short (kept 0 of 2), and the draft builds with the ratio kept."""
    out = tmp_path / "t"
    doc = _run(out, _calm_keep(0), regimes=["calm", "shocked"])
    cells = {c["regime"]: c for c in doc["cells"]}
    calm, shocked = cells["calm"], cells["shocked"]
    assert calm["gates"] == [] and calm["short"] and doc["short"] == [
        {"split": "development", "size": 12, "regime": "calm", "kept": 0, "count": 2}]
    assert shocked["gates"] == [] and shocked["trimmed"] == 1 and len(shocked["reserves"]) == 3
    assert [r["candidate"] for r in shocked["reserves"]] == [0, 1, 2] and shocked["short_gates"] == 1
    assert any("SHORT" in s for s in json.loads((out / "spec.json").read_text())["result"]["short"])
    p.write_draft(out / p.SELECTION_FILE, tmp_path / "d.json", allow_dry_run=True)
    reg = load_registry(tmp_path / "d.json")
    dev12 = [e for e in reg.entries if e.family == WS_LOADED]
    assert not [e for e in dev12 if e.status == GATE]
    assert [e.id for e in dev12 if e.regime == "shocked"] == [
        "dev-ws_loaded-12-shocked-r0", "dev-ws_loaded-12-shocked-r1", "dev-ws_loaded-12-shocked-r2"]


def test_one_calm_world_keeps_the_ratio_without_a_short_flag(tmp_path: Path) -> None:
    """One calm world kept of 2 (half its count): not short; 2 × 1 shocked > 1 calm, so the shocked gate is trimmed."""
    doc = _run(tmp_path / "h", _calm_keep(1), regimes=["calm", "shocked"])
    cells = {c["regime"]: c for c in doc["cells"]}
    assert len(cells["calm"]["gates"]) == 1 and not cells["calm"]["short"] and doc["short"] == []
    assert cells["shocked"]["trimmed"] == 1 and cells["shocked"]["gates"] == []


def test_a_full_selection_trims_nothing(tmp_path: Path) -> None:
    doc = _run(tmp_path / "f", lambda w, k, m: (0.8, False), regimes=["calm", "shocked"])
    assert all(c["trimmed"] == 0 and not c["short"] for c in doc["cells"]) and doc["short"] == []


def test_a_draft_refuses_an_episode_seed_that_is_a_selection_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review finding 2: no registry episode seed (guard or R9 world) may equal a pre-screen selection seed."""
    from tokenomics.eval import registry as reg_mod

    _run(tmp_path / "x", lambda w, k, m: BY_K.get(k, (0.8, False)))
    p.write_draft(tmp_path / "x" / p.SELECTION_FILE, tmp_path / "ok.json", allow_dry_run=True)
    guard_seed = next(e.episode_seeds[0] for e in load_registry(tmp_path / "ok.json").guard_worlds())
    assert guard_seed not in reg_mod.r9_selection_seeds()
    monkeypatch.setattr(reg_mod, "r9_selection_seeds", lambda: frozenset({guard_seed}))
    with pytest.raises(ValueError, match="equal pre-screen selection seeds"):
        p.write_draft(tmp_path / "x" / p.SELECTION_FILE, tmp_path / "bad.json", allow_dry_run=True)


def test_a_draft_without_a_lock_is_refused_clearly(tmp_path: Path) -> None:
    """Review finding 5: a missing lock is a refusal (exit 2), not a traceback."""
    _run(tmp_path / "x", lambda w, k, m: BY_K.get(k, (0.8, False)))
    (tmp_path / "x" / p.LOCK_FILE).unlink()
    with pytest.raises(ValueError, match="no locked selection"):
        p.write_draft(tmp_path / "x" / p.SELECTION_FILE, tmp_path / "d.json", allow_dry_run=True)
    assert p.main(["--mode", "draft", "--selection", str(tmp_path / "x" / p.SELECTION_FILE), "--out",
                   str(tmp_path / "d.json"), "--allow-dry-run-selection"]) == 2


def test_reuse_rows_is_refused_on_a_registry_with_guard_worlds(tmp_path: Path) -> None:
    """Review finding 4: under R9 the v2 worlds are guard worlds; reuse would match nothing, so it is refused."""
    from dataclasses import replace

    from tokenomics.eval.gate_cli import _refuse_reuse_under_rules
    from tokenomics.eval.registry import Registry

    _run(tmp_path / "x", lambda w, k, m: BY_K.get(k, (0.8, False)))
    p.write_draft(tmp_path / "x" / p.SELECTION_FILE, tmp_path / "d.json", allow_dry_run=True)
    reg = load_registry(tmp_path / "d.json")
    bare = Registry(name=reg.name, seed_ranges=reg.seed_ranges, saturation_ceiling=reg.saturation_ceiling,
                    shock_profiles=reg.shock_profiles, entries=tuple(
                        replace(e, fund_mechanism=None, partial_delivery=None) for e in reg.entries
                        if e.region is None))
    with pytest.raises(ValueError, match="has guard worlds"):
        _refuse_reuse_under_rules(bare)


def _widen(out: Path, fill: Fill) -> int:
    return p.widen(out, workers=1, run_job_fn=_stub(fill), log=lambda s: None)


def test_a_widening_keeps_every_kept_world_and_extends_the_lock(tmp_path: Path) -> None:
    """Ruling 16: at scale 8 the 12-producer calm cell wants 2 gates + 2 reserves within 16 candidates; only
    candidate 3 passes there, so it is short. The widening plays another 4 × 4 = 16 from the same stream (candidates
    16..), keeps candidate 3 as a gate, fills the cell, keeps the first selection beside the new one and extends the
    lock; a second widening is refused."""
    out = tmp_path / "w"
    fill = lambda w, k, m: (0.8, False) if k == 3 or k >= 16 else (0.3, False)  # noqa: E731
    first = _run(out, fill)
    old = json.loads((out / p.LOCK_FILE).read_text())["selection_sha256"]
    c, = first["cells"]
    assert [x["candidate"] for x in c["gates"]] == [3] and c["reserves"] == [] and c["candidates_used"] == 16
    assert _widen(out, fill) == 0
    lock = json.loads((out / p.LOCK_FILE).read_text())
    assert lock["extends"][0]["selection_sha256"] == old and (out / f"selection_{old[:12]}.json").exists()
    doc, sha = p.load_selection(out / p.SELECTION_FILE)
    c, = doc["cells"]
    assert sha == lock["selection_sha256"] != old and doc["extends"] == old
    assert [x["candidate"] for x in c["gates"]] == [3, 16] and [x["candidate"] for x in c["reserves"]] == [17, 18]
    assert c["widened_by"] == 16 and c["short_gates"] == c["short_reserves"] == 0
    spec = json.loads((out / "spec.json").read_text())
    assert spec["widenings"][0]["extends"] == old and spec["result"]["short"] == []
    with pytest.raises(ValueError, match="one widening per selection"):
        _widen(out, fill)
    p.write_draft(out / p.SELECTION_FILE, tmp_path / "d.json", allow_dry_run=True)  # the extended lock drafts


def test_a_widened_cell_still_short_is_reported(tmp_path: Path) -> None:
    out = tmp_path / "s"
    fill = lambda w, k, m: (0.8, False) if k == 3 else (0.3, False)  # noqa: E731
    _run(out, fill)
    assert _widen(out, fill) == 0
    doc, _ = p.load_selection(out / p.SELECTION_FILE)
    c, = doc["cells"]
    assert c["candidates_used"] == 32 and [x["candidate"] for x in c["gates"]] == [3]
    assert (c["short_gates"], c["short_reserves"]) == (1, 2)
    assert any("1 gate(s), 2 reserve(s) short" in s for s in json.loads((out / "spec.json").read_text())["result"]["short"])


def test_wave_two_always_holds_both_k5_members() -> None:
    """Ruling 17: W2 = the design's rule plus both k5_rf5 selection members, whatever wins in wave 1."""
    from tokenomics.eval.roster import (WAVE2_ALWAYS_R9, DevRow, Roster, RosterMember, contract_for, is_stochastic,
                                        wave2_members)

    pairs = (("entity_planner", "round_robin"), ("stock_aware", "proportional"),
             (p.K5, "makeable_split"), (p.K5, "makeable_weighted_whole"))
    roster = Roster(name="t", replicates=2, members=tuple(
        RosterMember(a, o, contract_for(a, o), is_stochastic(a, o)) for a, o in pairs))
    rows = [DevRow("w", "development", 12, 1, m.id, 100.0 if m.producing == "stock_aware" else 10.0)
            for m in roster.members]
    assert wave2_members(roster, rows) == ("entity_planner/round_robin", "stock_aware/proportional")
    assert set(wave2_members(roster, rows, WAVE2_ALWAYS_R9)) == {
        "entity_planner/round_robin", "stock_aware/proportional", *WAVE2_ALWAYS_R9}


def test_the_r9_screen_runs_in_two_waves_by_size(tmp_path: Path) -> None:
    """Ruling 17: on a registry with guard worlds, wave 1 plays every 12-producer world (gate and guard) with the whole
    roster, wave 2 every 42-producer world with W2, which holds both k5_rf5 members although they never win at 12."""
    from tokenomics.eval.gate_cli import run_screen
    from tokenomics.eval.roster import Roster, RosterMember, contract_for, is_stochastic

    _run(tmp_path / "x", lambda w, k, m: BY_K.get(k, (0.8, False)))
    p.write_draft(tmp_path / "x" / p.SELECTION_FILE, tmp_path / "d.json", allow_dry_run=True)
    reg = load_registry(tmp_path / "d.json")
    pairs = (("entity_planner", "round_robin"), ("entity_planner", "makeable_split"),
             ("stock_aware", "proportional"), (p.K5, "makeable_split"), (p.K5, "makeable_weighted_whole"))
    roster = Roster(name="roster-v3-test", replicates=2, members=tuple(
        RosterMember(a, o, contract_for(a, o), is_stochastic(a, o)) for a, o in pairs))
    seen: list[dict] = []

    def run(job: dict) -> dict[str, str]:
        seen.append(job)
        u = 100.0 if job["subject"] == "entity_planner/round_robin" else 50.0
        row = row_to_dict(EpisodeRow(
            world=job["world"], size=job["size"], regime=job["regime"], episode=job["episode"],
            subject=job["subject"], replicate=job["replicate"], units=u, dead=False,
            demand_digest=f"d-{job['world']}-{job['episode']}", r_start=1.0, r_end=0.9,
            consumer_fill_rate={"c0": 0.5}, ordered_units=200.0, fulfilled_units=u))
        return {**row, **{c: job[c] for c in ("fund_mechanism", "partial_delivery") if c in job}}

    out = tmp_path / "screen"
    run_screen(out_dir=out, horizon=12, workers=1, registry=reg, roster=roster, dry_run=True, member_waves="v3",
               worlds_per_family=1, episodes_per_world=1, run_job_fn=run, log=lambda s: None)
    waves = json.loads((out / "spec.json").read_text())["member_waves"]
    assert len(waves) == 2
    w1, w2 = waves
    played1, played2 = w1["gate_worlds"] + w1["guard_worlds"], w2["gate_worlds"] + w2.get("guard_worlds", [])
    assert {reg.entry(w).size for w in played1} == {12} and {reg.entry(w).size for w in played2} == {42}
    assert w1["gate_worlds"] and w1["guard_worlds"] and w2["guard_worlds"]
    assert set(w2["members"]) == {"entity_planner/round_robin", "entity_planner/makeable_split",
                                  f"{p.K5}/makeable_split", f"{p.K5}/makeable_weighted_whole"}
    assert {j["size"] for j in seen if j["subject"] == "stock_aware/proportional"} == {12}


def test_a_shocked_r9_entry_has_a_smoke_form(tmp_path: Path) -> None:
    """A dry two-wave screen with `shocks-i-smoke` rebuilds every shocked region world as its smoke form; an R9 entry
    keeps its candidate and selection there, so the registry built from it still validates as R9 (16.x dry run)."""
    from tokenomics.eval.registry import Registry, smoke_variant

    out = tmp_path / "s"
    _run(out, lambda w, k, m: BY_K.get(k, (0.8, False)), regimes=["calm", "shocked"])
    p.write_draft(out / p.SELECTION_FILE, tmp_path / "d.json", allow_dry_run=True)
    reg = load_registry(tmp_path / "d.json")
    e = next(e for e in reg.entries if e.family == WS_LOADED and e.regime == "shocked")
    sm = smoke_variant(e)
    assert {k: sm.region[k] for k in ("pool", "candidate", "selection")} == \
        {k: e.region[k] for k in ("pool", "candidate", "selection")}
    Registry(name=f"{reg.name}-dry-run", seed_ranges=reg.seed_ranges,
             entries=tuple(sm if x.id == e.id else x for x in reg.entries), saturation_ceiling=reg.saturation_ceiling,
             shock_profiles=reg.shock_profiles, fund_mechanism=reg.fund_mechanism,
             partial_delivery=reg.partial_delivery)


W_FILL: Fill = lambda w, k, m: (0.8, False) if k == 3 or k >= 16 else (0.3, False)  # noqa: E731


def test_a_widening_refuses_other_pins_or_a_kept_world_that_replays_differently(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """15.3 review 1: the widening rebuilds the locked pins from today's code (a changed fill floor is refused), and
    every locked gate world and reserve must replay with the same seed, choice, rho and decision (a row edited under a
    kept world is refused); the new selection records the widening's own source."""
    out = tmp_path / "p"
    _run(out, W_FILL)
    monkeypatch.setattr(p, "FLOOR", 0.45)
    with pytest.raises(ValueError, match="fill_floor"):
        _widen(out, W_FILL)
    monkeypatch.undo()
    rows = out / "episodes.csv"
    lines = rows.read_text().splitlines(keepends=True)
    rows.write_text("".join(ln.replace(",80.0,", ",85.0,") if "-c003," in ln else ln for ln in lines))
    with pytest.raises(ValueError, match="another seed, choice, rho or decision"):
        _widen(out, W_FILL)
    rows.write_text("".join(lines))
    assert _widen(out, W_FILL) == 0
    doc, _ = p.load_selection(out / p.SELECTION_FILE)
    assert set(doc["widening_source"]) == {"tree_sha256", "commit"}


def test_the_lock_chain_refuses_tampering_and_the_old_copy(tmp_path: Path) -> None:
    """15.3 review 3: a tampered first file, a tampered extension, a draft from the old copy, a missing chain file and a
    document whose `extends` differs from its lock's are each refused with a ValueError."""
    out = tmp_path / "c"
    _run(out, W_FILL)
    old = json.loads((out / p.LOCK_FILE).read_text())["selection_sha256"]
    assert _widen(out, W_FILL) == 0
    first, ext = out / f"selection_{old[:12]}.json", out / p.SELECTION_FILE
    good_first, good_ext = first.read_bytes(), ext.read_bytes()
    first.write_bytes(good_first.replace(b'"budget": 16', b'"budget": 17'))
    with pytest.raises(ValueError, match="not the extended selection"):
        p.write_draft(ext, tmp_path / "d.json", allow_dry_run=True)
    first.write_bytes(good_first)
    ext.write_bytes(good_ext.replace(b'"budget": 32', b'"budget": 33'))
    with pytest.raises(ValueError, match="is not the locked"):
        p.write_draft(ext, tmp_path / "d.json", allow_dry_run=True)
    ext.write_bytes(good_ext)
    with pytest.raises(ValueError, match="is not the locked"):
        p.write_draft(first, tmp_path / "d.json", allow_dry_run=True)
    first.unlink()
    with pytest.raises(ValueError, match="is missing"):
        p.write_draft(ext, tmp_path / "d.json", allow_dry_run=True)
    assert p.main(["--mode", "draft", "--selection", str(ext), "--out", str(tmp_path / "d.json"),
                   "--allow-dry-run-selection"]) == 2  # a refusal, not a traceback
    first.write_bytes(good_first)
    doc = json.loads(good_ext)
    doc["extends"] = "0" * 64
    text = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()
    ext.write_bytes(text)
    lock = json.loads((out / p.LOCK_FILE).read_text())
    (out / p.LOCK_FILE).write_text(json.dumps(lock | {"selection_sha256": p.sha256_bytes(text)}))
    with pytest.raises(ValueError, match="its lock"):
        p.load_selection(ext)


def test_a_short_42_cell_beside_a_sibling_with_spare_worlds_is_reported() -> None:
    """15.3 review 2: reported for the director, never acted on."""
    def cell(fam: str, short: int, reserves: int) -> dict:
        return {"split": "development", "family": fam, "size": 42, "regime": "calm", "short_gates": short,
                "reserves": [{}] * reserves}
    assert p._sibling_spare({"cells": [cell(WS_LOADED, 1, 0), cell(WS_WIDE, 0, 2)]}) == [
        "development/ws_loaded/42/calm short 1 gate(s); ws_wide keeps 2 reserve(s)"]
    assert p._sibling_spare({"cells": [cell(WS_LOADED, 1, 0), cell(WS_WIDE, 0, 0)]}) == []


# --- R10 (add-gate-v3 R10 rulings 3-4, ADR-0071): the revised keep rule; r9 stays reproducible ---

MFill = Callable[[int, str], tuple[float, bool]]  # (candidate index, member id) -> (fill, dead)


def _run10(out: Path, fill: MFill, **kw: object) -> tuple[dict, list[dict]]:
    jobs: list[dict] = []

    def run(job: dict) -> dict[str, str]:
        jobs.append(job)
        return _stub(lambda w, k, m: fill(k, job["subject"]))(job)

    args = dict(workers=1, horizon=12, dry_run=True, splits=["development"], sizes=[12], regimes=["calm"], scale=8,
                rule="r10")
    args.update(kw)
    assert p.run(out, run_job_fn=run, log=lambda s: None, **args) == 0  # type: ignore[arg-type]
    return json.loads((out / p.SELECTION_FILE).read_text()), jobs


K5X_MS, K5X_MWW, RND_MS = (f"{p.K5X}/makeable_split", f"{p.K5X}/makeable_weighted_whole", "random/makeable_split")


def test_r10_members_play_their_own_replicates() -> None:
    """R10 ruling 3: k5_rf5x x makeable_split R 1, k5_rf5x x MWW R 2, random x makeable_split R 1: 4 rows per selection
    episode, 12 per candidate; the default rule is r10; r9 keeps its single roster at R = 2."""
    from tokenomics.eval.registry import WS_LOADED

    assert p.DEFAULT_RULE == "r10" and p.selection_runs("r10") == 4 and p.selection_runs("r9") == 3
    d = next(x for x in p.draws("development", WS_LOADED, 12, "calm") if x.candidate is not None)
    jobs = p.selection_jobs(p.candidate_entry("development", WS_LOADED, 12, "calm", d), "r10")
    reps = {}
    for j in jobs:
        reps.setdefault(j["subject"], set()).add(j["replicate"])
    assert reps == {K5X_MS: {0}, K5X_MWW: {0, 1}, RND_MS: {0}} and len(jobs) == 12
    r9 = p.selection_jobs(p.candidate_entry("development", WS_LOADED, 12, "calm", d), "r9")
    assert {j["subject"] for j in r9} == {f"{p.K5}/makeable_split", f"{p.K5}/makeable_weighted_whole"}
    assert len(r9) == 9 and p.selection_roster().replicates == 2


def test_r10_keep_rule_the_random_members_death_does_not_disqualify(tmp_path: Path) -> None:
    """Candidate 0: a k5_rf5x member dies -> death. Candidate 1: only the random member dies, the k5_rf5x members
    fill 0.8 -> kept. Candidate 2: the k5_rf5x members fill 0.40 (below 0.50), random 0.70 -> kept on the best fill
    of the three. Candidate 3: random reaches the calm line 0.93 -> line."""
    def fill(k: int, m: str) -> tuple[float, bool]:
        if k == 0:
            return 0.8, m == K5X_MWW
        if k == 1:
            return (0.8, False) if m != RND_MS else (0.2, True)
        if k == 2:
            return (0.70, False) if m == RND_MS else (0.40, False)
        if k == 3:
            return (0.95, False) if m == RND_MS else (0.8, False)
        return 0.8, False

    doc, jobs = _run10(tmp_path / "r", fill)
    c, = doc["cells"]
    assert [x["candidate"] for x in c["gates"]] == [1, 2] and [x["candidate"] for x in c["reserves"]] == [4, 5]
    assert c["decided"] == {"kept": 4, "line": 1, "fill_floor": 0, "death": 1}
    assert c["gates"][1]["best_fill"] == pytest.approx(0.70) and c["gates"][0]["dead"] is False
    assert doc["pins"]["keep_rule"] == "r10" and doc["pins"]["survivors"] == [K5X_MS, K5X_MWW]
    assert doc["pins"]["replicates"] == {K5X_MS: 1, K5X_MWW: 2, RND_MS: 1} and doc["pins"]["budget_factor"] == 8
    header = (tmp_path / "r" / p.CANDIDATES_FILE).read_text().splitlines()[0]
    assert header.endswith(f"fill_{K5X_MS},fill_{K5X_MWW},fill_{RND_MS}")


def test_r10_reads_eight_times_the_count_then_one_widening_of_four(tmp_path: Path) -> None:
    """Nothing passes: the first pass plays 8 x (2 gates + 2 reserves) = 32 candidates; the widening adds 4 x 4 = 16
    (ruling 16) under the locked r10 rule and extends the lock."""
    out = tmp_path / "e"
    played: set[str] = set()

    def fill(k: int, m: str) -> tuple[float, bool]:
        return 0.3, False

    def stub(job: dict) -> dict[str, str]:
        played.add(job["world"])
        return _stub(lambda w, k, m: (0.3, False))(job)

    c, = _run10(out, fill)[0]["cells"]
    assert c["budget"] == 32 and c["candidates_used"] == 32
    assert p.widen(out, workers=1, run_job_fn=stub, log=lambda s: None) == 0
    doc, _ = p.load_selection(out / p.SELECTION_FILE)
    c, = doc["cells"]
    assert c["candidates_used"] == 48 and c["widened_by"] == 16 and len(played) == 16
    assert doc["pins"]["keep_rule"] == "r10"


def test_r10_locks_another_selection_than_r9_on_the_same_rows(tmp_path: Path) -> None:
    fill = lambda w, k, m: BY_K.get(k, (0.8, False))  # noqa: E731
    a = _run(tmp_path / "a", fill)
    b, _ = _run10(tmp_path / "b", lambda k, m: BY_K.get(k, (0.8, False)))
    la = json.loads((tmp_path / "a" / p.LOCK_FILE).read_text())["selection_sha256"]
    lb = json.loads((tmp_path / "b" / p.LOCK_FILE).read_text())["selection_sha256"]
    assert la != lb and "keep_rule" not in a["pins"] and b["pins"]["keep_rule"] == "r10"


def test_r9_pins_are_exp0149_and_exp0150s_as_run() -> None:
    """The old mode stays reproducible: today's r9 pins equal the locked EXP-0149 selection's and EXP-0150's widened
    one's (source aside), so a widening or a rerun under r9 continues them unchanged."""
    root = Path(__file__).resolve().parents[2] / "experiments"
    files = [root / "EXP-0149-gate-v3-prescreen" / "artifacts" / "prescreen" / "selection.json",
             root / "EXP-0150-gate-v3-widening" / "artifacts" / "prescreen" / "selection.json"]
    if not all(f.exists() for f in files) or files[0].read_bytes().startswith(b"version https://git-lfs"):
        pytest.skip("EXP-0149 / EXP-0150 selections not present")
    today = json.loads(json.dumps(p.selection_pins(horizon=100, dry_run=False, splits=list(p.SPLITS),
                                                   sizes=list(p.SIZES), families=None, regimes=list(p.REGIMES),
                                                   scale=1)))
    for f in files:
        doc, _ = p.load_selection(f)
        assert {k: v for k, v in doc["pins"].items() if k != "source"} == today, f
        assert p.rule_of(doc["pins"]) == "r9"


def test_wave_two_under_ruling_9_on_a_roster_with_k5x(tmp_path: Path) -> None:
    """R10 ruling 9: with k5_rf5x in the roster, W2 = the wave-1 winners, every k5_rf5x member and both k5_rf5
    selection members; entity_planner members only through wave 1 (or the list). The roster without k5_rf5x (the test
    above) keeps ruling 17's set. The 121-member draft has all of them."""
    from tokenomics.eval.gate_cli import run_screen
    from tokenomics.eval.roster import (WAVE2_ALWAYS_R9, WAVE2_ALWAYS_R10, Roster, RosterMember, build_roster_v3,
                                        contract_for, is_stochastic)

    assert WAVE2_ALWAYS_R10 == WAVE2_ALWAYS_R9 + (K5X_MS, K5X_MWW)
    assert set(WAVE2_ALWAYS_R10) <= set(build_roster_v3().member_ids)
    _run(tmp_path / "x", lambda w, k, m: BY_K.get(k, (0.8, False)))
    p.write_draft(tmp_path / "x" / p.SELECTION_FILE, tmp_path / "d.json", allow_dry_run=True)
    reg = load_registry(tmp_path / "d.json")
    pairs = (("entity_planner", "round_robin"), ("entity_planner", "makeable_split"), ("stock_aware", "proportional"),
             (p.K5, "makeable_split"), (p.K5, "makeable_weighted_whole"), (p.K5X, "makeable_split"),
             (p.K5X, "makeable_weighted_whole"), (p.K5X, "round_robin"))
    roster = Roster(name="roster-v3-test", replicates=2, members=tuple(
        RosterMember(a, o, contract_for(a, o), is_stochastic(a, o)) for a, o in pairs))

    def run(job: dict) -> dict[str, str]:
        u = 100.0 if job["subject"] == "entity_planner/round_robin" else 50.0
        row = row_to_dict(EpisodeRow(
            world=job["world"], size=job["size"], regime=job["regime"], episode=job["episode"],
            subject=job["subject"], replicate=job["replicate"], units=u, dead=False,
            demand_digest=f"d-{job['world']}-{job['episode']}", r_start=1.0, r_end=0.9,
            consumer_fill_rate={"c0": 0.5}, ordered_units=200.0, fulfilled_units=u))
        return {**row, **{c: job[c] for c in ("fund_mechanism", "partial_delivery") if c in job}}

    out = tmp_path / "screen"
    run_screen(out_dir=out, horizon=12, workers=1, registry=reg, roster=roster, dry_run=True, member_waves="v3",
               worlds_per_family=1, episodes_per_world=1, run_job_fn=run, log=lambda s: None)
    w1, w2 = json.loads((out / "spec.json").read_text())["member_waves"]
    # R10 ruling 9: every k5_rf5x member + both k5_rf5 members + the wave-1 winner; entity_planner/makeable_split
    # (no winner) is no longer always in
    assert set(w2["members"]) == {"entity_planner/round_robin", *WAVE2_ALWAYS_R9, f"{p.K5X}/makeable_split",
                                  f"{p.K5X}/makeable_weighted_whole", f"{p.K5X}/round_robin"}


def test_the_screen_names_the_members_behind_x_per_cell() -> None:
    """R10 ruling 6: per family x size x regime, the episodes each member sets the hindsight baseline on and those
    whose run-down is at or below the family's X."""
    from types import SimpleNamespace

    from tokenomics.eval.gate import EpisodeBest
    from tokenomics.eval.gate_cli import x_members

    e = lambda f, z, r: SimpleNamespace(family=f, size=z, regime=r)  # noqa: E731
    entries = {"a": e("ws_loaded", 12, "calm"), "b": e("ws_loaded", 12, "calm"), "c": e("ws_loaded", 42, "shocked")}
    b = lambda w, ep, m, rd: EpisodeBest(world=w, size=entries[w].size, episode=ep, member=m, units=1.0,  # noqa: E731
                                         run_down=rd, fill_rates=(0.9,), fill=0.9)
    bests = [b("a", 1, K5X_MS, 0.70), b("a", 2, f"{p.K5}/makeable_split", 0.80), b("b", 1, K5X_MS, 0.72),
             b("c", 1, K5X_MWW, 0.60)]
    cals = [SimpleNamespace(family="ws_loaded", calibration=SimpleNamespace(x=0.72))]
    out = x_members(bests, entries, cals)  # type: ignore[arg-type]
    assert out == [
        {"family": "ws_loaded", "size": 12, "regime": "calm", "x": 0.72, "episodes": 3,
         "argmax": {K5X_MS: 2, f"{p.K5}/makeable_split": 1}, "at_or_below_x": {K5X_MS: 2}},
        {"family": "ws_loaded", "size": 42, "regime": "shocked", "x": 0.72, "episodes": 1,
         "argmax": {K5X_MWW: 1}, "at_or_below_x": {K5X_MWW: 1}}]


def test_staged_and_full_keep_the_same_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R10 ruling 8: reading the members in stages keeps exactly the full rule's set (gates and reserves, in draw
    order) on fills with deaths, line hits by each member and floor drops; only the labels and fills of dropped
    candidates may differ, and they name the members played."""
    import random as rnd
    from dataclasses import replace as dc_replace

    gen = rnd.Random(7)
    table = {(k, m): (gen.choice([0.3, 0.6, 0.8, 0.9, 0.95]), gen.random() < 0.08)
             for k in range(80) for m in (K5X_MS, K5X_MWW, RND_MS)}
    fill = lambda k, m: table[(k, m)]  # noqa: E731
    staged, sjobs = _run10(tmp_path / "s", fill)
    monkeypatch.setitem(p.RULES, "r10", dc_replace(p.R10, staged=False))
    full, fjobs = _run10(tmp_path / "f", fill)
    for a, b in zip(staged["cells"], full["cells"]):
        assert [x["candidate"] for x in a["gates"]] == [x["candidate"] for x in b["gates"]]
        assert [x["candidate"] for x in a["reserves"]] == [x["candidate"] for x in b["reserves"]]
    assert len(sjobs) < len(fjobs)
    assert staged["pins"]["evaluation"] == "staged" and "evaluation" not in full["pins"]


def test_a_staged_drop_names_the_members_played_and_plays_no_more(tmp_path: Path) -> None:
    """Candidate 0: k5_rf5x x makeable_split reaches the line -> dropped after one member (3 jobs). Candidate 1: the
    MWW member dies -> dropped after two (9 jobs). Candidate 2 plays all three. The lock and the spec say staged; the
    spec reports per cell the keep rate and the unread rest of the stream."""
    def fill(k: int, m: str) -> tuple[float, bool]:
        if k == 0:
            return (0.95, False) if m == K5X_MS else (0.5, False)
        if k == 1:
            return 0.8, m == K5X_MWW
        return 0.8, False

    out = tmp_path / "d"
    doc, jobs = _run10(out, fill)
    per = {}
    for j in jobs:
        per.setdefault(int(j["world"].rsplit("-c", 1)[1]), set()).add(j["subject"])
    assert per[0] == {K5X_MS} and per[1] == {K5X_MS, K5X_MWW} and per[2] == {K5X_MS, K5X_MWW, RND_MS}
    rows = {int(r["candidate"]): r for r in __import__("csv").DictReader((out / p.CANDIDATES_FILE).open())
            if r["played"] == "True"}
    assert rows[0]["decision"] == "line" and rows[1]["decision"] == "death" and rows[2]["decision"] == "kept"
    c, = doc["cells"]
    assert c["gates"][0]["members_played"] == [K5X_MS, K5X_MWW, RND_MS] and c["gates"][0]["staged_stop"] is False
    assert json.loads((out / p.LOCK_FILE).read_text())["evaluation"] == "staged"
    rep, = json.loads((out / "spec.json").read_text())["result"]["cells"]
    assert rep["read"] >= c["candidates_used"] and rep["read"] == len(rows)  # a wave may read past the fill
    assert rep["kept"] == sum(r["decision"] == "kept" for r in rows.values()) and rep["staged_stops"] == 2
    assert rep["keep_rate"] == pytest.approx(rep["kept"] / rep["read"]) and rep["unread"] == len(
        [d for d in p.draws("development", "ws_loaded", 12, "calm") if d.candidate is not None]) - rep["read"]
    r9 = _run(tmp_path / "r9", lambda w, k, m: BY_K.get(k, (0.8, False)))
    assert "evaluation" not in json.loads((tmp_path / "r9" / p.LOCK_FILE).read_text()) and "keep_rule" not in r9["pins"]


def test_a_roster_missing_a_k5_rf5_selection_member_is_still_refused(tmp_path: Path) -> None:
    """dbd2cedd review 1: only the R10 additions are skipped when absent; a roster without a `WAVE2_ALWAYS_R9` member
    is refused as before."""
    from tokenomics.eval.gate_cli import run_screen
    from tokenomics.eval.roster import Roster, RosterMember, contract_for, is_stochastic

    _run(tmp_path / "x", lambda w, k, m: BY_K.get(k, (0.8, False)))
    p.write_draft(tmp_path / "x" / p.SELECTION_FILE, tmp_path / "d.json", allow_dry_run=True)
    reg = load_registry(tmp_path / "d.json")
    pairs = (("entity_planner", "round_robin"), (p.K5, "makeable_split"))  # k5_rf5 x MWW missing
    roster = Roster(name="roster-v3-test", replicates=2, members=tuple(
        RosterMember(a, o, contract_for(a, o), is_stochastic(a, o)) for a, o in pairs))

    def run(job: dict) -> dict[str, str]:
        row = row_to_dict(EpisodeRow(
            world=job["world"], size=job["size"], regime=job["regime"], episode=job["episode"],
            subject=job["subject"], replicate=job["replicate"], units=50.0, dead=False,
            demand_digest=f"d-{job['world']}-{job['episode']}", r_start=1.0, r_end=0.9,
            consumer_fill_rate={"c0": 0.5}, ordered_units=200.0, fulfilled_units=50.0))
        return {**row, **{c: job[c] for c in ("fund_mechanism", "partial_delivery") if c in job}}

    with pytest.raises(ValueError, match="not in roster"):
        run_screen(out_dir=tmp_path / "screen", horizon=12, workers=1, registry=reg, roster=roster, dry_run=True,
                   member_waves="v3", worlds_per_family=1, episodes_per_world=1, run_job_fn=run, log=lambda s: None)


def test_resuming_under_another_keep_rule_names_it(tmp_path: Path) -> None:
    """dbd2cedd review 2: an r9 directory resumed without --rule r9 is refused naming the rule it was run under."""
    out = tmp_path / "r9"
    _run(out, lambda w, k, m: BY_K.get(k, (0.8, False)))
    with pytest.raises(ValueError, match="keep rule 'r9'; pass --rule r9"):
        p.run(out, workers=1, horizon=12, dry_run=True, splits=["development"], sizes=[12], regimes=["calm"], scale=8,
              rule="r10", run_job_fn=_stub(lambda w, k, m: (0.8, False)), log=lambda s: None)


def test_wave2_members_without_the_planner_rule() -> None:
    from tokenomics.eval.roster import DevRow, Roster, RosterMember, contract_for, is_stochastic, wave2_members

    pairs = (("entity_planner", "round_robin"), ("stock_aware", "proportional"), (p.K5X, "makeable_split"))
    roster = Roster(name="t", replicates=2, members=tuple(
        RosterMember(a, o, contract_for(a, o), is_stochastic(a, o)) for a, o in pairs))
    rows = [DevRow("w", "development", 12, 1, m.id, 100.0 if m.producing == "stock_aware" else 10.0)
            for m in roster.members]
    assert wave2_members(roster, rows, (K5X_MS,), planner_always=False) == (K5X_MS, "stock_aware/proportional")
    assert "entity_planner/round_robin" in wave2_members(roster, rows, (K5X_MS,))


def test_the_list_tool_takes_the_line_0_99() -> None:
    from tokenomics.eval import wave2_extra as w

    assert 0.99 in w.THRESHOLDS
