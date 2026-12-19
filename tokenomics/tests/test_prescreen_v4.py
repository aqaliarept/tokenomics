"""add-gate-v4 D12 / ruling 16, task 8.1 (`eval/prescreen_v4.py`, `eval/gate_v4_worlds.py`, `eval/registry.py`): the
selection streams (ranges, the 13.6 floor, fresh streams, the excluded draws, the seeds reserved in the newest tier);
keep rule `r11` (members, survivors, staged, under W; refused on the v3 streams); the candidates (the set's rule values,
the slots, W); the cells (v3's counts, 2 reserves, 8 x budget); the staged decision after W; the ratio trim; the size
rule; the registry admitting `ws_heavy` (a draft from a selection, its checks, v3 unchanged); a small run with
recompute."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tokenomics.eval import gate as G
from tokenomics.eval import gate_v4_worlds as V
from tokenomics.eval import prescreen as PS
from tokenomics.eval import prescreen_v4 as P
from tokenomics.eval import registry as R

REPO = Path(__file__).resolve().parents[2]
REGISTRY_V3 = REPO / "tokenomics/tokenomics/eval/registry/worlds_v3.json"  # named literally


def test_the_selection_streams() -> None:
    for split in V.SELECT_SPLITS:
        for size in V.HEAVY_SIZES:
            for regime in V.REGIMES:
                pool = V.select_pool(split, size, regime)
                assert len(pool) == V.SELECT_POOL and pool[0].atlas == f"gate-v4-ws_heavy-{split}-{regime}"
                cands = V.select_candidates(split, size, regime)
                assert 0.45 < len(cands) / len(pool) < 0.55  # the conditioned form: about half pass the floor
                assert all(V.load_of(p) > 13.6 and 0.25 <= p.levers.capacity_scale <= 0.5
                           and 1.7 <= p.levers.k_c <= 8 and 1.7 <= p.levers.m_q <= 8 for p in cands)
                assert all(p.levers.shocks == (regime == "shocked") for p in pool)
                assert regime == "calm" or all(p.levers.pattern == "drift" for p in pool)
    calm = V.select_pool("development", 12, "calm")
    assert len({p.levers.pattern for p in calm}) >= 5  # ruling 15: the calm pattern is the sampler's
    corner = {p.world_id for s in V.HEAVY_SIZES for p in V.heavy_points(s)}  # EXP-0187's worlds are never drawn again
    assert not corner & {p.world_id for sp in V.SELECT_SPLITS for s in V.HEAVY_SIZES for r in V.REGIMES
                         for p in V.select_pool(sp, s, r)}


def test_the_excluded_draws_and_the_reserved_seeds() -> None:
    from tokenomics.train import order_es_worlds as O

    others = set().union(*[s for k, s in O.every_reserved_seeds().items() if k != V.SELECT_SOURCE])
    external = {(sp, z, r, p.index) for sp in V.SELECT_SPLITS for z in V.HEAVY_SIZES for r in V.REGIMES
                for p in V.select_pool(sp, z, r) if set(V._seeds_of(p, r)) & others}
    assert external == set(V.SELECT_EXTERNAL_CLASH)  # the pinned clash re-derived from the reserved sources
    assert set(V.SELECT_EXTERNAL_CLASH) <= V.excluded_draws()
    seeds = V.select_seeds()
    assert O.post_v29_reserved_seeds()[V.SELECT_SOURCE] == seeds and seeds <= O.training_reserved_union()
    assert not seeds & others and P.seed_problems() == []
    for split, size, regime, index in V.excluded_draws():
        assert index not in {p.index for p in V.select_candidates(split, size, regime)}


def test_the_keep_rule() -> None:
    r = PS.RULES["r11"]
    assert r.member_ids == ("entity_planner_buyahead_k5_rf5_ex_nocap/makeable_split",
                            "entity_planner_buyahead_k5_rf5_ex/random")
    assert [n for *_, n in r.members] == [1, 2] and set(r.survivors) == set(r.member_ids)
    assert r.staged and r.budget_factor == 8
    assert "r11" not in PS.V3_RULES
    with pytest.raises(ValueError, match="for the v3 streams"):
        PS.run(Path("/nonexistent"), workers=1, dry_run=True, rule="r11")


def test_the_candidates_and_the_cells() -> None:
    cells = P.plan(P.SPLITS, P.SIZES, P.REGIMES, 1)
    counts = {(c.split, c.size, c.regime): c.target for c in cells}
    assert counts[("development", 12, "calm")] == 8 and counts[("development", 42, "shocked")] == 4
    assert counts[("sealed", 12, "calm")] == 16 and counts[("sealed", 42, "shocked")] == 8
    assert P.RESERVES == {12: 2, 42: 2} and all(c.reserves == 2 for c in cells)
    assert all(c.budget == 8 * (c.target + c.reserves) for c in cells)
    c = next(c for c in cells if (c.split, c.size, c.regime) == ("development", 42, "shocked"))
    e = P.candidate_entry(c.split, c.size, c.regime, c.candidates[0])
    assert e.family == "ws_heavy" and e.warmup_cycles == 30 and e.accept_slots == (2048, 128, 96)
    assert e.fund_use == "asked" and e.partial_delivery == "by_part" and e.fund_mechanism == "spend_receipts"
    assert e.generator["params"]["shock_profile"] == "shocks-i" and len(e.episode_seeds) == 3
    js = PS.selection_jobs(e, "r11")
    assert len(js) == 9 and all(j["warmup_cycles"] == 30 and j["accept_slots"] == "2048/128/96" for j in js)
    assert len(PS.selection_jobs(e, "r11", 1)) == 6


def _row(world: str, subject: str, ep: int, rep: int, aw: int, dead: bool = False) -> G.EpisodeRow:
    return G.EpisodeRow(world=world, size=12, regime="calm", episode=ep, subject=subject, replicate=rep,
                        units=float(aw), dead=dead, demand_digest="d", r_start=1.0, r_end=1.0,
                        consumer_fill_rate={"c": 0.5}, ordered_units=200.0, fulfilled_units=float(aw + 50),
                        warmup_cycles=30, aw_ordered_units=100, aw_units=aw, aw_orders_placed=10, aw_orders_full=1,
                        aw_orders_partial=0, aw_partial_units=0, aw_fill_rate={"c": aw / 100}, start_ordered_units=100,
                        start_units=50, pre_ordered_units=20, pre_units=10)


def test_the_staged_decision_reads_after_the_warm_up() -> None:
    a, b = PS.R11.member_ids
    first = [_row("w", a, ep, 0, 96) for ep in (1, 2, 3)]
    dec, _ = P.judge_stage(first, "calm")  # 0.96 after W (the whole episode reads 0.73): at the line, stopped
    assert dec["decision"] == PS.LINE and dec["staged_stop"]
    low = [_row("w", a, ep, 0, 70) for ep in (1, 2, 3)]
    dec, stage = P.judge_stage(low, "calm")
    assert dec is None and stage == 1  # the second member plays next
    both = low + [_row("w", b, ep, r, 60) for ep in (1, 2, 3) for r in (0, 1)]
    dec, _ = P.judge_stage(both, "calm")
    assert dec["decision"] == PS.KEEP and dec["best_fill"] == pytest.approx(0.70)
    dead = low[:2] + [_row("w", a, 3, 0, 70, dead=True)]
    assert P.judge_stage(dead, "calm")[0]["decision"] == PS.DEATH


def test_the_rising_flag_reads_the_first_best_member_on_a_tie() -> None:
    a, b = PS.R11.member_ids
    c = P.plan(("development",), (42,), ("calm",), 8)[0]
    d = c.candidates[0]
    c.decisions[d.candidate] = {"fills": {b: 0.8, a: 0.8}, "decision": PS.KEEP}
    assert P.rising(c, d, {}, {}, "t")["best_member"] == a  # 42: rising None, the member still named


def test_the_ratio_trim() -> None:
    def cell(regime: str, n: int, target: int) -> dict:
        return {"split": "development", "size": 12, "regime": regime, "target_gates": target, "target_reserves": 2,
                "gates": [{"index": i} for i in range(n)], "reserves": [{"index": 99}], "trimmed": 0,
                "short_gates": target - n, "short": False}

    cells = [cell("calm", 3, 8), cell("shocked", 4, 4)]
    short = P.trim(cells)
    assert len(cells[1]["gates"]) == 1 and cells[1]["trimmed"] == 3 and [x["index"] for x in cells[1]["reserves"]] == [1, 2, 3, 99]
    assert short and cells[0]["short"]
    assert cells[1]["short_gates"] == 3 and cells[1]["short_reserves"] == 0  # 4 reserves held: none short (the review)
    assert cells[0]["short_gates"] == 5 and cells[0]["short_reserves"] == 1


def test_the_size_rule() -> None:
    cells = P.plan(P.SPLITS, P.SIZES, P.REGIMES, 1)
    a, b = PS.R11.member_ids
    secs = [{"size": str(s), "subject": m, "seconds": str(t)} for s, ta, tb in ((12, 5.0, 4.7), (42, 34.0, 29.0))
            for m, t in ((a, ta), (b, tb))]
    sp = P.size_plan(cells, secs)
    assert sp["run"] and 10 < sp["estimate_vcpu_h"] < P.ALLOWANCE and sp["stop_vcpu_h"] == pytest.approx(1.5 * sp["estimate_vcpu_h"], abs=2e-3)
    assert P.ALLOWANCE == 18.0 and sp["timing_extra_s"] > 0
    heavy = [x | {"seconds": str(4 * float(x["seconds"]))} for x in secs]
    assert not P.size_plan(cells, heavy)["run"]
    assert not P.size_plan(cells, secs[:2])["run"]  # no seconds at 42: no run


def _selection(n: int = 2) -> dict:
    cells = []
    for split, size, regime in (("development", 12, "calm"), ("development", 12, "shocked")):
        cands = V.select_candidates(split, size, regime)[:n + 1]
        items = [{"candidate": k, "index": p.index} for k, p in enumerate(cands)]
        cells.append({"split": split, "size": size, "regime": regime, "gates": items[:n if regime == "calm" else 1],
                      "reserves": items[n if regime == "calm" else 1:]})
    return {"cells": cells}


def test_the_registry_admits_ws_heavy() -> None:
    v3 = R.load_registry(REGISTRY_V3)
    reg = R.draft_worlds_v4_heavy(v3, _selection(), "a" * 64)
    again = R.registry_from_dict(json.loads(reg.to_json()))
    again.check_replay()
    assert again.version == reg.version and again.warmup_cycles == 30
    assert again.accept_slots == {12: (256, 96, 96), 42: (2048, 128, 96)}
    fams = {e.family for e in again.entries}
    assert fams == {"sparse_wide", "ws_heavy"}  # ws_loaded and ws_wide leave the set
    assert {e.status for e in again.entries if e.family == "sparse_wide"} == {"guard", "reserve"}
    h = [e for e in again.entries if e.family == "ws_heavy"]
    assert [e.id for e in h] == ["dev-ws_heavy-12-calm-00", "dev-ws_heavy-12-calm-01", "dev-ws_heavy-12-calm-r0",
                                 "dev-ws_heavy-12-shocked-00", "dev-ws_heavy-12-shocked-r0", "dev-ws_heavy-12-shocked-r1"]
    assert {len(e.episode_seeds) for e in h if e.regime == "shocked"} == {10}
    assert any(e.generator["params"]["levers"]["pattern"] != "cyclic" for e in h if e.regime == "calm")


def test_the_registry_refuses_a_bad_ws_heavy_entry() -> None:
    v3 = R.load_registry(REGISTRY_V3)
    reg = R.draft_worlds_v4_heavy(v3, _selection(), "a" * 64)
    e = next(x for x in reg.entries if x.id == "dev-ws_heavy-12-calm-00")
    others = [x for x in reg.entries if x.id != e.id]

    def remake(entry: R.WorldEntry, name: str = "worlds-v4") -> R.Registry:
        return replace(reg, name=name, entries=tuple(others + [entry]))

    lv = dict(e.generator["params"]["levers"]) | {"k_c": 1.8, "m_q": 2.0}  # load 3.6: below the floor
    with pytest.raises(ValueError, match="outside ws_heavy"):
        remake(replace(e, generator={"generator": "world_space", "params": e.generator["params"] | {"levers": lv}}))
    with pytest.raises(ValueError, match="not the draw.s registry episode seeds"):
        remake(replace(e, episode_seeds=(1, 2, 3)))
    with pytest.raises(ValueError, match="prefix of the draw.s registry episode seeds"):  # a dry run's scope
        remake(replace(e, episode_seeds=(1, 2, 3)), name="worlds-v4" + R.DRY_SCOPE_SUFFIX)
    rec = dict(e.region["record"]) | {"fund_use": None}
    with pytest.raises(ValueError, match="world record names fund_use"):
        remake(replace(e, region=e.region | {"record": rec}))
    rec = {k: v for k, v in e.region["record"].items() if k != "config_sha256"}
    with pytest.raises(ValueError, match="no config_sha256"):
        remake(replace(e, region=e.region | {"record": rec}))
    with pytest.raises(ValueError, match="from registry v4 on"):
        remake(e, name="worlds-v3")


def test_registry_v3_is_unchanged() -> None:
    v3 = R.load_registry(REGISTRY_V3)
    assert v3.version == R.registry_from_dict(json.loads(REGISTRY_V3.read_text())).version
    assert not any(e.family == "ws_heavy" for e in v3.entries)
    assert v3.coverage_problems() == R.registry_from_dict(json.loads(REGISTRY_V3.read_text())).coverage_problems()


def test_a_small_run_and_recompute(tmp_path: Path) -> None:
    out = tmp_path / "pre"
    code = P.run(out, workers=1, horizon=40, dry_run=True, splits=("development",), sizes=(12,),
                 regimes=("calm",), scale=8, max_candidates=1, log=lambda s: None)
    assert code == 0
    doc = json.loads((out / "selection.json").read_text())
    assert doc["format"] == P.FORMAT and len(doc["cells"]) == 1
    sizes = json.loads((out / "sizes.json").read_text())
    assert set(sizes["seconds"]) == {f"12|{m}" for m in PS.R11.member_ids}
    assert P.recompute(out) == []


SELECTION_0188 = REPO / "experiments/EXP-0188-gate-v4-prescreen/artifacts/selection.json"  # named literally
LOCK_0188 = REPO / "experiments/EXP-0188-gate-v4-prescreen/artifacts/selection_lock.json"


def test_the_committed_v4_draft_is_the_lock_s(tmp_path: Path) -> None:
    """add-gate-v4 ruling 17: `registry.REGISTRY_V4_DRAFT` is the draft `prescreen_v4 --mode draft` builds from EXP-0188's
    locked selection, byte for byte, with the recorded version."""
    for f in (SELECTION_0188, LOCK_0188):
        if f.read_bytes()[:40].startswith(b"version https://git-lfs"):
            pytest.skip(f"{f.name} is an LFS pointer here")
    out = tmp_path / "draft.json"
    assert P.write_draft(SELECTION_0188, out) == R.REGISTRY_V4_DRAFT_VERSION
    assert out.read_bytes() == R.REGISTRY_V4_DRAFT.read_bytes()
    reg = R.load_registry(R.REGISTRY_V4_DRAFT)
    assert sum(e.family == "ws_heavy" for e in reg.entries) == 88 and reg.coverage_problems() == []


def test_a_real_v4_registry_with_a_cut_seed_list_is_refused() -> None:
    """The 9.2 review: a `ws_heavy` entry's episode seeds are the draw's registry seeds whole; a prefix (a dry run's
    episode cut) is admitted only on a dry run's derived scope (`...-dry-run`)."""
    from dataclasses import replace

    import pytest

    from tokenomics.eval import registry as R

    reg = R.load_registry(R.REGISTRY_V4_DRAFT)
    i = next(k for k, e in enumerate(reg.entries) if e.family == "ws_heavy")
    cut = list(reg.entries)
    cut[i] = replace(cut[i], episode_seeds=cut[i].episode_seeds[:1])
    with pytest.raises(ValueError, match="not the draw's registry episode seeds"):
        replace(reg, entries=tuple(cut))
    replace(reg, name=reg.name + R.DRY_SCOPE_SUFFIX, entries=tuple(cut))  # a dry run's scope keeps the cut
