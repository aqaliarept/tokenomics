"""add-champion-iteration-2 1.1 (D2): the champion's headroom map. The sample (256 + 96 + 32 worlds, reserved in the
newest tier with no seed another source holds, the one clashing draw excluded), the jobs under set v4's rule values,
the classes, the labeller's subset, the readings, a real run refused with a filter, and a horizon-12 dry run valid with
recompute MATCH."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tokenomics.eval import champion2_map as M
from tokenomics.eval import champion2_worlds as W


def _pointer(p: Path) -> bool:
    return not p.is_file() or p.read_bytes()[:3] == b"ver"


def test_the_sample_and_its_reservation() -> None:
    from tokenomics.train.order_es_worlds import every_reserved_seeds, post_v29_reserved_seeds

    pts = M.points()
    assert [len([p for p in pts if M.cell_of(p) == c]) for c in ("space12", "heavy12", "heavy42")] == [256, 96, 32]
    assert len({p.world_id for p in pts}) == len(pts)
    assert all(M.load_of(p) > 9.1 for p in pts if W.sample_of(p) == "heavy")
    assert {M.regime_of(p) for p in pts if W.sample_of(p) == "heavy"} == {"calm", "shocked"}
    tier = post_v29_reserved_seeds()
    assert tier[W.SOURCE] == W.reserved_seeds()
    assert W.clashes() == []
    # the excluded draw: its episode seed is another source's, and it is not a kept draw
    from tokenomics.eval import gate_v4_worlds as V

    (size, regime, index), = W.EXTERNAL_CLASH
    draw = V._draw(W.heavy_stream(regime), size, regime, W.HEAVY_POOL[size], tuple(sorted(V.HEAVY_RANGES.items())))
    p = next(q for q in draw if q.index == index)
    others = set().union(*(s for k, s in every_reserved_seeds().items() if k != W.SOURCE))
    assert W.episode_of(p) in others and p.world_id not in {q.world_id for q in pts}


def test_the_jobs_play_set_v4s_rule_values() -> None:
    from tokenomics.eval import buffer_check as B
    from tokenomics.eval import gate_cli as g
    from tokenomics.eval.roster import Roster, RosterMember

    for size in (12, 42):  # V4_HEAVY_RULES = what registry v4 stamps on its worlds (`gate_cli.build_jobs`)
        e = next(x for x in B.registry().entries if x.size == size)
        (j,) = [j for j in g.build_jobs([e], Roster(name="one", replicates=1, members=(
            RosterMember("entity_planner", "makeable_split", "joint_stack", False),)), "rebuilt",
                                   episodes_per_world=1) if j["subject"] == g.CANDIDATE]
        assert {k: j[k] for k in M.rules(size)} == M.rules(size)
    pts = M.points()
    for p in (pts[0], next(q for q in pts if q.size == 42)):
        js = M.jobs_for(p)
        assert len(js) == 6 and len({j["key"] for j in js}) == 6
        assert [j["kind"] for j in js] == ["arm"] + ["member"] * 5
        assert js[0]["arm"] == "s7" and js[0]["s7_models"] == str(M.S7_PT)
        for j in js:
            assert j["warmup_cycles"] == 30 and j["fund_mechanism"] == "spend_receipts" and j["fund_use"] == "asked"
            assert j["partial_delivery"] == "by_part" and j["replenish_bound"] == "headroom"
            assert j["accept_slots"] == ("256/96/96" if p.size == 12 else "2048/128/96")


def test_the_classes_and_the_labeller_subset() -> None:
    assert [M.class_of(False, f) for f in (0.98, 0.979, 0.95, 0.949)] == ["full", "near", "near", "room"]
    assert M.class_of(True, 1.0) == "dead" and M.class_of(False, None) == "no_orders"
    ws = [{"world": f"w{i}", "size": 12, "dead": i == 0, "fill": 0.5} for i in range(30)] + \
         [{"world": "ok", "size": 12, "dead": False, "fill": 0.96}, {"world": "x42", "size": 42, "dead": False,
                                                                     "fill": 0.9}]
    sub = M.labeller_subset(ws)
    assert len(sub[12]) == 16 and "w0" not in sub[12] and "ok" not in sub[12] and sub[42] == ["x42"]
    assert sub == M.labeller_subset(list(reversed(ws)))  # the order is the hash's, never the input's


def test_the_readings() -> None:
    rows = [{"kind": "consumer", "grp": "rejected:declined", "unfilled": 70}, {"kind": "consumer", "grp": "x",
                                                                               "unfilled": 30},
            {"kind": "replenishment", "grp": "y", "unfilled": 999}]
    ll = M.leading_loss(rows)
    assert ll["leading"] == "rejected:declined" and abs(ll["lead"] - 0.4) < 1e-9
    assert M.leading_loss([{"kind": "consumer", "grp": "a", "unfilled": 52}, {"kind": "consumer", "grp": "b",
                                                                              "unfilled": 48}])["leading"] == "none"
    worlds = [{"world": "a", "aw_units": 90.0}, {"world": "b", "aw_units": 300.0}]
    t = M.teacher_reading(worlds, {12: ["a", "b"], 42: []}, {"a": 100.0, "b": 300.0})
    # the equal-weight mean of the per-world ratios decides (0.95), the pooled ratio (390 / 400) is reported
    assert t["12"]["reading"] == "labeller_ahead" and abs(t["12"]["ratio"] - 0.95) < 1e-9
    assert abs(t["12"]["pooled_ratio"] - 0.975) < 1e-9
    assert M.teacher_reading(worlds, {12: ["b"]}, {"b": 300.0})["12"]["reading"] == "labeller_level"
    assert t["42"]["reading"] == "undefined"


def test_the_labeller_at_42_is_priced_from_both_families() -> None:
    import hashlib
    import statistics

    stats = []
    for rel, sha in M.LABELLER42_ROWS.values():
        p = M.REPO / rel
        if _pointer(p):
            pytest.skip("the labeller's recorded rows are LFS pointers here")
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sha
        s = [float(r["seconds"]) for r in map(json.loads, p.read_text().splitlines())
             if r.get("kind") == "labeller" and int(r["size"]) == 42]
        stats.append((statistics.fmean(s), max(s)))
    assert M.LABELLER42_S == (round(max(a for a, _ in stats), 1), round(max(b for _, b in stats), 1))


def test_labeller_short_beside_the_reading() -> None:
    worlds = [{"world": "a", "aw_units": 90.0}, {"world": "b", "aw_units": 300.0}]
    t = M.teacher_reading(worlds, {12: ["a", "b"]}, {"a": 100.0, "b": None}, {12: 2})
    assert t["12"]["count"] == "labeller_short" and t["12"]["played"] == ["a"] and t["12"]["missing"] == ["b"]
    t = M.teacher_reading(worlds, {12: ["a", "b"]}, {"a": 100.0, "b": 300.0}, {12: 2})
    assert t["12"]["count"] == "labeller_complete"


def test_a_real_run_refuses_a_filter(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="need --dry-run"):
        M.run(tmp_path / "x", workers=1, type_="ccx33", source_commit="a" * 40, dataset="d", filters={"space": 1},
              log=lambda s: None)
    with pytest.raises(ValueError, match="40-hex"):
        M.run(tmp_path / "x", workers=1, type_="ccx33", source_commit="", dataset="d", log=lambda s: None)
    assert not (tmp_path / "x").exists()


def test_a_dry_run_is_valid_and_recomputes(tmp_path: Path) -> None:
    if _pointer(M.S7_PT) or _pointer(M.HEAD) or _pointer(M.S6):
        pytest.skip("checkpoints are LFS pointers here")
    out = tmp_path / "map"
    code = M.run(out, workers=1, type_="ccx33", source_commit="", dataset="c2map-test", dry_run=True, horizon=12,
                 warmup=4, filters={"space": 1, "heavy12": 3, "heavy42": 0}, labeller_n={12: 2, 42: 0},
                 log=lambda s: None)
    assert code == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["status"] == "valid" and doc["dataset_problems"] == [] and len(doc["worlds"]) == 4
    assert sum(doc["sizes"]["12"]["classes"].values()) == 4
    assert doc["labeller"]["12"]["played"]  # the labeller played on its subset, its units from the events
    tables = json.loads((out / "tables.json").read_text())
    assert {"cuts12", "other12", "tier12", "cap12", "reason12", "lost12"} <= set(tables)
    assert M.recompute(out) == []
    sub = json.loads((out / "labeller_subset.json").read_text())
    (out / "labeller_subset.json").write_text(json.dumps({k: v[:-1] for k, v in sub.items()}))
    assert any("re-derived" in p for p in M.recompute(out))  # the review: the subset re-derived from s7's rows
