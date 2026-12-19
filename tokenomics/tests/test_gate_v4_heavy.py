"""add-gate-v4 D11 / ruling 13, task 7.1 (`eval/gate_v4_heavy.py`, `eval/gate_v4_worlds.py`): the leaf module holds the
probe's worlds and seeds unchanged and imports only `world_space`; the `ws_heavy` sampler (ranges, load filter, the two
regimes' patterns, draw order, seeds reserved in the newest tier and disjoint from every other source); the jobs (eight
arms, the family's slots, v4 rules, W = 30); the labeller's order; the classes and the reading (`family_stands` /
`family_thin`, the no-refusal member's share); the slot check; the size rule; a small run with recompute."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from tokenomics.eval import gate as G
from tokenomics.eval import gate_v4_heavy as H
from tokenomics.eval import gate_v4_probe as P
from tokenomics.eval import gate_v4_worlds as V

REPO = Path(__file__).resolve().parents[2]
# inputs named literally (the suite selector ships their LFS content to a worker)
S6 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt"
HEAD = REPO / "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt"
LEAF = REPO / "tokenomics/tokenomics/eval/gate_v4_worlds.py"


def test_the_leaf_module_holds_the_probe_unchanged_and_imports_only_world_space() -> None:
    assert V.PROBE_SOURCE == P.RESERVED_SOURCE and V.probe_seeds() == P.probe_seeds()
    assert [p.world_id for p in V.probe_points()] == [p.world_id for p in P.sample(P.N_WORLDS)]
    assert V.probe_episode(V.probe_points()[3]) == P.episode_of(P.sample(P.N_WORLDS)[3])
    tree = ast.parse(LEAF.read_text())
    mods = {(n.module or "") for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level}
    assert mods == {"world_space"}  # DIAGNOSTICS 69: a driver's edit leaves the seed tier unaffected


def test_the_sampler() -> None:
    for s in V.HEAVY_SIZES:
        for r in V.REGIMES:
            pool, kept = V.heavy_pool(s, r), V.heavy_kept(s, r)
            assert len(pool) == V.POOL[s] and len(kept) == V.TARGET[s]
            assert kept == [p for p in pool if V.load_of(p) > V.LOAD_MIN][:V.TARGET[s]]  # draw order
            assert 0.40 < V.pass_share(s, r) < 0.60  # expected 0.50
            for p in pool:
                lv = p.levers
                assert 9.1 / 8 <= lv.k_c <= 8 and 9.1 / 8 <= lv.m_q <= 8 and 0.25 <= lv.capacity_scale <= 0.5
                assert lv.shocks == (r == "shocked") and lv.pattern == (V.PATTERN_OF[r] or lv.pattern)
                assert r == "calm" or lv.pattern == "drift"
                assert (lv.shock_rate, lv.hit_magnitude, lv.outage_duration) == (1.0, 0.45, 3)  # shocks-i
            assert {p.levers.choice for p in kept} <= set(V.CHOICES[s])
    assert {p.world_id for p in V.heavy_points(12)} & {p.world_id for p in V.heavy_points(42)} == set()
    assert len({p.levers.pattern for p in V.heavy_kept(12, "calm")}) >= 5  # ruling 15: every kind on calm worlds


def test_the_seeds_are_reserved_in_the_newest_tier() -> None:
    from tokenomics.train import order_es_worlds as O

    seeds = V.heavy_seeds()
    assert len(seeds) == 2 * sum(2 * V.POOL[s] for s in V.HEAVY_SIZES)  # world + episode seed, every draw
    assert O.post_v29_reserved_seeds()[V.HEAVY_SOURCE] == seeds and seeds <= O.training_reserved_union()
    assert H.seed_problems() == []


def test_the_jobs() -> None:
    from tokenomics.eval.baselines import K5_RF3X_NOCAP

    for s in V.HEAVY_SIZES:
        p = V.heavy_points(s)[0]
        js = H.jobs_for(p)
        assert [j["arm"] for j in js] == ["s6", *H.member_ids()] and len(H.member_ids()) == 7
        assert all(j["warmup_cycles"] == 30 and j["fund_use"] == "asked" and j["partial_delivery"] == "by_part"
                   and j["accept_slots"] == "/".join(map(str, H.SLOTS[s])) and j["size"] == s for j in js)
        assert len({j["key"] for j in js}) == 8 and js[0]["producing"] == "rebuilt"
    assert H.no_refusal_ids() == (f"{K5_RF3X_NOCAP}/makeable_split", f"{K5_RF3X_NOCAP}/mww_keyed")
    lab = H.labeller_job(V.heavy_points(12)[0], 100)
    assert lab["slots"] == list(H.SLOTS[12]) and lab["entry"]["family"] == "ws_heavy"


def _row(world: str, size: int, regime: str, subject: str, aw: int, dead: bool = False) -> dict:
    return G.row_to_dict(G.EpisodeRow(
        world=world, size=size, regime=regime, episode=1, subject=subject, replicate=0, units=float(aw + 20),
        dead=dead, demand_digest="d", r_start=1.0, r_end=1.0, consumer_fill_rate={"c": 0.9}, ordered_units=140.0,
        fulfilled_units=float(aw + 20), holding_units_per_cycle=2.0, working_end=100, working_projected=90,
        warmup_cycles=30, aw_ordered_units=100, aw_units=aw, aw_orders_placed=10, aw_orders_full=aw // 10,
        aw_orders_partial=0, aw_partial_units=0, aw_fill_rate={"c": aw / 100}, start_ordered_units=40,
        start_units=20, pre_ordered_units=20, pre_units=10))


def _world(p, fills: list[int], s6: int | None = 95, beyond: int = 0) -> list[dict]:
    reg = H.regime_of(p)
    out = [{"key": f"{p.world_id}|{m}", "world": p.world_id, "arm": m, "row": _row(p.world_id, p.size, reg, m, f),
            "es_episode_id": str(10_000 * p.size + 10 * p.index + i)}
           for i, (m, f) in enumerate(zip(H.member_ids(), fills))]
    if s6 is not None:
        out.append({"key": f"{p.world_id}|s6", "world": p.world_id, "arm": "s6", "beyond_k": beyond,
                    "row": _row(p.world_id, p.size, reg, "candidate", s6),
                    "es_episode_id": str(10_000 * p.size + 10 * p.index + 9)})
    return out


def _pts() -> list:
    return [p for s in V.HEAVY_SIZES for r in V.REGIMES for p in V.heavy_kept(s, r, 3)]


def test_the_reading() -> None:
    pts = _pts()  # 3 worlds per cell
    band = [80, 70, 60, 50, 40, 30, 20]  # the best member (member 0) fills 0.80: in band in every cell
    full = [99, 90, 80, 70, 60, 50, 40]
    rows = [r for p in pts for r in _world(p, band if p.index == pts[0].index or p in pts[1::3] else full)]
    doc = H.reading(pts, rows, [], {})
    assert doc["status"] == "valid" and doc["family"] == "family_stands" and not doc["cells_short"]
    assert doc["labeller_short"] and len(doc["labeller_worlds"]) < H.N_LABELLER  # fewer in band at 12: said so
    assert all(w["rho"] > 0 and w["load"] > V.LOAD_MIN for w in doc["worlds"])  # the load and, beside it, rho
    assert doc["roster"] == "no_refusal_stays_out" and set(doc["no_refusal_baseline_share_in_band"].values()) == {0.0}
    # the 42 shocked cell saturated: thin, the cell named
    sat = [r for p in pts for r in _world(p, full if (p.size, H.regime_of(p)) == (42, "shocked") else band)]
    thin = H.reading(pts, sat, [], {})
    assert thin["family"] == "family_thin" and thin["cells_short"] == ["42:shocked"]
    # the no-refusal member sets the baseline everywhere: it joins
    nr = [r for p in pts for r in _world(p, [60, 50, 40, 30, 20, 80, 10])]
    joined = H.reading(pts, nr, [], {})
    assert joined["roster"] == "no_refusal_joins" and joined["no_refusal_joining"] == [H.no_refusal_ids()[0]]


def test_the_roster_line_counts_each_member_on_its_own() -> None:
    """D11: a member that sets the baseline on a tenth of the in-band worlds; 6% + 5% pooled is 11%, yet neither joins."""
    pts = [p for s in V.HEAVY_SIZES for p in H.points(s)][:100]
    ms, mw = H.no_refusal_ids()
    fills = {0: [80, 70, 60, 50, 40, 30, 20], 1: [60, 50, 40, 30, 20, 80, 10], 2: [60, 50, 40, 30, 20, 10, 80]}
    rows = [r for i, p in enumerate(pts) for r in _world(p, fills[1 if i < 6 else 2 if i < 11 else 0])]
    doc = H.reading(pts, rows, [], {})
    assert doc["in_band_worlds"] == 100 and doc["no_refusal_baseline_share_in_band"] == {ms: 0.06, mw: 0.05}
    assert doc["roster"] == "no_refusal_stays_out" and doc["no_refusal_joining"] == []


def test_a_stop_reads_undefined_and_reports_the_finished_sizes() -> None:
    pts = _pts()
    rows = [r for p in pts if p.size == 12 for r in _world(p, [80, 70, 60, 50, 40, 30, 20])]
    late = H.unfinished(pts, rows, [])
    assert late == [p.world_id for p in pts if p.size == 42]
    doc = H.undefined_doc(pts, rows, [], {}, False, late, H.N_LABELLER, False)
    assert doc["status"] == "undefined" and doc["family"] is None and set(doc["finished_sizes"]) == {"12"}
    assert doc["finished_sizes"]["12"]["never_deciding"] and set(doc["finished_sizes"]["12"]["cells"]) == {
        "12:calm", "12:shocked"}


def test_a_member_failure_is_invalid_and_s6_past_the_slots_is_flagged() -> None:
    pts = _pts()[:2]
    rows = _world(pts[0], [80] * 7, beyond=3) + _world(pts[1], [80] * 7)[1:]
    worlds, problems = H.world_table(pts, rows, [{"world": pts[1].world_id, "arm": H.member_ids()[0]}], {})
    assert worlds[0]["s6_flagged"] and "ratio" not in worlds[0]["s6"]
    assert problems and "member play failed" in problems[0]


def test_the_labeller_order_alternates_the_regimes() -> None:
    ws = [{"world": f"{r}-{i}", "size": 12, "regime": r, "index": i,
           "class": "in_band_flat" if i % 2 == 0 else "saturated"} for r in V.REGIMES for i in range(12)]
    assert H.labeller_worlds(ws, 4) == ["calm-0", "shocked-0", "calm-2", "shocked-2"]
    assert H.labeller_worlds(ws, 2, any_class=True) == ["calm-0", "shocked-0"]


def test_the_slot_check() -> None:
    lists = {1: {"bids": 128, "reservations": 48, "pending": 48}, 2: {"bids": 1025, "reservations": 1, "pending": 0},
             3: {"bids": 129, "reservations": 0, "pending": 0}}
    bad = H.slot_problems(lists, {1: 12, 2: 42, 3: 12})
    assert len(bad) == 2 and "episode 2 at 42: bids" in bad[0] and "episode 3 at 12: bids" in bad[1]


def test_the_size_rule_stops_over_the_allowance() -> None:
    pts = [p for s in V.HEAVY_SIZES for p in H.points(s)]
    t = H.timing_worlds(pts)
    assert len(t) == 8

    def rows(sec: float) -> list[dict]:
        return [{"world": w, "arm": a, "seconds": sec * (1 + V.load_of(next(p for p in pts if p.world_id == w)) / 20)}
                for w in t for a in ("s6", *H.member_ids())]

    ok = H.size_plan(pts, rows(3.0), 8, lab_s=[40.0, 90.0])
    assert ok["run"] and ok["worlds"] == 128 and ok["estimate_vcpu_h"] <= H.ALLOWANCE
    assert ok["labeller_play_s"] == 90.0 and ok["labeller_s"] == 720.0  # its longest timing play, not a guess
    assert not H.size_plan(pts, rows(60.0), 8)["run"]


def test_a_short_pool_stops_and_is_never_widened(monkeypatch: pytest.MonkeyPatch) -> None:
    assert H.pool_short(V.HEAVY_SIZES, None) == []
    monkeypatch.setitem(V.TARGET, 42, 40)  # more than a pool of 64 keeps at a pass share of 0.5
    short = H.pool_short((42,), None)
    assert len(short) == 2 and all("kept of 40 in a pool of 64" in x for x in short)


def test_a_failed_labeller_timing_play_stops_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The review: the labeller is priced from its timing plays; a failed one stops before the read (exit 3), never
    priced at 0."""
    for f in (S6, HEAD):
        if f.read_bytes()[:40].startswith(b"version https://git-lfs"):
            pytest.skip(f"{f.name} is an LFS pointer here")
    real = H.labeller_job
    monkeypatch.setattr(H, "labeller_job", lambda p, h: real(p, h) | {"combo": "no-such-combo"})
    out = tmp_path / "run"
    assert H.run(out, "t-heavy", 1, "", False, {12: 1, 42: 0}, 12, "ccx33", 1, log=lambda s: None) == 3
    sizes = json.loads((out / "sizes.json").read_text())
    assert sizes["run"] is False and sizes["labeller_problems"] == ["labeller timing plays: 0 ended of 2"]


def test_a_small_run_and_recompute(tmp_path: Path) -> None:
    for f in (S6, HEAD):
        if f.read_bytes()[:40].startswith(b"version https://git-lfs"):
            pytest.skip(f"{f.name} is an LFS pointer here")
    out = tmp_path / "run"
    assert H.run(out, "t-heavy", 1, "", True, {12: 1, 42: 0}, 12, "ccx33", 1, log=lambda s: None) == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["status"] == "valid" and len(doc["worlds"]) == 2 and doc["dataset_problems"] == []
    assert len(doc["labeller"]) == 1 and set(doc["s6_lists"]) == {w["world"] for w in doc["worlds"]}
    sizes = json.loads((out / "sizes.json").read_text())
    assert sizes["slot_problems"] == [] and len(sizes["timing_lists"]) == 2
    timing = json.loads((out / "timing.json").read_text())
    assert timing["slot_lines"]["12"] == {"bids": 128, "reservations": 48, "pending": 48}
    assert timing["slot_lines"]["42"] == {"bids": 1024, "reservations": 64, "pending": 48}  # ruling 14, d27a866b
    assert len(timing["labeller_s"]) == 2 and len(timing["s6_lists"]) == 2
    assert H.main(["--mode", "recompute", "--out-dir", str(out)]) == 0
