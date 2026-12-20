"""rebuild-learned-stack ruling 87, task 5.3 (`eval/buffer_check.py`, EXP-0192): the floors' arithmetic (need_i from
the routed bids, the window of the 14 cycles before, no same-cycle need, the shelf), the tiers from the world's chain,
the reading's labels, the price and the line (8), the two copied functions pinned to their originals, and a horizon-12
dry run whose unfloored copy equals `own` and whose recompute matches."""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tokenomics.eval import buffer_check as B

REPO = Path(__file__).resolve().parents[2]
S6 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt"
HEAD = REPO / "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt"


@dataclass
class _Bid:
    inputs: dict = field(default_factory=dict)
    quantity: int = 1


def _floors(shelf: bool = False) -> B.Floors:
    reg = B.registry()
    e = next(x for x in reg.entries if x.family == "ws_heavy" and x.size == 12)
    return B.Floors(e.config(), ("final", "mid"), shelf)


def test_the_tiers_follow_the_worlds_chain() -> None:
    f = _floors()
    assert set(f.tier.values()) == {"final", "mid"}
    cfg = B.registry().entries[0].config()
    sheets = {int(s.product): s.inputs for s in cfg.process_sheets}
    primal = [str(p.id) for p in cfg.producer_configs if not any(sheets.get(int(q)) for q in p.produces)]
    assert primal and not any(p in f.tier for p in primal)  # primal producers are never floored


def test_need_reads_only_the_cycles_before_the_decision() -> None:
    """The superviser (5.3): need_i is read at the accept turn, after the producing decision of the same cycle, so a
    floor at cycle t reads cycles t - 14 .. t - 1 only."""
    f = _floors()
    pid = next(iter(f.tier))
    assert f.floor(pid, 1, 7) == 0.0  # no window yet
    f.record(pid, 5, [_Bid({7: 3}), _Bid({7: 4})])
    assert f.floor(pid, 5, 7) == 0.0  # the same cycle's need is not seen
    assert f.floor(pid, 6, 7) == B.PEAK * 7
    f.record(pid, 6, [_Bid({7: 2})])
    assert f.floor(pid, 7, 7) == B.PEAK * 7  # the largest over the window
    assert f.floor(pid, 5 + B.WINDOW, 7) == B.PEAK * 7  # cycle 5 still in the window (19 - 14 = 5)
    assert f.floor(pid, 6 + B.WINDOW, 7) == B.PEAK * 2  # cycle 5 out, cycle 6 in
    assert f.floor(pid, 7 + B.WINDOW, 7) == 0.0  # empty window: the cycles without bids count 0


def test_the_shelf_of_buf_even() -> None:
    f = _floors(shelf=True)
    pid = next(p for p in f.tier if any(f.sheets.get(q) for q in f.produces[p]))
    i, content = next(iter(f.sheets[f.produces[pid][0]].items()))
    f.record(pid, 3, [_Bid({}, quantity=9), _Bid({}, quantity=4)])
    shelf = sum(f.sheets.get(q, {}).get(i, 0) for q in f.produces[pid]) * 9
    assert shelf >= content * 9 and f.floor(pid, 4, i) == float(shelf)


def test_a_two_product_producer_shelves_an_input_not_needed_in_the_window() -> None:
    """Ruling 87 as settled (7c401a31): composite producers declare several products (at 12 two each); `buf:even`'s
    shelf gives an input that no bid of the window needed a floor of its content x the largest sub-order, while
    `buf:peak`'s floor for it stays 0."""
    peak, even = _floors(False), _floors(True)
    pid = next(p for p in even.tier if len(even.produces[p]) >= 2
               and len({i for q in even.produces[p] for i in even.sheets.get(q, {})}) >= 2)
    q0, q1 = even.produces[pid][:2]
    i0 = next(iter(even.sheets[q0]))
    i1 = next(i for i in even.sheets[q1] if i not in even.sheets[q0])
    bids = [_Bid({i0: even.sheets[q0][i0] * 6}, quantity=6)]  # only q0 ordered: i1 not needed
    for f in (peak, even):
        f.record(pid, 8, bids)
    assert peak.floor(pid, 9, i1) == 0.0
    shelf = sum(even.sheets.get(q, {}).get(i1, 0) for q in even.produces[pid]) * 6
    assert shelf > 0 and even.floor(pid, 9, i1) == float(shelf)
    assert even.floor(pid, 9, i0) == max(B.PEAK * even.sheets[q0][i0] * 6,
                                         sum(even.sheets.get(q, {}).get(i0, 0) for q in even.produces[pid]) * 6)
    one = B.Floors(B.registry().entries[0].config(), ("final", "mid"), False, peak=B.PEAK_OF["buf:peak1"])
    p1 = next(iter(one.tier))
    one.record(p1, 2, [_Bid({5: 4})])
    assert one.floor(p1, 3, 5) == 4.0  # `buf:peak1`: 1 x the largest need


def test_the_expansion_is_pressed_only_where_a_floor_binds() -> None:
    assert B.presses(True, 81.0, 100) and not B.presses(True, 80.0, 100)
    assert not B.presses(False, 500.0, 100)  # no floor binds: `s6` unchanged
    assert not B.presses(True, 500.0, 0)  # no limit


def test_the_reading() -> None:
    def arm(g: float, wf: float = 0.97, calm: float = 1.0, gc: float = 1.12, gs: float = 1.15) -> dict:
        return {"guard_shocked": {"ratio": g, "worst_fill": wf}, "guard_calm": {"ratio": calm, "worst_fill": 1.0},
                "gate_calm": {"ratio": gc, "worst_fill": 1.0}, "gate_shocked": {"ratio": gs, "worst_fill": 1.0}}

    own = arm(0.959, 0.93)
    r = B.reading({"own": own, "buf:peak": arm(0.985), "buf:even": arm(0.96), "buf:peak:final": arm(0.982),
                   "buf:peak:mid": arm(0.96)})
    assert (r["reading"], r["costs_hard_worlds"], r["tier"]) == ("buffer", False, "final")
    r = B.reading({"own": own, "buf:peak": arm(0.985, gc=1.09), "buf:even": arm(0.96), "buf:peak:final": arm(0.96),
                   "buf:peak:mid": arm(0.96)})
    assert (r["reading"], r["costs_hard_worlds"], r["tier"]) == ("buffer", True, "both_needed")
    r = B.reading({"own": own, "buf:peak": arm(0.975, 0.90), "buf:even": arm(0.96), "buf:peak:final": arm(0.96),
                   "buf:peak:mid": arm(0.96)})
    assert r["reading"] == "buffer_partial"  # 0.975 >= 0.970, but its worst fill keeps it from clearing
    r = B.reading({"own": own, "buf:peak": arm(0.965), "buf:even": arm(0.962), "buf:peak:final": arm(0.96),
                   "buf:peak:mid": arm(0.96)})
    assert (r["reading"], r["tier"]) == ("not_buffer", "none")


def test_the_price_and_the_line() -> None:
    jobs = [{"key": f"k{i}", "kind": "arm", "family": "sparse_wide", "regime": "shocked", "arm": "own"}
            for i in range(200)]
    sp = B.price(jobs, {("sparse_wide", "shocked", "own"): 10.0}, "ccx33", 0.0, [])
    wall = max(2000 / 8, 18.0) * B.MARGIN + B.SETUP_S + B.TAIL_S
    assert abs(sp["estimate_vcpu_h"] - wall * 8 / 3600) < 2e-3 and sp["run"] and B.LINE == 8.0
    assert not B.price(jobs, {("sparse_wide", "shocked", "own"): 300.0}, "ccx33", 0.0, [])["run"]
    assert not B.price(jobs, {}, "ccx33", 0.0, [])["run"]


def test_the_copies_are_pinned_to_their_originals() -> None:
    """`floored_policies` copies `rb_dagger_level_amend.decode_policies`, the floored path of `arm_play` copies
    `gate_rebuilt.play`: an edit of an original fails here until the copy is reviewed against it."""
    from tokenomics.eval import gate_rebuilt as grb
    from tokenomics.train import rb_dagger_level_amend as A

    def sha(f: object) -> str:
        return hashlib.sha256(inspect.getsource(f).encode()).hexdigest()

    assert sha(A.decode_policies) == DECODE_POLICIES_SHA256
    assert sha(grb.play) == GATE_REBUILT_PLAY_SHA256


DECODE_POLICIES_SHA256 = "da161538ed7c2494c08df07cb46e8fc56def40c9b9ad18301bb0f3cbbe9e524d"  # at 52f100a9
GATE_REBUILT_PLAY_SHA256 = "c8289bf50a30258df1153c590488b65bc35b0b21d5db8fcb43b8b6b6896c21a0"  # at 52f100a9


def test_the_world_episodes_of_ruling_87() -> None:
    w = B.worlds(B.registry())
    by = {}
    for e, eps in w:
        by.setdefault((e.family, e.regime, e.status), []).append(len(eps))
    assert by[("sparse_wide", "shocked", "guard")] == [10] * 4
    assert by[("sparse_wide", "calm", "guard")] == [3] * 8
    assert sorted(by[("ws_heavy", "calm", "gate")] + by[("ws_heavy", "shocked", "gate")]) == [3] * 12
    jobs = B.plan(B.registry(), 100)
    assert sum(j["kind"] == "arm" for j in jobs) == 100 * len(B.ARMS) == 600
    assert sum(j["kind"] == "labeller" for j in jobs) == 4 * B.LABELLER_EPISODES
    assert len({j["key"] for j in jobs}) == len(jobs)


def test_a_dry_run_whose_unfloored_copy_equals_own(tmp_path: Path) -> None:
    if not S6.is_file() or S6.read_bytes()[:3] == b"ver":
        pytest.skip("s6's checkpoint is an LFS pointer here")
    out = tmp_path / "bc"
    code = B.run(out, workers=1, type_="ccx33", source_commit="", models=str(S6), head=str(HEAD), dataset="bc-test",
                 dry_run=True, horizon=12, filters={"families": ["sparse_wide"], "regimes": ["shocked"],
                                                    "max_worlds": 1, "episodes_per_world": 1,
                                                    "arms": ["own", "_copy", "buf:peak"]}, log=lambda s: None)
    assert code == 0
    rows = {r["arm"]: r for r in (json.loads(x) for x in (out / B.ROWS).read_text().splitlines())}
    assert rows["own"]["row"] == rows["_copy"]["row"]
    assert "buf_final_cut_cycles" in rows["own"]["buf"]  # counted for the reference too
    assert rows["buf:peak"]["buf"]["buf_final_decisions"] > 0
    assert json.loads((out / "reading.json").read_text())["status"] == "valid"
    assert B.recompute(out) == []
    assert json.loads((out / "plan.json").read_text())["pins"]["peak_of"] == {"buf:peak1": 1.0}
    old = B.PEAK_OF["buf:peak1"]
    try:  # a changed dose factor is refused on the same --out-dir
        B.PEAK_OF["buf:peak1"] = 0.5
        with pytest.raises(ValueError, match="other pins"):
            B.run(out, workers=1, type_="ccx33", source_commit="", models=str(S6), head=str(HEAD), dataset="bc-test",
                  dry_run=True, horizon=12, filters={"families": ["sparse_wide"], "regimes": ["shocked"],
                                                     "max_worlds": 1, "episodes_per_world": 1,
                                                     "arms": ["own", "_copy", "buf:peak"]}, log=lambda s: None)
    finally:
        B.PEAK_OF["buf:peak1"] = old
    from tokenomics.eval.events import store

    con = store.connect(memory="1GB")
    tampered = rows["buf:peak"] | {"row": rows["buf:peak"]["row"] | {
        "fulfilled_units": str(float(rows["buf:peak"]["row"]["fulfilled_units"]) + 1)}}
    assert B.unit_problems(out, con, list(rows.values())) == []
    assert B.unit_problems(out, con, [tampered])  # the arm's own episode id is found and its units checked


def test_the_merge_is_priced_and_a_missing_calm_cell_is_not_a_zero() -> None:
    jobs = [{"key": f"k{i}", "kind": "arm", "family": "sparse_wide", "regime": "shocked", "arm": "own"}
            for i in range(200)]
    base = B.price(jobs, {("sparse_wide", "shocked", "own"): 10.0}, "ccx33", 0.0, [])
    sp = B.price(jobs, {("sparse_wide", "shocked", "own"): 10.0}, "ccx33", 0.0, ["k0", "k1"], close_s=0.5)
    assert sp["merge_s"] == round(0.5 * 198 * B.MARGIN, 1) and sp["estimate_vcpu_h"] > base["estimate_vcpu_h"]

    def arm(g: float, calm: float | None) -> dict:
        d = {"guard_shocked": {"ratio": g, "worst_fill": 0.97}, "gate_calm": {"ratio": 1.1, "worst_fill": 1.0},
             "gate_shocked": {"ratio": 1.1, "worst_fill": 1.0}}
        return d | ({} if calm is None else {"guard_calm": {"ratio": calm, "worst_fill": 1.0}})

    rest = {a: arm(0.96, 1.0) for a in ("buf:even", "buf:peak:final", "buf:peak:mid")}
    assert B.reading({"own": arm(0.959, 1.0), "buf:peak": arm(0.985, 0.0)} | rest)["costs_hard_worlds"]
    assert not B.reading({"own": arm(0.959, 1.0), "buf:peak": arm(0.985, None)} | rest)["costs_hard_worlds"]


def test_the_labeller_section_reads_exp0190s_hindsight_baseline() -> None:
    import csv

    if not B.EXP0190_EPISODES.is_file() or B.EXP0190_EPISODES.read_bytes()[:3] == b"ver":
        pytest.skip("EXP-0190's episodes.csv is an LFS pointer here")
    with B.EXP0190_EPISODES.open(newline="") as fh:
        d = next(x for x in csv.DictReader(fh) if x["subject"] == "candidate"
                 and x["world"] == "dev-sparse_wide-12-shocked-00")
    own = {"arm": "own", "world": d["world"], "episode": int(d["episode"]), "row": dict(d)}
    lab = own | {"arm": "labeller", "row": dict(d) | {"subject": "reference:labeller"}}
    s = B.labeller_section([own, lab])["reference:labeller"]
    (w,) = s["worlds"]
    assert w["status"] == "guard" and w["candidate_over_reference"] == 1.0  # the labeller row is own's, copied
    assert abs(w["over_baseline"] - w["units"] / w["baseline"]) < 1e-12 and w["baseline"] >= w["units"]
    assert B.labeller_section([own]) is None


def test_the_development_read_plan_reuse_and_checks() -> None:
    """Rebuild ruling 88 (EXP-0193): every development world-episode at 12 and 42 with its twin on the shocked worlds
    (416 jobs), EXP-0192's 100 `buf:peak` rows reused only where key, arm pins and world hash are equal, the seeded
    checks (members with their baseline setters, `s6`, reused rows replayed)."""
    import collections

    reg = B.registry()
    jobs = B.read_plan(reg, 100)
    c = collections.Counter((j["size"], j["twin"]) for j in jobs)
    assert c == {(12, False): 128, (12, True): 80, (42, False): 128, (42, True): 80}
    assert len({j["key"] for j in jobs}) == len(jobs)
    if not B.EXP0192_ROWS.is_file() or B.EXP0192_ROWS.read_bytes()[:3] == b"ver":
        pytest.skip("EXP-0192's rows are an LFS pointer here")
    reused, why = B.reuse_rows(jobs, 100, reg)
    assert len(reused) == 100 and not why and all(r["reused"] == "EXP-0192" and r["arm"] == "buf:peak" for r in reused)
    assert B.reuse_rows(jobs, 12, reg) == ([], ["EXP-0192's pins differ in ['horizon']"])  # a dry run reuses nothing
    ch = B.check_jobs(reg, jobs, reused)
    k = collections.Counter((x["kind"], x["size"]) for x in ch)
    assert k == {("check_member", 12): 24, ("check_member", 42): 12, ("check_s6", 12): 4, ("check_s6", 42): 2,
                 ("check_reuse", 12): 4}
    assert sum(bool(x.get("setter")) for x in ch) == 18  # each sampled world-episode's baseline setter
    assert {x["family"] for x in ch if x["kind"] == "check_s6" and x["size"] == 42} == {"sparse_wide", "ws_heavy"}
    assert B.check_jobs(reg, jobs, reused) == ch  # seeded


def test_a_read_dry_run_records_the_intent_and_recomputes(tmp_path: Path) -> None:
    if not S6.is_file() or S6.read_bytes()[:3] == b"ver":
        pytest.skip("s6's checkpoint is an LFS pointer here")
    out = tmp_path / "rd"
    code = B.run_read(out, workers=1, type_="ccx33", source_commit="", models=str(S6), head=str(HEAD),
                      dataset="rd-test", dry_run=True, horizon=12,
                      filters={"sizes": [12], "families": ["sparse_wide"], "regimes": ["shocked"], "max_worlds": 1,
                               "episodes_per_world": 1, "member_checks": 1, "s6_checks": 1, "reuse_checks": 0},
                      log=lambda s: None)
    assert code == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["status"] == "valid" and doc["kind"] == B.READ_KIND and doc["intent_rows"] > 0
    assert doc["checks"]["members"] == 2 and doc["checks"]["setters"] == 1 and doc["checks"]["s6"] == 1
    rows = [json.loads(x) for x in (out / B.ROWS).read_text().splitlines()]
    assert sorted(r["twin"] for r in rows) == [False, True]
    assert (out / "events" / "dataset" / "decision_intent").is_dir()
    assert B.recompute_read(out) == []


def test_the_reads_resilience_and_verdict_code_reproduce_exp0190() -> None:
    """The review of 5.7: the read's `resilience.csv` code on EXP-0190's own candidate and twin rows gives EXP-0190's
    `resilience.csv`, and its verdict code EXP-0190's whole verdict but the merged `reference`."""
    from tokenomics.eval import gate as G
    from tokenomics.eval import gate_cli as g

    res = B.EXP0190_EPISODES.parent / "resilience.csv"
    if not res.is_file() or res.read_bytes()[:3] == b"ver" or B.EXP0190_EPISODES.read_bytes()[:3] == b"ver":
        pytest.skip("EXP-0190's files are LFS pointers here")
    rows = [{"world": x.world, "row": G.row_to_dict(x)} for x in g.read_rows(B.EXP0190_EPISODES)
            if x.subject in (G.CANDIDATE, G.TWIN)]
    assert B.resilience_text(rows) == res.read_text()
    assert B.machinery_problems() == []


def test_a_failure_is_superseded_by_a_later_row(tmp_path: Path) -> None:
    out = tmp_path / "rd"
    out.mkdir()
    (out / B.FAILURES).write_text(json.dumps({"key": "k1", "check": "exception"}) + "\n")
    (out / B.ROWS).write_text(json.dumps({"key": "k1"}) + "\n")
    ok = {r["key"] for r in B._lines(out / B.ROWS)}
    assert [f for f in B._lines(out / B.FAILURES) if f["key"] not in ok] == []
    assert B.DIGESTS_QUERY.is_file() and B.DIGESTS_QUERY.name == "buffer_config_digests.sql"
