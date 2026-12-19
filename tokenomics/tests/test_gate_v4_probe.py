"""add-gate-v4 D10 / ruling 11, task 6.2 (`eval/gate_v4_probe.py`): the sample and its jobs (v4 rules, W = 30, the six
arms), the seeds reserved in the newest tier, the timing worlds, the size rule's cut, the classes from the five
members (s6 never deciding, its failure leaving the cell empty, a world past the accept slots flagged), the in-band
split, the table by lever with its deaths, the reading, and a one-world run with recompute."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tokenomics.eval import gate as G
from tokenomics.eval import gate_v4_probe as P

REPO = Path(__file__).resolve().parents[2]
# inputs named literally (the suite selector ships their LFS content to a worker)
S6 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt"
HEAD = REPO / "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt"


@pytest.fixture(scope="module")
def points() -> list:
    return P.sample(P.N_WORLDS)


def test_the_jobs(points: list) -> None:
    js = P.jobs_for(points[0])
    assert [j["arm"] for j in js] == ["s6", *P.member_ids()] and len(P.member_ids()) == 5
    assert all(j["warmup_cycles"] == 30 and j["fund_use"] == "asked" and j["partial_delivery"] == "by_part"
               for j in js)
    assert js[0]["producing"] == "rebuilt" and len({j["key"] for j in js}) == 6
    assert {P.regime_of(p) for p in points} == {"calm", "shocked"}
    assert all(j["regime"] == P.regime_of(points[0]) for j in js)


def test_the_seeds_are_reserved_in_the_newest_tier() -> None:
    from tokenomics.train import order_es_worlds as O

    assert O.post_v29_reserved_seeds()[P.RESERVED_SOURCE] == P.probe_seeds()
    assert P.probe_seeds() <= O.training_reserved_union()
    assert P.seed_problems() == []


def test_the_timing_worlds_sit_at_the_lever_extremes(points: list) -> None:
    t = P.timing_worlds(points)
    first = {p.world_id: p for p in points[:P.N_CUT]}
    assert len(t) == P.N_TIMING == len(set(t)) and set(t) <= set(first)
    chosen = [first[w] for w in t]
    choices = sorted({p.levers.choice for p in first.values()})
    assert {p.levers.choice for p in chosen} == {choices[0], choices[-1]}
    assert sum(p.levers.shocks for p in chosen) == 4  # shocks on in half
    loads = sorted(P.load_of(p) for p in first.values())
    assert sum(P.load_of(p) <= loads[len(loads) // 4] for p in chosen) >= 3  # a light half and a heavy half
    assert sum(P.load_of(p) >= loads[3 * len(loads) // 4] for p in chosen) >= 3


def test_the_size_rule_cuts_and_stops(points: list) -> None:
    def rows(sec: float) -> list[dict]:
        return [{"world": w, "arm": a, "seconds": sec * (1 + P.load_of(points[int(w[-4:])]) / 64)}
                for w in P.timing_worlds(points) for a in ("s6", *P.member_ids())]

    light = P.size_plan(points, rows(4.0))
    assert not light["over_priced_factor"] and light["plan"]["worlds"] == P.N_WORLDS and light["run"]
    heavy = P.size_plan(points, rows(30.0))
    assert heavy["over_priced_factor"] and heavy["plan"]["worlds"] == P.N_CUT
    assert P.size_plan(points, rows(300.0))["run"] is False  # over 10 at 192: back to the superviser
    flat = [{"world": w, "arm": a, "seconds": 17.0} for w in P.timing_worlds(points) for a in ("s6", *P.member_ids())]
    mid = P.size_plan(points, flat)  # 102 s a world (under 3 x 38) but over 10 at 256, under it at 192
    assert mid["full"]["estimate_vcpu_h"] > 10 >= mid["plan"]["estimate_vcpu_h"] and mid["plan"]["worlds"] == 192
    assert mid["run"]


def _row(world: str, subject: str, aw: int, dead: bool = False) -> dict:
    return G.row_to_dict(G.EpisodeRow(
        world=world, size=12, regime="calm", episode=1, subject=subject, replicate=0, units=float(aw + 20), dead=dead,
        demand_digest="d", r_start=1.0, r_end=1.0, consumer_fill_rate={"c": 0.9}, ordered_units=140.0,
        fulfilled_units=float(aw + 20), warmup_cycles=30, aw_ordered_units=100, aw_units=aw, aw_orders_placed=10,
        aw_orders_full=aw // 10, aw_orders_partial=0, aw_partial_units=0, aw_fill_rate={"c": aw / 100},
        start_ordered_units=40, start_units=20, pre_ordered_units=20, pre_units=10))


def _world(p, fills: list[int], s6: int | None = 95, beyond: int = 0, dead: tuple[int, ...] = ()) -> list[dict]:
    out = [{"key": f"{p.world_id}|{m}", "world": p.world_id, "arm": m, "row": _row(p.world_id, m, f, i in dead),
            "es_episode_id": str(1000 * p.index + i)} for i, (m, f) in enumerate(zip(P.member_ids(), fills))]
    if s6 is not None:
        out.append({"key": f"{p.world_id}|s6", "world": p.world_id, "arm": "s6", "beyond_k": beyond,
                    "row": _row(p.world_id, "candidate", s6), "es_episode_id": str(1000 * p.index + 9)})
    return out


def test_the_classes_s6_and_the_in_band_split(points: list) -> None:
    calm = [p for p in points if P.regime_of(p) == "calm"][:6]
    rows = (_world(calm[0], [96, 90, 80, 70, 60]) + _world(calm[1], [94, 90, 80, 70, 60])
            + _world(calm[2], [80, 70, 60, 50, 40]) + _world(calm[3], [80, 70, 60, 50, 40])
            + _world(calm[4], [40, 30, 20, 10, 5], s6=None) + _world(calm[5], [96, 9, 8, 7, 6], beyond=3, dead=(0,)))
    eid = lambda p: 1000 * p.index  # noqa: E731 - the best member is member 0 in every world above
    blocks = {eid(calm[2]): {40: (10.0, 7.0), 80: (10.0, 9.0)}, eid(calm[3]): {40: (10.0, 8.0), 80: (10.0, 8.2)}}
    fails = [{"world": calm[4].world_id, "arm": "s6"}]
    worlds, problems = P.world_table(calm, rows, fails, blocks)
    assert problems == []
    cls = [w["class"] for w in worlds]
    assert cls == ["saturated", "thin", "in_band_rising", "in_band_flat", "low", "dead"]
    assert worlds[0]["s6"]["ratio"] == pytest.approx(95 / 96)
    assert worlds[4]["s6"]["failed"] and "ratio" not in worlds[4]["s6"]  # an s6 failure: the cell empty, still valid
    assert worlds[5]["s6_flagged"] and "ratio" not in worlds[5]["s6"]  # past the slots: flagged, not read
    assert worlds[5]["best_dead"] and not worlds[5]["all_dead"]
    doc = P.reading(calm, rows, fails, blocks, {p.world_id: 1.0 for p in calm})
    assert doc["status"] == "valid" and doc["label"] == "room_found" and doc["in_band_share"] == pytest.approx(2 / 6)
    assert doc["by_lever"]["shocks"]["False"]["best_dead"] == 1
    assert any(x.startswith("shocks=") for x in doc["levers_named"])


def test_a_member_failure_is_invalid(points: list) -> None:
    p = points[0]
    rows = _world(p, [90, 80, 70, 60, 50])[1:]
    _w, problems = P.world_table([p], rows, [{"world": p.world_id, "arm": P.member_ids()[0]}], {})
    assert problems and "member play failed" in problems[0]


def test_one_world_run_and_recompute(tmp_path: Path) -> None:
    for f in (S6, HEAD):
        if f.read_bytes()[:40].startswith(b"version https://git-lfs"):
            pytest.skip(f"{f.name} is an LFS pointer here")
    out = tmp_path / "run"
    assert P.run(out, "t-probe", 1, "", True, 1, 12, "ccx33", log=lambda s: None) == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["status"] == "valid" and len(doc["worlds"]) == 1 and doc["worlds"][0]["s6"]["beyond_k"] == 0
    assert P.main(["--mode", "recompute", "--out-dir", str(out)]) == 0


def test_a_deadline_reads_the_192_prefix_or_is_undefined(points: list) -> None:
    pts = points[:P.N_CUT + 1]
    rows = [r for p in pts[:P.N_CUT] for r in _world(p, [96, 90, 80, 70, 60])]
    doc = P.reading(pts, rows, [], {}, {p.world_id: 1.0 for p in pts}, deadline=True)
    assert doc["status"] == "valid" and doc["worlds_planned"] == P.N_CUT
    assert doc["deadline"] == {"cut": True, "read": P.N_CUT, "unfinished": [pts[-1].world_id]}
    short = [r for r in rows if r["world"] != pts[5].world_id]
    und = P.reading(pts, short, [], {}, {p.world_id: 1.0 for p in pts}, deadline=True)
    assert und["status"] == "undefined" and und["label"] is None and pts[5].world_id in und["deadline"]["unfinished"]
    fail = [r for r in rows if not (r["world"] == pts[0].world_id and r["arm"] == P.member_ids()[1])]
    bad = P.reading(pts, fail, [{"world": pts[0].world_id, "arm": P.member_ids()[1]}], {},
                    {p.world_id: 1.0 for p in pts}, deadline=True)
    assert bad["status"] == "invalid"  # a member failure inside a played world stays invalid


def test_a_resume_closes_a_pending_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A row written before its batch was closed (a kill between the row and the segment): the resume merges it."""
    for f in (S6, HEAD):
        if f.read_bytes()[:40].startswith(b"version https://git-lfs"):
            pytest.skip(f"{f.name} is an LFS pointer here")
    out = tmp_path / "run"
    (out / "events").mkdir(parents=True)
    job = P.jobs_for(P.sample(1)[0])[1]  # a member's play
    from tokenomics.eval import gate_rebuilt as grb

    monkeypatch.setattr(grb, "play", grb.play)  # `_init` rebinds it in this process: restored after the test
    P._init(12, (str(S6), str(HEAD)))
    r = P.play((job, str(out), "t-probe"))
    from tokenomics.eval import gate_v4_labeller as LB

    LB._append(out / LB.ROWS, r)
    assert P.run(out, "t-probe", 1, "", True, 1, 12, "ccx33", log=lambda s: None) == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["status"] == "valid" and doc["dataset_problems"] == []
