"""Tests of `attainability_v3.py` (add-gate-v3 task 5.1): the three pre-registered routing floors,
headroom and perfect-fill on synthetic rows, the family rule, and agreement with `gate_cli`'s
two-wave screen tables on screen rows. Run from `/srv/research/tokenomics/tokenomics`:

    ../.venv/bin/python -m pytest -q -p no:cacheprovider \\
        ../openspec/changes/add-gate-v3/probes/test_attainability_v3.py
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attainability_v3 as at  # noqa: E402

ROUTERS = at.INPUT_AWARE + at.BLIND


def row(world: str, episode: int, subject: str, units: float, *, replicate: int = 0,
        regime: str = "calm", size: int = 12, ordered: float = 100.0,
        fulfilled: float | None = None, dead: bool = False) -> dict:
    return {"world": world, "size": str(size), "regime": regime, "episode": str(episode),
            "subject": subject, "replicate": str(replicate), "units": repr(float(units)),
            "dead": "true" if dead else "false", "ordered_units": repr(float(ordered)),
            "fulfilled_units": repr(float(units if fulfilled is None else fulfilled))}


def routing_rows(world: str, regime: str, units: dict[str, list[list[float]]],
                 episodes: int = 2) -> list[dict]:
    """units[ordering] = per episode, per replicate units; the rest 50; R = 2 for stochastic."""
    out = []
    for o in ROUTERS:
        mid = f"entity_planner/{o}"
        reps = 2 if at.is_stochastic(mid) else 1
        for ep, vals in enumerate(units.get(o, [[50.0, 50.0]] * episodes)):
            for r in range(reps):
                out.append(row(world, 100 + ep, mid, vals[r % len(vals)], replicate=r,
                               regime=regime))
    return out


def reading(rows: list[dict], world: str, mode: str = at.PREREGISTERED) -> dict:
    eps = at.by_episode(rows)
    return at.routing_world(world, rows[0]["regime"], eps[world], mode)


# --- the three pre-registered floors ---


def test_floor_calm_both_sides_deterministic_is_zero() -> None:
    """makeable_split beats round_robin by 6%, both deterministic: floor 0, the world counts."""
    r = reading(routing_rows("w", "calm", {"round_robin": [[100.0]] * 2,
                                           "makeable_split": [[106.0]] * 2,
                                           "makeable_weighted_whole": [[60.0, 60.0]] * 2,
                                           "random_whole": [[60.0, 60.0]] * 2,
                                           "random": [[60.0, 60.0]] * 2}), "w")
    assert (r["input_aware"], r["blind"], r["floor"], r["floor_type"]) == (
        "makeable_split", "round_robin", 0.0, "calm_deterministic")
    assert r["reach_gain"] == pytest.approx(0.06) and r["counts"]


def test_floor_calm_with_a_stochastic_side() -> None:
    """MWW runs 110, 120, 110, 120 (s 5.77, n 4) against deterministic RR 100: floor
    3 * sqrt(s^2 / 4), the gain 0.15 counts."""
    r = reading(routing_rows("c", "calm", {"round_robin": [[100.0]] * 2,
                                           "makeable_weighted_whole": [[110.0, 120.0]] * 2}),
                "c")
    s2 = statistics.stdev([110.0, 120.0, 110.0, 120.0]) ** 2
    assert r["floor_type"] == "calm_stochastic"
    assert r["floor"] == pytest.approx(3 * math.sqrt(s2 / 4)) and r["counts"]


def test_floor_shocked_paired_differences() -> None:
    """d = (10, 30): sd 14.14, floor 3 * 14.14 / sqrt(2) = 30 > the mean difference 20: no count;
    one shocked episode leaves the floor undefined (no count)."""
    rows = routing_rows("s", "shocked", {"round_robin": [[100.0], [100.0]],
                                         "makeable_split": [[110.0], [130.0]]})
    r = reading(rows, "s")
    assert r["floor_type"] == "shocked" and r["floor"] == pytest.approx(30.0)
    assert r["reach_gain"] == pytest.approx(0.2) and not r["counts"]
    one = [x for x in routing_rows("o", "shocked", {"round_robin": [[100.0]],
                                                    "makeable_split": [[150.0]]}, episodes=1)]
    r1 = reading(one, "o")
    assert r1["floor"] is None and not r1["counts"]


def test_cut_only_mode_drops_the_floor_and_tolerates_missing_blind_routers() -> None:
    rows = [x for x in routing_rows("s", "shocked", {"round_robin": [[100.0], [100.0]],
                                                     "makeable_split": [[110.0], [130.0]]})
            if not x["subject"].endswith("/even_split_rotating")]
    assert reading(rows, "s")["reading"] == "insufficient_members"  # pre-registered: all 9
    r = reading(rows, "s", at.CUT_ONLY)
    assert r["floor_type"] == at.CUT_ONLY and r["counts"] and r["blind_routers"] == 8


def test_family_rule_one_third() -> None:
    rows: list[dict] = []
    for i in range(6):
        gain = 110.0 if i < 2 else 100.0
        rows += routing_rows(f"w{i}", "calm", {"round_robin": [[100.0]] * 2,
                                                "makeable_split": [[gain]] * 2})
    group = {f"w{i}": "f" for i in range(6)}
    res = at.routing(rows, group)
    assert res["groups"][0]["reading"] == "routing_matters"  # 2 of 6
    res = at.routing([x for x in rows if x["world"] != "w1"],
                     {k: v for k, v in group.items() if k != "w1"})
    assert res["groups"][0]["reading"] == "routing_flat"  # 1 of 5
    poor = routing_rows("p", "calm", {"round_robin": [[100.0]] * 2, "even_split": [[50.0]] * 2,
                                      "makeable_split": [[101.5]] * 2})
    assert at.routing(poor, {"p": "g"})["groups"][0]["reading"] == "routing_flat"


# --- headroom and perfect fill ---


def test_headroom_argmax_ties_and_median() -> None:
    """The argmax is the largest replicate-mean units, ties to the smallest member id; the world's
    fill is the mean over episodes of its fill; the family x size value the median."""
    rows = []
    for i, f in enumerate([0.5, 0.9, 0.7]):
        w = f"w{i}"
        rows += [row(w, 1, "b/x", 10, fulfilled=100 * f), row(w, 1, "a/x", 10, fulfilled=0),
                 row(w, 1, "c/x", 5, fulfilled=100)]
    out = at.headroom(rows, None, {f"w{i}": "fam" for i in range(3)})
    assert out[("fam", 12)]["median_fill"] == pytest.approx(0.0)  # a/x wins the tie, fill 0
    out = at.headroom(rows, ["b/x", "c/x"], {f"w{i}": "fam" for i in range(3)})
    assert out[("fam", 12)]["median_fill"] == pytest.approx(0.7)


def test_perfect_fill_is_ordered_over_the_hindsight_baseline() -> None:
    """Per world sum(ordered) / sum(baseline) over its episodes (the argmax member's ordered
    units), the mean over worlds, flagged below the margin."""
    rows = [row("w0", 1, "a/x", 90), row("w0", 2, "a/x", 100), row("w0", 1, "b/x", 50),
            row("w0", 2, "b/x", 50),
            row("w1", 1, "a/x", 95, regime="shocked"), row("w1", 1, "b/x", 20, regime="shocked")]
    pf = at.perfect_fill(rows, None, {"w0": "fam", "w1": "fam"})
    cells = {(c["size"], c["regime"]): c for c in pf["by_size_regime"]}
    assert cells[(12, "calm")]["perfect_fill_ratio"] == pytest.approx(200 / 190)
    assert not cells[(12, "calm")]["unattainable"]  # 1.0526 >= 1.05
    assert cells[(12, "shocked")]["perfect_fill_ratio"] == pytest.approx(100 / 95)
    assert cells[(12, "shocked")]["unattainable"]  # 1.0526 < 1.10


# --- agreement with gate_cli's two-wave screen tables ---


def test_agrees_with_gate_clis_screen_tables(tmp_path: Path) -> None:
    """A dry-run two-wave screen (stub job runner, every member `entity_planner` so W2 = the
    roster): the script's perfect-fill and routing tables equal `gate_cli`'s on its rows."""
    pytest.importorskip("tokenomics")
    from tokenomics.eval.gate import EpisodeRow
    from tokenomics.eval.gate_cli import row_to_dict, run_screen
    from tokenomics.eval.registry import build_worlds_v3
    from tokenomics.eval.roster import Roster, RosterMember, contract_for, is_stochastic

    roster = Roster(name="roster-v3-test", replicates=2, members=tuple(
        RosterMember("entity_planner", o, contract_for("entity_planner", o),
                     is_stochastic("entity_planner", o)) for o in ROUTERS))
    level = {o: 60.0 + 5 * i for i, o in enumerate(ROUTERS)}

    def stub(job: dict) -> dict:
        o = job["subject"].split("/", 1)[1]
        u = level[o] + 3.0 * job["replicate"] + (job["episode"] % 7)
        return row_to_dict(EpisodeRow(
            world=job["world"], size=job["size"], regime=job["regime"], episode=job["episode"],
            subject=job["subject"], replicate=job["replicate"], units=float(u), dead=False,
            demand_digest=f"d{job['episode']}", r_start=1.0, r_end=0.9,
            consumer_fill_rate={"c0": 0.7}, ordered_units=150.0, fulfilled_units=0.6 * u))

    out = tmp_path / "s"
    _, status = run_screen(out_dir=out, horizon=12, workers=1, registry=build_worlds_v3(),
                           roster=roster, dry_run=True, member_waves="v3", worlds_per_family=1,
                           run_job_fn=stub, log=lambda s: None)
    assert status == 0
    rep = json.loads((out / "screening.json").read_text())
    rows = at.load_rows(out / "episodes.csv")
    fam = {r["world"]: r["world"].split("-")[1] for r in rows}
    pf = at.perfect_fill(rows, None, fam)
    gate_world = {w["world"]: w["perfect_fill_ratio"] for w in rep["attainability"]["by_world"]}
    mine = {w["world"]: w["perfect_fill_ratio"] for w in pf["by_world"]}
    assert mine.keys() == gate_world.keys()
    assert all(mine[w] == pytest.approx(gate_world[w], rel=1e-12) for w in mine)
    for key in ("by_size_regime", "by_family"):
        g = {tuple(c[k] for k in ("size", "regime", "family") if k in c): c
             for c in rep["attainability"][key]}
        m = {tuple(c[k] for k in ("size", "regime", "family") if k in c): c for c in pf[key]}
        assert g.keys() == m.keys()
        for k in g:
            assert m[k]["perfect_fill_ratio"] == pytest.approx(g[k]["perfect_fill_ratio"])
            assert m[k]["unattainable"] == g[k]["unattainable"]
    res = at.routing(rows, {r["world"]: (fam[r["world"]], int(r["size"])) for r in rows})
    gate_rt = {w["world"]: w for w in rep["routing"]["worlds"]}
    assert {w["world"] for w in res["worlds"]} == set(gate_rt)
    for w in res["worlds"]:
        g = gate_rt[w["world"]]
        assert (w["reading"], w["counts"], w["input_aware"], w["blind"], w["floor_type"]) == (
            g["reading"], g["counts"], g["input_aware"], g["blind"], g["floor_type"])
        assert w["reach_gain"] == pytest.approx(g["reach_gain"])
        assert (w["floor"] is None) == (g["floor"] is None)
        if w["floor"] is not None:
            assert w["floor"] == pytest.approx(g["floor"])
    gate_fams = {(f["family"], f["size"]): f["reading"] for f in rep["routing"]["families"]}
    assert {g["group"]: g["reading"] for g in res["groups"]} == {
        (f, z): r for (f, z), r in gate_fams.items()}
