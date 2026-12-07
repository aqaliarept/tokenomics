"""The teacher read (rebuild-learned-stack task 3.2, notes/3.2.md): readings on synthetic rows, the licence's secondary
rule, the neutrality and digest checks, the size rule's cuts and reason, the allowance, and one tiny real dry run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tokenomics.eval import plan_ceiling_read as pcr
from tokenomics.eval import rb_teacher_read as tr
from tokenomics.eval.gate import EpisodeRow, row_to_dict

M12 = pcr.members_for(12)
SPLIT, WHOLE = M12  # the split member sets R in every synthetic world-episode below


def _gate_row(world: str, ep: int, subject: str, units: float, dead: bool, regime: str) -> dict[str, str]:
    return row_to_dict(EpisodeRow(world=world, size=12, regime=regime, episode=ep, subject=subject, replicate=0,
                                  units=units, dead=dead, demand_digest="dd", r_start=1.0, r_end=0.8,
                                  consumer_fill_rate={"c1": 0.5, "c2": 0.9}, orders_placed=100, orders_full=60,
                                  orders_partial=10, partial_units=5))


def _row(arm: str, part: str, world: str, ep: int, units: float, dead: bool = False, digest: str = "dd") -> dict:
    regime = "calm" if part == "V" else "shocked"
    kind = "member" if arm.startswith("ref:") else "teacher"
    r = {"job_id": f"{arm}|{world}|{ep}", "kind": kind, "arm": arm, "part": part, "size": 12, "world": world,
         "episode": ep, "regime": regime, "family": "ws_loaded", "units": float(units), "dead": dead,
         "demand_digest": digest, "shock_digest": "sd",
         "gate_row": _gate_row(world, ep, arm, units, dead, regime), "seconds": 1.0,
         "capacity": {"cap_end": 900.0 if kind == "teacher" else 1000.0},
         "probe": {"budget_blocks": {"0": {"final": 60, "raw": 40}}, "budget_cycles": 10,
                   "asks": {"input_asks": 10, "input_units": 100, "input_unfunded_asks": 1,
                            "input_unfunded_units": 2, "investment_asks": 3, "investment_unfunded_asks": 0},
                   "grant_cycles": 10}}
    if kind == "teacher":
        r |= {"declines": {"later": 3, "never": 1}, "beyond_k": 0, "solve_cycles": 100, "unsolved": [],
              "solve": {"total_s": 5.0, "max_s": 0.2, "max_vars": 10}}
    return r


def synth(calm_d: list[float], shocked_d: list[list[float]], t_dead: set[tuple[str, int]] = frozenset(),
          r_units: float = 1000.0) -> tuple[list[dict], list[dict], dict]:
    """Rows, plan and EXP-0156 rows: one calm V world per `calm_d` entry (its teacher - R), one panel world per
    `shocked_d` entry (one value per episode). R = the split member's units; the whole member plays 100 less."""
    rows, ceiling = [], {}
    worlds = [("V", f"v-{i}", [(1000 + i, d)]) for i, d in enumerate(calm_d)] + \
        [("panel", f"p-{i}", [(2000 + 10 * i + k, d) for k, d in enumerate(ds)]) for i, ds in enumerate(shocked_d)]
    for part, w, eps in worlds:
        for ep, d in eps:
            rows.append(_row("rb_teacher", part, w, ep, r_units + d, dead=(w, ep) in t_dead))
            for m, u in ((SPLIT, r_units), (WHOLE, r_units - 100)):
                rows.append(_row(f"ref:{m}", part, w, ep, u))
                ceiling.setdefault(f"{w}|{ep}", {})[m] = {
                    "units": u, "dead": False, "demand_digest": "dd", "shock_digest": "sd", "chain": True,
                    "bounds": {"C_buy": r_units * 1.2, "C_all": r_units * 1.3}}
            for m in tr.read_members(12)[2:]:  # ruling 37: the uncapped members (no EXP-0156 row), below R here
                rows.append(_row(f"ref:{m}", part, w, ep, r_units - 200))
    return rows, [{k: r[k] for k in ("job_id", "kind", "arm", "part", "size", "world", "episode", "regime",
                                     "family")} for r in rows], ceiling


def read(calm_d: list[float], shocked_d: list[list[float]], **kw: Any) -> dict:
    rows, plan, ceiling = synth(calm_d, shocked_d, **kw)
    return tr.reading(rows, plan, ceiling, {}, tr.HORIZON)


PANEL_OK = [[40.0, 60.0, 50.0], [45.0, 55.0, 52.0], [48.0, 51.0, 49.0], [50.0, 47.0, 53.0]]


def test_ahead() -> None:
    d = read([100.0, 110.0, 95.0, 105.0], PANEL_OK)
    assert d["status"] == "valid"
    assert d["cells"]["12/calm"]["rb_teacher"]["label"] == tr.AHEAD
    assert d["cells"]["12/shocked"]["rb_teacher"]["label"] == tr.AHEAD
    assert (d["reading"], d["licence"]) == (tr.AHEAD, "teacher_ahead")
    # the world is the unit: a panel world = the mean of its 3 episodes
    assert d["cells"]["12/shocked"]["rb_teacher"]["per_world"]["p-0"] == pytest.approx(50.0)
    rep = d["reported"]["12/calm"]["arms"]["rb_teacher"]
    assert rep["share_of_room_buy_median"] == pytest.approx(100.0 / 200.0, rel=0.1)
    assert rep["guards"]["run_down"]["ratio"] == pytest.approx(1.0)
    assert rep["stats"]["unfunded_asks"]["unfunded_input_unit_share"] == pytest.approx(0.02)
    # ruling 34.3 (reported): working capacity at the end and r_end over R's member's, capped mean over worlds
    end = rep["end_capacity"]
    assert end["working_capacity"]["capped_mean"] == pytest.approx(0.9)
    assert end["working_capacity"]["worlds_below_margin"] == 4 and end["working_capacity"]["worlds"] == 4
    assert end["r_end"]["capped_mean"] == pytest.approx(1.0) and end["r_end"]["margin"] == 0.95
    assert (end["working_capacity"]["role"], end["r_end"]["role"]) == ("gate_run_down_reading", "reported")  # ruling 35
    assert rep["per_world"]["v-0"]["cap_end_ratio"] == pytest.approx(0.9)


def test_short_and_level() -> None:
    assert read([-100.0, -110.0, -95.0], PANEL_OK)["reading"] == tr.SHORT
    d = read([100.0, -120.0, 30.0, -20.0], PANEL_OK)
    assert d["cells"]["12/calm"]["rb_teacher"]["label"] == tr.LEVEL
    assert (d["reading"], d["licence"]) == (tr.LEVEL, "none")


def test_undefined_with_one_world() -> None:
    d = read([100.0], PANEL_OK)
    assert d["cells"]["12/calm"]["rb_teacher"]["label"] == tr.UNDEFINED
    assert d["reading"] == tr.UNDEFINED and d["licence"] == "none"


def test_deaths_worse_reads_short() -> None:
    d = read([100.0, 110.0, 95.0, 105.0], PANEL_OK, t_dead={("v-1", 1001)})
    c = d["cells"]["12/calm"]["rb_teacher"]
    assert c["deaths_worse"] and c["label"] == tr.SHORT and d["reading"] == tr.SHORT


def test_secondary_rule_counts() -> None:
    noisy = [[1.0, 2.0, 3.0], [2.0, 1.0, 2.0], [1.0, 1.0, 1.0], [400.0, 300.0, 500.0]]  # all ahead, 3 SE too wide
    d = read([100.0, 110.0, 95.0, 105.0], noisy)
    assert d["cells"]["12/shocked"]["rb_teacher"]["label"] == tr.LEVEL
    rule = d["secondary_rule"]
    assert rule["applies"] and rule["holds"]
    assert (rule["panel_worlds_ahead"], rule["panel_world_episodes_ahead"]) == (4, 12)
    assert (d["reading"], d["licence"]) == (tr.LEVEL, "secondary_rule")
    # 9 of 12 world-episodes ahead (every world still ahead on its mean): no licence
    nine = [[-1.0, 2.0, 3.0], [2.0, -1.0, 2.0], [1.0, 1.0, -1.0], [400.0, 300.0, 500.0]]
    d = read([100.0, 110.0, 95.0, 105.0], nine)
    assert d["secondary_rule"]["panel_world_episodes_ahead"] == 9
    assert not d["secondary_rule"]["holds"] and d["licence"] == "none"
    # a panel world behind R: no licence
    behind = [[1.0, 2.0, 3.0], [2.0, 1.0, 2.0], [-5.0, -5.0, 4.0], [400.0, 300.0, 500.0]]
    assert read([100.0, 110.0, 95.0, 105.0], behind)["licence"] == "none"


def test_neutrality_and_digests_flag_a_difference() -> None:
    rows, plan, ceiling = synth([100.0, 110.0], PANEL_OK)
    assert tr.reading(rows, plan, ceiling, {}, tr.HORIZON)["status"] == "valid"
    bad = json.loads(json.dumps(ceiling))
    bad["v-0|1000"][SPLIT]["units"] += 1
    d = tr.reading(rows, plan, bad, {}, tr.HORIZON)
    assert d["status"] == "invalid" and any("v-0|1000" in x and "units" in x for x in d["invalid"])
    bad = json.loads(json.dumps(ceiling))
    bad["p-1|2011"][WHOLE]["shock_digest"] = "other"
    assert tr.reading(rows, plan, bad, {}, tr.HORIZON)["status"] == "invalid"
    # off the registered horizon neutrality is not checked (EXP-0156 played 100), digests still are
    assert tr.reading(rows, plan, bad, {}, 12)["neutrality"]["checked"] is False
    r2 = [dict(r, demand_digest="x") if r["arm"] == "rb_teacher" and r["world"] == "v-1" else r for r in rows]
    d = tr.reading(r2, plan, ceiling, {}, 12)
    assert d["status"] == "invalid" and any("digests differ" in x for x in d["invalid"])
    d = tr.reading(rows[:-1], plan, ceiling, {}, tr.HORIZON)
    assert d["status"] == "invalid" and "without a row" in d["invalid"][0]


# --- the size rule ---


def _timing(long_future_42: bool = False) -> tuple[dict, dict]:
    price, counts = {}, {}
    for arm in (*tr.ARMS, *(f"ref:{m}" for m in pcr.members_for(42))):
        price[f"42/V/{arm}"] = 400.0
        counts[f"42/V/{arm}"] = 6
    for arm in (*tr.ARMS, *(f"ref:{m}" for m in M12)):
        price[f"12/V/{arm}"] = 12.0
        counts[f"12/V/{arm}"] = 16
    if long_future_42:
        price["42/V/rb_teacher_future"] = tr.LONG_42_S + 1
    return {"price_s": price, "rss_mb": {k: 600.0 for k in price}}, counts


def test_size_rule_cuts_in_order_and_names_the_reason() -> None:
    timing, counts = _timing()
    full = tr.size_plan(timing, counts, 0.0, 4, allowance=1e9)
    assert full["run"] and full["cuts"] == [] and full["reason"] is None
    one = tr.size_plan(timing, tr.cut_counts(counts, [tr.CUT_ORDER[0]]), 0.0, 4, allowance=1e9)
    assert one["estimate_vcpu_h"] < full["estimate_vcpu_h"]
    mid = tr.STOP_FACTOR * (one["estimate_vcpu_h"] + full["estimate_vcpu_h"]) / 2
    p = tr.size_plan(timing, counts, 0.0, 4, allowance=mid)
    assert p["run"] and p["cuts"] == [tr.CUT_ORDER[0]]
    assert "42/V/rb_teacher_visible" not in p["counts"] and "42/V/rb_teacher_kbuy" in p["counts"]
    # nothing fits: every cut taken, 12 producers never cut, the reason names stop, room and billed
    p = tr.size_plan(timing, counts, 1.0, 4, allowance=1.0)
    assert not p["run"] and p["cuts"] == list(tr.CUT_ORDER)
    assert all(k.startswith("12/") for k in p["counts"]) and p["counts"] == {k: v for k, v in counts.items()
                                                                             if k.startswith("12/")}
    assert "stop" in p["reason"] and "room 0.000" in p["reason"] and "billed 1.0" in p["reason"]
    assert (p["allowance_vcpu_h"], p["room_vcpu_h"]) == (1.0, 0.0)


def test_size_rule_long_42_episode_cuts_42() -> None:
    timing, counts = _timing(long_future_42=True)
    p = tr.size_plan(timing, counts, 0.0, 4, allowance=1e9)
    assert p["cuts"] == ["42"] and p["long_42"] == ["42/V/rb_teacher_future"] and p["run"]
    assert not any(k.startswith("42/") for k in p["counts"])


def test_size_needs_the_allowance(tmp_path: Path) -> None:
    out = tmp_path / "size"
    assert tr.main(["--mode", "size", "--dry-run", "--out-dir", str(out)]) == 2
    marker = json.loads((out / "size.exit").read_text())
    assert marker["exit_code"] == 2 and "allowance" in marker["error"]


def test_real_run_refused_without_the_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tr, "PREREG_SHA256", "")
    out = tmp_path / "real"
    assert tr.main(["--mode", "run", "--out-dir", str(out), "--source-commit", "a" * 40]) == 2
    assert "not pinned" in json.loads((out / "run.exit").read_text())["error"]


def test_pinned_prereg_matches_the_code_and_a_real_run_needs_sizes(tmp_path: Path) -> None:
    """Rulings 39 / 41: v1 is frozen on EXP-0159 attempt 4's choice (`forecast|mean|5|0.5`, `headroom`); the pinned
    file equals the code's document, and a real run still refuses without the size step's sizes.json."""
    if tr.input_problems() or not tr.input_path("choice").read_bytes().startswith(b"{"):
        pytest.skip("inputs are not present (git lfs pull)")
    assert tr.PREREG_SHA256 and tr.prereg_problems() == []
    assert tr.combination() == "forecast|mean|5|0.5" and "attempt-4" in tr.CHOICE
    out = tmp_path / "real"
    assert tr.main(["--mode", "run", "--out-dir", str(out), "--source-commit", "a" * 40]) == 2
    assert "sizes" in json.loads((out / "run.exit").read_text())["error"]


# --- one tiny real dry run (horizon 12, one 12-producer world, every arm plus R) ---


def test_tiny_dry_run_is_valid_and_recomputes(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    if tr.input_problems(names=["v_list", "panel_list", "v_rows", "panel_rows"]):
        pytest.skip("EXP-0156's inputs are not present (git lfs pull)")
    out = tmp_path / "dry"
    assert tr.main(["--mode", "run", "--dry-run", "--worlds", "12:1", "--horizon", "12", "--workers", "1",
                    "--out-dir", str(out)]) == 0
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert sorted(r["arm"] for r in rows) == sorted([*tr.ARMS, tr.TWIN, *(f"ref:{m}" for m in tr.read_members(12))])
    assert all(r.get("replenish_edge_asks") == 0 for r in rows if r["arm"] != tr.TWIN)  # ADR-0074: never at the edge
    # the teacher's env (rb_imitation.make_env) and the gate's `_play` env give the same digests
    assert len({(r["demand_digest"], r["shock_digest"]) for r in rows}) == 1
    # ruling 39: every probed row carries the largest bid list and the bids past the slots (the twin carries no probe)
    assert all(r["probe"]["max_bid_list"] > 0 and r["probe"]["bids_past_slots"] >= 0 for r in rows if r["arm"] != tr.TWIN)
    d = json.loads((out / "reading.json").read_text())
    assert d["status"] == "valid" and d["invalid"] == [] and d["note_dry"]
    assert d["reading"] == tr.UNDEFINED  # one world in one cell
    stats = d["reported"]["12/calm"]["arms"]["rb_teacher"]["stats"]
    assert stats["bid_lists"]["max_bid_list"] > 0 and "share_of_room_note" in d["reported"]["12/calm"]["arms"]["rb_teacher"]
    assert json.loads((out / "run.exit").read_text())["exit_code"] == 0
    assert tr.main(["--mode", "recompute", "--out-dir", str(out)]) == 0


def test_the_twin_must_equal_the_probed_deciding_row() -> None:
    """The deciding arm is played once more without any probe on the first world-episode of each (size, cell); a twin
    that differs from its probed row (units, death, digests, the gate row) makes the read invalid."""
    rows, plan, ceiling = synth([100.0, 110.0], PANEL_OK)
    pr = next(r for r in rows if r["arm"] == "rb_teacher" and r["world"] == "v-0")
    twin = {k: pr[k] for k in ("part", "size", "world", "episode", "regime", "family", "units", "dead",
                               "demand_digest", "shock_digest", "gate_row", "seconds")} | {
        "job_id": f"{tr.TWIN}|v-0|1000", "kind": "twin", "arm": tr.TWIN}
    keys = ("job_id", "kind", "arm", "part", "size", "world", "episode", "regime", "family")
    plan2 = plan + [{k: twin[k] for k in keys}]
    d = tr.reading(rows + [twin], plan2, ceiling, {}, tr.HORIZON)
    assert d["status"] == "valid" and d["twin"] == {"rows": 1, "differences": []}
    d = tr.reading(rows + [twin | {"units": twin["units"] + 1}], plan2, ceiling, {}, tr.HORIZON)
    assert d["status"] == "invalid" and any("twin" in x and "units" in x for x in d["invalid"])
    # one twin per (size, cell) in the job plan
    s = [{"part": "V", "size": 12, "world": f"v-{i}", "episode": i, "regime": "calm", "family": "ws_loaded",
          "entry": {}, "members": []} for i in range(3)] + \
        [{"part": "panel", "size": 12, "world": "p-0", "episode": 9, "regime": "shocked", "family": "ws_loaded",
          "entry": {}, "members": []}]
    js = tr.jobs_for(s, 12, "forecast|mean|8|0.5")
    assert [j["world"] for j in js if j["kind"] == "twin"] == ["v-0", "p-0"]
    assert all(tr.class_of(j) == f"12/{j['part']}/rb_teacher" for j in js if j["kind"] == "twin")


def test_probe_reads_the_bid_list_at_production_and_counts_past_the_slots() -> None:
    """Ruling 39: the probe wraps each producer's `produce` once per system and reads its bid list at entry; bids past
    K_BID are counted per producer-cycle; the wrapped call returns what the original returns."""
    from types import SimpleNamespace

    from tokenomics.env.producer_turns import K_BID, K_RES

    class Prod:
        def __init__(self, n: int, res: int = 0) -> None:
            self.bids = list(range(n))
            self.reservations, self.pending = list(range(res)), []

        def produce(self, outage: bool = False) -> str:
            self.bids = []
            return "made"

    a, b = Prod(3), Prod(K_BID + 5, res=K_RES + 2)
    system = SimpleNamespace(producing_agents={"p1": a, "p2": b}, cycle_counter=1)
    env = SimpleNamespace(system=system, spec_=SimpleNamespace(accept_slots=None))
    probe = tr.Probe()
    pol = probe.producing(lambda e, agent: "act")
    assert pol(env, "producer-p1") == "act" and pol(env, "producer-p2") == "act"  # wrapped once, not twice
    assert a.produce() == "made" and b.produce() == "made"
    assert (probe.max_bids, probe.past_slots) == (K_BID + 5, 5)
    b.bids = list(range(K_BID + 2))
    b.produce()
    s = probe.summary()
    assert (s["max_bid_list"], s["bids_past_slots"]) == (K_BID + 5, 7)
    assert s["claims_past_slots"] == 4  # ruling 44: two producer-cycles of b with K_RES + 2 carried reservations
    # under the env's raised slots (rulings 44 / 45) nothing is past them
    c = Prod(K_BID + 5, res=K_RES + 2)
    raised = tr.Probe()
    raised.producing(lambda e, agent: "act")(SimpleNamespace(system=SimpleNamespace(producing_agents={"c": c},
                                                                                    cycle_counter=1),
                                                             spec_=SimpleNamespace(accept_slots=(1024, 128, 96))), "x")
    c.produce()
    assert (raised.past_slots, raised.claims_past) == (0, 0)


def test_the_teacher_arms_at_42_carry_the_raised_slots_and_r_does_not() -> None:
    """Rulings 44 / 45: at 42 the teacher's arms and the twin play under `ACCEPT_SLOTS[42]`; R's members (plain env)
    and every 12-producer job carry no slots (today's 64 / 48 / 48)."""
    s = [{"part": "V", "size": size, "world": f"w{size}", "episode": 1, "regime": "calm", "family": "ws_loaded",
          "entry": {}, "members": [{"subject": "a/b", "producing": "a", "ordering": "b"}]} for size in (12, 42)]
    js = tr.jobs_for(s, 12, "forecast|mean|5|0.5")
    for j in js:
        want = list(tr.ACCEPT_SLOTS[42]) if j["size"] == 42 and j["kind"] in ("teacher", "twin") else None
        assert j.get("slots") == want, j["job_id"]
    assert tr.ACCEPT_SLOTS[42] == (1024, 128, 96)



def test_a_42_cell_whose_bid_list_passes_the_raised_slots_is_marked_without_ratios() -> None:
    """Ruling 47: every row keeps its largest list; a 42 cell where a bid list passes the raised slots (1,024) is
    marked and its ratios are not quoted."""
    rows, plan, ceiling = synth([100.0, 110.0], PANEL_OK)
    for r in rows:
        r["size"] = 42
        r["probe"] = dict(r["probe"], max_bid_list=1100 if r["world"] == "v-0" and r["arm"] == "rb_teacher" else 70)
    plan = [dict(p, size=42) for p in plan]
    members = list(tr.read_members(42))
    ceil42 = {}
    for k, v in ceiling.items():
        ceil42[k] = {m: dict(next(iter(v.values()))) for m in pcr.members_for(42)}
    rows2 = [r for r in rows if not r["arm"].startswith("ref:")]
    for r in [r for r in rows if r["arm"] == f"ref:{SPLIT}"]:
        for m in members:
            rows2.append(dict(r, arm=f"ref:{m}", job_id=f"ref:{m}|{r['world']}|{r['episode']}"))
    plan2 = [{k: r[k] for k in ("job_id", "kind", "arm", "part", "size", "world", "episode", "regime", "family")}
             for r in rows2]
    d = tr.reading(rows2, plan2, ceil42, {}, tr.HORIZON)
    rep = d["reported"]["42/calm"]
    assert rep["slots_exceeded"]["world_episodes"] == ["v-0|1000"] and "ratios_not_quoted" in rep
    assert all(w["ratio_to_R"] is None for a in rep["arms"].values() for w in a["per_world"].values())
