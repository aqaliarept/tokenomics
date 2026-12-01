"""The hindsight plan ceiling (rebuild-learned-stack D8.2, rulings 4-6; notes/2.1.md): hand-checked tiny worlds where
each bound is known, a reference that is optimal gives a chain of equal values, and on a played episode the chain nests
with C_all not below either reference member."""

from __future__ import annotations

import pytest

pytest.importorskip("scipy")

from tokenomics.eval import plan_ceiling as pc  # noqa: E402

RESTORE_ONLY = {pc.RESTORE: (9, 2, "c"), pc.UPGRADE: (9, 0, "c")}


def _spec(produces: set[int], cap: int, *, mx: int | None = None, deg: int = 0, invest: dict | None = None,
          limit: int = 0) -> pc.ProducerSpec:
    return pc.ProducerSpec(frozenset(produces), {"c": cap}, {"c": cap if mx is None else mx}, deg,
                           invest or {pc.RESTORE: (99, 0, "c"), pc.UPGRADE: (99, 0, "c")}, limit, {})


def _play(world: pc.World, cycles: int, delivered: float, bids: list[pc.RoutedBid], orders: dict,
          caps: dict[str, list[int]]) -> pc.Play:
    cap = {(m, "c", t): v for m, vs in caps.items() for t, v in enumerate(vs, 1)}
    return pc.Play(cycles, delivered, cap, {}, {}, {}, bids, orders)


SHEETS = {1: pc.Sheet({"c": 1}, {}), 2: pc.Sheet({"c": 1}, {3: 1}), 3: pc.Sheet({"c": 1}, {}),
          9: pc.Sheet({"c": 1}, {}), 99: pc.Sheet({"c": 1}, {})}


def test_each_bound_on_a_hand_checked_world() -> None:
    """A makes product 1 (2 / cycle), B makes it too (1 / cycle); TTL 1, 2 cycles. Order o1: 3 units at t = 1, routed
    to A at 1 and accepted, never made (R = 0); order o2: 2 units at t = 2, routed to A at 2 and declined.
    C_work: o1's bid at t 1-2 -> 3. C_accept: o2's bid too, A's 4 units over two cycles -> 4. C_route: any declarer:
    o1 3 (A t1 2 + B t1 1), o2 2 (A t2) -> 5."""
    world = pc.World(2, 1, SHEETS, {"A": _spec({1}, 2), "B": _spec({1}, 1)},
                     [pc.ConsumerOrder("o1", 1, 3, 1), pc.ConsumerOrder("o2", 1, 2, 2)], {}, set())
    bids = [pc.RoutedBid("o1", "A", 1, 3, 1, True, pc.CONSUMER), pc.RoutedBid("o2", "A", 1, 2, 2, False, pc.CONSUMER)]
    orders = {"o1": (pc.CONSUMER, 1, 3, 1, None), "o2": (pc.CONSUMER, 1, 2, 2, None)}
    play = _play(world, 2, 0.0, bids, orders, {"A": [2, 2], "B": [1, 1]})
    got = {b: pc.solve(world, play, b).value for b in pc.BOUNDS}
    assert got[pc.C_WORK] == pytest.approx(3) and got[pc.C_ACCEPT] == pytest.approx(4)
    assert got[pc.C_ROUTE] == pytest.approx(5) and got[pc.C_BUY] == pytest.approx(5)


def test_input_buying_and_its_lead_time() -> None:
    """F assembles product 2 from one unit of input 3 (made by S); an order for 2 units at t = 1, TTL 2, 3 cycles, no
    input ever bought: C_accept = C_route = 0; C_buy: S makes at t 1-2, F assembles at t 2-3 -> 2."""
    world = pc.World(3, 2, SHEETS, {"F": _spec({2}, 1), "S": _spec({3}, 1)}, [pc.ConsumerOrder("o", 2, 2, 1)],
                     {}, set())
    play = _play(world, 3, 0.0, [pc.RoutedBid("o", "F", 2, 2, 1, True, pc.CONSUMER)],
                 {"o": (pc.CONSUMER, 2, 2, 1, None)}, {"F": [1, 1, 1], "S": [1, 1, 1]})
    got = {b: pc.solve(world, play, b).value for b in pc.BOUNDS}
    assert got[pc.C_ACCEPT] == pytest.approx(0) and got[pc.C_ROUTE] == pytest.approx(0)
    assert got[pc.C_BUY] == pytest.approx(2)


def test_investments_free_in_c_all_with_relaxed_degradation() -> None:
    """A makes product 1, capacity 2 = max, degradation 50%: the realised path 2, 1, 0 gives C_buy = 3. In C_all a
    restoration (+2, product 9 from B, 1 / cycle) completes at t = 1 and t = 2, so A works 2 every cycle -> 6."""
    world = pc.World(3, 2, SHEETS, {"A": _spec({1}, 2, deg=50, invest=RESTORE_ONLY), "B": _spec({9}, 1)},
                     [pc.ConsumerOrder("o", 1, 10, 1)], {}, set())
    play = _play(world, 3, 0.0, [], {"o": (pc.CONSUMER, 1, 10, 1, None)}, {"A": [2, 1, 0], "B": [1, 1, 1]})
    assert pc.solve(world, play, pc.C_BUY).value == pytest.approx(3)
    assert pc.solve(world, play, pc.C_ALL).value == pytest.approx(6)


def test_an_optimal_reference_gives_an_equal_chain() -> None:
    """One producer with room for everything; the reference makes the whole order: every bound equals R."""
    world = pc.World(2, 1, SHEETS, {"A": _spec({1}, 5)}, [pc.ConsumerOrder("o", 1, 3, 1)], {}, set())
    play = _play(world, 2, 3.0, [pc.RoutedBid("o", "A", 1, 3, 1, True, pc.CONSUMER)],
                 {"o": (pc.CONSUMER, 1, 3, 1, None)}, {"A": [5, 5]})
    c = pc.chain(world, play)
    assert c.problems == [] and all(r.value == pytest.approx(3) for r in c.bounds.values())


def test_a_capacity_hit_and_an_outage_bound_c_all() -> None:
    """A capacity hit of 0.5 at t = 2 leaves at most (1 - 0.5) x 4 + 1 = 3; an outage at t = 3 makes nothing."""
    world = pc.World(3, 2, SHEETS, {"A": _spec({1}, 4)}, [pc.ConsumerOrder("o", 1, 20, 1)],
                     {("A", "c", 2): 0.5}, {("A", 3)})
    play = _play(world, 3, 0.0, [], {"o": (pc.CONSUMER, 1, 20, 1, None)}, {"A": [4, 2, 2]})
    assert pc.solve(world, play, pc.C_ALL).value == pytest.approx(4 + 3)


def test_the_chain_nests_on_a_played_episode() -> None:
    """Both reference members on one V candidate world at horizon 12: R = the row's units, the chain nests, C_all is not
    below either member, the observer's capacity identities hold."""
    from tokenomics.env import TokenomicsAECEnv
    from tokenomics.eval import gate_cli as g
    from tokenomics.eval import prescreen as p
    from tokenomics.eval.joint_stack import joint_stack_env
    from tokenomics.eval.registry import with_world_rules
    from tokenomics.eval.runner import run_episode
    from tokenomics.eval.task_archive import REPRODUCERS
    from tokenomics.train import rb_worlds as rb

    horizon = 12
    d = next(x for x in rb.draws(rb.VALID_ATLAS, "ws_loaded", 12, "calm") if x.candidate is not None)
    e = rb.entry(rb.VALID_ATLAS, "ws_loaded", 12, "calm", d)
    g._worker_init(horizon, None, None)
    plays = []
    for job in g.build_jobs([e], p.selection_roster(), None):
        if job["replicate"] != 0 or job["episode"] != e.episode_seeds[0]:
            continue
        gen = job["generator"]
        cfg = with_world_rules(REPRODUCERS[gen["generator"]](job["world_seed"], **gen.get("params", {})),
                               job.get("fund_mechanism"), job.get("partial_delivery"))
        env = (joint_stack_env(cfg, horizon) if job["contract"] == g.JOINT_STACK
               else TokenomicsAECEnv(config=cfg, horizon=horizon))
        obs = pc.PlanObserver()
        obs.attach(env)
        prod, order = g._policies(job)
        run_episode(env, prod, order, seed=job["episode"], action_seed=job["action_seed"])
        assert obs.problems == []
        plays.append((obs, float(env.episode_stats["consumer_fulfilled_units"] if not isinstance(
            env.episode_stats["consumer_fulfilled_units"], dict)
            else sum(env.episode_stats["consumer_fulfilled_units"].values()))))
    assert len(plays) == 2
    units = [u for _, u in plays]
    for obs, u in plays:
        play = obs.play()
        assert play.delivered == pytest.approx(u)
        c = pc.chain(obs.world, play, units)
        assert c.problems == [] and c.death is None
        vals = [play.delivered] + [c.bounds[b].value for b in pc.BOUNDS]
        assert all(a <= b + 1e-6 * max(1, u) for a, b in zip(vals, vals[1:]))
        assert c.bounds[pc.C_ALL].value >= max(units) - 1e-6


def _row(world: str, member: str, regime: str, units: float, bounds: dict[str, float], dead: bool = False,
         problems: list[str] | None = None) -> dict:
    return {"world": world, "size": 12, "regime": regime, "family": "ws_loaded", "episode": 1, "member": member,
            "units": units, "dead": dead, "cycles": 100, "demand_digest": "d", "shock_digest": "s",
            "bounds": bounds, "problems": problems or []}


def _b(a: float, r: float, buy: float, all_: float) -> dict[str, float]:
    return {pc.C_WORK: a, pc.C_ACCEPT: a, pc.C_ROUTE: r, pc.C_BUY: buy, pc.C_ALL: all_}


def test_the_reading_labels_deaths_and_validity() -> None:
    """Pooled ratios per regime against 1.05 / 1.10: attainable on C_buy, investment_needed on C_all only,
    out_of_reach below on C_all; the member setting R decides; deaths are marked and read without beside; a problem or
    a digest difference makes the read invalid."""
    from tokenomics.eval import plan_ceiling_read as r

    m1, m2 = r.MEMBERS
    rows = [_row("w1", m1, "calm", 100, _b(100, 100, 106, 106)), _row("w1", m2, "calm", 90, _b(90, 90, 90, 90)),
            _row("w2", m1, "shocked", 100, _b(100, 100, 111, 112)), _row("w2", m2, "shocked", 50, _b(50, 50, 50, 60))]
    assert r.reading(rows)["reading"] == r.ATTAINABLE
    rows[2] = _row("w2", m1, "shocked", 100, _b(100, 100, 105, 112))
    assert r.reading(rows)["reading"] == r.INVESTMENT_NEEDED
    rows[2] = _row("w2", m1, "shocked", 100, _b(100, 100, 105, 108), dead=True)
    doc = r.reading(rows)
    assert doc["reading"] == r.OUT_OF_REACH and doc["sizes"]["12"]["deaths"] == ["w2"]
    assert doc["sizes"]["12"]["without_deaths"]["reading"] == r.ATTAINABLE
    assert doc["sizes"]["12"]["without_deaths"]["differs"] is True
    bad = [*rows[:3], {**rows[3], "shock_digest": "x"}]
    assert r.reading(bad)["status"] == "invalid"
    assert r.reading([*rows[:3], {**rows[3], "problems": ["C_buy: unsolved"]}])["status"] == "invalid"


def test_the_ceiling_pre_registration_matches_the_code() -> None:
    from tokenomics.eval import plan_ceiling_read as r

    assert r.prereg_problems() == []


def test_the_schedules_must_equal_the_realised_orders_on_the_played_cycles() -> None:
    """The 2.1 review: after a death or a horizon cut C_all reads demand from the schedules; on the played cycles they
    must equal the realised consumer orders (product, quantity, placement), else the chain is invalid."""
    world = pc.World(3, 1, SHEETS, {"A": _spec({1}, 5)},
                     [pc.ConsumerOrder("c@1", 1, 2, 1), pc.ConsumerOrder("c@2", 1, 2, 2), pc.ConsumerOrder("c@3", 1, 4, 3)],
                     {}, set())
    orders = {"o1": (pc.CONSUMER, 1, 2, 1, None), "o2": (pc.CONSUMER, 1, 2, 2, None)}
    cut = _play(world, 2, 4.0, [pc.RoutedBid("o1", "A", 1, 2, 1, True, pc.CONSUMER),
                                pc.RoutedBid("o2", "A", 1, 2, 2, True, pc.CONSUMER)], orders, {"A": [5, 5]})
    c = pc.chain(world, cut)
    assert c.problems == [] and c.death == 2
    assert c.bounds[pc.C_ALL].value == pytest.approx(8)  # the third cycle's order from the schedule
    wrong = _play(world, 2, 4.0, [], {"o1": (pc.CONSUMER, 1, 3, 1, None), "o2": (pc.CONSUMER, 1, 2, 2, None)},
                  {"A": [5, 5]})
    assert any("schedules" in p for p in pc.schedule_problems(world, wrong))


def test_a_saved_trace_rebuilds_the_world_and_the_play() -> None:
    world = pc.World(3, 2, SHEETS, {"A": _spec({1}, 2, deg=50, invest=RESTORE_ONLY), "B": _spec({9}, 1)},
                     [pc.ConsumerOrder("o", 1, 10, 1)], {("A", "c", 2): 0.5}, {("B", 3)})
    play = _play(world, 3, 1.0, [pc.RoutedBid("o", "A", 1, 10, 1, True, pc.CONSUMER)],
                 {"o": (pc.CONSUMER, 1, 10, 1, None)}, {"A": [2, 1, 0], "B": [1, 1, 1]})
    assert pc.world_from(pc.world_doc(world)) == world
    assert pc.play_from(pc.play_doc(play)) == play


def test_the_reference_members_are_k5_rf5x_and_the_random_producer_at_42() -> None:
    """Ruling 18: `k5_rf5x` x makeable_split and x MWW at 12; at 42 also `random` x makeable_split; replicate 0, the
    first V episode."""
    from tokenomics.eval import plan_ceiling_read as r
    from tokenomics.train import rb_worlds as rb

    k5x = "entity_planner_buyahead_k5_rf5_ex"
    assert r.MEMBERS == (f"{k5x}/makeable_split", f"{k5x}/makeable_weighted_whole")
    for size, fam in ((12, "ws_loaded"), (42, "ws_wide")):
        d = next(x for x in rb.draws(rb.VALID_ATLAS, fam, size, "calm") if x.candidate is not None)
        e = rb.entry(rb.VALID_ATLAS, fam, size, "calm", d)
        js = r.jobs([e])
        assert len(js) == 1 and js[0]["episode"] == e.episode_seeds[0]  # ruling 20: one job per world-episode
        ms = js[0]["members"]
        assert {j["subject"] for j in ms} == set(r.members_for(size)) and len(ms) == len(r.members_for(size))
        assert {(j["replicate"], j["episode"]) for j in ms} == {(0, e.episode_seeds[0])}
        assert js[0]["chain"] == ("all" if size == 12 else "reference")
        assert [j["episode"] for j in r.jobs([e], 2)] == list(e.episode_seeds[:2])
    assert r.members_for(42) == r.MEMBERS + ("random/makeable_split",)


# --- ruling 20 (after EXP-0156 attempt 1) ---


def test_the_run_order_puts_12_first_and_ws_wide_first_at_42() -> None:
    from tokenomics.eval import plan_ceiling_read as r

    js = [{"size": 42, "family": "ws_loaded", "world": "a"}, {"size": 42, "family": "ws_wide", "world": "b"},
          {"size": 12, "family": "ws_loaded", "world": "c"}, {"size": 12, "family": "ws_loaded", "world": "d"}]
    assert [j["world"] for j in r.run_order(js)] == ["c", "d", "b", "a"]


def _timing(rss: float = 1200.0, **price: float) -> dict:
    return {"load_factor": 1.5, "price_s": {"12/ws_loaded": 40.0, "42/ws_loaded": 700.0, "42/ws_wide": 1600.0, **price},
            "jobs": {k: {"peak_rss_mb": 300.0 if k.startswith("12/") else rss}
                     for k in ("12/ws_loaded", "42/ws_loaded", "42/ws_wide")}}


def test_the_size_rule_prices_by_family_and_picks_the_cheapest_type() -> None:
    """Each job priced by its family and size; wall = max(longest, sum / vCPU) x the load factor + setup; billed =
    wall x vCPU; the type with the least billed vCPU-h."""
    from tokenomics.eval import plan_ceiling_read as r

    counts = {"12/ws_loaded/calm": 16, "42/ws_loaded/calm": 2, "42/ws_wide/calm": 2, "42/ws_wide/shocked": 2}
    plan = r.size_plan(_timing(), counts, 0.0)
    total = 16 * 40 + 2 * 700 + 4 * 1600
    want = {t: (max(1600, total / v) * 1.5 + r.SETUP_S) * v / 3600 for t, v in r.CCX_TYPES.items()}
    t = min(want, key=want.get)
    assert plan["type"] == t and plan["estimate_vcpu_h"] == pytest.approx(want[t]) and plan["cuts"] == []
    assert plan["run"] and plan["workers"] == r.CCX_TYPES[t] == plan["vcpu"]  # 1.2 GB jobs fit every type


def test_the_memory_bound_caps_the_workers_or_skips_a_type() -> None:
    """The superviser's memory bound: on each type at most RAM_MARGIN x RAM / (the largest planned job's peak memory)
    workers; the whole type is billed; a type that holds no job is skipped."""
    from tokenomics.eval import plan_ceiling_read as r

    counts = {"12/ws_loaded/calm": 16, "42/ws_wide/calm": 2}
    plan = r.size_plan(_timing(rss=5000.0), counts, 0.0)  # 5 GB jobs: ccx13 (8 GB) holds 1, ccx23 2, ccx33 5
    caps = {t: min(v, int(r.CCX_RAM_GB[t] * 1024 * r.RAM_MARGIN // 5000)) for t, v in r.CCX_TYPES.items()}
    assert caps["ccx13"] == 1 and caps["ccx23"] == 2 and plan["workers"] == caps[plan["type"]]
    ps = [40.0] * 16 + [1600.0] * 2
    want = {t: (max(1600.0, sum(ps) / caps[t]) * 1.5 + r.SETUP_S) * v / 3600 for t, v in r.CCX_TYPES.items()}
    assert plan["type"] == min(want, key=want.get) and plan["estimate_vcpu_h"] == pytest.approx(min(want.values()))
    small = r.size_plan(_timing(rss=7000.0), counts, 0.0)
    assert small["type"] != "ccx13"  # 7 GB > 0.8 x 8 GB: ccx13 holds none and is skipped
    with pytest.raises(ValueError, match="no dedicated type"):
        r.size_plan(_timing(rss=10 ** 6), counts, 0.0)


def test_the_cuts_follow_ruling_20_and_never_touch_12() -> None:
    from tokenomics.eval import plan_ceiling_read as r

    counts = {"12/ws_loaded/calm": 16, "42/ws_loaded/calm": 2, "42/ws_wide/calm": 2, "42/ws_wide/shocked": 2}
    assert r.cut_counts(counts, ["42:ws_wide:one_per_regime"], 1) == {
        "12/ws_loaded/calm": 16, "42/ws_loaded/calm": 2, "42/ws_wide/calm": 1, "42/ws_wide/shocked": 1}
    assert r.cut_counts(counts, ["42:ws_wide:one_per_regime", "42:ws_wide"], 1) == {
        "12/ws_loaded/calm": 16, "42/ws_loaded/calm": 2}
    assert r.cut_counts(counts, list(r.CUT_ORDER), 1) == {"12/ws_loaded/calm": 16}
    huge = r.size_plan(_timing(**{"42/ws_wide": 60000.0}), counts, 0.0)
    assert huge["cuts"][:2] == ["42:ws_wide:one_per_regime", "42:ws_wide"] and "12/ws_loaded/calm" in huge["counts"]
    never = r.size_plan(_timing(**{"12/ws_loaded": 10 ** 6}), counts, 0.0)
    assert never["cuts"] == list(r.CUT_ORDER) and never["counts"] == {"12/ws_loaded/calm": 16} and not never["run"]

    class E:
        def __init__(self, size: int, family: str, regime: str, i: str) -> None:
            self.size, self.family, self.regime, self.id = size, family, regime, i

    es = [E(12, "ws_loaded", "calm", "a"), E(42, "ws_wide", "calm", "b"), E(42, "ws_wide", "calm", "c"),
          E(42, "ws_loaded", "calm", "d")]
    assert [e.id for e in r.plan_entries(es, ["42:ws_wide:one_per_regime"])] == ["a", "b", "d"]
    assert [e.id for e in r.plan_entries(es, ["42"])] == ["a"]


def test_at_42_only_the_member_that_sets_r_has_a_chain() -> None:
    """Rows of the other members carry units and digests without bounds; the member that sets R must have a chain."""
    from tokenomics.eval import plan_ceiling_read as r

    m1, m2, m3 = r.members_for(42)
    rows = [{**_row("w", m1, "calm", 100, _b(100, 100, 120, 130)), "size": 42, "chain": True},
            {**_row("w", m2, "calm", 90, None), "size": 42, "chain": False},
            {**_row("w", m3, "calm", 80, None), "size": 42, "chain": False}]
    doc = r.reading(rows)
    assert doc["status"] == "valid" and doc["sizes"]["42"]["deciding"] is False
    rows[1]["units"] = 110
    assert r.reading(rows)["status"] == "invalid"  # the member that sets R has no chain


def test_the_panel_lists_the_development_shocked_ws_loaded_gate_worlds(tmp_path) -> None:
    from tokenomics.eval import plan_ceiling_read as r
    from tokenomics.eval.registry import build_worlds_v3, save_registry

    reg = build_worlds_v3()
    path = tmp_path / "worlds.json"
    save_registry(reg, path)
    doc = r.panel_list(path)
    want = [e for e in reg.entries if (e.split, e.status, e.family, e.regime)
            == ("development", "gate", "ws_loaded", "shocked")]
    assert [w["id"] for w in doc["worlds"]] == [e.id for e in want] and want
    assert doc["episodes_per_world"] == 3 and doc["dry_run"] is False
    assert all(w["fund_mechanism"] == reg.fund_mechanism and w["partial_delivery"] == reg.partial_delivery
               for w in doc["worlds"])
    (tmp_path / "panel.json").write_text(__import__("json").dumps(doc))
    es = r._entries(tmp_path / "panel.json", [12, 42])
    assert r.episodes_per_world(tmp_path / "panel.json") == 3
    assert {j["episode"] for j in r.jobs(es[:1], 3)} == set(es[0].episode_seeds[:3])


def test_the_combined_reading_takes_calm_from_v_and_shocked_from_the_panel() -> None:
    from tokenomics.eval import plan_ceiling_read as r

    m1, m2 = r.MEMBERS
    v = [_row("v1", m1, "calm", 100, _b(100, 100, 106, 106)), _row("v1", m2, "calm", 90, _b(90, 90, 90, 90)),
         _row("vs", m1, "shocked", 100, _b(100, 100, 100, 100)), _row("vs", m2, "shocked", 1, _b(1, 1, 1, 1))]
    p = [_row("p1", m1, "shocked", 100, _b(100, 100, 111, 112)), _row("p1", m2, "shocked", 50, _b(50, 50, 50, 60)),
         _row("pc", m1, "calm", 100, _b(100, 100, 100, 100)), _row("pc", m2, "calm", 1, _b(1, 1, 1, 1))]
    doc = r.combined_reading(v, p, {"calm": "V", "shocked": "panel"})
    assert doc["reading"] == r.ATTAINABLE and (doc["sources"]["calm"], doc["sources"]["shocked"]) == ("V", "panel")
    assert "ws_wide at 42" in doc["sources"]["note"]
    assert doc["rests_on"] == {"12": {"calm": 1, "shocked": 1}}


def test_a_real_size_stays_within_the_load_width() -> None:
    """2.2 review: a real size leaves out types wider than the width the load factor was measured at."""
    from tokenomics.eval import plan_ceiling_read as r

    counts = {"12/ws_loaded/calm": 16, "42/ws_wide/calm": 2}
    plan = r.size_plan(_timing(), counts, 0.0, 1, max_vcpu=4)
    assert r.CCX_TYPES[plan["type"]] <= 4 and plan["max_vcpu"] == 4


def _rows_of(world: str, size: int, members: tuple[str, ...]) -> list[dict]:
    return [{**_row(world, m, "calm", 10, _b(10, 10, 10, 10)), "size": size, "chain": True} for m in members]


def test_a_kill_between_members_and_a_cut_last_line_resume_to_complete_rows(tmp_path) -> None:
    """2.2 review: a world-episode's rows are written in one write; on resume an incomplete world-episode (a kill
    between members) is dropped and played again, and a last line cut mid-write is dropped."""
    import json

    from tokenomics.eval import plan_ceiling_read as r

    path = tmp_path / "rows.jsonl"
    full = _rows_of("w1", 12, r.MEMBERS)
    r._append_rows(path, full)
    part = _rows_of("w2", 12, r.MEMBERS)[:1]
    r._append_rows(path, part)
    with path.open("a") as fh:
        fh.write(json.dumps(_rows_of("w3", 12, r.MEMBERS)[0])[:40])  # cut mid-line
    assert [x["world"] for x in r._read_rows(path)] == ["w1", "w1", "w2"]
    assert r._done(r._read_rows(path)) == {("w1", 1)}
    r._keep_complete(path)
    assert r._read_rows(path) == [dict(x) for x in full] and path.read_text().endswith("\n")
    with pytest.raises(ValueError):  # a bad line that is not the last is corruption, not a cut write
        path.write_text("{bad\n" + json.dumps(full[0]) + "\n")
        r._read_rows(path)
