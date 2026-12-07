"""The planner teacher (`eval/rb_teacher.py`, rebuild-learned-stack task 3.1, ruling 23): the forecast rules, the
leak test (equal histories up to t give equal actions at t), the visible arm's horizon, the `kbuy` arm's asks."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from tokenomics.eval import rb_teacher as rt

pytest.importorskip("scipy")

H = 12


def test_mean_forecast_is_the_trailing_mean_per_product() -> None:
    hist = {c: {"a": 2 * c, "b": 1} for c in range(20)}
    f = rt.forecast(hist, 19, 3, "mean")
    want = sum(2 * c for c in range(6, 20)) / 14
    assert f[("a", 20)] == pytest.approx(want) and f[("a", 22)] == pytest.approx(want)
    assert f[("b", 21)] == pytest.approx(1.0)
    assert rt.forecast({0: {"a": 3}}, 0, 2, "mean") == {("a", 1): 3.0, ("a", 2): 3.0}
    assert rt.forecast({}, 5, 3, "mean") == {}


def test_periodic_forecast_repeats_a_short_period_else_falls_back_to_the_mean() -> None:
    cyc = [36, 0, 12, 120, 84, 48, 60]
    hist = {c: {"a": cyc[c % 7]} for c in range(16)}
    assert rt.period_of(hist, 15) == 7
    f = rt.forecast(hist, 15, 8, "periodic")
    for c in range(16, 24):
        assert f.get(("a", c), 0.0) == cyc[c % 7]
    # seen over fewer than two periods: no period, the trailing mean
    short = {c: hist[c] for c in range(10)}
    assert rt.period_of(short, 9) is None
    assert rt.forecast(short, 9, 2, "periodic") == rt.forecast(short, 9, 2, "mean")
    # a break in the repeat: no period
    broken = dict(hist) | {15: {"a": 999}}
    assert rt.period_of(broken, 15) is None
    with pytest.raises(ValueError, match="unknown forecast rule"):
        rt.forecast(hist, 15, 2, "fitted")


def _env(idx: int = 0, regime: str = "shocked", horizon: int = H) -> tuple[Any, int]:
    from tokenomics.train import rb_imitation as ri
    from tokenomics.train import rb_worlds as rw

    e = [x for x in rw.train_list() if x.size == 12 and x.family == "ws_loaded" and x.regime == regime][idx]
    ep = int(e.episode_seeds[0])
    return ri.make_env(e, ep, 0, horizon), ep


def _play(teacher: rt.Teacher, env: Any, ep: int, before: Callable[[Any], None] | None = None) -> list[tuple]:
    """Every action the teacher emits, keyed by (cycle, agent)."""
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval.runner import run_episode

    seen: list[tuple] = []

    def rec(fn: Callable[[Any, str], np.ndarray]) -> Callable[[Any, str], np.ndarray]:
        def go(e: Any, agent: str) -> np.ndarray:
            a = fn(e, agent)
            seen.append((e.system.cycle_counter, agent, np.asarray(a, np.float32).tobytes()))
            return a
        return go

    if before is not None:
        before(env)
    run_episode(env, rec(teacher.producing), rec(teacher.ordering), seed=ep, action_seed=None,
                fund_policy=default_fund_policy, accept_policy=rec(teacher.accept))
    return seen


def _variant(monkeypatch: pytest.MonkeyPatch, t_cut: int, changed: bool) -> None:
    """Before the episode: every scheduled consumer gets an unrolled schedule (cycle c orders entry c - 1) and the
    episode gets a shock schedule with a capacity hit at cycle 3 and an outage after t_cut. `changed`: every entry for
    a cycle after t_cut is another product / quantity, and the outage starts two cycles later; up to t_cut both
    variants are equal. The consumers' schedules and `env._demand_schedules` change together."""
    import tokenomics.env.aec_env as ae
    from tokenomics.domain.consumer import ScheduledConsumer
    from tokenomics.domain.shocks import ShockEvent, ShockKind, ShockTarget

    build = ae.TokenomicsAECEnv._build_consumers

    def consumers(self: Any, seed: int | None) -> dict:
        out = build(self, seed)
        n = self.horizon + 10
        for cid, c in out.items():
            if isinstance(c, ScheduledConsumer):
                s = list(self._demand_schedules[cid])
                un = [s[k % len(s)] for k in range(n)]
                if changed:  # index k is cycle k + 1: cycles after t_cut are k >= t_cut
                    base = list(un)
                    un[t_cut:] = [(base[(k + 3) % n][0], base[(k + 3) % n][1] + 7) for k in range(t_cut, n)]
                c._schedule = un
                self._demand_schedules[cid] = tuple(un)
        return out

    def shocks(config: Any, seed: int | None, horizon: int) -> tuple:
        p = config.producer_configs[0]
        ty = sorted(p.capacities)[0]
        return (ShockEvent(ShockKind.CAPACITY_HIT, ShockTarget(producer=p.id, capacity_types=(ty,)), 3, 1, 0.3),
                ShockEvent(ShockKind.PRODUCER_OUTAGE, ShockTarget(producer=p.id), t_cut + (3 if changed else 1), 2,
                           1.0))

    monkeypatch.setattr(ae.TokenomicsAECEnv, "_build_consumers", consumers)
    monkeypatch.setattr(ae, "build_schedule", shocks)


@pytest.mark.parametrize("mode", ["forecast", "kbuy", "visible", "future"])
def test_equal_histories_up_to_t_give_equal_actions_at_t(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ruling 23.1's leak test: two episodes whose demand and shock schedules are equal up to cycle t and differ
    after it (both fixed before the episode) give the same actions at every cycle <= t. `future` reads the realised
    demand of the next H cycles: it is the negative control and must act differently at some cycle <= t."""
    t_cut = 6
    runs = []
    for changed in (False, True):
        with monkeypatch.context() as m:
            _variant(m, t_cut, changed)
            env, ep = _env()
            runs.append(_play(rt.Teacher(mode=mode), env, ep))
            assert [e.start_cycle for e in env._shock_schedule] == [3, t_cut + (3 if changed else 1)]
    a, b = runs
    upto_a, upto_b = [x for x in a if x[0] <= t_cut], [x for x in b if x[0] <= t_cut]
    assert upto_a and [x[:2] for x in upto_a] == [x[:2] for x in upto_b]
    if mode == "future":
        assert upto_a != upto_b  # the negative control sees the changed future
    else:
        assert upto_a == upto_b
    assert [x for x in a if x[0] > t_cut] != [x for x in b if x[0] > t_cut]  # the change was seen after t


def test_the_forecast_reads_only_the_recorded_history() -> None:
    """The teacher's history is the consumer orders placed per cycle, recorded at each cycle's first producer turn."""
    env, ep = _env()
    t = rt.Teacher()
    _play(t, env, ep)
    assert sorted(t.history) == list(range(min(t.history), max(t.history) + 1))  # every played cycle
    placed = sum(sum(h.values()) for h in t.history.values())
    assert placed > 0
    assert all(s["status"] == "optimal" for s in t.solves)


def test_the_visible_arms_plan_is_worth_the_same_at_horizon_ttl_and_ttl_plus_2() -> None:
    """Ruling 7 (the reported arm `rb_teacher_visible`): no open order's window passes t + TTL, so a longer horizon
    changes the plan's value at no cycle (planned consumer units, units bought). The actions themselves can differ:
    the optimum is degenerate in which buyer buys from whom (seen at cycle 1 of this world)."""
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval.runner import run_episode

    env, ep = _env(regime="calm")
    t = rt.Teacher(mode="visible")
    seen: list[int] = []

    def value(s: Any, p: rt.Plan) -> tuple[float, float]:
        units = sum(v for (oid, _), v in list(p.t_work.items()) + list(p.later.items())
                    if oid in s.orders and s.orders[oid].kind() == "consumer")
        return round(units, 6), round(sum(p.buy_t.values()) + sum(p.buy_later.values()), 6)

    def prod(e: Any, agent: str) -> np.ndarray:
        s = e.system
        if not seen or seen[-1] != s.cycle_counter:
            seen.append(s.cycle_counter)
            _, gates = t._gates_first(e)
            ttl = s.order_ttl
            assert value(s, rt.build_plan(s, ttl, gates)) == value(s, rt.build_plan(s, ttl + 2, gates))
        return t.producing(e, agent)

    run_episode(env, prod, t.ordering, seed=ep, action_seed=None, fund_policy=default_fund_policy,
                accept_policy=t.accept)
    assert len(seen) == H


def test_kbuy_is_the_references_buying_at_every_producers_own_turn() -> None:
    """`kbuy` takes `k5_rf5x`'s actions for every producer at the cycle's first producer turn (`_gates_first`). Each
    equals what an independent `k5_rf5x` gives at that producer's own turn (the env's evaluation point), and the asks
    fixed in the program equal what the env decodes from it (ADR-0025), for every producer of every cycle."""
    from tokenomics.env.decode import decode_producing
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval.baselines import producing_policy
    from tokenomics.eval.runner import run_episode

    env, ep = _env()
    t = rt.Teacher(mode="kbuy")
    own = producing_policy(rt.GATES_FROM)
    flags: list[bool] = []

    def prod(e: Any, agent: str) -> np.ndarray:
        a = t.producing(e, agent)
        b = np.asarray(own(e, agent), np.float32)
        pid = e._role[agent][1]
        view = e.system.producing_agents[pid].view()
        mine, ref = decode_producing(e.spec_, a, view), decode_producing(e.spec_, b, view)
        want = {g: int(q) for (p, g), q in t._k_asks(e).items() if p == pid}
        flags.append(np.array_equal(a, b) and dict(mine.replenishments) == dict(ref.replenishments) == want)
        return a

    run_episode(env, prod, t.ordering, seed=ep, action_seed=None, fund_policy=default_fund_policy,
                accept_policy=t.accept)
    assert len(flags) == H * len(env.spec_.producer_ids) and all(flags)


def test_the_clairvoyant_arm_reads_the_realised_schedule() -> None:
    """`future` (hidden information, reported only) plans on the demand the schedules place in t + 1 ... t + H:
    after the episode, `realised(env, t, H)` equals the consumer orders the teacher recorded in those cycles."""
    env, ep = _env()
    t = rt.Teacher(mode="future")
    _play(t, env, ep)
    last = max(t.history)
    for c0 in range(min(t.history), last - t.horizon + 1):
        got = rt.realised(env, c0, t.horizon)
        want = {(x, c): float(q) for c in range(c0 + 1, c0 + t.horizon + 1) for x, q in t.history[c].items() if q}
        assert got == want
    assert all(s["status"] == "optimal" for s in t.solves)


def test_the_history_resets_when_the_cycle_goes_back_and_h_covers_the_chain() -> None:
    t = rt.Teacher()
    with pytest.raises(ValueError, match="recipe depth"):
        rt.Teacher(horizon=4)
    env, ep = _env()
    _play(t, env, ep)
    first = dict(t.history)
    env, ep = _env()
    _play(t, env, ep)  # a second episode on the same teacher: cycle 1 again, the history starts over
    assert t.history == first


def test_asks_never_exceed_the_envs_per_input_cap() -> None:
    """The env decodes each input's ask to at most `max_replenish` (ADR-0025); the program caps every ask, at t and
    later, there too, so it never routes against inputs the env would not order."""
    env, ep = _env()
    t = rt.Teacher()
    seen: list[bool] = []

    def prod(e: Any, agent: str) -> np.ndarray:
        plan = t.plan(e)
        pid = e._role[agent][1]
        cap = e.spec_.max_replenish[pid]
        seen.append(all(q <= cap for (b, _), q in plan.asks.items() if b == pid))
        return t.producing(e, agent)

    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval.runner import run_episode

    run_episode(env, prod, t.ordering, seed=ep, action_seed=None, fund_policy=default_fund_policy,
                accept_policy=t.accept)
    assert seen and all(seen)


def _grid_rows(units: dict[str, list[float]]) -> list[dict]:
    rows = []
    for arm, us in units.items():
        for i, u in enumerate(us):
            rows.append({"job_id": f"{arm}|w{i}|1", "arm": arm, "world": f"w{i}", "episode": 1, "units": u,
                         "dead": False, "held": 1.0, "solve_s": 1.0, "unsolved": 0})
    return rows


def test_the_grid_choice_takes_the_simplest_combination_within_3_se_of_the_best() -> None:
    """notes/3.1.md R4: the highest mean units; within 3 SE (paired) ties; among ties mean < periodic, H 5 < 8,
    w 0.5 < 0.9."""
    from tokenomics.eval import rb_teacher_grid as gr

    base = [100.0, 200.0, 300.0, 400.0]
    units = {f"ref:{o}": base for o in gr.REFS}
    for rule, h, w in gr.GRID:
        units[gr.combo_arm(rule, h, w)] = [u - 50 for u in base]
    best = gr.combo_arm("periodic", 8, 0.9)
    units[best] = [u + 10 for u in base]
    near = gr.combo_arm("periodic", 5, 0.9)
    units[near] = [u + 10 - d for u, d in zip(base, (1.0, 2.0, 0.0, 1.0))]  # within 3 SE of the best
    doc = gr.choice(_grid_rows(units))
    assert doc["best"] == best and doc["chosen"] == near
    assert doc["table"][gr.combo_arm("mean", 5, 0.5)]["ties_best"] is False
    assert doc["table"][best]["vs_R"]["mean"] == pytest.approx(10.0)
    # ruling 29: among the ties a setting with a dead episode loses to one without, then the pinned order
    rows = _grid_rows(units)
    for r in rows:
        if r["arm"] == near and r["world"] == "w0":
            r["dead"] = True
    doc = gr.choice(rows)
    assert doc["table"][near]["deaths"] == 1 and doc["chosen"] == best and "ruling 29" in doc["rule"]

    # ruling 34 (the rule's last form): among the ties without a death, the most world-episodes ahead of R first, then
    # the pinned order; here `mean,5,0.9` is ahead on 4 of 4 and `mean,5,0.5` on 3, both within 3 SE of the best
    units = {f"ref:{o}": base for o in gr.REFS}
    for rule, h, w in gr.GRID:
        units[gr.combo_arm(rule, h, w)] = [u - 50 for u in base]
    units[best] = [u + 10 for u in base]
    units[gr.combo_arm("mean", 5, 0.5)] = [u + d for u, d in zip(base, (12.0, 11.0, 9.0, -1.0))]
    units[gr.combo_arm("mean", 5, 0.9)] = [u + d for u, d in zip(base, (6.0, 12.0, 4.0, 10.0))]
    doc = gr.choice(_grid_rows(units))
    t = doc["table"]
    assert t[gr.combo_arm("mean", 5, 0.5)]["ahead_of_R"] == 3 and t[gr.combo_arm("mean", 5, 0.9)]["ahead_of_R"] == 4
    assert t[best]["ahead_of_R"] == 4 and t[gr.combo_arm("mean", 5, 0.5)]["ties_best"]
    assert doc["chosen"] == gr.combo_arm("mean", 5, 0.9) and "ruling 34" in doc["rule"]


def test_the_swap_table_flags_a_planner_decision_that_loses_under_equal_buying() -> None:
    from tokenomics.eval import rb_teacher_grid as gr

    units = {}
    for c in gr.CELLS:
        units["swap|" + "|".join(c)] = [100.0, 200.0, 300.0]
    units["swap|K|P|R"] = [80.0, 175.0, 281.0]  # the planner's routing under the reference's buying
    ref = _grid_rows({"ref:makeable_split": [100.0, 200.0, 300.0]})
    doc = gr.swap_read(_grid_rows(units), ref)
    assert [(x["buying"], x["decision"], x["other_fixed"]) for x in doc["losing"]] == [("K", "routing", "R")]
    assert doc["K|R|R_equals_R_makeable_split"] == {"n": 3, "equal": 3, "holds": True}
    units["swap|K|R|R"] = [100.0, 201.0, 300.0]  # the reference's buying is not reproduced on one world-episode
    assert gr.swap_read(_grid_rows(units), ref)["K|R|R_equals_R_makeable_split"]["holds"] is False


def test_the_hard_subset_is_k5_rf5x_makeable_splits_rejection_on_ws_loaded() -> None:
    """Ruling 24's addition: `hard:<rate>` keeps a `ws_loaded` T world when k5_rf5x x makeable_split rejects at least
    `rate` of consumer orders on its first episode (whatever the other reference member does; `sparse_wide` never);
    the choice reads the kept worlds and reports the same table on every world beside it."""
    from tokenomics.eval import rb_teacher_grid as gr

    rows = []
    for w, fam, (ms, mw) in (("w0", "ws_loaded", ((100.0, 0.20), (190.0, 0.01))),
                             ("w1", "ws_loaded", ((100.0, 0.01), (120.0, 0.30))),
                             ("w2", "ws_loaded", ((50.0, 0.30), (60.0, 0.25))),
                             ("w3", "sparse_wide", ((50.0, 0.40), (60.0, 0.40)))):
        for arm, (u, rej) in (("ref:makeable_split", ms), ("ref:mww_keyed", mw)):
            rows.append({"job_id": f"{arm}|{w}|1", "arm": arm, "world": w, "family": fam, "episode": 1, "units": u,
                         "consumer_rejection_rate": rej, "dead": False, "held": 1.0})
    assert gr.kept_worlds(rows, "all") == ["w0", "w1", "w2", "w3"]
    assert gr.kept_worlds(rows, "hard:0.10") == ["w0", "w2"]
    arm = gr.combo_arm("mean", 5, 0.5)
    rows += [{"job_id": f"{arm}|{w}|1", "arm": arm, "world": w, "family": "ws_loaded", "episode": 1, "units": 10.0,
              "dead": False, "held": 1.0} for w in ("w0", "w1", "w2", "w3")]
    doc = gr.choice(rows, "hard:0.10")
    assert doc["kept_worlds"] == ["w0", "w2"] and doc["world_episodes"] == 2 and doc["chosen"] == arm
    assert doc["table_all_t"][arm]["vs_R"]["n"] == 4


def test_the_grid_stops_below_twelve_t_hard_worlds(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ruling 24's addition: fewer than 12 T-hard worlds stop the grid after the hardness pass (exit 4,
    `hardness.json` with the count), no combination played, no fallback to all of T."""
    from tokenomics.eval import rb_teacher_grid as gr

    played: list[str] = []

    def fake(job: dict) -> dict:
        played.append(job["arm"])
        return {"job_id": job["job_id"], "arm": job["arm"], "world": job["world"], "size": 12, "family": job["family"],
                "regime": job["regime"], "episode": job["episode"], "units": 1.0, "dead": False, "held": 0.0,
                "consumer_rejection_rate": 0.5 if job["world"].endswith("000") else 0.0, "seconds": 0.0}

    monkeypatch.setattr(gr, "play", fake)
    code = gr.main(["--mode", "grid", "--dry-run", "--worlds", "3", "--horizon", "6", "--t-subset", "hard:0.10",
                    "--out-dir", str(tmp_path), "--workers", "1"])
    hard = json.loads((tmp_path / "grid" / "hardness.json").read_text())
    assert code == gr.TOO_FEW_HARD and hard["count"] == 1 and hard["gate"] == gr.HARD_MIN
    assert played and all(a.startswith("ref:") for a in played)
    assert json.loads((tmp_path / "grid.exit").read_text())["exit_code"] == gr.TOO_FEW_HARD



def test_the_extension_pool_is_beyond_t_two_calm_to_one_shocked_and_reserved() -> None:
    """Ruling 24: the extension continues T's ws_loaded 12 streams beyond T's draws, two calm to one shocked, 192 at
    most; the whole pool is reserved in the newest tier (`rb_train_extension`), disjoint from every other source,
    and T's own list is unchanged."""
    from tokenomics.train import order_es_worlds as ow
    from tokenomics.train import rb_worlds as rw

    ext = rw.extension_draws()
    assert len(ext) == rw.EXTENSION_MAX and [r for r, _ in ext[:6]] == [rw.CALM, rw.CALM, rw.SHOCKED] * 2
    t = [e for e in rw.train_list() if e.size == 12 and e.family == "ws_loaded"]
    ids = {rw.world_id("t", "ws_loaded", 12, r, d.index) for r, d in ext}
    assert not ids & {e.id for e in t} and len(t) == 48
    src = ow.post_v29_reserved_seeds()
    pool = src[rw.TRAIN_EXTENSION_SOURCE]
    assert pool == rw.extension_reserved_seeds()
    assert not pool & set().union(*[v for k, v in ow.every_reserved_seeds().items() if k != rw.TRAIN_EXTENSION_SOURCE])


def test_the_extension_reads_its_decisions_in_draw_order_and_locks_them(tmp_path, monkeypatch) -> None:
    """Waves of k5_rf5x x makeable_split first episodes; the kept worlds are those at the rate or more among the
    candidates used, in draw order, up to the wanted count; locked; recompute re-checks them."""
    from tokenomics.eval import rb_teacher_grid as gr
    from tokenomics.train import rb_worlds as rw

    ext = rw.extension_draws()[:8]
    rate = {rw.world_id("t", "ws_loaded", 12, r, d.index): v
            for (r, d), v in zip(ext, (0.05, 0.2, 0.3, 0.01, 0.4, 0.5, 0.6, 0.7))}

    def fake(job: dict) -> dict:
        return {"job_id": job["job_id"], "arm": job["arm"], "world": job["world"], "size": 12, "family": "ws_loaded",
                "regime": job["regime"], "episode": job["episode"], "units": 1.0, "dead": False, "held": 0.0,
                "consumer_rejection_rate": rate[job["world"]], "seconds": 0.0}

    monkeypatch.setattr(gr, "play", fake)
    kept = gr.extend(tmp_path, workers=1, horizon=6, rate=0.10, found_in_t=1, max_extra=8, want=4, log=lambda s: None)
    names = list(rate)
    assert [e.id for e in kept] == [names[1], names[2], names[4]]  # 1 from T + 3 = 4 wanted
    doc = json.loads((tmp_path / "extension" / gr.EXT_FILE).read_text())
    assert doc["used"] == names[:5] and gr.extension_problems(tmp_path) == []
    assert [e.id for e in gr.extension_worlds(tmp_path)] == [e.id for e in kept]
    (tmp_path / "extension" / gr.EXT_FILE).write_text("{}")
    assert gr.extension_problems(tmp_path)


def test_the_ceiling_read_splits_the_distance_and_checks_the_replayed_member() -> None:
    """Ruling 29 (B): per world-episode teacher - R, future - teacher and C_buy - future over R, at H 5 and H 8 of the
    chosen rule and weight; the replayed member must equal its grid row, else `neutral` is False."""
    from tokenomics.eval import rb_teacher_grid as gr

    base = {"world": "w0", "episode": 1, "dead": False, "r_end": 0.7, "held": 5.0}
    grid = [base | {"arm": "ref:makeable_split", "units": 100.0}, base | {"arm": "ref:mww_keyed", "units": 90.0},
            base | {"arm": gr.combo_arm("mean", 5, 0.5), "units": 104.0},
            base | {"arm": gr.combo_arm("mean", 8, 0.5), "units": 106.0}]
    rows = [base | {"arm": "ceiling:makeable_split", "units": 100.0, "bounds": {"C_buy": 120.0, "C_all": 130.0},
                    "problems": []},
            base | {"arm": "future|mean|5|0.5", "units": 110.0}, base | {"arm": "future|mean|8|0.5", "units": 112.0}]
    doc = gr.ceiling_read(rows, grid, {"chosen": gr.combo_arm("mean", 8, 0.5)})
    cell = doc["worlds"]["w0|1"]
    assert doc["neutral"] and cell["member"] == "makeable_split" and cell["C_all_minus_C_buy_over_R"] == pytest.approx(0.1)
    assert cell["by_h"]["5"] == pytest.approx({"teacher": 104.0, "future": 110.0, "teacher_dead": False,
                                               "future_dead": False, "teacher_minus_R": 0.04,
                                               "future_minus_teacher": 0.06, "C_buy_minus_future": 0.10})
    assert cell["by_h"]["8"]["future_minus_teacher"] == pytest.approx(0.06)
    rows[0] = rows[0] | {"units": 101.0}
    assert gr.ceiling_read(rows, grid, {"chosen": gr.combo_arm("mean", 8, 0.5)})["neutral"] is False


def test_investment_work_is_fixed_at_the_earliest_cycle_its_supplier_allows() -> None:
    """Ruling 30: an investment order with room at placement is worked then (restoration, then upgrade, then inventory
    expansion, before anything else is planned); an order the placement cycle cannot hold moves to the next cycle that
    can; a product with inputs is left to the program."""
    from types import SimpleNamespace as NS

    from tokenomics.eval import rb_teacher as rt

    def agent(cap: int, sheets: dict) -> NS:
        return NS(capacities={"c": cap}, produces=set(sheets), sheets=sheets, degradation_for=lambda ct: 0,
                  reserved_capacity=lambda: {})

    primal = NS(require={"c": 3}, inputs={})
    system = NS(producing_agents={"s0": agent(4, {"r": primal}), "s1": agent(0, {"r": primal}),
                                  "s2": agent(9, {"comp": NS(require={"c": 1}, inputs={"r": 1})})})
    invs = [("up", "upgrade", "r", 1, 1, 3), ("rest", "restoration", "r", 1, 1, 3),
            ("late", "inventory_expansion", "r", 1, 2, 3), ("comp", "restoration", "comp", 1, 1, 3)]
    fixed = rt.fix_investments(system, 1, [1, 2, 3], invs)
    assert fixed["rest"] == ("s0", 1)  # restoration first: room at placement on s0 (s1 has none)
    assert fixed["up"] == ("s0", 2)  # s0's 4 units at cycle 1 hold one order of 3: the upgrade moves to cycle 2
    assert fixed["late"] == ("s0", 3)  # placed at 2, cycle 2 taken by the upgrade: the next cycle that holds it
    assert "comp" not in fixed  # a product with inputs is left to the program


def test_the_capacity_probe_reports_without_changing_the_episode() -> None:
    """Ruling 30's reported cells (capacity at the end and averaged, max capacity, investments applied, restoration
    accept delay) come from a read-only probe: the row with the probe equals the same episode played without it."""
    from tokenomics.env.producer_turns import default_accept_policy, default_fund_policy
    from tokenomics.eval import rb_teacher_grid as gr
    from tokenomics.eval.baselines import producing_policy
    from tokenomics.eval.routing_audit import ordering_policy
    from tokenomics.eval.runner import run_episode
    from tokenomics.train import rb_imitation as ri
    from tokenomics.train import rb_worlds as rw

    e = next(x for x in rw.train_list() if x.size == 12 and x.family == "ws_loaded")
    job = gr._job(e, 8, "ref:makeable_split")
    row = gr.play(job)
    env = ri.make_env(ri._entry(job), job["episode"], job["replicate"], 8)
    run_episode(env, producing_policy(ri.TEACHER_PRODUCER), ordering_policy("makeable_split"), seed=job["episode"],
                action_seed=None, fund_policy=default_fund_policy, accept_policy=default_accept_policy)
    st = env.episode_stats
    assert row["units"] == float(sum(st["consumer_fulfilled_units"].values())) and row["r_end"] == st["r_end"]
    rep = row["reported"]
    ps = env.system.producing_agents.values()
    assert rep["cap_end"] == sum(sum(p.capacities.values()) for p in ps)
    assert rep["cap_max_end"] == sum(sum(p.max_capacities.values()) for p in ps)
    assert sum(rep["restoration_accept_delay"].values()) >= rep["applied"]["restoration"]


def test_r0_end_holds_the_denominator_at_reset_and_the_funnel_reads_the_record() -> None:
    """Ruling 31.3: r0_end = mean over producers of mean over types of min(1, current / max at reset), so it equals r
    when nothing was upgraded; ruling 31.2: the funnel from the event record counts what the episode's rows count
    (input orders asked = funded <= placed units, investments applied = the probe's), and the recorded play equals the
    unrecorded row."""
    from tokenomics.eval import rb_teacher_grid as gr
    from tokenomics.train import rb_worlds as rw

    e = next(x for x in rw.train_list() if x.size == 12 and x.family == "ws_loaded")
    plain = gr.play(gr._job(e, 8, "ref:makeable_split"))
    rec = gr.play(gr._job(e, 8, "funnel:ref:makeable_split"))
    assert all(rec[k] == plain[k] for k in ("units", "dead", "r_end", "held"))
    rep, fun = rec["reported"], rec["funnel"]
    assert rep["applied"] == {k: v["applied"] for k, v in fun["investments"].items()}
    if rep["applied"]["upgrade"] == 0:
        assert rep["r0_end"] == pytest.approx(rec["r_end"])
    else:
        assert rep["r0_end"] >= rec["r_end"] - 1e-12
    for v in fun["levels"].values():
        assert v["planned"] is None and v["funded"] <= v["asked"] and v["delivered"] <= v["asked"]


def test_restoration_and_upgrade_of_one_product_keep_their_own_plans() -> None:
    """The review of 8c7bf183: k5_rf5x can fire restoration and upgrade for one producer in one cycle, both buying the
    same product; each gate order keeps its own plan (keyed by kind), so the restoration reads its own fixed cycle."""
    from types import SimpleNamespace as NS

    from tokenomics.domain.requests import InvestmentType
    from tokenomics.eval import rb_teacher as rt

    plan = rt.Plan(cycle=5, t_work={("gate:p1:restoration", "s0"): 1.0}, later={("gate:p1:upgrade", "s0"): 1.0},
                   gated={("p1", "r", "restoration"): "gate:p1:restoration", ("p1", "r", "upgrade"): "gate:p1:upgrade"})

    def order(kind: InvestmentType) -> NS:
        req = NS(producer_id="p1", type=kind)
        return NS(id=f"o-{kind.name}", product="r", investment_request=req, replenishment_request=None,
                  kind=lambda: "investment")

    t = rt.Teacher(mode="forecast", rule="mean", horizon=5)
    now, later = t._units_for(plan, order(InvestmentType.RESTORATION))
    assert now == {"s0": 1.0} and later == {}
    now, later = t._units_for(plan, order(InvestmentType.UPGRADE))
    assert now == {} and later == {"s0": 1.0}
