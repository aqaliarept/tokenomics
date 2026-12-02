"""The planner teacher (`eval/rb_teacher.py`, rebuild-learned-stack task 3.1, ruling 23): the forecast rules, the
leak test (equal histories up to t give equal actions at t), the visible arm's horizon, the `kbuy` arm's asks."""

from __future__ import annotations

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


@pytest.mark.parametrize("mode", ["forecast", "kbuy", "visible"])
def test_equal_histories_up_to_t_give_equal_actions_at_t(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ruling 23.1's leak test: the same world-episode with its demand schedule changed after cycle t gives the same
    actions at every cycle <= t."""
    from tokenomics.domain.consumer import ScheduledConsumer

    t_cut = 6
    env, ep = _env()
    a = _play(rt.Teacher(mode=mode), env, ep)
    orig = ScheduledConsumer.order

    def changed(self: ScheduledConsumer) -> list:  # cycles after t_cut order another quantity of another product
        if self._cycle > t_cut:
            p, q = self._schedule[(self._cycle + 3) % len(self._schedule)]
            self._schedule[self._cycle % len(self._schedule)] = (p, q + 7)
        return orig(self)

    monkeypatch.setattr(ScheduledConsumer, "order", changed)
    env, ep = _env()
    b = _play(rt.Teacher(mode=mode), env, ep)
    upto = [x for x in a if x[0] <= t_cut]
    assert upto and upto == [x for x in b if x[0] <= t_cut]
    assert [x for x in a if x[0] > t_cut] != [x for x in b if x[0] > t_cut]  # the change was seen later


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


def test_kbuy_asks_are_the_ones_the_env_decodes_from_k5_rf5x() -> None:
    """`kbuy` fixes `k5_rf5x`'s asks of the cycle; they equal what the env decodes from its action (ADR-0025)."""
    from tokenomics.env.decode import decode_producing

    env, ep = _env()
    t = rt.Teacher(mode="kbuy")
    checked = []

    def prod(e: Any, agent: str) -> np.ndarray:
        a = t.producing(e, agent)
        pid = e._role[agent][1]
        cmd = decode_producing(e.spec_, np.asarray(a), e.system.producing_agents[pid].view())
        want = {g: int(q) for (p, g), q in t._k_asks(e).items() if p == pid}
        if not checked or checked[-1][0] != e.system.cycle_counter:
            checked.append((e.system.cycle_counter, []))
        checked[-1][1].append(dict(cmd.replenishments) == want)
        return a

    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval.runner import run_episode

    run_episode(env, prod, t.ordering, seed=ep, action_seed=None, fund_policy=default_fund_policy,
                accept_policy=t.accept)
    # the first producer's asks are decoded before any producer of the cycle acts: headroom equal
    assert checked and all(flags[0] for _, flags in checked)


def test_the_clairvoyant_arm_reads_the_realised_schedule() -> None:
    """`future` (hidden information, reported only) plans on the demand the schedules place in t + 1 ... t + H."""
    env, ep = _env()
    t = rt.Teacher(mode="future")
    _play(t, env, ep)
    d = rt.realised(env, 3, 2)
    assert d and all(c in (4, 5) for _, c in d)
    assert all(s["status"] == "optimal" for s in t.solves)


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


def test_the_swap_table_flags_a_planner_decision_that_loses_under_equal_buying() -> None:
    from tokenomics.eval import rb_teacher_grid as gr

    units = {}
    for c in gr.CELLS:
        units["swap|" + "|".join(c)] = [100.0, 200.0, 300.0]
    units["swap|K|P|R"] = [80.0, 175.0, 281.0]  # the planner's routing under the reference's buying
    ref = _grid_rows({"ref:makeable_split": [100.0, 200.0, 300.0]})
    doc = gr.swap_read(_grid_rows(units), ref)
    assert [(x["buying"], x["decision"], x["other_fixed"]) for x in doc["losing"]] == [("K", "routing", "R")]
    assert doc["K|R|R_equals_R_makeable_split"] == {"n": 3, "equal": 3}


def test_the_hard_subset_keeps_worlds_where_the_member_that_sets_r_rejects_enough() -> None:
    """`--t-subset hard:<rate>`: a world is kept when the reference member with the larger units there rejects at
    least `rate` of consumer orders; the choice reads the kept worlds only."""
    from tokenomics.eval import rb_teacher_grid as gr

    rows = []
    for w, (ms, mw) in {"w0": ((100.0, 0.20), (90.0, 0.01)), "w1": ((100.0, 0.01), (120.0, 0.02)),
                        "w2": ((50.0, 0.30), (60.0, 0.25))}.items():
        for arm, (u, rej) in (("ref:makeable_split", ms), ("ref:mww_keyed", mw)):
            rows.append({"job_id": f"{arm}|{w}|1", "arm": arm, "world": w, "episode": 1, "units": u,
                         "consumer_rejection_rate": rej, "dead": False, "held": 1.0})
    assert gr.kept_worlds(rows, "all") == ["w0", "w1", "w2"]
    assert gr.kept_worlds(rows, "hard:0.05") == ["w0", "w2"]
    arm = gr.combo_arm("mean", 5, 0.5)
    rows += [{"job_id": f"{arm}|{w}|1", "arm": arm, "world": w, "episode": 1, "units": 10.0, "dead": False,
              "held": 1.0} for w in ("w0", "w2")]
    doc = gr.choice(rows, "hard:0.05")
    assert doc["kept_worlds"] == ["w0", "w2"] and doc["world_episodes"] == 2 and doc["chosen"] == arm
