"""Stage B of the planner teacher (rebuild rulings 41, 42, 46, 47; notes/stage-b.md): the copy of `build_plan` equals the
original without `invest` (and the original's source is pinned, so an edit there fails until the copy is checked), the
teacher deciding its investments plays T-hard worlds with every cycle solved and its toggles from the plan, the terminal
value's parts, and the read's clauses."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import numpy as np
import pytest

from tokenomics.eval import rb_teacher as rt
from tokenomics.eval import rb_teacher_grid as gr
from tokenomics.eval import rb_teacher_invest as ti

REPO = Path(__file__).resolve().parents[2]
ATT4 = REPO / "experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-4/teacher"
BUILD_PLAN_SHA256 = "bf7a665b958fca9ed2a7a2ddd48193e1fc121619bb6991146c109caf278abbe0"


def test_the_original_build_plan_is_the_one_the_copy_was_taken_from() -> None:
    """Drift guard: `rb_teacher.build_plan` is pinned whole by the teacher read's pre-registration; the copy in
    `rb_teacher_invest` was taken from this source. An edit of the original fails here until the copy is checked."""
    assert hashlib.sha256(inspect.getsource(rt.build_plan).encode()).hexdigest() == BUILD_PLAN_SHA256


def _have_att4() -> bool:
    p = ATT4 / "grid" / "choice.json"
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


def _job(world: str, arm: str, horizon: int = 12) -> dict:
    j = next(j for j in gr.jobs_for("grid", ATT4, None, 100, 0, "all") if j["world"] == world)
    e = next(e for e in gr.t_worlds(12, None) + gr.extension_worlds(ATT4) if e.id == world)
    return gr._job(e, horizon, arm, arm, gr.HEADROOM) | {"episode": j["episode"]}


@pytest.mark.parametrize("world", ["rb-t-ws_loaded-12-calm-021", "rb-t-ws_loaded-12-shocked-307"])
def test_the_copy_without_invest_is_the_original_program(world: str) -> None:
    """On every cycle of a horizon-12 play of the forecast teacher, `build_plan_invest(..., invest=None)` returns the
    original's plan (work, asks, status)."""
    pytest.importorskip("scipy")
    if not _have_att4():
        pytest.skip("EXP-0159 attempt 4's records are not present (git lfs pull)")
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval.runner import run_episode

    checked = []

    class Twin(rt.Teacher):
        def plan(self, env):  # type: ignore[no-untyped-def]
            new = self._key != (id(env.system), env.system.cycle_counter)
            p = super().plan(env)
            if new:
                sysm = env.system
                demand = rt.forecast(self.history, sysm.cycle_counter, self.horizon, self.rule)
                _acts, gates = self._gates_first(env)
                q = ti.build_plan_invest(sysm, self.horizon, gates, demand, self.w_forecast, self.gamma, None, None)
                assert (q.t_work, q.later, q.buy_t, q.buy_later, q.asks, q.status) == \
                    (p.t_work, p.later, p.buy_t, p.buy_later, p.asks, p.status)
                checked.append(sysm.cycle_counter)
            return p

    job = _job(world, "forecast|mean|5|0.5")
    env = gr._env_for(job)
    t = Twin(mode="forecast", rule="mean", horizon=5, w_forecast=0.5, gamma=gr.GAMMA)
    run_episode(env, t.producing, t.ordering, seed=job["episode"], action_seed=None, fund_policy=default_fund_policy,
                accept_policy=t.accept)
    assert len(checked) == 12


@pytest.mark.parametrize("world", ["rb-t-ws_loaded-12-calm-021", "rb-t-ws_loaded-12-calm-044"])
def test_the_teacher_decides_its_investments_with_every_cycle_solved(world: str) -> None:
    pytest.importorskip("scipy")
    if not _have_att4():
        pytest.skip("EXP-0159 attempt 4's records are not present (git lfs pull)")
    for arm in ("invest:util|mean|5|0.5", "invest:path|mean|5|0.5"):
        row = gr.play(_job(world, arm) | {"spend": True})
        assert row["units"] > 0 and not row["dead"]
        assert sum(row["placed"].values()) > 0
        # every investment applied was placed by the plan (the gates' toggles are replaced)
        applied = row["reported"]["applied"]
        assert all(applied.get(k, 0) <= row["placed"][k] for k in ti.INVEST_KINDS)
        assert row["spend"]["cycles"] == 12 and 0.0 <= row["spend"]["investment_share"] <= 1.0


def test_unknown_arm_refused() -> None:
    with pytest.raises(ValueError):
        ti.InvestTeacher(invest="weight")


def test_content_and_capacity_value_on_a_three_step_chain() -> None:
    """content: 1 for the consumer product, 2 for an input used twice, 2 x 3 for that input's input; the capacity value
    = (1 / (need x content)) x sum_{j=1..ceil(1/d)} (gamma (1 - d))^j."""
    from types import SimpleNamespace as N

    sheets = {"F": N(inputs={"I": 2}, require={"c": 1}), "I": N(inputs={"R": 3}, require={"c": 2}),
              "R": N(inputs={}, require={"c": 4})}
    prods = {"f": N(sheets={"F": sheets["F"]}, produces={"F"}, degradation=10),
             "i": N(sheets={"I": sheets["I"]}, produces={"I"}, degradation=10),
             "r": N(sheets={"R": sheets["R"]}, produces={"R"}, degradation=50)}
    system = N(producing_agents=prods)
    c = ti.content_factors(system)
    assert c == {"F": 1.0, "I": 2.0, "R": 6.0}
    life10 = sum((0.9 * 0.9) ** j for j in range(1, 11))
    assert ti.capacity_value(system, "f", "c", 0.9, c) == pytest.approx(1.0 * life10)
    assert ti.capacity_value(system, "i", "c", 0.9, c) == pytest.approx(1 / (2 * 2) * life10)
    life50 = sum((0.9 * 0.5) ** j for j in range(1, 3))
    assert ti.capacity_value(system, "r", "c", 0.9, c) == pytest.approx(1 / (4 * 6) * life50)


def test_the_read_needs_all_three_clauses() -> None:
    ch = "forecast|mean|5|0.5"
    doc = {"chosen": ch, "kept_worlds": [f"w{i}" for i in range(4)]}
    grid = []
    for i in range(4):
        grid += [{"world": f"w{i}", "episode": 1, "arm": ch, "units": 1000.0, "dead": False, "r_end": 1.0, "held": 1.0,
                  "reported": {"cap_end": 100}},
                 {"world": f"w{i}", "episode": 1, "arm": "ref:makeable_split", "units": 900.0, "dead": False,
                  "reported": {"cap_end": 100, "applied": {}}}]

    def rows(d: float, cap: int, dead: bool = False) -> list[dict]:
        out = []
        for i in range(4):
            out.append(dict(grid[2 * i]))
            out.append({"world": f"w{i}", "episode": 1, "arm": f"invest:util|{ch[9:]}", "units": 1000.0 + d + i,
                        "dead": dead, "reported": {"cap_end": cap, "applied": {}},
                        "spend": {"investment_share": 0.5}, "placed": {}})
        return out

    assert gr.invest_read(rows(50.0, 100), grid, doc)["reading"] == "ahead"
    assert gr.invest_read(rows(50.0, 90), grid, doc)["failing"] == ["working capacity not lower (plain mean of ratios >= 1)"]
    assert gr.invest_read(rows(50.0, 100, dead=True), grid, doc)["failing"] == ["deaths not worse"]
    assert gr.invest_read(rows(-50.0, 100), grid, doc)["reading"] == "not_ahead"
    bad = rows(50.0, 100)
    bad[0] = dict(bad[0], units=999.0)
    assert not gr.invest_read(bad, grid, doc)["neutral"]
    assert np.isfinite(gr.invest_read(rows(50.0, 100), grid, doc)["d"])


def _hand_world(demand: int, restores: int):  # type: ignore[no-untyped-def]
    """A final producer f (capacity = max = 10, degradation 20%, so it decays 2 per cycle; restoration `restores`,
    upgrade +5, one product F of one capacity unit) and a supplier s of the investment product X; one open consumer
    order of `demand` units. With `restores` 2 f is at its sustainable max (100 x 2 / 20 = 10)."""
    from types import SimpleNamespace as N

    f = N(capacities={"c": 10}, max_capacities={"c": 10}, degradation=20, degradation_for=lambda ct: 2,
          restoration=N(require="X", restores=restores, type="c", cost=1),
          upgrade=N(require="X", increases=5, type="c", cost=1), inventory_expansion=None, restoration_running=False,
          upgrade_running=False, inventory_expansion_running=False, inventory={}, inventory_limit=0, headroom=lambda: 0,
          produces={"F"}, sheets={"F": N(require={"c": 1}, inputs={})}, reserved_capacity=lambda: {},
          replenish_cost_per_unit=0)
    s = N(capacities={"c": 100}, max_capacities={"c": 100}, degradation=10, degradation_for=lambda ct: 10,
          restoration=None, upgrade=None, inventory_expansion=None, restoration_running=False, upgrade_running=False,
          inventory_expansion_running=False, inventory={}, inventory_limit=0, headroom=lambda: 0, produces={"X"},
          sheets={"X": N(require={"c": 1}, inputs={})}, reserved_capacity=lambda: {}, replenish_cost_per_unit=0)
    o = N(id="c1", product="F", funded=True, unresolved_quantity=lambda: demand, remaining_ttl=lambda: 1,
          kind=lambda: "consumer", replenishment_request=None, investment_request=None)
    return N(cycle_counter=1, order_ttl=2, producing_agents={"f": f, "s": s}, orders={"c1": o})


def _upgrades(demand: int, restores: int) -> dict:
    pytest.importorskip("scipy")
    sysm = _hand_world(demand, restores)
    pl = ti.build_plan_invest(sysm, 5, [], {("F", c): float(demand) for c in range(2, 7)}, 0.5, 0.9, None, None,
                              ti.InvestSpec(budgets=None, util={"f": 1.0, "s": 1.0}, gamma=0.9))
    assert pl.status == "optimal"
    return {k: v for k, v in list(pl.t_work.items()) + list(pl.later.items()) if ":upgrade:" in k[0]}


def test_no_upgrade_at_the_sustainable_max_and_one_where_restoration_covers_its_decay() -> None:
    """The review of 03f51735: at its sustainable max a producer's upgrade adds decay one restoration per cycle cannot
    cover, so it erodes working capacity for good: the program plans none, whatever the demand. Below it (restores 4:
    spare 2 per cycle covers two upgrades' added decay of 1 each) and with demand above the max, it plans upgrades, at
    most two (the third would erode)."""
    assert _upgrades(10, 2) == {} and _upgrades(16, 2) == {}
    ups = _upgrades(16, 4)
    assert 1 <= len(ups) <= 2 and min(int(k[0].rsplit(":", 1)[1]) for k in ups) <= 2


def test_erosion_price_and_the_spare_restoration() -> None:
    sysm = _hand_world(10, 2)
    c = ti.content_factors(sysm)
    price, per_up, spare = ti.erosion_price(sysm, "f", "c", 0.9, c)
    assert price == pytest.approx(1.0 * 0.9 / 0.1 ** 2) and per_up == pytest.approx(1.0) and spare == 0.0
    price, per_up, spare = ti.erosion_price(_hand_world(10, 4), "f", "c", 0.9, c)
    assert spare == pytest.approx(2.0)
    assert ti.erosion_price(sysm, "s", "c", 0.9, c) == (0.0, 0.0, 0.0)  # no upgrade spec: nothing to price
