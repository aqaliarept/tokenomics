"""Ruling 64's play-only checks (`eval/rb_quantity_checks.py`): the plays, the q-arm changing only the teacher's input
quantities, the world value in force, the references and both pre-stated readings."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tokenomics.eval import rb_quantity_checks as qc


def test_the_plays() -> None:
    c1, c2 = qc.check1_jobs(), qc.check2_jobs()
    assert len({qc._key(j) for j in c1}) == 6 and len(c1) == 12
    assert all("ws_loaded" in j["world"] for j in c1)
    assert len({qc._key(j) for j in c2}) == 16 and len(c2) == 16 * (len(qc.MEMBERS) + 1 + 3) and len(qc.ARMS_Q) == 3
    assert all(j["mechanism"] == qc.RECEIPTS and j["signal"] == "asked" for j in c2)
    r164, r167 = qc.references()
    assert all(("base", qc._key(j)) in r164 and ("teacher", qc._key(j)) in r164 for j in c1)
    assert all((j["arm"], qc._key(j)) in r167 for j in c2 if not j.get("q"))


@pytest.mark.parametrize("arm", ["q:ref", "q:mean", "q:level"])
def test_the_q_arm_changes_only_the_input_quantities(arm: str) -> None:
    """On one state a q-arm's action equals the stage-B teacher's on every component but the inputs; `q:ref`'s inputs
    are the reference rule's, `q:mean`'s and `q:level`'s their definitions from the copy's plan."""
    from tokenomics.eval import baselines as bl
    from tokenomics.eval import rb_teacher_grid as gr
    from tokenomics.eval import rb_teacher_invest as ti
    from tokenomics.env.producer_turns import default_accept_policy, default_fund_policy
    from tokenomics.eval.runner import run_episode

    import math

    from tokenomics.eval import rb_teacher_plan_copy as pc

    j = [x for x in qc.check2_jobs(1) if x.get("q") == arm][0] | {"horizon": 4}
    seen: dict[str, Any] = {}

    def env_for(job: Any) -> Any:
        from tokenomics.train import rb_imitation as ri

        return ri.make_env(qc._Use(ri._entry(job), job.get("bound"), job.get("slots")), job["episode"],
                           job["replicate"], job["horizon"])

    env = env_for(j)
    spec = (j["combo"]).split("|")
    kw = {"invest": "util", "rule": spec[1], "horizon": int(spec[2]), "w_forecast": float(spec[3]), "gamma": gr.GAMMA,
          "floor": True}
    saved = ti.build_plan_invest
    ti.build_plan_invest = pc.build_plan_invest_copy  # as the run plays it
    try:
        base, q = ti.InvestTeacher(**kw), qc._q_teacher(arm)(**kw)
        ref = bl.producing_policy(bl.K5_RF5X_NOCAP)

        def p(e: Any, agent: str) -> Any:
            a, b = base.producing(e, agent), q.producing(e, agent)
            g = e.spec_.num_inputs
            assert np.array_equal(a[g:], b[g:])
            if arm == "q:ref":
                assert np.array_equal(b[:g], ref(e, agent)[:g])
            else:
                pid = e._role[agent][1]
                plan = q.plan(e)
                for gp in e.spec_.producer_inputs[pid]:
                    qty = q._qty(e, pid, gp)
                    assert qty >= 0
                    if arm == "q:mean":
                        tot = sum(plan.planned_asks.get((pid, gp, c), 0.0) for c in plan.ask_cycles)
                        assert qty == math.ceil(tot / len(plan.ask_cycles) - 1e-9)
                        seen["mean_pos"] = seen.get("mean_pos", 0) + (qty > 0)
                    else:
                        seen["level_pos"] = seen.get("level_pos", 0) + (qty > 0)
            seen["n"] = seen.get("n", 0) + 1
            return a

        run_episode(env, p, base.ordering, seed=int(j["episode"]), action_seed=None, fund_policy=default_fund_policy,
                    accept_policy=base.accept)
    finally:
        ti.build_plan_invest = saved
    assert seen["n"] >= 12
    assert arm == "q:ref" or seen.get("mean_pos", 0) + seen.get("level_pos", 0) > 0  # the arm asks something
    assert env.system.used_signal == "asked" and env.system.fund_mechanism == qc.RECEIPTS


def test_the_copy_is_the_pinned_function_plus_its_insertions() -> None:
    import inspect

    from tokenomics.eval import rb_teacher_invest as ti
    from tokenomics.eval import rb_teacher_plan_copy as pc

    assert pc.copied_problems() == []
    stripped = "".join(x for x in pc.copied_source().splitlines(keepends=True) if "# COPY+" not in x)
    assert stripped.replace("build_plan_invest_copy(", "build_plan_invest(", 1) == inspect.getsource(ti.build_plan_invest)


def test_the_stage_b_teacher_plays_identical_rows_through_the_copy() -> None:
    from tokenomics.eval import rb_teacher_invest as ti

    j = [x for x in qc.check2_jobs(1) if x["arm"] == qc.STAGE_B and not x.get("q")][0] | {"horizon": 6}
    a, _ = qc.play_check2(j)  # the run's path: the copy
    saved = ti.build_plan_invest
    from tokenomics.eval import rb_teacher_plan_copy as pc

    ti.build_plan_invest = saved
    import tokenomics.eval.rb_quantity_checks as mod

    orig_copy = pc.build_plan_invest_copy
    pc.build_plan_invest_copy = saved  # the pinned function in the copy's place
    try:
        b, _ = mod.play_check2(j)
    finally:
        pc.build_plan_invest_copy = orig_copy
    for f in ("units", "dead", "r_end", "held", "full_share"):
        assert a[f] == b[f], f


def _r(check: int, arm: str, world: str, units: float, dead: bool = False) -> dict[str, Any]:
    return {"job_id": f"{arm}|{world}|1", "check": check, "arm": arm, "world": world, "episode": 1, "units": units,
            "dead": dead, "signal_in_force": "asked"}


def test_check1_reading() -> None:
    r164 = {("base", f"w{i}|1"): {"units": 100.0, "dead": False} for i in range(6)}
    rows = [_r(1, "c1:base", f"w{i}", 100.0) for i in range(6)]
    rows += [_r(1, "c1:e", f"w{i}", 98.0 if i < 5 else 80.0) for i in range(6)]
    assert qc.reading_check1(rows, r164)["label"] == "level_range"
    rows[-2]["units"] = 90.0
    assert qc.reading_check1(rows, r164)["label"] == "unstable"
    rows[0]["units"] = 99.0  # the base replay off its EXP-0164 row
    assert qc.reading_check1(rows, r164)["label"] == "invalid"


def test_check2_reading() -> None:
    ws = [f"w{i}" for i in range(6)]
    rows = []
    for i, w in enumerate(ws):
        rows += [_r(2, m, w, 100.0 + i) for m in qc.MEMBERS]
        rows.append(_r(2, qc.STAGE_B, w, 150.0 + i * 1.1))
        rows.append(_r(2, "q:ref", w, 150.0 + i * 1.1 + (0.5 if i % 2 else -0.5)))
    out = qc.reading_check2(rows, {}, dry=True)
    assert out["arms"]["q:ref"]["keeps"] and out["decision"].startswith("imitate_gates_investments_routing")
    assert out["arms"]["q:ref"]["edge_share_kept"] == pytest.approx(1.0, abs=0.01)
    for r in rows:
        if r["arm"] == "q:ref":
            r["units"] -= 40.0
    out = qc.reading_check2(rows, {}, dry=True)
    assert not out["arms"]["q:ref"]["keeps"] and out["decision"].startswith("to_user")
    for r in rows:  # q:ref ahead of the teacher: still keeps, and is named for the director
        if r["arm"] == "q:ref":
            r["units"] += 40.0 + 30.0
    out = qc.reading_check2(rows, {}, dry=True)
    assert out["arms"]["q:ref"]["vs_stage_b"]["label"] == "ahead" and out["arms"]["q:ref"]["keeps"]
    assert out["ahead_of_teacher"] == ["q:ref"] and out["ahead_to_director"]
    assert out["decision"].startswith("imitate_gates_investments_routing")
    rows[0]["signal_in_force"] = "need"
    assert qc.reading_check2(rows, {}, dry=True)["invalid"]


def test_check1_references_split_exp0164s_round_0_unambiguously() -> None:
    """The reviewer's nit on check 1's references: every `dagger:r0` row of EXP-0164 has exactly one of its teacher-
    and student-acted producing counts at 0, and the (driver, world, episode) keys are unique (83 base-driven, 83
    teacher-driven); asserted on the pinned input itself, since the frozen driver reads it."""
    import json
    from collections import Counter

    keys: Counter = Counter()
    for line in (qc.REPO / qc.EXP0164_ROWS).read_text().splitlines():
        r = json.loads(line)
        if r["arm"] != "dagger:r0":
            continue
        t, s = r["acted"]["producer"]
        assert (t == 0) != (s == 0), r["world"]
        keys[("base" if t == 0 else "teacher", qc._key(r))] += 1
    assert set(keys.values()) == {1}
    assert Counter(d for d, _ in keys) == {"base": 83, "teacher": 83}
