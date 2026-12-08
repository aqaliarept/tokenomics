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
    assert len({qc._key(j) for j in c2}) == 16 and len(c2) == 16 * (len(qc.MEMBERS) + 1 + len(qc.ARMS_Q))
    assert all(j["mechanism"] == qc.RECEIPTS and j["signal"] == "asked" for j in c2)
    r164, r167 = qc.references()
    assert all(("base", qc._key(j)) in r164 and ("teacher", qc._key(j)) in r164 for j in c1)
    assert all((j["arm"], qc._key(j)) in r167 for j in c2 if not j.get("q"))


def test_the_q_arm_changes_only_the_input_quantities() -> None:
    """On one state the q:ref teacher's action equals the stage-B teacher's on every component but the inputs, and the
    reference rule's on the inputs."""
    from tokenomics.eval import baselines as bl
    from tokenomics.eval import rb_teacher_grid as gr
    from tokenomics.eval import rb_teacher_invest as ti
    from tokenomics.env.producer_turns import default_accept_policy, default_fund_policy
    from tokenomics.eval.runner import run_episode

    j = [x for x in qc.check2_jobs(1) if x.get("q") == "q:ref"][0] | {"horizon": 4}
    seen: dict[str, Any] = {}

    def env_for(job: Any) -> Any:
        from tokenomics.train import rb_imitation as ri

        return ri.make_env(qc._Use(ri._entry(job), job.get("bound"), job.get("slots")), job["episode"],
                           job["replicate"], job["horizon"])

    env = env_for(j)
    spec = (j["combo"]).split("|")
    kw = {"invest": "util", "rule": spec[1], "horizon": int(spec[2]), "w_forecast": float(spec[3]), "gamma": gr.GAMMA,
          "floor": True}
    base, q = ti.InvestTeacher(**kw), qc._q_teacher("q:ref")(**kw)
    ref = bl.producing_policy(bl.K5_RF5X_NOCAP)

    def p(e: Any, agent: str) -> Any:
        a, b, r = base.producing(e, agent), q.producing(e, agent), ref(e, agent)
        g = e.spec_.num_inputs
        assert np.array_equal(a[g:], b[g:]) and np.array_equal(b[:g], r[:g])
        seen["n"] = seen.get("n", 0) + 1
        return a

    run_episode(env, p, base.ordering, seed=int(j["episode"]), action_seed=None, fund_policy=default_fund_policy,
                accept_policy=base.accept)
    assert seen["n"] >= 12
    assert env.system.used_signal == "asked" and env.system.fund_mechanism == qc.RECEIPTS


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
    rows[0]["signal_in_force"] = "need"
    assert qc.reading_check2(rows, {}, dry=True)["invalid"]
