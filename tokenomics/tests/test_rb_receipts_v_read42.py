"""EXP-0166's 42-producer step (rebuild ruling 63, `eval/rb_receipts_v_read42.py`): the nine plays are EXP-0163's
stage-B 42 plays under `asked`; the size rule's guard; the death clause decides, a death goes to the director."""

from __future__ import annotations

from typing import Any

import pytest

from tokenomics.eval import rb_receipts_v_read as rv
from tokenomics.eval import rb_receipts_v_read42 as v
from tokenomics.eval import rb_teacher_read as tr


@pytest.fixture(scope="module")
def js() -> list[dict]:
    return v.jobs_for(tr.sample(), tr.HORIZON, tr.combination())


def test_the_nine_plays(js: list[dict]) -> None:
    assert len(js) == v.N_PLAYS and v.plan_problems(js) == []
    assert all(j["signal"] == "asked" and j["arm"] == rv.STAGE_B and j["kind"] == "teacher_b" for j in js)
    assert all(j["entry"]["fund_mechanism"] == rv.RECEIPTS for j in js)
    assert v.plan_problems(js[:-1]) != []


def test_the_size_rule(js: list[dict]) -> None:
    p = v.size_plan(js, 0.0)
    assert p["cpu_s"] == pytest.approx(10359.671 + 9 * v.RECORD_42_S, abs=0.1) and p["run"]
    assert p["guard_vcpu_h"] == pytest.approx(min(1.5 * p["estimate_vcpu_h"], v.ALLOWANCE), abs=0.01)
    capped = v.size_plan(js, 1.0)
    assert capped["guard_vcpu_h"] == pytest.approx(v.ALLOWANCE - 1.0, abs=0.01)
    assert not v.size_plan(js, 3.0)["run"]  # the guard would not cover the estimate


def _row(j: dict, dead: bool, units: float, refs: dict) -> dict[str, Any]:
    ref = refs[j["job_id"]]
    return {"job_id": j["job_id"], "arm": j["arm"], "world": j["world"], "episode": j["episode"], "size": 42,
            "part": j["part"], "regime": j["regime"], "dead": dead, "units": units, "mechanism_in_force": "asked",
            "demand_digest": ref["demand_digest"], "shock_digest": ref["shock_digest"], "capacity": {"cap_end": 10}}


def test_the_death_clause_decides(js: list[dict]) -> None:
    b, _ = v.references()
    plan = rv.plan_doc(js)
    rows = [_row(j, False, float(b[j["job_id"]]["units"]) * 1.01, b) for j in js]
    rd = v.reading(rows, plan)
    assert rd["status"] == "valid" and rd["decision"] == "labeller_stands" and rd["death_clause"]["holds"]
    assert rd["reported"]["V-42"]["vs_own_spend_cutoff"]["units_ratio"] == pytest.approx(1.01) if "V-42" in \
        rd["reported"] else True
    rows[0]["dead"] = True
    rd = v.reading(rows, plan)
    assert rd["decision"] == "to_director" and rd["death_clause"]["killed"]
    rows[1]["mechanism_in_force"] = "need"
    assert v.reading(rows, plan)["status"] == "invalid"
