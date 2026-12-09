"""EXP-0174's accept arm at 42 (`eval/rb_accept42_probe.py`, rebuild ruling 75 step 2): the plan, both arms on one
42-producer world-episode (the rule's declines recorded in `accept_rule`), and the pre-stated reading (7 of 9 at 0.95 of
R), with the neutrality check against EXP-0173's `s4` row."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from tokenomics.eval import rb_accept42_probe as E  # noqa: E402
from tokenomics.eval import rb_receipts_v_read as rv  # noqa: E402
from tokenomics.eval import rb_transfer42_read as T  # noqa: E402

S3 = "experiments/EXP-0172-rb-dagger42/artifacts/resume/read/models/s3.pt"  # the stand-in student before EXP-0173


def test_the_plan() -> None:
    js = E.jobs()
    assert sum(j["arm"] == "stocknet" for j in js) == 9 and sum(j["arm"] == "own" for j in js) == 1
    assert len({rv._key(j) for j in js}) == 9 and all(j["slots"] == [1024, 128, 96] for j in js)


def test_both_arms_play_one_world_episode(tmp_path: Path) -> None:
    p = E.REPO / S3
    if not p.exists() or p.stat().st_size < 10_000:  # a missing input fails: a skip must not count as green
        pytest.fail(f"{p} is not present (git lfs content)")
    js = [j for j in E.jobs(4) if rv._key(j) in E.OWN_WORLD_EPISODES]
    rows = {j["arm"]: E.play_job((j, str(tmp_path), str(p))) for j in js}
    assert set(rows) == set(E.ARMS)
    assert rows["own"]["demand_digest"] == rows["stocknet"]["demand_digest"]
    dt = rows["stocknet"]["declines_by_tier"]
    assert dt and all(v["declined"] <= v["default_accepted"] for v in dt.values())
    assert rows["own"]["declines_by_tier"] == {}
    assert Path(rows["stocknet"]["es_work"]).exists()


def _row(arm: str, world: str, units: float, ep: int = 1, dead: bool = False) -> dict[str, Any]:
    return {"job_id": f"{arm}|{world}|{ep}", "arm": arm, "world": world, "episode": ep, "units": units, "dead": dead,
            "demand_digest": "d", "shock_digest": "s", "gate_row": {"orders_full": 1, "orders_placed": 2},
            "declines_by_tier": {}}


def test_the_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    worlds = [f"w{i}" for i in range(9)]
    ref = {f"{w}|1": {"units": 100.0, "dead": False, "demand_digest": "d", "shock_digest": "s"} for w in worlds}
    monkeypatch.setattr(T, "references", lambda root=T.REPO: {"R": ref, "present": ref, "labeller": ref,
                                                              "base_price": ref})
    plan = [{"job_id": f"stocknet|{w}|1"} for w in worlds] + [{"job_id": "own|w0|1"}]

    def rows(n: int, own_units: float = 80.0) -> list:
        return [_row("stocknet", w, 96.0 if i < n else 50.0) for i, w in enumerate(worlds)] + \
            [_row("own", "w0", own_units)]

    own = {"w0|1": {"units": 80.0, "dead": False}}
    r = E.reading(rows(7), plan, dry=True, own_ref=own)
    assert r["reading"] == "acceptance" and r["deciding"]["at_line"] == 7
    assert E.reading(rows(6), plan, dry=True, own_ref=own)["reading"] == "not_acceptance"
    assert E.reading(rows(7, 81.0), plan, dry=False, own_ref=own)["status"] == "invalid"  # own differs
    assert E.reading(rows(7)[:-1], plan, dry=True, own_ref=own)["status"] == "invalid"  # a missing row


def test_the_size_prices_measured_plays() -> None:
    p = E.size_plan(E.jobs())
    assert p["plays"] == 10 and p["guard_vcpu_h"] == pytest.approx(1.5 * p["estimate_vcpu_h"], abs=2e-3)
