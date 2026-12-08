"""EXP-0170's transfer read at 42 (`eval/rb_transfer42_read.py`, rebuild ruling 70): the plan (EXP-0166's nine
42-producer world-episodes, two stacks), the references, the size, both stacks' plays on one world-episode (equal
demand and shock digests, the slots and world rules in force), and the pre-stated reading's clauses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from tokenomics.eval import rb_receipts_v_read as rv  # noqa: E402
from tokenomics.eval import rb_transfer42_read as T  # noqa: E402


def test_the_plan_and_the_references() -> None:
    js = T.jobs()
    assert len(js) == 18 and len({rv._key(j) for j in js}) == 9 and {j["stack"] for j in js} == set(T.STACKS)
    assert all(int(j["size"]) == 42 and j["slots"] == [1024, 128, 96] and j["bound"] == "headroom" for j in js)
    assert T.plan_problems(js) == []
    refs = T.references()
    assert {k: len(v) for k, v in refs.items()} == {"R": 9, "present": 9, "labeller": 9, "base_price": 9}


def test_the_size() -> None:
    p = T.size_plan(T.jobs())
    assert p["run"] and p["guard_vcpu_h"] <= T.ALLOWANCE and p["plays"] == 18 and p["events"]


def test_both_stacks_play_one_world_episode(tmp_path: Path) -> None:
    p = T.REPO / T.S2
    if not p.exists() or p.stat().st_size < 10_000:  # a missing input fails: a skip must not count as green
        pytest.fail(f"{p} is not present (git lfs content)")
    js = [j for j in T.jobs(4) if j["world"] == "rb-v-ws_loaded-42-calm-004"][:2]
    rows = {j["stack"]: T.play_job((j, str(tmp_path))) for j in js}
    assert set(rows) == set(T.STACKS)
    assert rows["s2"]["demand_digest"] == rows["base"]["demand_digest"]
    assert rows["s2"]["shock_digest"] == rows["base"]["shock_digest"]
    assert all(Path(r["es_work"]).exists() for r in rows.values())
    assert rows["s2"]["decode"] == T.DECODE and "clip" in rows["s2"] and "probe" in rows["base"]


def _row(stack: str, world: str, units: float, dead: bool = False, ep: int = 1) -> dict[str, Any]:
    return {"job_id": f"{stack}|{world}|{ep}", "stack": stack, "world": world, "episode": ep, "units": units,
            "dead": dead, "demand_digest": "d", "shock_digest": "s", "capacity": {"cap_end": 10.0},
            "gate_row": {"consumer_fill_rate": "{}", "orders_full": 1, "orders_placed": 1,
                         "holding_units_per_cycle": 5.0}, "probe": {"bids_past_slots": 0}, "clip": {}}


def test_the_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    worlds = [f"w{i}" for i in range(4)]
    plan = [{"job_id": f"{s}|{w}|1", "stack": s, "world": w, "episode": 1, "part": "V", "regime": "calm"}
            for w in worlds for s in T.STACKS]
    ref = {f"{w}|1": _row("R", w, 1000.0) for w in worlds}
    monkeypatch.setattr(T, "references", lambda root=T.REPO: {"R": ref, "present": ref, "labeller": ref,
                                                              "base_price": ref})
    ok = [_row("s2", w, 1000.0 + i) for i, w in enumerate(worlds)] + [_row("base", w, 900.0) for w in worlds]
    assert T.reading(ok, plan, [])["reading"] == "transfers"
    behind = [_row("s2", w, 900.0 - i) for i, w in enumerate(worlds)] + [_row("base", w, 900.0) for w in worlds]
    r = T.reading(behind, plan, [])
    assert r["reading"] == "does_not_transfer" and any("behind R" in x for x in r["failing"])
    s2_died = [_row("s2", worlds[0], 1000.0, dead=True)] + ok[1:]
    r = T.reading(s2_died, plan, [])
    assert r["reading"] == "does_not_transfer" and any("deaths" in x for x in r["failing"])
    base_died = ok[:-1] + [_row("base", worlds[-1], 900.0, dead=True)]
    r = T.reading(base_died, plan, [])  # the candidate's plays only decide; a base-stack death is named, to the director
    assert r["reading"] == "transfers" and r["base_stack_deaths"] and r["to_director"]
    assert T.reading(ok[:-1], plan, [])["status"] == "invalid"  # a missing row


def test_clip_shares_pool_by_rows() -> None:
    a = {"clip": {"rows": {"producer.input": 10}, "share": {"producer.input": [0.5, 0.0]}}}
    b = {"clip": {"rows": {"producer.input": 30}, "share": {"producer.input": [0.1, 0.2]}}}
    sh = T.clip_shares([a, b])
    assert sh["producer.input[0]"] == pytest.approx((5 + 3) / 40) and sh["producer.input[1]"] == pytest.approx(0.15)
