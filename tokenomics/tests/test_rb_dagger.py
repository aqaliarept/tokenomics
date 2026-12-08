"""Stage 3b, DAgger (`train/rb_dagger.py`): the base stack (rebuild ruling 51 (b))."""

from __future__ import annotations

import json

import pytest

from tokenomics.train import rb_dagger as dg

ATT5 = dg.REPO / "experiments/EXP-0158-rb-imitation/artifacts/attempt-5/run/imit/monitor_rows.jsonl"


def _have(p) -> bool:  # type: ignore[no-untyped-def]
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


def test_the_base_is_the_default_accept_stack_with_the_better_units() -> None:
    """D8.4: the stage-1 stack with the better units under ruling 46's default accept turn (attempt 5's V at 12)."""
    if not _have(ATT5):
        pytest.skip("EXP-0158 attempt 5's rows are not present (git lfs pull)")
    units: dict[str, list[float]] = {}
    for line in ATT5.open():
        r = json.loads(line)
        if str(r["size"]) == "12" and str(r["arm"]).endswith("_def"):
            units.setdefault(r["arm"], []).append(float(r["fulfilled_units"]))
    best = max(units, key=lambda s: sum(units[s]) / len(units[s]))
    assert best == f"rb_imit_{dg.BASE_DECODE}_def" and dg.BASE_MODELS.endswith(f"models_rb_imit_{dg.BASE_DECODE}.pt")


def test_the_base_stack_loads_its_pinned_checkpoint_and_plays_the_default_accept_turn(
        monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    if not _have(dg.REPO / dg.BASE_MODELS):
        pytest.skip("EXP-0158 attempt 5's models are not present (git lfs pull)")
    import tokenomics.env.producer_turns as pt

    sentinel = object()
    monkeypatch.setattr(pt, "default_accept_policy", lambda env, agent: sentinel)
    _p, _o, a = dg.base_stack()
    assert a(None, "prod_p0_0") is sentinel  # the accept turn is the domain's default, never the learned head


def test_a_checkpoint_that_differs_from_the_pin_is_refused(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / dg.BASE_MODELS
    p.parent.mkdir(parents=True)
    p.write_bytes(b"not the stage-1 stack")
    with pytest.raises(ValueError, match="pinned"):
        dg.base_models_path(tmp_path)


ATT4 = dg.REPO / "experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-4/teacher"
COMBO = "forecast|mean|5|0.5"


def _job(beta: float, world: str = "rb-t-ws_loaded-12-calm-021", horizon: int = 12, teacher: str = "present") -> dict:
    from tokenomics.eval import rb_teacher_grid as gr

    e = next(e for e in gr.t_worlds(12, None) + gr.extension_worlds(ATT4) if e.id == world)
    j = gr._job(e, horizon, COMBO, COMBO, gr.grid_bound(ATT4))
    return j | {"round": 0, "beta": beta, "teacher": teacher, "combo": COMBO, "models": None,
                "job_id": f"dagger|{world}|{j['episode']}|b{beta}"}


def _ready() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    if not _have(ATT4 / "grid" / "choice.json") or not _have(dg.REPO / dg.BASE_MODELS):
        pytest.skip("EXP-0159 attempt 4's grid or EXP-0158's models are not present (git lfs pull)")


def test_beta_one_is_the_teachers_own_play() -> None:
    """beta = 1: every decision is the teacher's, so the episode equals the teacher's own play (the grid's `play`), and
    every producer / orderer decision is labelled."""
    _ready()
    from tokenomics.eval import rb_teacher_grid as gr

    job = _job(1.0)
    rec = dg.record_job(job)
    own = gr.play(dict(job, arm=COMBO))
    assert float(rec["row"]["fulfilled_units"]) == own["units"]  # gate rows hold strings
    assert str(rec["row"]["dead"]).lower() in ("true", "1") if own["dead"] else str(rec["row"]["dead"]).lower() in ("false", "0")
    assert rec["row"]["acted"]["producer"][1] == 0 and rec["row"]["acted"]["orderer"][1] == 0
    assert rec["row"]["offplan"]["seen"] == 0  # the teacher's own routing: nothing off the plan
    assert len(rec["producer"]) == 12 * 12 and rec["orderer"]
    f, y = rec["producer"][0]
    assert set(y) == {"toggles", "replenish_u", "mask"} and f["product"].shape[1] == 18 + 3 + 15 + 1


def test_beta_zero_is_the_base_stacks_own_play() -> None:
    """beta = 0: the student plays every decision on the default accept turn; the teacher only labels."""
    _ready()
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval import rb_teacher_grid as gr
    from tokenomics.eval.runner import run_episode

    job = _job(0.0)
    rec = dg.record_job(job)
    env = gr._env_for(job)
    p, o, a = dg.base_stack()
    run_episode(env, p, o, seed=int(job["episode"]), action_seed=None, fund_policy=default_fund_policy, accept_policy=a)
    assert float(rec["row"]["fulfilled_units"]) == sum(env.episode_stats["consumer_fulfilled_units"].values())
    assert rec["row"]["acted"]["producer"][0] == 0 and len(rec["producer"]) == 12 * 12


def test_the_stage_b_teacher_labels_too() -> None:
    _ready()
    rec = dg.record_job(_job(0.5, teacher="invest"))
    assert rec["producer"] and rec["row"]["acted"]["producer"][0] > 0 and rec["row"]["acted"]["producer"][1] > 0
    # the stage-B teacher's off-plan step fires under the mixture (student-routed bids at teacher-played accept turns):
    # 298 seen, 170 accepted at horizon 12 when this was written
    assert rec["row"]["offplan"]["seen"] > 0 and 0 < rec["row"]["offplan"]["accepted"] <= rec["row"]["offplan"]["seen"]
    with pytest.raises(ValueError):
        dg.make_teacher("visible", COMBO)


def test_beta_one_with_the_stage_b_teacher_is_its_own_play() -> None:
    """beta = 1 with the stage-B teacher (its plan's investments, the gate floor): the episode equals its own play (the
    grid's `invest:utilg` arm), nothing off the plan."""
    _ready()
    from tokenomics.eval import rb_teacher_grid as gr

    job = _job(1.0, teacher="invest")
    rec = dg.record_job(job)
    own = gr.play(dict(job, arm="invest:utilg|mean|5|0.5", combo="invest:utilg|mean|5|0.5"))
    assert float(rec["row"]["fulfilled_units"]) == own["units"]
    assert rec["row"]["offplan"]["seen"] == 0 and rec["row"]["acted"]["producer"][1] == 0


# --- ruling 54: plan C's driver ---


def test_stride_and_the_per_kind_sample(tmp_path) -> None:  # type: ignore[no-untyped-def]
    assert dg.stride(5, 10) == [0, 1, 2, 3, 4] and dg.stride(10, 4) == [0, 2, 5, 7]
    files = []
    for i, w in enumerate(("a", "b", "c")):
        p = tmp_path / f"{w}.pkl.gz"
        dg.save_records(p, {"producer": [("f", {"i": i * 100 + k}) for k in range(40)],
                            "orderer": [("f", {"i": k}) for k in range(10)]})
        files.append((w, p))
    old = dict(dg.SAMPLE)
    try:
        dg.SAMPLE.update(producer=30, orderer=100)
        train, hold, counts = dg.aggregate(files, {"a"})
    finally:
        dg.SAMPLE.update(old)
    assert counts["train"] == {"producer": 80, "orderer": 20} and counts["held"] == {"producer": 40, "orderer": 10}
    assert len(train["producer"]) == 30 and len(train["orderer"]) == 20  # thinned by stride / kept whole
    assert train["producer"][0][1]["i"] == 100  # world a is held out
    assert dg.aggregate(files, {"a"})[0]["producer"] == dg.aggregate(files, {"a"})[0]["producer"]  # deterministic


def _mrow(units: float, dead: bool = False, cap: float = 100.0, world: str = "w", ep: int = 1) -> dict:
    return {"world": world, "episode": ep, "units": units, "dead": dead, "capacity": {"cap_end": cap}, "size": 12,
            "part": "V", "regime": "calm",
            "gate_row": {"orders_placed": "10", "orders_full": "9", "consumer_fill_rate": '{"c0": 0.9, "c1": 0.8}'}}


def test_paired_reads_units_and_guards() -> None:
    keys = [f"w{i}|1" for i in range(5)]
    base = {k: _mrow(1000, world=k[:2]) for k in keys}
    stud = {k: _mrow(1100 + i, world=k[:2]) for i, k in enumerate(keys)}
    r = dg.paired(stud, base, keys)
    assert r["label"] == "better" and not r["any_guard_worse"] and r["worlds"] == 5
    worse = {k: dict(v, capacity={"cap_end": 50.0 + i}) for i, (k, v) in enumerate(stud.items())}
    assert dg.paired(worse, base, keys)["guards"]["cap_end"]["worse"]
    died = dict(stud) | {keys[0]: dict(stud[keys[0]], dead=True)}
    assert dg.paired(died, base, keys)["guards"]["dead"]["worse"]  # more deaths than the base stack


def test_closure_and_the_round3_rule() -> None:
    keys = [f"w{i}|1" for i in range(5)]
    base = {k: _mrow(1000, world=k[:2]) for k in keys}
    teacher = {k: _mrow(1200 + i, world=k[:2]) for i, k in enumerate(keys)}
    stud = {k: _mrow(1100 + i / 2, world=k[:2]) for i, k in enumerate(keys)}
    c = dg.closure(stud, base, teacher, keys)
    assert c["defined"] and 0.45 < c["c"] < 0.55
    level = {k: _mrow(1000 + (1 if i % 2 else -1), world=k[:2]) for i, k in enumerate(keys)}
    assert not dg.closure(stud, base, level, keys)["defined"]
    assert dg.round3_due({"defined": True, "c": 0.5}, {"defined": True, "c": 0.7})["play"]
    assert not dg.round3_due({"defined": True, "c": 0.65}, {"defined": True, "c": 0.7})["play"]  # gain < 0.1
    assert not dg.round3_due({"defined": True, "c": 0.7}, {"defined": True, "c": 0.95})["play"]  # c_2 >= 0.9
    assert not dg.round3_due({"defined": False, "c": None}, {"defined": True, "c": 0.5})["play"]


def test_the_size_prices_by_diagnostics_61() -> None:
    old = dict(dg.TIMED)
    try:
        dg.TIMED.update(record=1, monitor=1)
        one = dg.size_plan("present", 83, {12: 28, 42: 9}, 4, 27.9)
        dg.TIMED.update(record=3, monitor=3)
        three = dg.size_plan("present", 83, {12: 28, 42: 9}, 4, 27.9)
    finally:
        dg.TIMED.update(old)
    assert one["factors"]["record"] == 5.0 and one["factors"]["monitor"] == 4.0 and three["factors"]["record"] == 1.5
    assert three["estimate_vcpu_h"] < one["estimate_vcpu_h"]
    assert three["fit_s"] == round(3 * sum(dg.SAMPLE.values()) * dg.EPOCHS["max"] * dg.FIT_S_PER_DECISION_EPOCH)


def test_a_dry_run_of_plan_c_and_its_recompute(tmp_path) -> None:  # type: ignore[no-untyped-def]
    _ready()
    out = tmp_path / "dry"
    assert dg.main(["--mode", "run", "--dry-run", "--teacher", "present", "--train-worlds", "2", "--monitor-worlds",
                    "V-12:1", "--episodes", "1", "--horizon", "12", "--workers", "1", "--out-dir", str(out),
                    "--records-dir", str(tmp_path / "recs")]) == 0
    assert (out / "reading.json").exists() and sorted(p.name for p in (out / "models").glob("*.pt")) == \
        ["s0.pt", "s1.pt", "s2.pt"]
    assert not (out / "records").exists() and any((tmp_path / "recs").rglob("*.pkl.gz"))
    assert dg.main(["--mode", "recompute", "--out-dir", str(out)]) == 0


def test_the_final_reading_needs_both_12_cells() -> None:
    better = {"label": "better", "guards": {g: {"worse": False} for g in dg.GUARD_KEYS}}
    par = {"label": "parity", "guards": {g: {"worse": False} for g in dg.GUARD_KEYS}}
    short = {"label": "short", "guards": {g: {"worse": False} for g in dg.GUARD_KEYS}}

    def r(c12, s12):  # type: ignore[no-untyped-def]
        return {"s2": {"cells": {"12/calm": c12, "12/shocked": s12}, "closure": {}}}

    assert dg.final_reading(r(better, better), "s2", {})["reading"] == "better"
    assert dg.final_reading(r(better, par), "s2", {})["reading"] == "parity"
    assert dg.final_reading(r(better, short), "s2", {})["reading"] == "short"
    worse = dict(better, guards=dict(better["guards"], cap_end={"worse": True}))
    d = dg.final_reading(r(better, worse), "s2", {})
    assert d["reading"] == "parity" and d["guard_worse"] == ["12/shocked:cap_end"]
    bad = r(better, better)
    bad["s2"]["teacher_digest_differs"] = ["w|1"]
    assert dg.final_reading(bad, "s2", {})["reading"] == "invalid"
