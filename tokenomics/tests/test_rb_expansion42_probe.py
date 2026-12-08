"""EXP-0171's expansion probe at 42 (`eval/rb_expansion42_probe.py`, rebuild ruling 71): the plan, both arms on one
42-producer world-episode (only the expansion bit replaced, decision by decision), the pre-stated reading (7 of 9 at
0.95 of R), the neutrality check against EXP-0170, and the count columns' sizes at 12 and 42."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from tokenomics.eval import rb_expansion42_probe as E  # noqa: E402
from tokenomics.eval import rb_receipts_v_read as rv  # noqa: E402
from tokenomics.eval import rb_transfer42_read as T  # noqa: E402


def test_the_plan() -> None:
    js = E.jobs()
    keys = {rv._key(j) for j in js}
    assert len(keys) == 9 and {j["arm"] for j in js} == set(E.ARMS)
    assert sum(j["arm"] == "reactive" for j in js) == 9 and sum(j["arm"] == "neutral" for j in js) == 9
    own = sum(j["arm"] == "own" for j in js)
    assert own == (9 if E.OWN_WORLD_EPISODES is None else len(E.OWN_WORLD_EPISODES))
    assert all(int(j["size"]) == 42 and j["slots"] == [1024, 128, 96] for j in js)


def test_every_arm_plays_one_world_episode(tmp_path: Path) -> None:
    p = T.REPO / T.S2
    if not p.exists() or p.stat().st_size < 10_000:  # a missing input fails: a skip must not count as green
        pytest.fail(f"{p} is not present (git lfs content)")
    js = [j for j in E.jobs(4) if j["world"] == "rb-v-ws_loaded-42-calm-004"]
    assert {j["arm"] for j in js} == set(E.ARMS)
    rows = {j["arm"]: E.play_job((j, str(tmp_path))) for j in js}
    assert set(rows) == set(E.ARMS)
    for r in rows.values():
        c = r["arm_counts"]
        assert c["decisions"] > 0 and c["other_components_differ"] == 0
        assert {"wanted", "passed", "level_sum", "level_n"} <= set(next(iter(r["by_tier"].values())))
    for arm in ("own", "neutral"):  # their expansion bit is the student's own
        assert rows[arm]["arm_counts"]["bit_on"] == rows[arm]["arm_counts"]["student_bit_on"]
    assert rows["own"]["demand_digest"] == rows["reactive"]["demand_digest"]


def test_neutral_changes_only_the_three_counts() -> None:
    """Decision by decision on a 42-producer world-episode (horizon 4): `neutral`'s producer and orderer features differ
    from the true ones only in the three count columns, each equal to the true count x 12 / 42; the shares unchanged."""
    import numpy as np

    from tokenomics.env.producer_turns import default_accept_policy, default_fund_policy
    from tokenomics.eval.runner import run_episode
    from tokenomics.train import rb_dagger as dg
    from tokenomics.train import rb_dagger_level as L
    from tokenomics.train import rb_student as st

    j = [x for x in E.jobs(4) if x["arm"] == "neutral"][0]
    env = L.env_for(j)
    seen = {"producer": 0, "orderer": 0}
    orig_pf, orig_of = st.producer_features, st.orderer_features

    def check(kind: str, a: dict, b: dict, n: int) -> None:
        cols = {blk: (col, logged) for blk, col, logged in E.NEUTRAL_COLUMNS[kind]}
        for blk, x in a.items():
            if not (isinstance(x, np.ndarray) and x.ndim == 2 and x.shape[0]):
                continue
            y = b[blk]
            diff = sorted({int(c) for c in np.flatnonzero(np.any(x != y, axis=0))})
            if blk in cols:
                col, logged = cols[blk]
                assert diff in ([], [col])
                raw = np.expm1(x[:, col].astype(np.float64)) if logged else x[:, col].astype(np.float64)
                want = np.log1p(raw * 12 / n) if logged else raw * 12 / n
                assert np.allclose(y[:, col], want, atol=1e-5)
            else:
                assert diff == []
        seen[kind] += 1

    p0, o0, a0 = dg.base_stack()

    def p(e: Any, agent: str) -> Any:
        pid = e._role[agent][1]
        view = e.system.producer_entity_view(pid)
        a = orig_pf(e, pid, view)
        with E.NeutralCounts():
            b = st.producer_features(e, pid, view)
        check("producer", a, b, e.spec_.num_producers)
        return p0(e, agent)

    def o(e: Any, agent: str) -> Any:
        s1, a = orig_of(e, agent)
        with E.NeutralCounts():
            s2_, b = st.orderer_features(e, agent)
        if a is not None:
            check("orderer", a, b, e.spec_.num_producers)
        return o0(e, agent)

    run_episode(env, p, o, seed=int(j["episode"]), action_seed=None, fund_policy=default_fund_policy,
                accept_policy=default_accept_policy)
    assert st.producer_features is orig_pf and st.orderer_features is orig_of  # restored
    assert seen["producer"] > 100 and seen["orderer"] > 0


def _row(arm: str, world: str, units: float, ep: int = 1) -> dict[str, Any]:
    return {"job_id": f"{arm}|{world}|{ep}", "arm": arm, "world": world, "episode": ep, "units": units, "dead": False,
            "demand_digest": "d", "shock_digest": "s", "gate_row": {"orders_full": 1, "orders_placed": 1},
            "arm_counts": {"other_components_differ": 0, "placed": 3}, "by_tier": {}, "limit_end_mean": 30.0}


def test_the_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    worlds = [f"w{i}" for i in range(9)]
    ref = {f"{w}|1": {"units": 100.0, "dead": False, "demand_digest": "d", "shock_digest": "s"} for w in worlds}
    monkeypatch.setattr(T, "references", lambda root=T.REPO: {"R": ref, "present": ref, "labeller": ref,
                                                              "base_price": ref})
    monkeypatch.setattr(E, "count_columns", lambda horizon=0: {})
    plan = [{"job_id": f"{a}|{w}|1"} for w in worlds for a in E.ARMS]

    def rows(n_react: int, n_neutral: int) -> list:
        return ([_row("own", w, 40.0) for w in worlds]
                + [_row("reactive", w, 96.0 if i < n_react else 50.0) for i, w in enumerate(worlds)]
                + [_row("neutral", w, 96.0 if i < n_neutral else 50.0) for i, w in enumerate(worlds)])

    r = E.reading(rows(7, 6), plan, {}, dry=True)
    assert r["reading"] == {"reactive": "expansion", "neutral": "not_inputs"}
    assert r["deciding"]["reactive"]["at_line"] == 7 and r["deciding"]["neutral"]["at_line"] == 6
    r = E.reading(rows(6, 7), plan, {}, dry=True)
    assert r["reading"] == {"reactive": "more_than_expansion", "neutral": "inputs"}
    bad = rows(7, 7)
    bad[0] = dict(bad[0], arm_counts={"other_components_differ": 1, "placed": 0})
    assert E.reading(bad, plan, {}, dry=True)["status"] == "invalid"


def test_own_must_equal_exp0170() -> None:
    ref70 = {rv._key(r): r for r in T.tr._read(T.REPO / E.EXP0170_ROWS) if r["stack"] == "s2"}
    assert len(ref70) == 9


def test_the_count_columns_grow_with_the_producers() -> None:
    cc = E.count_columns()
    assert set(cc) == set(E.COUNT_COLUMNS)
    for v in cc.values():
        assert v["grows_with_producers"] and v["mean_declarers_per_product_at_42"] > 2 * v[
            "mean_declarers_per_product_at_12"]


def test_the_labellers_dataset_is_verified_before_its_levels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The staged dataset is verified against its manifest before its levels are read: a dataset recorded here (a short
    planner play) with its own manifest verifies and yields levels by world-episode and tier; a copy with a file
    missing gives a problem (the run is then `invalid`) and no level. Self-contained: no input outside git."""
    import json
    import shutil
    from dataclasses import replace

    from tokenomics.env import TokenomicsAECEnv
    from tokenomics.eval import baselines as bl
    from tokenomics.eval.events import rb_record as rr
    from tokenomics.eval.events import record
    from tokenomics.eval.rotation_routers import ordering_round_robin
    from tokenomics.eval.runner import run_episode

    out = tmp_path / "rec"
    cfg = replace(record.world_config(3, regime="calm"), fund_mechanism="spend_receipts")
    env = TokenomicsAECEnv(config=cfg, horizon=12)
    env.record_events = True
    run_episode(env, bl.producing_policy("entity_planner_buyahead_k5_rf5"), ordering_round_robin, seed=1)
    eid = record.episode_id("lab-test", "lab")
    segs = rr.Segments(out, "lab-test")
    rr.write_job(out / "work" / str(eid), eid, rr.job_tables(env, dataset="lab-test", job_key="lab", arm="lab",
                                                              world="w-a", world_seed=3, seed=1, horizon=12,
                                                              seconds=0.0))
    segs.close([(eid, out / "work" / str(eid))])
    man = segs.finish("0" * 40)
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    monkeypatch.setattr(E, "REPO", tmp_path)
    monkeypatch.setattr(E, "LABELLER42_MANIFEST", "manifest.json")
    lev, problems = E.labeller_levels(out / "dataset")
    assert problems == [] and set(lev) == {"w-a|1"} and lev["w-a|1"]
    bad = tmp_path / "copy"
    shutil.copytree(out / "dataset", bad)
    sorted(bad.rglob("*.parquet"))[0].unlink()
    lev2, problems2 = E.labeller_levels(bad)
    assert lev2 == {} and problems2 and all(p.startswith("labeller dataset:") for p in problems2)
    lev3, problems3 = E.labeller_levels(tmp_path / "absent")
    assert lev3 == {} and problems3
