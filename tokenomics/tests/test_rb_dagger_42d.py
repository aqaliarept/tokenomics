"""EXP-0179 (`train/rb_dagger_42d.py`, rebuild ruling 81): the rule's value from a record's own columns, the final
tier from the records, the relabel (single-input fact enforced), the widened level head equal to `s5` at the start,
and the plan."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("torch")

from tokenomics.train import rb_dagger_42d as X  # noqa: E402


def _rec(pid: str, depth: float, routed: float, units: float, count: float = 1.0, elig: float = 1.0,
         maxr: float = 4.0) -> tuple[dict, dict]:
    P = np.zeros((1, 37), np.float32)
    P[0, X.COL_ELIG] = elig
    P[0, X.COL_DEPTH] = math.log1p(depth)
    P[0, X.COL_COUNT] = math.log1p(count)
    P[0, X.COL_UNITS] = math.log1p(units)
    P[0, X.COL_ROUTED] = math.log1p(routed)
    G = np.zeros((1, 18), np.float32)
    G[0, X.L.COL_MAXR] = math.log1p(maxr)
    f = {"product": P, "input": np.zeros((1, 43), np.float32), "global": G,
         "prod_in_ix": np.asarray([[0, 0]], np.int64), "prod_in": [(0, 0)]}
    y = {"toggles": np.zeros(3, np.float32), "level": np.asarray([0.5], np.float32),
         "mask": np.asarray([1.0], np.float32), "pid": pid, "cycle": 1}
    return f, y


def test_the_rule_from_a_records_columns() -> None:
    f, _y = _rec("p1", 3, routed=2.0, units=3.0)
    assert X.routed_need(f) == pytest.approx([6.0], rel=1e-5)
    live = {k: v for k, v in f.items() if k != "prod_in_ix"}  # a live view holds the edge list only
    assert X.routed_need(live) == pytest.approx([6.0], rel=1e-5)


def test_the_final_tier_and_the_relabel() -> None:
    recs = [_rec("p_fin", 3, 2.0, 3.0), _rec("p_mid", 2, 5.0, 1.0)]
    fin = X.final_pids(recs)
    assert fin == {"p_fin"}
    out, st = X.relabel(recs, fin)
    assert out[0][1]["level"] == pytest.approx([3 * 6.0 / 4.0], rel=1e-5)  # 3 x need / m
    assert out[1][1]["level"] == pytest.approx([0.5])  # the intermediate tier unchanged
    assert st["final_records"] == 1 and st["label_rows"] == 1
    with pytest.raises(ValueError, match="more than one input"):
        X.relabel([_rec("p_fin", 3, 2.0, 3.0, count=2.0)], {"p_fin"})


def test_the_widened_head_starts_equal_to_s5() -> None:
    p = X.REPO / X.S5
    if not p.exists() or p.stat().st_size < 10_000:
        pytest.fail(f"{p} is not present (git lfs content)")
    from tokenomics.train import rb_dagger_level as L
    from tokenomics.train import rb_dagger_level_amend2 as A2
    from tokenomics.train import rb_student_v2 as v2

    job = L.v12_jobs(1, 3)[0]
    with A2.own_state_heads():
        env = L.env_for(job)
        env.reset(seed=int(job["episode"]))
        sp, _so = A2.load_level(str(p))
        fs = [L._strip_copies(v2.producer_features(env, pid, env.system.producer_entity_view(pid), sp), sp.copies)
              for pid in list(env.system.producing_agents)]
        net = X.widen_level(sp)
        assert X.start_check(sp, net, fs)["equal"]


def test_the_plan_and_size() -> None:
    assert len(X.follow12_jobs()) == 29
    p = X.size_plan()
    assert p["guard_vcpu_h"] == pytest.approx(1.5 * p["estimate_vcpu_h"], abs=2e-3)


def test_the_record_rule_equals_the_hook_on_a_real_play() -> None:
    """The review's item 1: on a 12-producer world stepped a few cycles (the routed EMAs nonzero), 3 x the record
    form's need on each final producer's stripped live features equals the play hook's need (rel 1e-5), and the level
    head's own-state input is nonzero somewhere."""
    p = X.REPO / X.S5
    if not p.exists() or p.stat().st_size < 10_000:
        pytest.fail(f"{p} is not present (git lfs content)")
    from tokenomics.env.producer_turns import default_accept_policy, default_fund_policy
    from tokenomics.eval import baselines as bl
    from tokenomics.eval import rb_level_arms42 as M
    from tokenomics.eval.rotation_routers import ordering_round_robin
    from tokenomics.eval.runner import run_episode
    from tokenomics.train import rb_dagger_level as L
    from tokenomics.train import rb_dagger_level_amend2 as A2
    from tokenomics.train import rb_student_v2 as v2

    job = L.v12_jobs(1, 5)[0]
    with A2.own_state_heads():
        env = L.env_for(job)
        run_episode(env, bl.producing_policy("entity_planner_buyahead_k5_rf5"), ordering_round_robin,
                    seed=int(job["episode"]), fund_policy=default_fund_policy, accept_policy=default_accept_policy)
        sp, _so = A2.load_level(str(p))
        finals = M._finals(env, {})
        checked, fs = 0, []
        for pid in env.system.producing_agents:
            view = env.system.producer_entity_view(pid)
            f = L._strip_copies(v2.producer_features(env, pid, view, sp), sp.copies)
            fs.append(f)
            if str(pid) not in finals:
                continue
            hook = M.routed_need(view)
            rec = X.routed_need(f)
            want = np.asarray([hook.get(int(g), 0.0) for g in f["inputs"]])
            if want.sum() > 0:
                assert 3 * rec == pytest.approx(3 * want, rel=1e-5)
                checked += 1
        assert checked > 0
        m = np.concatenate([np.full(len(L.position_and_m(f)[0]), L.position_and_m(f)[1]) for f in fs])
        assert float(X.need_input(fs, m).abs().sum()) > 0
        net = X.widen_level(sp)
        assert X.start_check(sp, net, fs)["equal"]  # with a nonzero routed-need input


def test_a_world_outside_the_list_and_a_tier_mismatch_refuse(tmp_path: pytest.TempPathFactory) -> None:
    from pathlib import Path

    from tokenomics.train import rb_dagger as dg

    rec = Path(str(tmp_path)) / "r.pkl.gz"
    dg.save_records(rec, {"producer": [_rec("p_fin", 3, 2.0, 3.0), _rec("p_mid", 2, 5.0, 1.0)], "orderer": []})
    q = Path(str(tmp_path)) / "out" / "r.pkl.gz"
    with pytest.raises(ValueError, match="outside the training list"):
        X.relabel_one(("w", str(rec), str(q), None))
    with pytest.raises(ValueError, match="is not producer_roles"):
        X.relabel_one(("w", str(rec), str(q), ["p_fin", "p_other"]))
    st = X.relabel_one(("w", str(rec), str(q), ["p_fin"]))
    assert X._kept(q) and st["copy_sha256"]
    q.write_bytes(b"tampered")
    assert not X._kept(q)  # a copy that does not match its stats is redone
