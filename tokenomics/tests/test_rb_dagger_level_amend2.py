"""EXP-0169's amendment 2 (`train/rb_dagger_level_amend2.py`, rebuild ruling 69): the two own-state inputs from the
recorded columns and the student's own level head, the toggles' head widened at zero weight (equal decisions on
records and in play), the own-state net's save and load, the gradient reaching the new columns, the gate's rule, the
reading's two views and the size."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")

from tokenomics.train import rb_dagger_level as L  # noqa: E402
from tokenomics.train import rb_dagger_level_amend as A  # noqa: E402
from tokenomics.train import rb_dagger_level_amend2 as A2  # noqa: E402

HORIZON = 6


def _first() -> str:
    p = A.REPO / A.KEPT / "models" / "s0A.pt"
    if not p.exists() or p.stat().st_size < 10_000:  # a missing input fails: a skip must not count as green
        pytest.fail(f"EXP-0169's kept model {p} is not present (git lfs content)")
    return str(p)


@pytest.fixture(scope="module")
def played() -> dict:
    """A horizon-6 gate episode of the first student: the student-format views of every producing decision."""
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval import rb_teacher_read as tr
    from tokenomics.eval.runner import run_episode
    from tokenomics.train import rb_student as st

    first = _first()
    job = [j for j in L.gate_jobs(tr.combination(), HORIZON) if j["world"].endswith("calm-007")][0]
    sp, so = L.load_level(first)
    prod, order, accept = A.decode_policies(A.ToggleDecode(A2.DECODE))(sp, so)
    fs: list = []
    views: list = []

    def p(e: Any, agent: str) -> Any:
        pid = e._role[agent][1]
        fs.append(st.producer_features(e, pid, e.system.producer_entity_view(pid)))
        views.append(e.system.producing_agents[pid].view())
        return prod(e, agent)

    env = L.env_for(job)
    run_episode(env, p, order, seed=int(job["episode"]), action_seed=None, fund_policy=default_fund_policy,
                accept_policy=accept)
    return {"first": first, "job": job, "fs": fs, "views": views, "sp": sp, "so": so}


def test_the_own_state_inputs_from_the_recorded_columns(played: dict) -> None:
    import torch

    sp, fs, views = played["sp"], played["fs"], played["views"]
    net = A2.widen_gates(sp)
    with torch.no_grad():
        _g, raw, p, m = A2.heads_batch(net, fs)
    lev = net.level_over_m(raw).double().numpy() * m
    ask = np.minimum(np.maximum(lev - p, 0.0), L.ACT_TOP * m)
    i = 0
    seen = 0
    for f, v in zip(fs, views):
        k = len(f["inputs"])
        s = float(ask[i:i + k].sum())
        i += k
        own = A2.own_state([f], torch.tensor(ask[i - k:i]), torch.zeros(k, dtype=torch.long), 1)[0].double().numpy()
        if v.inventory_limit <= 0:
            assert k == 0 and own.tolist() == [0.0, 0.0]
            continue
        mr = max(1, int(round(np.expm1(float(np.asarray(f["global"])[0, L.COL_MAXR])))))
        held = sum(v.inventory.values())
        inb = sum(v.outstanding_inbound.values())
        want_m = max(-A2.MARGIN_CLIP, min(A2.MARGIN_CLIP, (max(0, v.headroom) - s) / mr)) / A2.MARGIN_CLIP
        want_f = max(0.0, min(A2.FILL_CLIP, (held + inb + s) / v.inventory_limit)) / A2.FILL_CLIP
        assert own[0] == pytest.approx(want_m, abs=1e-5) and own[1] == pytest.approx(want_f, abs=1e-6)
        assert -1.0 <= own[0] <= 1.0 and 0.0 <= own[1] <= 1.0
        seen += 1
    assert seen > 10


def test_the_widened_head_starts_equal(played: dict) -> None:
    """On the episode's views: the widened net's logits and level equal the first student's (start check); in play
    under `acc:exp` the decoded actions equal decision by decision."""
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval.runner import run_episode

    sp, so = played["sp"], played["so"]
    net = A2.widen_gates(sp)
    chk = A2.start_check(sp, net, {"producer": [(f, None) for f in played["fs"]]})
    assert chk["equal"] and chk["gates_max_diff"] == 0.0
    ref = A.decode_policies(A.ToggleDecode(A2.DECODE))(sp, so)
    n = [0, 0]
    with A2.own_state_heads():
        wid = A.decode_policies(A.ToggleDecode(A2.DECODE))(net, so)

        def p(e: Any, agent: str) -> Any:
            a, b = np.asarray(ref[0](e, agent)), np.asarray(wid[0](e, agent))
            n[0] += 1
            n[1] += int(np.array_equal(a, b))
            return a

        env = L.env_for(played["job"])
        run_episode(env, p, ref[1], seed=int(played["job"]["episode"]), action_seed=None,
                    fund_policy=default_fund_policy, accept_policy=ref[2])
    assert n[0] >= 50 and n[1] == n[0]


def test_save_load_and_the_gradient(played: dict, tmp_path: Path) -> None:
    import torch

    net = A2.widen_gates(played["sp"])
    path = tmp_path / "os.pt"
    A2.save_level(path, net, played["so"])
    sp2, _so2 = A2.load_level(str(path))
    assert getattr(sp2, "own_state", False) and sp2.gates_own.weight.shape == (3, 2)
    with torch.no_grad():
        g1, _r1, _p, _m = A2.heads_batch(net, played["fs"][:40])
        g2, _r2, _p, _m = A2.heads_batch(sp2, played["fs"][:40])
    assert torch.equal(g1, g2)
    plain, _ = A2.load_level(played["first"])  # a file without the flag loads as before
    assert not getattr(plain, "own_state", False)
    g, _raw, _p, _m = A2.heads_batch(net, played["fs"][:40])
    g.sum().backward()
    assert float(net.gates_own.weight.grad.abs().sum()) > 0  # the new inputs reach the fit


def _row(units: float) -> dict:
    return {"units": units, "dead": False}


def test_the_gate_rule() -> None:
    base = {f"w{i}|1": _row(5000.0) for i in range(4)}
    g = A2.gate_reading({k: _row(4600.0) for k in base}, base)
    assert g["continue"] and g["units"] == 18400.0 and not g["line_0_97_reported"]
    assert not A2.gate_reading({k: _row(4568.0) for k in base}, base)["continue"]  # 18,272 <= 18,275
    assert not A2.gate_reading({"w0|1": _row(20000.0)}, base)["continue"]  # four worlds needed


def test_gate_sum_is_the_pinned_rows() -> None:
    assert A2.GATE_SUM == 18275.0 == A2.gate_sum()


def test_the_size() -> None:
    p = A2.size_plan("ccx23", billed=43.758)
    assert p["run"] and p["guard_vcpu_h"] <= p["room_vcpu_h"] + A2.RESERVE_COVER
    assert not A2.size_plan("ccx23", billed=51.0)["run"]


def test_the_v_reading_has_both_views() -> None:
    from tokenomics.train import rb_dagger as dg

    assert callable(dg.round_reading) and callable(dg.final_reading)
    assert "without_gate_worlds" in A2.v_reading.__code__.co_consts
