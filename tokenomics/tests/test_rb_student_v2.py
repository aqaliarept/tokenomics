"""DAgger's student, second form (rebuild ruling 60): the copies, the drift guard, and the start check as an equality:
before any fit the student reproduces the base stack's gates, routing and asks on round-0 records and decision by
decision in play (to the decode's rounding)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tokenomics.eval import rb_teacher_read as tr  # noqa: E402
from tokenomics.eval.rb_teacher_grid import _env_for  # noqa: E402
from tokenomics.eval.runner import run_episode  # noqa: E402
from tokenomics.env.producer_turns import default_fund_policy  # noqa: E402
from tokenomics.train import rb_dagger as dg  # noqa: E402
from tokenomics.train import rb_imitation as ri  # noqa: E402
from tokenomics.train import rb_student as st  # noqa: E402
from tokenomics.train import rb_student_v2 as v2  # noqa: E402


@pytest.fixture(scope="module")
def built() -> dict:
    """Round-0 records of both drivers on two training worlds (horizon 8), the v2 student from them."""
    combo = tr.combination()
    recs: dict[str, list] = {"producer": [], "orderer": []}
    for beta in (0.0, 1.0):
        for j in dg.train_jobs(0, beta, dg.TEACHER, combo, None, 2, 8):
            r = dg.record_job(j)
            recs["producer"] += r["producer"]
            recs["orderer"] += r["orderer"]
    pm, om = ri.load_models(str(dg.base_models_path()))
    sp, so, rec = v2.from_base(pm, om, [f for f, _ in recs["producer"]], [f for f, _ in recs["orderer"]])
    sp1, so1 = st.from_base(pm, om)
    return {"recs": recs, "sp": sp, "so": so, "rec": rec, "sp1": sp1, "so1": so1}


def test_the_drift_guard_holds() -> None:
    assert v2.copied_problems() == []


def test_copies_exist_and_the_old_normaliser_is_untouched(built: dict) -> None:
    sp, sp1 = built["sp"], built["sp1"]
    assert any(built["rec"]["producer"]["copies"].values())  # round-0 records widen some scales past 2x
    for k in sp1.norm.blocks:
        n = getattr(sp1.norm, f"c_{k}").shape[0]
        assert torch.equal(getattr(sp.norm, f"c_{k}")[:n], getattr(sp1.norm, f"c_{k}"))
        assert torch.equal(getattr(sp.norm, f"s_{k}")[:n], getattr(sp1.norm, f"s_{k}"))
        cols = sp.copies.get(k, [])
        assert sp.enc[k][0].weight.shape[1] == n + len(cols)
        if cols:
            assert torch.all(sp.enc[k][0].weight[:, n:] == 0)  # copies enter at zero weight


def test_before_any_fit_the_student_equals_the_base_stack_on_round0_records(built: dict) -> None:
    sp, so, sp1, so1 = built["sp"], built["so"], built["sp1"], built["so1"]
    fs = [f for f, _ in built["recs"]["producer"]][:400]
    with torch.no_grad():
        g2, u2 = v2.student_heads_batch(sp, fs)
        h, pooled, seg, _ = st.student_trunk_batch(sp1, fs)
        g1 = sp1.gates(pooled)
        frac = torch.sigmoid(sp1.replenish(torch.cat([h["input"], pooled[seg["input"]]], 1))).squeeze(-1)
    assert torch.allclose(g2, g1, atol=1e-5)
    assert torch.allclose(u2, torch.log1p(frac), atol=1e-6)
    ords = [f for f, _ in built["recs"]["orderer"]][:200]
    with torch.no_grad():
        for f in ords:
            a = so(v2.with_copies(f, so.copies))
            b = so1(f)
            for x, y in zip(a, b):
                assert torch.allclose(x, y, atol=1e-5)


def test_before_any_fit_the_student_plays_as_the_base_stack(built: dict) -> None:
    """Decision by decision on the base stack's own play: the same producing and ordering actions (asks to the
    decode's rounding), so the same episode."""
    bp, bo, ba = dg.base_stack()
    vp, vo, _ = v2.policies(built["sp"], built["so"])
    j = [x for x in dg.monitor_jobs(None, None, 8) if int(x["size"]) == 12 and x["part"] == "V"][0]
    diffs: list[float] = []
    n = {"p": 0, "o": 0}

    def p(env: Any, agent: str) -> Any:
        a, b = bp(env, agent), vp(env, agent)
        diffs.append(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))))
        n["p"] += 1
        return a

    def o(env: Any, agent: str) -> Any:
        a, b = bo(env, agent), vo(env, agent)
        assert np.allclose(a, b, atol=1e-4)
        n["o"] += 1
        return a

    run_episode(_env_for(j), p, o, seed=int(j["episode"]), action_seed=None, fund_policy=default_fund_policy,
                accept_policy=ba)
    assert n["p"] > 50 and n["o"] > 20
    assert max(diffs) < 1e-3, max(diffs)


def test_save_and_load_round_trip(built: dict, tmp_path: Path) -> None:
    p = tmp_path / "v2.pt"
    v2.save(p, built["sp"], built["so"])
    sp, so = v2.load(p)
    fs = [f for f, _ in built["recs"]["producer"]][:50]
    with torch.no_grad():
        a, b = v2.student_heads_batch(sp, fs), v2.student_heads_batch(built["sp"], fs)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and sp.copies == built["sp"].copies
