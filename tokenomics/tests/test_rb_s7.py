"""rebuild-learned-stack task 5.6 (rebuild ruling 88, 3c208570): `s7`'s units. At the start parameters `s7` equals
`s6` bit for bit (heads on recorded states, and a played episode); at the label parameters the level output equals
the arm's target and the expansion press the arm's 0.8 rule, on the arm's recorded states (representability)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tokenomics.eval import buffer_check as B  # noqa: E402
from tokenomics.train import rb_s7 as S  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
S6 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt"
HEAD = REPO / "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt"
STEEP = {"tog_g": 10.0, "tog_w": 1.0, "tog_b": -B.EXPAND_AT}  # slope 10 x TOG_SCALE at the line 0.8  # the press as a steep ramp at 0.8


def _pointer(p: Path) -> bool:
    return not p.is_file() or p.read_bytes()[:3] == b"ver"


@pytest.fixture(scope="module")
def arm_records() -> tuple[list, list]:
    """The arm `buf:peak` played 40 cycles on one calm `ws_heavy` world at 12, its training records captured."""
    if _pointer(S6) or _pointer(HEAD):
        pytest.skip("s6's checkpoints are LFS pointers here")
    from tokenomics.eval import gate_cli as g
    from tokenomics.eval import gate_rebuilt as grb

    pair = (str(S6), str(HEAD))
    g._init_worker(40, None, None, pair)
    orig = grb.play
    if not B._ORIGINAL_PLAY:
        B._ORIGINAL_PLAY.append(orig)
    grb.play = B.arm_play
    try:
        reg = B.registry()
        job = [j for j in B.read_plan(reg, 40, {"sizes": [12], "families": ["ws_heavy"], "regimes": ["calm"],
                                                "max_worlds": 1, "episodes_per_world": 1}) if not j["twin"]][0]
        row = g.run_job(job | {"records": True})
        assert "check" not in row
        recs = list(B.LAST_RECORDS)
    finally:
        grb.play = orig
    from tokenomics.train import rb_dagger_42d as R42
    from tokenomics.train import rb_dagger_level as L

    with R42.routed_need_heads():
        sp, _so = R42.load_level(str(S6))
    sp.eval()
    return recs, [f for f, _ in recs]  # records hold the view without its copies


def _s6() -> tuple:
    from tokenomics.train import rb_dagger_42d as R42

    with R42.routed_need_heads():
        sp, so = R42.load_level(str(S6))
    sp.eval()
    return sp, so


def test_the_start_equals_s6_bit_for_bit(arm_records: tuple) -> None:
    from tokenomics.train import rb_dagger_42d as R42

    _recs, fs = arm_records
    sp, _so = _s6()
    net = S.widen_s7(sp)
    net.eval()
    with torch.no_grad():
        g0, r0, _p, _m = R42.heads_batch(sp, fs)
        g1, r1, _p, _m = S.heads_batch(net, fs)
    assert torch.equal(g0, g1) and torch.equal(r0, r1)


def test_the_units_represent_the_arm(arm_records: tuple) -> None:
    """At g = 1, k = 2, c = 0 the level is the arm's T_i / m; with the steep press the expansion fires where the arm
    pressed (but within 0.005 of the line), and a state the press raises the arm did not press is one `s6` already
    fired (label 1)."""
    from tokenomics.train import rb_dagger_42d as R42

    recs, fs = arm_records
    sp, _so = _s6()
    net = S.widen_s7(sp)
    net.eval()
    S.set_units(net, S.LABEL | STEEP)
    with torch.no_grad():
        g0, _r0, _p, _m = R42.heads_batch(sp, fs)
        g1, r1, _p, m = S.heads_batch(net, fs)
        y = net.level_over_m(r1).numpy()
    lab = np.concatenate([yy["level"] for _, yy in recs])
    mask = np.concatenate([yy["mask"] for _, yy in recs]) > 0
    assert mask.all()  # every input row of a record is a decoded input row
    assert np.allclose(y[mask], lab[mask], rtol=1e-5, atol=1e-4)
    pressed = np.array([yy["pressed"] for _, yy in recs])
    assert pressed.sum() > 20
    p = torch.sigmoid(g1[:, S.EXPANSION]).numpy()
    near = np.array([abs(_load(f, yy) - B.EXPAND_AT) < 0.005 for f, yy in recs])
    assert (p[pressed & ~near] > 0.99).all()
    raised = ((g1[:, S.EXPANSION] - g0[:, S.EXPANSION]).abs() > 0).numpy()
    tog = np.array([yy["toggles"][S.EXPANSION] for _, yy in recs])
    assert (tog[raised & ~pressed] == 1).all()
    # the other two toggles never move
    assert torch.equal(g1[:, :S.EXPANSION], g0[:, :S.EXPANSION])


def _load(f: dict, y: dict) -> float:
    from tokenomics.train import rb_dagger_level_amend2 as A2

    gl = np.asarray(f["global"], np.float64)[0]
    lim = float(np.round(np.expm1(gl[A2.COL_LIMIT])))
    m = max(1.0, float(round(np.expm1(gl[9]))))
    return float((y["level"] * m).sum() / lim) if lim > 0 else 0.0


def test_an_s7_play_at_the_start_equals_s6s(tmp_path: Path) -> None:
    """`s7_play` with the start units plays `s6`'s episode: the row equal on every field."""
    if _pointer(S6) or _pointer(HEAD):
        pytest.skip("s6's checkpoints are LFS pointers here")
    from tokenomics.eval import gate_cli as g
    from tokenomics.eval import gate_rebuilt as grb

    sp, so = _s6()
    path = tmp_path / "s7_start.pt"
    S.save_s7(path, S.widen_s7(sp), so)
    reg = B.registry()
    job = [j for j in B.read_plan(reg, 12, {"sizes": [12], "families": ["sparse_wide"], "regimes": ["shocked"],
                                            "max_worlds": 1, "episodes_per_world": 1}) if not j["twin"]][0]
    orig = grb.play
    try:
        g._init_worker(12, None, None, (str(S6), str(HEAD)))
        grb.play = orig
        want = g.run_job(dict(job))
        g._init_worker(12, None, None, (str(path), str(HEAD)))
        grb.play = S.s7_play
        got = g.run_job(dict(job))
    finally:
        grb.play = orig
    assert "check" not in got and got == want


def test_the_training_draws_and_their_reservation() -> None:
    """3c208570 (question 5): 24 a cell at 12 and 8 at 42 from fresh streams; the pool reserved as `rb_s7_train` in
    the newest tier (later reads and gate draws exclude it), the round's own draws checked against every other source
    only, so the registration never excludes the stream from its own training."""
    from tokenomics.train import order_es_worlds as O
    from tokenomics.train import rb_s7_run as R
    from tokenomics.train import rb_s7_worlds as W

    ev = O.every_reserved_seeds()
    own = ev[W.SOURCE]
    assert own == W.reserved_seeds() and own <= O.training_reserved_union()
    others = R.others_reserved()
    assert not (own & others)
    for fam in W.FAMILIES:
        for size in W.SIZES:
            for regime in W.REGIMES:
                k = W.kept(fam, size, regime, others)
                assert len(k) == W.COUNTS[size] and not W.clashes(fam, size, regime, others)
                assert all(W.eligible(d) for d in k)
    ds = R.draws()
    assert len(ds) == 2 * 2 * (24 + 8) and len({d.world_id for d in ds}) == len(ds)
    e = R.entry(ds[0])
    assert e.warmup_cycles == 30 and e.fund_use == "asked" and e.partial_delivery == "by_part"


def test_the_fidelity_reading() -> None:
    arm = {"cells": {"guard_12_shocked": {"ratio": 1.0, "worst_fill": 0.99}, "gate_12_calm": {"ratio": 1.12,
                                                                                               "worst_fill": 1.0}}}
    good = {"failing_clauses": [], "cells": {"guard_12_shocked": {"ratio": 0.995, "worst_fill": 0.985},
                                             "gate_12_calm": {"ratio": 1.11, "worst_fill": 1.0}}}
    r = B.fidelity_reading(good, arm)
    assert r["leads_to"] == "refit_done" and r["fidelity_short"] == []
    short = good | {"failing_clauses": ["no_regression"], "cells": good["cells"] | {
        "guard_12_shocked": {"ratio": 0.97, "worst_fill": 0.96}}}
    r = B.fidelity_reading(short, arm)
    assert r["leads_to"] == "further_round" and r["fidelity_short"] == ["guard_12_shocked"]
    held = good | {"failing_clauses": ["no_regression"]}
    assert B.fidelity_reading(held, arm)["leads_to"] == "back_to_director"
