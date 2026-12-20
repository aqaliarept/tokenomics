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
STEEP = {"tog_g": 1.0e5, "tog_w": 1.0, "tog_b": -B.EXPAND_AT}  # 1e-6 above the line 0.8 lifts the logit by 100  # the press as a steep ramp at 0.8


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
    """At g = 1, k = 2, c = 0 the level is the arm's T_i / m (rtol 1e-5, atol 1e-4: float32 against the label); with
    the steep press the expansion fires wherever the arm pressed but within 1e-6 of the line (counted, at most 2), and
    a state the press raises the arm did not press is one `s6` already fired (label 1)."""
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
    near = np.array([abs(_load(f, yy) - B.EXPAND_AT) < 1e-6 for f, yy in recs])
    assert int((pressed & near).sum()) <= 2  # the exemption, counted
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
    """The review of 5.6: fidelity in the failing clause's own cell; one further round only (round 2 never asks
    for another); a cell undefined in either reading is a problem, never held."""
    arm = {"cells": {"guard_12_shocked": {"ratio": 1.0, "worst_fill": 0.99}, "gate_12_calm": {"ratio": 1.12,
                                                                                               "worst_fill": 1.0}}}
    good = {"failing_clauses": [], "cells": {"guard_12_shocked": {"ratio": 0.995, "worst_fill": 0.985},
                                             "gate_12_calm": {"ratio": 1.11, "worst_fill": 1.0}}}
    r = B.fidelity_reading(good, arm)
    assert r["leads_to"] == "refit_done" and r["fidelity_short"] == [] and r["fidelity_problems"] == []
    short = good | {"failing_clauses": ["no_regression"], "cells": good["cells"] | {
        "guard_12_shocked": {"ratio": 0.97, "worst_fill": 0.96}}}
    assert B.fidelity_reading(short, arm, ["guard_12_shocked"])["leads_to"] == "further_round"
    assert B.fidelity_reading(short, arm, ["gate_12_calm"])["leads_to"] == "back_to_director"  # not its own cell
    assert B.fidelity_reading(short, arm, ["guard_12_shocked"], s7_round=2)["leads_to"] == "back_to_director"
    held = good | {"failing_clauses": ["no_regression"]}
    assert B.fidelity_reading(held, arm, ["guard_12_shocked"])["leads_to"] == "back_to_director"
    missing = good | {"cells": {"gate_12_calm": good["cells"]["gate_12_calm"]}}
    assert B.fidelity_reading(missing, arm)["fidelity_problems"]


def test_the_press_gain_cannot_suppress_expansion(arm_records: tuple) -> None:
    """The review of 5.6 (blocking): the gains are held >= 0 and the press starts above the line (threshold 1), so a
    fit on states where a floor binds and the label is 0 leaves g at 0 (it never learns to suppress expansion), and a
    fit on the arm's states raises g and moves the threshold down toward 0.8."""
    recs, _fs = arm_records
    sp, so = _s6()
    zero = [r for r in recs if r[1]["binds"] and r[1]["toggles"][S.EXPANSION] == 0]
    assert len(zero) > 20
    net = S.widen_s7(sp)
    net.eval()
    so.eval()
    S.fit_units(net, so, {"producer": zero}, {"producer": zero}, steps=200, lr=0.05)
    u = net.units()
    assert u["tog_g"] == 0.0 and u["floor_g"] >= 0.0
    net = S.widen_s7(sp)
    net.eval()
    res = S.fit_units(net, so, {"producer": recs}, {"producer": recs}, steps=300, lr=0.05)
    u = res["units"]
    assert u["tog_g"] > 0.0 and u["floor_g"] > 0.0 and B.EXPAND_AT - 0.1 < u["threshold"] < 1.0


def test_the_cached_loss_equals_level_losses(arm_records: tuple) -> None:
    """The fit runs on `s6`'s outputs cached once (`rb_s7.cache` / `loss_cached`): at any unit values its loss equals
    `rb_dagger_level.level_losses` (gates + inputs) through the heads on the fit's branch."""
    from tokenomics.train import rb_dagger_level as L

    recs, _fs = arm_records
    sp, so = _s6()
    net = S.widen_s7(sp)
    net.eval()
    so.eval()
    c = S.cache(net, recs)
    for vals in (S.START, S.LABEL | {"tog_g": 3.0, "tog_w": 1.0, "tog_b": -0.8},
                 {"floor_g": 0.4, "floor_k": 1.7, "floor_c": 0.1, "tog_g": 0.5, "tog_w": 0.9, "tog_b": -0.7}):
        S.set_units(net, vals)
        net.fitting = True
        with S.s7_heads(), torch.no_grad():
            lo = L.level_losses(net, so, {"producer": recs})
        net.fitting = False
        with torch.no_grad():
            got = float(S.loss_cached(net, c))
        assert abs(got - float(lo["gates"] + lo["inputs"])) <= 1e-4 * max(1.0, abs(got))


def test_the_thin_cells_of_exp0193() -> None:
    """Rebuild ruling 89 (420ccf21): the break-even fidelity per cell from EXP-0193's own rows (read as `s7`, every
    ratio over the arm 1.000): `ws_heavy` 42 shocked first at 1.10 / 1.116 = 0.986, the shocked guards beside it."""
    import json

    rows_p = REPO / "experiments/EXP-0193-rb-buffer-read/artifacts/rows.jsonl"  # named whole: the suite stages it
    if any(not p.is_file() or p.read_bytes()[:3] == b"ver" for p in (B.EXP0193_READING, rows_p, B.EXP0190_EPISODES)):
        pytest.skip("EXP-0193's or EXP-0190's files are LFS pointers here")
    rows = [json.loads(x) for x in rows_p.read_text().splitlines()]
    rep = B.read_report(rows, (12, 42))
    arm = json.loads(B.EXP0193_READING.read_text())
    fid = B.fidelity_reading({"cells": B.read_cells(rep), "failing_clauses": []}, arm)
    thin = B.thin_cells(rep, arm, fid["fidelity"])
    assert thin[0] == {"cell": "gate_42_shocked", "margin": 1.1, "arm_ratio": 1.116, "break_even": 0.986,
                       "s7_over_arm": 1.0}
    assert {t["cell"] for t in thin[:3]} == {"gate_42_shocked", "guard_42_shocked", "guard_12_shocked"}
    assert fid["leads_to"] == "refit_done" and len(thin) == 8


def test_run_down_by_reference_on_exp0195() -> None:
    """Rebuild ruling 90 (2d28724e): the paired run-down guard per guard cell by which tied member sets the reference
    (reported, never deciding), on EXP-0195's rows; the harness's column equals the verdict's run-down ratio."""
    import json

    rows_p = REPO / "experiments/EXP-0195-rb-s7-read/artifacts/rows.jsonl"
    if not rows_p.is_file() or rows_p.read_bytes()[:3] == b"ver" or B.EXP0190_EPISODES.read_bytes()[:3] == b"ver":
        pytest.skip("EXP-0195's or EXP-0190's rows are LFS pointers here")
    r = B.run_down_by_reference([json.loads(x) for x in rows_p.read_text().splitlines()])
    want = {"guard_12_calm": (0.957, 0.984, 0.954, 0.925), "guard_12_shocked": (0.959, 0.986, 0.949, 0.884),
            "guard_42_calm": (0.971, 0.991, 0.956, 0.929), "guard_42_shocked": (0.950, 0.970, 0.944, 0.912)}
    for cell, vals in want.items():
        got = tuple(round(r[cell][k], 3) for k in ("harness", "least", "median", "most"))
        assert got == vals, (cell, got)
        assert r[cell]["least_tied"] == r[cell]["least"]  # ADR-0079's rule is the least tied capacity
        assert 0.0 < r[cell]["tied_share"] <= 1.0
    v = json.loads((rows_p.parent / "verdict.json").read_text())
    for c in v["guards"]:
        assert abs(r[f"guard_{c['size']}_{c['regime']}"]["harness"] - c["run_down_ratio"]) < 1e-6
