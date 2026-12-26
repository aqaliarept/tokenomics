"""add-champion-iteration-2 2.1 (D3): search space v1 on `s7`: 26 numbers; θ = 0 is `s7` bit for bit (nothing patched,
and the tiered path at zero offsets plays `s7`'s row exactly); the paired objective and its penalties; stage 0's split,
batches, statistic and step; a real run refused with a filter; a horizon-12 dry run valid with recompute MATCH."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tokenomics.train import champion2_search as C

pytest.importorskip("torch")


def _pointer(p: Path) -> bool:
    return not p.is_file() or p.read_bytes()[:3] == b"ver"


def test_the_search_space() -> None:
    assert len(C.PARAMS) == 26 and len(set(C.PARAMS)) == 26
    from collections import Counter

    assert Counter(C.GROUP.values()) == {"A": 6, "B": 3, "C": 4, "D": 9, "E": 4}
    assert all(p.rsplit("_", 1)[1] in C.COMPOSITE for p in C.PARAMS if C.GROUP[p] in "ACE")


def test_theta_zero_patches_nothing() -> None:
    from tokenomics.train import rb_accept_head as H
    from tokenomics.train import rb_s7 as S7
    from tokenomics.train import rb_student_v2 as v2

    before = (S7.heads_batch, v2.producer_features, H.StudentAccept)
    with C.applied({p: 0.0 for p in C.PARAMS}):
        assert (S7.heads_batch, v2.producer_features, H.StudentAccept) == before
    with C.applied({"tog_b": 0.5}):
        assert S7.heads_batch is not before[0]
    assert (S7.heads_batch, v2.producer_features, H.StudentAccept) == before


def test_the_tiered_transform_at_zero_equals_s7() -> None:
    import torch

    from tokenomics.eval.champion2_map import S7_PT
    from tokenomics.train import rb_dagger_42d as R42
    from tokenomics.train import rb_dagger_level as L
    from tokenomics.train import rb_s7 as S7

    if _pointer(S7_PT) or not C.RECORDS.is_dir() or _pointer(C.EXP0194_ROWS):
        pytest.skip("s7.pt, EXP-0194's records or rows are not here")
    fs = C.calibration_states(1)[0][0][:200]
    with S7.s7_heads(), L._Patched(), torch.no_grad():
        net, _ = S7.load_s7(str(S7_PT))
        net.eval()
        g0, r0, _p, _m = S7.heads_batch(net, fs)
        gates, raw, p, m = R42.heads_batch(net, fs)
        g1, r1 = C.transform(net, fs, gates, raw, p, m, {q: 0.0 for q in C.PARAMS})
        assert torch.equal(g0, g1) and torch.equal(r0, r1)
        g2, r2 = C.transform(net, fs, gates, raw, p, m, {"lev_s_final": 0.5, "gate_restore_mid": 1.0})
        assert not torch.equal(r0, r2) or not torch.equal(g0, g2)


def test_the_objective() -> None:
    base = {"fill": 0.9, "dead": False, "working_end": 1000, "worst": 0.8}
    assert C.j_world({"fill": 0.95, "dead": False, "working_end": 1000, "worst": 0.8}, base)["J"] == pytest.approx(0.05)
    j = C.j_world({"fill": 0.95, "dead": True, "working_end": 900, "worst": 0.7}, base)
    assert j["death"] == 1.0 and j["working"] == pytest.approx(0.08) and j["worst"] == pytest.approx(0.09)
    assert C.j_world({"fill": 0.5, "dead": True, "working_end": 1000, "worst": 0.8}, base | {"dead": True})["death"] == 0.0


def test_the_split_and_the_batches() -> None:
    draws = C.worlds()
    assert len(draws) == 128
    sp = C.split(draws)
    assert [len(sp[h]) for h in "ABH"] == [32, 32, 64] and not set(sp["A"]) & set(sp["B"])
    by = {d.world_id: d for d in draws}
    for h in "AB":
        b = C.batch(draws, sp[h])
        assert len(b) == 16 and sum(by[w].size == 42 for w in b) == 4 and set(b) <= set(sp[h])


def test_the_statistic_and_the_step() -> None:
    eps = C.epsilons(24)
    assert eps.shape == (24, 26) and np.array_equal(eps, C.epsilons(24))
    rng = np.random.default_rng(0)
    signal = rng.standard_normal(24)
    tags = {}
    worlds = {"A": ["a"], "B": ["b"]}
    base = {w: {"summary": {"fill": 0.5, "dead": False, "working_end": 1, "worst": None}} for w in "ab"}
    for p in range(24):
        for h, w in (("A", "a"), ("B", "b")):
            tags[(w, f"p{p}+")] = {"summary": {"fill": 0.5 + 0.01 * signal[p], "dead": False, "working_end": 1,
                                               "worst": None}}
            tags[(w, f"p{p}-")] = {"summary": {"fill": 0.5 - 0.01 * signal[p], "dead": False, "working_end": 1,
                                               "worst": None}}
    sig = C.signal_reading(tags, base, worlds, eps)
    assert sig["corr"] == pytest.approx(1.0) and sig["corr_holds"] and sig["corr"] > sig["null_q95"]
    assert abs(np.linalg.norm(sig["direction"]) - 1.0) < 1e-9
    th = C.step_theta({p: 1.0 for p in C.PARAMS}, sig["direction"], 1.0)
    assert np.linalg.norm(list(th.values())) == pytest.approx(np.sqrt(26))


def test_a_real_run_refuses_a_filter(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="need --dry-run"):
        C.run(tmp_path / "x", workers=1, type_="ccx33", source_commit="a" * 40, dataset="d", filters={"held": 1},
              log=lambda s: None)
    assert not (tmp_path / "x").exists()


def test_the_tiered_path_at_zero_plays_s7(tmp_path: Path) -> None:
    from tokenomics.eval.champion2_map import HEAD, S6, S7_PT

    if _pointer(S7_PT) or _pointer(S6) or _pointer(HEAD):
        pytest.skip("checkpoints are LFS pointers here")
    d = C.worlds({"sizes": [12], "families": ["sparse_wide"], "regimes": ["calm"], "per_cell": 1})[0]
    C._init(12, (str(S6), str(HEAD)))
    j = C.job_of(d, {}, "base", False, 12, warmup=4)
    plain = C.play((j, str(tmp_path), "t"))
    with C.applied({}, force=True):  # the tiered heads, the tier features, the shifted accept head at zero offsets
        from tokenomics.eval import gate_cli as g

        gj = {k: v for k, v in j.items() if k not in ("theta", "tag", "record", "collect")}
        row = g.run_job(gj)
    forced = {k: v for k, v in row.items() if not k.startswith("__")}
    assert C.summary(forced) == plain["summary"]
    import hashlib

    assert hashlib.sha256(json.dumps(forced, sort_keys=True, default=str).encode()).hexdigest() == plain["row_sha256"]


def test_the_base_path_collecting_plays_s7(tmp_path: Path) -> None:
    from tokenomics.eval.champion2_map import HEAD, S6, S7_PT

    if _pointer(S7_PT) or _pointer(S6) or _pointer(HEAD):
        pytest.skip("checkpoints are LFS pointers here")
    d = C.worlds({"sizes": [12], "families": ["sparse_wide"], "regimes": ["calm"], "per_cell": 1})[0]
    C._init(12, (str(S6), str(HEAD)))
    plain = C.play((C.job_of(d, {}, "base", False, 12, warmup=4), str(tmp_path), "t"))
    collecting = C.play((C.job_of(d, {}, "base", False, 12, collect=True, warmup=4), str(tmp_path), "t"))
    assert collecting["row_sha256"] == plain["row_sha256"] and (tmp_path / "live").is_dir()


def test_the_step_is_normalised_over_the_kept_parameters() -> None:
    sigma = {p: (0.0 if i < 6 else 1.0) for i, p in enumerate(C.PARAMS)}
    u = np.zeros(len(C.PARAMS))
    u[10] = 1.0
    th = C.step_theta(sigma, u, 1.0)
    assert th[C.PARAMS[10]] == pytest.approx(np.sqrt(20)) and C.PARAMS[0] not in th


def test_a_dry_run_is_valid_and_recomputes(tmp_path: Path) -> None:
    from tokenomics.eval.champion2_map import HEAD, S6, S7_PT

    if _pointer(S7_PT) or _pointer(S6) or _pointer(HEAD) or not C.RECORDS.is_dir():
        pytest.skip("checkpoints or EXP-0194's records are not here")
    out = tmp_path / "sig"
    code = C.run(out, workers=1, type_="ccx33", source_commit="", dataset="c2sig-test", dry_run=True, horizon=12,
                 filters={"sizes": [12], "families": ["ws_heavy"], "regimes": ["calm"], "per_cell": 4, "held": 1},
                 pairs=2, cal_files=1, cal_iters=2, warmup=4, log=lambda s: None)
    assert code == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["status"] == "valid" and doc["reading"] in ("signal", "direction_only", "no_signal")
    assert len(doc["signal"]["d"]["A"]) == 2 and set(doc["sigma"]) == set(C.PARAMS)
    assert C.recompute(out) == []
    steps = json.loads((out / "steps.json").read_text())
    steps["sigma"][C.PARAMS[0]] += 1.0
    (out / "steps.json").write_text(json.dumps(steps))
    assert C.recompute(out, calibrate_again=False)  # the step θs no longer follow σ