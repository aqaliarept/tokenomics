"""DAgger's student (rebuild ruling 52): v6 + shares, the C2 normaliser and its fold, the C3 log-scale head."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tokenomics.env.spaces import ACTION_LOGIT_BOUND as B  # noqa: E402
from tokenomics.env.spaces import REPLENISH_SCALE_MAX  # noqa: E402
from tokenomics.train import rb_dagger as dg  # noqa: E402
from tokenomics.train import rb_student as st  # noqa: E402

ATT4 = dg.REPO / "experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-4/teacher"
COMBO = "forecast|mean|5|0.5"


def _have(p) -> bool:  # type: ignore[no-untyped-def]
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


def _states(cycles: int = 6, world: str = "rb-t-ws_loaded-12-calm-021") -> list[tuple]:
    """(env snapshot features) at the producer and orderer turns of a short teacher play: (kind, base f, student f)."""
    pytest.importorskip("scipy")
    if not _have(ATT4 / "grid" / "choice.json") or not _have(dg.REPO / dg.BASE_MODELS):
        pytest.skip("EXP-0159 attempt 4's grid or EXP-0158's models are not present (git lfs pull)")
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval import rb_teacher_grid as gr
    from tokenomics.eval.runner import run_episode
    from tokenomics.train import rb_imitation as ri

    e = next(e for e in gr.t_worlds(12, None) + gr.extension_worlds(ATT4) if e.id == world)
    job = gr._job(e, cycles, COMBO, COMBO, gr.grid_bound(ATT4))
    env = gr._env_for(job)
    t = dg.make_teacher("present", COMBO)
    out: list[tuple] = []

    def p(en, agent):  # type: ignore[no-untyped-def]
        pid = en._role[agent][1]
        view = en.system.producer_entity_view(pid)
        out.append(("producer", ri._features(en, pid, view), st.producer_features(en, pid, view), pid, en))
        a = t.producing(en, agent)
        out[-1] = out[-1] + (a,)
        return a

    def o(en, agent):  # type: ignore[no-untyped-def]
        s1, f1 = ri._orderer_features(en, agent)
        s2, f2 = st.orderer_features(en, agent)
        if f1 is not None:
            out.append(("orderer", f1, f2))
        return t.ordering(en, agent)

    run_episode(env, p, o, seed=int(job["episode"]), action_seed=None, fund_policy=default_fund_policy,
                accept_policy=t.accept)
    return out


def test_the_student_carried_over_is_the_base_stack_on_the_new_features() -> None:
    """`from_base`: gates and orderer logits on v6 + shares equal the base stack's on v5 (new columns at zero
    weight, normaliser at (0, 1)); the replenish head is the new one."""
    states = _states()
    from tokenomics.train import rb_imitation as ri

    pm, om = ri.load_models(str(dg.base_models_path()))
    sp, so = st.from_base(pm, om)
    pm.eval(), om.eval(), sp.eval(), so.eval()
    n_p = n_o = 0
    with torch.no_grad():
        for s in states:
            if s[0] == "producer":
                g_old, _ = pm(s[1])
                g_new, u = sp.student_heads(s[2])
                assert torch.allclose(g_old, g_new, atol=1e-5)
                assert u.shape[0] == s[2]["input"].shape[0]
                n_p += 1
            else:
                for a, b in zip(om(s[1]), so(s[2])):
                    assert torch.allclose(a, b, atol=1e-5)
                n_o += 1
    assert n_p and n_o
    prod0 = next(x for x in states if x[0] == "producer")
    assert prod0[2]["product"].shape[1] == st.S_DIMS["product"]


def test_the_shares_are_counts_over_the_producers() -> None:
    states = [s for s in _states(cycles=2) if s[0] == "producer"]
    f = states[0][2]
    n = states[0][4].spec_.num_producers
    for k, (_name, col) in st.SHARE_COLS.items():
        if f[k].shape[0]:
            assert np.allclose(f[k][:, -1], np.expm1(f[k][:, col]) / n, atol=1e-5)


def test_robust_scale() -> None:
    x = np.zeros((1000, 3))
    x[:20, 1] = 7.0  # zero-inflated: 2% at 7, IQR 0
    x[:, 2] = np.arange(1000)
    c, s = st.robust_scale(x)
    assert s[0] == 1.0  # constant column
    assert s[1] == pytest.approx(7.0 / 5.0)  # (p99 - median) / 5: the nonzero rows sit at the clip's edge, not past it
    assert s[2] == pytest.approx(np.quantile(x[:, 2], 0.75) - np.quantile(x[:, 2], 0.25))
    z = (x - c) / s
    assert (np.abs(z) > 5.0 + 1e-9).mean(0).max() <= 0.02


def test_the_fold_keeps_the_outputs_where_neither_clip_binds() -> None:
    """C2 point 3: after `refit` (new median / scale, first layers folded), every encoder's first layer gives the same
    pre-activations as before on rows inside both the old and the new clip."""
    states = _states()
    from tokenomics.train import rb_imitation as ri

    pm, om = ri.load_models(str(dg.base_models_path()))
    sp, so = st.from_base(pm, om)
    feats = [s[2] for s in states if s[0] == "producer"]
    before = {}
    with torch.no_grad():
        for k in sp.norm.blocks:
            x = np.concatenate([f[k] for f in feats if f[k].shape[0]] or [np.zeros((0, st.S_DIMS[k]), np.float32)])
            if not x.shape[0]:
                continue
            z_old = (torch.from_numpy(sp.norm.transform(k, x)) - getattr(sp.norm, f"c_{k}")) / getattr(sp.norm, f"s_{k}")
            before[k] = (x, z_old, sp.enc[k][0](sp.norm(k, x)))
        rec = st.refit(sp, feats, max_ratio=None)  # every column folded: exact where neither clip binds
        assert rec
        checked = 0
        for k, (x, z_old, y_old) in before.items():
            z_new = (torch.from_numpy(sp.norm.transform(k, x)) - getattr(sp.norm, f"c_{k}")) / getattr(sp.norm, f"s_{k}")
            inside = ((z_old.abs() < sp.norm.clip) & (z_new.abs() < sp.norm.clip)).all(1)
            y_new = sp.enc[k][0](sp.norm(k, x))
            assert torch.allclose(y_old[inside], y_new[inside], atol=1e-4, rtol=1e-4)
            checked += int(inside.sum())
        assert checked > 0


def test_a_teacher_label_decoded_reproduces_its_ask() -> None:
    """C3's exactness: the teacher's raw ask -> u = log1p(raw / B) -> decode_u -> the env's quantity rule
    (`env/decode.decode_producing`: round(min(raw, edge) / B x max_replenish)) gives the teacher's own quantity."""
    from tokenomics.env.decode import replenish_edge

    states = [s for s in _states() if s[0] == "producer"]
    n = 0
    for _k, _fv5, f, pid, env, act in states:
        lab = st.replenish_label(env, pid, act, f["inputs"])
        sp_, max_r, edge = env.spec_, env.spec_.max_replenish[pid], replenish_edge(env.spec_)
        for gp, u, m in zip(f["inputs"], lab["replenish_u"], lab["mask"]):
            if not m:
                continue
            raw = float(act[sp_.input_index[gp]])
            want = 0 if raw <= 0 else int(round(min(raw, edge) / B * max_r))
            got_raw = st.decode_u(float(u))
            got = 0 if got_raw <= 0 else int(round(min(got_raw, edge) / B * max_r))
            assert got == want
            n += 1
    assert n > 0


def test_the_edge_watch_and_the_decode_bounds() -> None:
    e = st.EdgeCount()
    e.add(np.asarray([0.0, 1.0, st.U_MAX, st.U_MAX + 3]))
    assert (e.n, e.edge) == (4, 2)
    assert st.decode_u(-1.0) == 0.0 and st.decode_u(99.0) == REPLENISH_SCALE_MAX * B
    assert st.decode_u(math.log1p(2.5)) == pytest.approx(2.5 * B)


def test_equal_weight() -> None:
    a, b = [{"i": i} for i in range(10)], [{"j": j} for j in range(4)]
    out = st.equal_weight(a, b)
    assert len(out) == 8 and sum("i" in x for x in out) == 4


def test_the_capped_fold_restarts_the_columns_whose_scale_exploded_and_keeps_the_trunk_sane() -> None:
    """Ruling 52 point 3 as built: a column whose scale grew more than `FOLD_MAX_RATIO`-fold restarts at zero weight
    (its mean clamped old contribution in the bias); the others fold exactly. The uncapped fold on the same records
    blows the trunk's hidden states up by orders of magnitude (old scales near 0); the capped fold keeps them at the
    base stack's scale."""
    states = _states(cycles=12)
    from tokenomics.train import rb_imitation as ri

    feats = [s[2] for s in states if s[0] == "producer"]
    out = {}
    for cap in (None, st.FOLD_MAX_RATIO):
        pm, om = ri.load_models(str(dg.base_models_path()))
        sp, _so = st.from_base(pm, om)
        rec = st.refit(sp, feats, max_ratio=cap)
        with torch.no_grad():
            h, _pooled, _seg, _ = st.student_trunk_batch(sp, feats)
        out[cap] = (float(h["input"].abs().max()), rec["restarted"], sp)
    big, _, _ = out[None]
    small, restarted, sp = out[st.FOLD_MAX_RATIO]
    assert small < 100.0 and small <= big
    for k, cols in restarted.items():
        assert torch.all(sp.enc[k][0].weight[:, [c["col"] for c in cols]] == 0)
        assert all(c["ratio"] > st.FOLD_MAX_RATIO for c in cols)


def test_the_capped_fold_is_exact_where_no_restarted_column_departs_from_its_mean() -> None:
    """The director's restatement (ruling 54): outputs (each encoder's first-layer pre-activations) equal the base
    stack's on rows where no restarted column departs from its clamped old mean and the old clip binds nowhere else;
    the restarted columns are derived by the rule (ratio > FOLD_MAX_RATIO), each named with its ratio."""
    states = _states(cycles=12)
    from tokenomics.train import rb_imitation as ri

    feats = [s[2] for s in states if s[0] == "producer"]
    pm, om = ri.load_models(str(dg.base_models_path()))
    sp, _so = st.from_base(pm, om)
    old = st.old_scales(sp)
    before = {}
    with torch.no_grad():
        for k in sp.norm.blocks:
            rows = [f[k] for f in feats if f[k].shape[0]]
            if rows:
                before[k] = np.concatenate(rows, 0)
        rec = st.refit(sp, feats)
        checked = 0
        for k, x in before.items():
            c_o, s_o = old[k]
            x = x.copy()
            for r in rec["restarted"].get(k, []):
                assert r["ratio"] > st.FOLD_MAX_RATIO
                x[:, r["col"]] = (c_o[r["col"]] + r["z_old_mean"] * s_o[r["col"]]).item()  # at its clamped mean
            z_old = (torch.from_numpy(sp.norm.transform(k, x)) - c_o) / s_o
            z_new = (torch.from_numpy(sp.norm.transform(k, x)) - getattr(sp.norm, f"c_{k}")) / getattr(sp.norm, f"s_{k}")
            inside = ((z_old.abs() < sp.norm.clip) & (z_new.abs() < sp.norm.clip)).all(1)
            # the base stack's first layer on the old normaliser, rebuilt from the carried weights
            pm2, om2 = ri.load_models(str(dg.base_models_path()))
            base, _ = st.from_base(pm2, om2)
            y_old = base.enc[k][0](z_old.clamp(-5, 5))
            y_new = sp.enc[k][0](sp.norm(k, x))
            assert torch.allclose(y_old[inside], y_new[inside], atol=1e-4, rtol=1e-4)
            checked += int(inside.sum())
        assert checked > 0


def test_the_trunk_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """The director's addition to ruling 54: a fit whose trunk max |h| passes 10 x its start value stops, named."""
    states = _states(cycles=4)
    from tokenomics.train import rb_imitation as ri

    pm, om = ri.load_models(str(dg.base_models_path()))
    sp, so = st.from_base(pm, om)
    prod = [(s[2], st.replenish_label(s[4], s[3], s[5], s[2]["inputs"])) for s in states if s[0] == "producer"]
    seq = iter([1.0, 2.0, 50.0, 60.0, 70.0])
    monkeypatch.setattr(st, "trunk_max", lambda net, fs: next(seq))
    fr = dg.fit_student(sp, so, {"producer": prod, "orderer": []}, {"producer": prod[:8], "orderer": []})
    assert fr["diverged"] and fr["diverged"]["trunk"] and fr["diverged"]["epoch"] == 2 and fr["epochs"] == 2
