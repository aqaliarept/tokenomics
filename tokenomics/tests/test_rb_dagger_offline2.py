"""Measurement 59.2 (rebuild ruling 62, `train/rb_dagger_offline2.py`): the drift guard on the copied fit, the training
sample's cell tags against `rb_dagger.aggregate`, the series keys from the event record on a recorded DAgger episode,
the window query against numpy, arm E's loss against M1's form, the linear heads, the pre-stated reading."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("duckdb")

from tokenomics.train import rb_dagger as dg  # noqa: E402
from tokenomics.train import rb_dagger_offline2 as o2  # noqa: E402


def test_the_drift_guard_holds() -> None:
    assert o2.copied_problems() == []


def test_train_tags_follow_the_aggregate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each fake record carries its (world, driver); the stride's tags equal what `aggregate` sampled."""
    monkeypatch.setitem(dg.SAMPLE, "producer", 7)
    files, n_of = [], {}
    for i, (w, d, n) in enumerate([("a", "base", 3), ("b", "base", 4), ("a", "teacher", 5), ("c", "r1", 6)]):
        p = tmp_path / f"f{i}.pkl.gz"
        dg.save_records(p, {"producer": [({"w": w, "d": d, "i": k}, None) for k in range(n)],
                            "orderer": []})
        files.append((w, p, d))
        n_of[str(p)] = {"producer": n, "orderer": 0}
    held = {"b"}
    train, _hold, _ = dg.aggregate([(w, p) for w, p, _ in files], held)
    tags = o2.train_tags(files, n_of, held)
    assert [(f["w"], f["d"]) for f, _ in train["producer"]] == tags and len(tags) == 7


def test_series_keys_from_the_event_record(tmp_path: Path) -> None:
    """A teacher-driven DAgger episode recorded: record i is producing decision i; every placed ask is listed by its
    aligned record, and the teacher's labels in units equal what it placed."""
    from tokenomics.eval import rb_teacher_read as tr
    from tokenomics.eval.events import rb_record as rr
    from tokenomics.eval.events import record as erec

    j = dg.train_jobs(0, 1.0, dg.TEACHER, tr.combination(), None, 1, 8)[0]
    side: list[float] = []
    from tokenomics.train import rb_student as st

    orig = st.replenish_label

    def label(env: Any, pid: str, action: Any, inputs: Any) -> Any:
        side.append(float(env.spec_.max_replenish[pid]))
        return orig(env, pid, action, inputs)

    envs: list[Any] = []
    st.replenish_label = label  # type: ignore[assignment]
    try:
        with rr.recorded(envs):
            rec = dg.record_job(j)
    finally:
        st.replenish_label = orig  # type: ignore[assignment]
    eid = erec.episode_id("o2-test", j["job_id"])
    rr.write_job(tmp_path / "work" / str(eid), eid, rr.job_tables(
        envs[0], dataset="o2-test", job_key=j["job_id"], arm="dagger:teacher", world=j["world"],
        world_seed=int(j["entry"]["world_seed"]), seed=int(j["episode"]), horizon=8, seconds=0.0))
    segs = rr.Segments(tmp_path, "o2-test")
    segs.close([(eid, tmp_path / "work" / str(eid))])
    segs.finish("0" * 40)
    order = o2.producer_order(tmp_path / "dataset", [eid])[eid]
    units = o2.placed(tmp_path / "dataset", [eid])[eid]
    keys = o2.keys_for(rec["producer"], order)
    assert len(keys) == sum(int((np.asarray(y["mask"]) > 0).sum()) for _, y in rec["producer"])
    a = o2.alignment(rec["producer"], order, units, side, True)
    assert a["n_stray"] == 0 and a["label_rows"] > 50
    assert a["label_equal"] / a["label_rows"] > 0.95, a
    with pytest.raises(ValueError):
        o2.keys_for(rec["producer"][:-1], order)


def test_the_window_query_equals_numpy(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    n = 400
    rows = {"cell": np.array(["ws_loaded/base"] * 200 + ["V/v_s2"] * 200), "episode_id": np.repeat([1, 2], 200),
            "producer": np.tile(np.repeat(["p0", "p1"], 100), 2), "product": np.tile(np.repeat([0, 1], 50), 4),
            "cycle": np.tile(np.arange(1, 51), 8)}
    for c in ("y", "mu_as_run", "mu_m1", "mu_m2", "mu_e"):
        rows[c] = np.where(rng.random(n) < 0.6, 0.0, rng.gamma(1.0, 0.5, n)).astype(np.float32).astype(np.float64)
    path = tmp_path / "rows.parquet"
    o2.write_rows(path, rows)
    got = o2.window_rows(path)
    for cell in ("ws_loaded/base", "V/v_s2"):
        m = rows["cell"] == cell
        for k in o2.WINDOWS:
            key = np.array([f"{e}|{p}|{q}|{(c - 1) // k}" for e, p, q, c in
                            zip(rows["episode_id"][m], rows["producer"][m], rows["product"][m], rows["cycle"][m])])
            u, inv = np.unique(key, return_inverse=True)
            wm = {c: np.bincount(inv, rows[c][m]) / np.bincount(inv) for c in ("y", "mu_e", "mu_as_run")}
            mean = wm["y"].mean()
            const = float((mean - wm["y"] * math.log(mean)).mean())
            for arm in ("e", "as_run"):
                mu = np.maximum(wm[f"mu_{arm}"], math.exp(-20))
                loss = float((mu - wm["y"] * np.log(mu)).mean())
                assert got[cell][str(k)][arm]["loss"] == pytest.approx(loss, rel=1e-9)
                assert got[cell][str(k)]["constant_loss"] == pytest.approx(const, rel=1e-9)
            assert got[cell][str(k)]["windows"] == len(u)


def test_arm_e_loss_is_m1s_form() -> None:
    rng = np.random.default_rng(2)
    u = torch.from_numpy(rng.uniform(-0.5, 4.0, 300).astype(np.float32))
    yu = torch.from_numpy(np.log1p(rng.gamma(1.0, 0.5, 300)).astype(np.float32))
    mask = torch.ones(300)
    got = float(o2.poisson_inputs(u, yu, mask)) / 300
    eta = o2.eta_of_u(u.numpy().astype(np.float64))
    assert got == pytest.approx(o2.m1_loss(np.expm1(yu.numpy().astype(np.float64)), eta), rel=1e-4)
    assert np.all(eta >= o2.ETA_MIN - 1e-6)


def test_the_linear_heads_play_what_the_table_reads() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(50, 6)).astype(np.float32)
    models = {"m1": (rng.normal(size=6).astype(np.float32) * 0.1, -0.7), "m2_logit": (rng.normal(size=6).astype(
        np.float32) * 0.1, -0.5), "m2_size": (rng.normal(size=6).astype(np.float32) * 0.1, 0.2)}
    e = {"x": x, "u_run": np.zeros(50, np.float32)}
    mus = o2.played_mus(e, np.zeros(50, np.float32), models)
    for kind in ("m1", "m2"):
        head = o2._linear_u_class()(models, kind)
        u = head(torch.from_numpy(x)).squeeze(-1).numpy()
        assert np.allclose(np.expm1(u), mus[kind], rtol=1e-5)


def _cell(tracks_m1: bool, rows: int = 5000) -> dict:
    return {"rows": rows, "m1": {"tracks": tracks_m1}}


def _win(e1: bool, e4: bool) -> dict:
    return {"1": {"e": {"tracks": e1}}, "4": {"e": {"tracks": e4}}}


def test_the_reading_rule() -> None:
    cells = o2.READ_CELLS
    ins = {c: _cell(True) for c in cells}
    out = {c: _cell(False) for c in cells}
    assert o2.reading(ins, out, {c: _win(True, True) for c in cells})["label"] == "gap"
    ins = {c: _cell(False) for c in cells}
    assert o2.reading(ins, out, {c: _win(True, True) for c in cells})["label"] == "trunk"
    assert o2.reading(ins, out, {cells[0]: _win(True, True), cells[1]: _win(False, True)})["label"] == "timing"
    assert o2.reading(ins, out, {c: _win(False, False) for c in cells})["label"] == "plan"
    thin = {cells[0]: _cell(False, 10), cells[1]: _cell(False)}
    assert o2.reading(thin, out, {c: _win(True, True) for c in cells})["label"] == "undefined"


def test_the_closed_loop_rule() -> None:
    rows = [{"arm": a, "world": w, "episode": 1, "units": u, "full_share": 0.8, "dead": False}
            for w in ("w1", "w2", "w3") for a, u in (("base", 1000.0), ("e", 975.0))]
    assert o2.loop_reading(rows)["next_fit"] == "v2_m1_end_to_end"
    rows[-1]["units"] = 960.0
    assert o2.loop_reading(rows)["next_fit"] == "to_director"
