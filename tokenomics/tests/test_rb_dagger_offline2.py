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


def _recorded_job(tmp_path: Path, beta: float) -> tuple[dict, dict, list, Path, int]:
    """One DAgger episode recorded at horizon 8 with its records and `max_replenish` side, as 59.1 kept them."""
    from tokenomics.eval import rb_teacher_read as tr
    from tokenomics.eval.events import rb_record as rr
    from tokenomics.eval.events import record as erec
    from tokenomics.train import rb_student as st

    j = dg.train_jobs(0, beta, dg.TEACHER, tr.combination(), None, 1, 8)[0]
    side: list[float] = []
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
    return j, rec, side, tmp_path / "dataset", eid


@pytest.mark.parametrize("beta", [1.0, 0.0])
def test_label_rows_are_keyed_by_the_event_record(tmp_path: Path, beta: float) -> None:
    """Record i is producing decision i: the record's inputs equal its producer's recipe inputs on every record; on a
    teacher-acted decision the label's toggles and units equal the recorded command; the keys follow `embed`'s order."""
    j, rec, side, data, eid = _recorded_job(tmp_path, beta)
    cmds = o2.commands(data, [eid])[eid]
    inputs = o2.recipe_inputs(data, [eid])[eid]
    rows, miss = o2.label_rows(j, rec["producer"], side, cmds, inputs)
    assert len(rows) == len(rec["producer"]) and miss["count"] == 0 and miss["inputs"] == 0
    assert miss["toggle_miss"] == 0 and miss["units_miss"] == 0
    assert miss["teacher_acted"] == (len(rows) if beta == 1.0 else 0)
    if beta == 1.0:
        assert miss["units_equal"] / miss["teacher_acted"] >= o2.UNITS_EQUAL_LINE
    assert {r["acted_by"] for r in rows} == ({"teacher"} if beta == 1.0 else {"base"})
    keys = o2.keys_for(rec["producer"], cmds)
    assert len(keys) == sum(int((np.asarray(y["mask"]) > 0).sum()) for _, y in rec["producer"])
    bad = list(cmds)
    bad[3] = (bad[3][0], bad[3][1], "nobody", bad[3][3], bad[3][4])
    assert o2.label_rows(j, rec["producer"], side, bad, inputs)[1]["inputs"] >= 1
    with pytest.raises(ValueError):
        o2.keys_for(rec["producer"][:-1], cmds)


def test_the_label_pass_writes_a_sibling_dataset_a_query_joins(tmp_path: Path) -> None:
    """The sibling dataset (driver tables only, the same episode ids) verifies against its manifest and the store
    CLI's query reads it beside its episode dataset."""
    import json

    from tokenomics.eval.events.__main__ import main
    from tokenomics.train import rb_dagger_offline as rbo

    j, rec, side, data, eid = _recorded_job(tmp_path / "ep", 1.0)
    rdir = tmp_path / "rec"
    dg.save_records(rbo.rec_path(rdir, j), rec)
    np.save(rbo.rec_path(rdir, j).with_suffix("").with_suffix(".maxr.npy"), np.asarray(side, np.float32))
    out = tmp_path / "out"
    out.mkdir()
    problems, tot = o2.label_pass([j], {j["job_id"]: {"es_episode_id": str(eid)}}, rdir, data, out, "0" * 40)
    assert problems == [] and tot["rows"] == len(rec["producer"])
    (tmp_path / "ep.manifest.json").write_text((tmp_path / "ep" / "manifest.json").read_text())
    man = json.loads((out / "labels_manifest.json").read_text())
    assert {f["path"].split("/")[0] for f in man["files"]} == {"label_decision"}
    sql = tmp_path / "q.sql"
    sql.write_text("SELECT count(*) FROM label_decision l JOIN producer_command c USING (episode_id, cycle, seq);\n")
    res = tmp_path / "res.json"
    assert main(["query", "--sql", str(sql), "--dataset", str(data), "--dataset", str(out / "labels"),
                 "--manifest", str(tmp_path / "ep.manifest.json"), "--manifest", str(out / "labels_manifest.json"),
                 "--out", str(res)]) == 0
    assert json.loads(res.read_text())["rows"] == [[len(rec["producer"])]]


def test_round0_blocks_and_copies_by_block_equal_choose_copies(tmp_path: Path) -> None:
    from tokenomics.train import rb_imitation as ri
    from tokenomics.train import rb_student as st
    from tokenomics.train import rb_student_v2 as v2

    j, rec, _side, _data, _eid = _recorded_job(tmp_path, 1.0)
    p = tmp_path / "r0.pkl.gz"
    dg.save_records(p, rec)
    pm, om = ri.load_models(str(dg.base_models_path()))
    sp1, so1 = st.from_base(pm, om)
    pb, ob = o2.round0_blocks([("w", p, "teacher")], list(sp1.norm.blocks), list(so1.norm.blocks))
    assert all(a.dtype == np.float32 for a in list(pb.values()) + list(ob.values()))
    want_p = v2.choose_copies(sp1.norm, [f for f, _ in rec["producer"]])
    want_o = v2.choose_copies(so1.norm, [f for f, _ in rec["orderer"]])
    assert o2.copies_by_block(sp1.norm, pb) == want_p and o2.copies_by_block(so1.norm, ob) == want_o


def test_the_window_query_joins_the_labels_and_equals_numpy(tmp_path: Path) -> None:
    """Predictions in `ask_rows.parquet`, labels in a `label_decision` sibling dataset: the join is complete, the
    labels equal the embedded ones, and every window statistic equals numpy's (M1's form and the deviance)."""
    import json

    from tokenomics.eval.events import driver_tables, store

    rng = np.random.default_rng(1)
    big = 2 ** 63 + 12345  # episode ids are unsigned 64-bit
    keys = [(e, p, q, c) for e in (1, big) for p in ("p0", "p1") for c in range(1, 51) for q in (0, 1)]
    n = len(keys)
    y = np.where(rng.random(n) < 0.6, 0.0, rng.gamma(1.0, 0.5, n)).astype(np.float32)
    u = np.log1p(y.astype(np.float64))
    rows = {"cell": np.array(["ws_loaded/base" if k[0] == 1 else "V/v_s2" for k in keys]),
            "episode_id": [k[0] for k in keys], "producer": [k[1] for k in keys],
            "product": [k[2] for k in keys], "cycle": [k[3] for k in keys],
            "y_check": np.expm1(u)}
    for c in ("mu_as_run", "mu_m1", "mu_m2", "mu_e"):
        rows[c] = np.where(rng.random(n) < 0.3, 0.0, rng.gamma(1.0, 0.5, n))
    path = tmp_path / "rows.parquet"
    o2.write_rows(path, rows)
    lab = tmp_path / "labels"
    work = tmp_path / "w"
    w = store.SegmentWriter(work)
    for e in (1, big):
        dec: dict = {}
        for i, k in enumerate(keys):
            if k[0] == e:
                dec.setdefault((k[3], k[1]), {})[str(k[2])] = float(u[i])
        w.write("label_decision", e, [{"cycle": c, "seq": 0, "agent": p, "role": "producer", "driver_action": "{}",
                                       "label_action": json.dumps({"replenish_u": v}), "acted_by": "teacher"}
                                      for (c, p), v in sorted(dec.items())])
    w.close()
    driver_tables.convert(work, lab, store.connect(), 0)
    jc = o2.join_check(path, lab)
    assert jc["ok"] and jc["rows"] == jc["joined"] == n and jc["max_rel_diff"] < 1e-9
    got = o2.window_rows(path, lab)
    dup = tmp_path / "labels_dup"
    driver_tables.convert(work, dup, store.connect(), 0)
    driver_tables.convert(work, dup, store.connect(), 1)  # every label key twice
    bad = o2.join_check(path, dup)
    assert not bad["ok"] and bad["label_rows"] == 2 * bad["label_keys"]
    for cell in ("ws_loaded/base", "V/v_s2"):
        m = rows["cell"] == cell
        sel = np.flatnonzero(m)
        for k in o2.WINDOWS:
            key = np.array([f"{rows['episode_id'][i]}|{rows['producer'][i]}|{rows['product'][i]}|"
                            f"{(rows['cycle'][i] - 1) // k}" for i in sel])
            uq, inv = np.unique(key, return_inverse=True)
            yy = np.bincount(inv, rows["y_check"][m]) / np.bincount(inv)
            mean = yy.mean()
            const = float((mean - yy * math.log(mean)).mean())
            ylogy = np.where(yy > 0, yy * np.log(np.where(yy > 0, yy, 1.0)), 0.0)
            cdev = float((2 * (ylogy - yy * math.log(mean) - yy + mean)).mean())
            for arm in ("e", "as_run"):
                mu = np.maximum(np.bincount(inv, rows[f"mu_{arm}"][m]) / np.bincount(inv), math.exp(-20))
                loss = float((mu - yy * np.log(mu)).mean())
                dev = float((2 * (ylogy - yy * np.log(mu) - yy + mu)).mean())
                assert got[cell][str(k)][arm]["loss"] == pytest.approx(loss, rel=1e-9)
                assert got[cell][str(k)][arm]["deviance_ratio"] == pytest.approx(dev / cdev, rel=1e-9)
            assert got[cell][str(k)]["constant_loss"] == pytest.approx(const, rel=1e-9)
            assert got[cell][str(k)]["windows"] == len(uq)


def test_arm_e_loss_is_m1s_deviance_and_keeps_its_gradient() -> None:
    rng = np.random.default_rng(2)
    u = torch.from_numpy(rng.uniform(0.01, 4.0, 300).astype(np.float32))
    yu = torch.from_numpy(np.log1p(rng.gamma(1.0, 0.5, 300) * (rng.random(300) < 0.5)).astype(np.float32))
    mask = torch.ones(300)
    got = float(o2.poisson_inputs(u, yu, mask)) / 300
    y = np.expm1(yu.numpy().astype(np.float64))
    sat = float(np.where(y > 0, y - y * np.log(np.where(y > 0, y, 1.0)), 0.0).mean())
    assert got == pytest.approx(o2.m1_loss(y, o2.eta_of_u(u.numpy().astype(np.float64))) - sat, rel=1e-4, abs=1e-6)
    assert got >= 0  # a deviance
    low = torch.tensor([-0.5, 1e-12, 0.3], requires_grad=True)  # two rows below the floor
    lab = torch.tensor([float(np.log1p(2.0)), 0.0, float(np.log1p(0.5))])
    o2.poisson_inputs(low, lab, torch.ones(3)).backward()
    g = low.grad.numpy()
    assert np.all(np.isfinite(g)) and g[0] < 0 and abs(g[0]) <= 2.0 + 1e-6  # M1's eta-gradient mu - y below the floor
    assert o2.clamp_share(np.array([-1.0, 0.5, 10.0])) == pytest.approx(2 / 3)
    split = o2.clamp_share(np.array([-1.0, 0.5, 10.0, -2.0]), np.array([0.0, 1.0, 1.0, 0.0]))
    assert split["y0"] == 1.0 and split["ypos"] == 0.5 and split["all"] == 0.75


def test_the_producer_sample_is_the_aggregates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(dg.SAMPLE, "producer", 7)
    files, n_of = [], {}
    for i, (w, d, n) in enumerate([("a", "base", 3), ("b", "base", 4), ("a", "teacher", 5), ("c", "r1", 6)]):
        p = tmp_path / f"f{i}.pkl.gz"
        dg.save_records(p, {"producer": [({"w": w, "i": k}, None) for k in range(n)], "orderer": [({"o": k}, None)
                                                                                                    for k in range(2)]})
        files.append((w, p, d))
        n_of[str(p)] = {"producer": n, "orderer": 2}
    train, _h, _ = dg.aggregate([(w, p) for w, p, _ in files], {"b"})
    assert o2.train_producer_sample(files, n_of, {"b"}) == train["producer"]


def test_the_memory_estimate_fits_the_machine() -> None:
    plan = o2.size_plan("ccx23")
    assert plan["memory"]["fits"] and plan["memory"]["peak_bytes"] == plan["memory"]["aggregate_and_fit_bytes"]
    assert plan["loads"] == 335 + 2 * 166 + (332 - 36) + 2 * 332 + 2 * 39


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
    return {"1": {"e": {"tracks": e1, "deviance_ratio": 0.9}}, "4": {"e": {"tracks": e4, "deviance_ratio": 0.8}}}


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
