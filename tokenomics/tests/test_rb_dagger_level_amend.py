"""EXP-0169's amendment (`train/rb_dagger_level_amend.py`, rebuild ruling 68): the toggle decodes (the accumulator's
arithmetic, its reset and deepcopy; `t50` equal to the run's threshold decision by decision; the accumulator on a real
episode), the labelled play's `label_decision` and `decision_intent`, the copies chosen again at zero weight, the pair
choice with its tie rule, the `t50` neutrality check and the size's cut."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")

from tokenomics.train import rb_dagger_level as L  # noqa: E402
from tokenomics.train import rb_dagger_level_amend as A  # noqa: E402

MODELS = A.REPO / A.KEPT / "models"
HORIZON = 6


def _model(form: str = "A") -> Path:
    p = MODELS / f"s0{form}.pt"
    if not p.exists() or p.stat().st_size < 10_000:
        pytest.skip("EXP-0169's kept models are not pulled (git lfs)")
    return p


def test_the_accumulator() -> None:
    d = A.ToggleDecode("acc:exp")
    logit = float(np.log(0.3 / 0.7))  # p = 0.3 on every bit
    fires = [d.bits("p1", c, np.array([5.0, -5.0, logit]))[0] for c in range(1, 8)]
    # A: 0.5 -> 0.8, 1.1 (fire, 0.1), 0.4, 0.7, 1.0 (fire, 0.0), 0.3, 0.6
    assert [f[2] for f in fires] == [False, True, False, False, True, False, False]
    assert all(f[0] and not f[1] for f in fires)  # the other bits at the threshold
    assert d.acc[("p1", 2)] == pytest.approx(0.6)
    twin = copy.deepcopy(d)
    twin.bits("p1", 8, np.array([0.0, 0.0, logit]))
    assert d.acc[("p1", 2)] == pytest.approx(0.6) and twin.acc[("p1", 2)] == pytest.approx(0.9)
    d.bits("p1", 1, np.array([0.0, 0.0, logit]))  # a new episode: reset, then 0.5 + 0.3
    assert d.acc[("p1", 2)] == pytest.approx(0.8)
    a = A.ToggleDecode("acc:all")
    out = a.bits("p2", 1, np.array([10.0, 10.0, 10.0]))[0]
    assert out == [True, True, True]  # 0.5 + ~1.0 >= 1
    t = A.ToggleDecode("t50")
    assert t.bits("p3", 1, np.array([0.1, -0.1, 0.0]))[0] == [True, False, False]  # logit > 0, as run
    with pytest.raises(ValueError):
        A.ToggleDecode("acc:none")


@pytest.fixture(scope="module")
def episode() -> dict:
    """One gate world at horizon 6 with the kept form A: the `t50` decode against `rb_dagger_level.policies` decision by
    decision, and the `acc:all` decode's intent."""
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval import rb_teacher_read as tr
    from tokenomics.eval.runner import run_episode

    model = str(_model())
    job = [j for j in L.gate_jobs(tr.combination(), HORIZON) if j["world"] == L.GATE_EXTRA][0]
    sp, so = L.load_level(model)
    ref_p, ref_o, ref_a = L.policies(sp, so)
    t50 = A.decode_policies(A.ToggleDecode("t50"))(sp, so)[0]
    sink: list = []
    dec = A.ToggleDecode("acc:all")
    acc = A.decode_policies(dec, sink)(sp, so)[0]
    n = [0, 0]

    def p(e: Any, agent: str) -> Any:
        a, b = np.asarray(ref_p(e, agent)), np.asarray(t50(e, agent))
        n[0] += 1
        n[1] += int(np.array_equal(a, b))
        acc(e, agent)
        return a

    env = L.env_for(job)
    run_episode(env, p, ref_o, seed=int(job["episode"]), action_seed=None, fund_policy=default_fund_policy,
                accept_policy=ref_a)
    return {"n": n, "sink": sink, "job": job, "model": model}


def test_t50_is_the_run_decision_by_decision(episode: dict) -> None:
    total, equal = episode["n"]
    assert total >= 50 and equal == total


def test_the_accumulator_on_a_real_episode(episode: dict) -> None:
    """Replaying the recorded probabilities through a fresh accumulator gives the recorded bits; the intent carries
    the wanted asks, the level and p for every producing decision."""
    rows = episode["sink"]
    assert len(rows) == episode["n"][0]
    acc: dict = {}
    for r in rows:
        x = json.loads(r["intent"])
        assert set(x) == {"wanted", "level_hat", "p", "fired", "acc"} and len(x["p"]) == 3
        for k in range(3):
            a = acc.get((r["agent"], k), A.ACC_START) + x["p"][k]
            fire = a >= 1.0
            acc[(r["agent"], k)] = a - 1.0 if fire else a
            assert x["fired"][k] == fire
        assert all(v >= 0 for v in x["wanted"].values())


def test_the_labelled_play_writes_labels_and_intent(tmp_path: Path) -> None:
    from tokenomics.eval.events import driver_tables as dt
    from tokenomics.eval.events import rb_record as rr
    from tokenomics.eval.events import store
    from tokenomics.eval import rb_teacher_read as tr

    model = str(_model())
    job = [j for j in L.gate_jobs(tr.combination(), HORIZON) if j["world"] == L.GATE_EXTRA][0]
    row = A.play_labelled((job, model, "acc:exp", str(tmp_path), "gate_A_acc_exp"))
    segs = rr.Segments(tmp_path / "events", A.DATASET)
    segs.close([(int(row["es_episode_id"]), Path(row["es_work"]))])
    segs.finish("0" * 40)
    con = store.connect()
    root = tmp_path / "events" / "dataset"
    store.attach_views(con, str(root))
    dt.attach_views(con, str(root))
    labels = con.execute("SELECT acted_by, label_action, driver_action, cycle, agent, seq FROM label_decision "
                         "ORDER BY seq").fetchall()
    intent = con.execute("SELECT intent, cycle, agent, seq FROM decision_intent ORDER BY seq").fetchall()
    assert len(labels) == len(intent) == row["expansion"]["decisions"] > 0
    assert {x[0] for x in labels} == {"student"}
    for lab, it in zip(labels, intent):
        assert (lab[3], lab[4], lab[5]) == (it[1], it[2], it[3])
        assert json.loads(lab[2])["asks"] == json.loads(it[0])["wanted"]
        assert set(json.loads(lab[1])) == {"toggles", "level"}
    assert row["units"] >= 0 and "edge" in row and row["decode"] == "acc:exp"


def test_the_copies_chosen_again_keep_the_function(tmp_path: Path) -> None:
    """New copies at zero weight: the widened model's gates and level equal the warm model's on records."""
    import torch

    from tokenomics.train import rb_dagger as dg

    model = str(_model())
    rec_dir = Path("/srv/research/dagger-records/EXP-0169/run/read/records/r0")
    files = [x for x in A.record_files(rec_dir) if x[1].exists()][:2] if rec_dir.exists() else []
    if not files:
        pytest.skip("round 0's records are not on this machine")
    files = [(w, p, "r1") for w, p, _d in files]
    dest = tmp_path / "w.pt"
    rec = A.rechoose_copies(model, files, dest)
    assert rec["models_sha256"]
    sp0, _ = L.load_level(model)
    sp1, _ = L.load_level(str(dest))
    fs = [f for f, _ in dg.load_records(files[0][1])["producer"][:64]]
    with torch.no_grad():
        g0, r0, _p, _m = L.heads_batch(sp0, fs)
        g1, r1, _p, _m = L.heads_batch(sp1, fs)
    assert float((g0 - g1).abs().max()) <= 1e-5 and float((r0 - r1).abs().max()) <= 1e-5
    for k, cols in sp0.copies.items():
        assert list(sp1.copies[k][: len(cols)]) == list(cols)  # the copies it had, kept in order


def _rows(units: list[float]) -> dict[str, dict]:
    return {f"w{i}|1": {"units": u, "dead": False} for i, u in enumerate(units)}


def test_the_pair_choice_and_its_tie_rule() -> None:
    base = _rows([100.0] * 4)
    plays = {"A:t50": _rows([90, 100, 100, 100]), "A:acc:exp": _rows([100, 100, 100, 101]),
             "B:acc:all": _rows([101, 101, 101, 101])}
    g = A.pair_reading(plays, base)
    assert g["passing"] == ["A:acc:exp", "B:acc:all"] and g["chosen"] == "A:acc:exp"  # 401 within 1% of 404
    plays["B:acc:all"] = _rows([110, 110, 110, 110])
    assert A.pair_reading(plays, base)["chosen"] == "B:acc:all"  # 440: beyond the tie
    none = A.pair_reading({"A:t50": _rows([90, 100, 100, 100])}, base)
    assert none["chosen"] is None and none["stop"] == "gate_fails"


def test_t50_neutrality() -> None:
    kept = {"A|w0|1": {"units": 10.0, "dead": False}}
    assert A.t50_neutrality({"A:t50": {"w0|1": {"units": 10.0, "dead": False}}}, kept) == []
    assert A.t50_neutrality({"A:t50": {"w0|1": {"units": 11.0, "dead": False}}}, kept)
    assert A.t50_neutrality({"A:acc:exp": {"w0|1": {"units": 11.0, "dead": False}}}, kept) == []


def test_the_size_and_its_cut() -> None:
    full = A.size_plan("ccx23", cut=False)
    cut = A.size_plan("ccx23", cut=True)
    assert full["students_read"] == 3 and cut["students_read"] == 2 and cut["guard_vcpu_h"] < full["guard_vcpu_h"]
    auto = A.size_plan("ccx23", billed=A.STAGE3_VCPU_H - full["guard_vcpu_h"] + 0.01)
    assert auto["cut"] and auto["full_read"]["guard_vcpu_h"] == full["guard_vcpu_h"]
    assert not A.size_plan("ccx23", room=0.1)["run"]
