"""EXP-0172's DAgger at 42 (`train/rb_dagger_42.py`, rebuild ruling 72 option (a)): the world split, the labelled
cycles, the sparse labeller's demand history (exact against a labeller recording every cycle), a sparse rollout's
records, the check's lines, the aggregate (round A whole), the gate and the two readings, and the size's branch."""

from __future__ import annotations

import gzip
import pickle
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from tokenomics.train import rb_dagger as dg  # noqa: E402
from tokenomics.train import rb_dagger_42 as D  # noqa: E402


def test_the_world_split() -> None:
    ws = D.worlds()
    assert [len(ws[k]) for k in ("gate", "round", "unused")] == [4, 16, 4]
    ids = [str(e.id) for v in ws.values() for e in v]
    assert len(set(ids)) == 24 and all(i.startswith("rb-t-ws_") and "-42-" in i for i in ids)
    shocked = {k: sum("shocked" in str(e.id) for e in v) for k, v in ws.items()}
    assert shocked == {"gate": 1, "round": 5, "unused": 2}
    r = [str(e.id) for e in ws["round"]]
    assert sum("shocked" in x for x in r) == 5 and r == [str(e.id) for e in D.interleave(D.worlds()["round"])]
    assert D.check_job_spec()["world"] == r[0] and "ws_loaded" in r[0] and "calm" in r[0]  # kept under every cut
    js = D.round_jobs(ws["round"], 8)
    assert len(js) == 32 and {j["driver"] for j in js} == set(D.DRIVERS)
    assert all(j["slots"] == [1024, 128, 96] and j["bound"] == "headroom" and j["beta"] == 0.0 for j in js)


def test_the_cut_order_keeps_the_classes_in_proportion() -> None:
    from collections import Counter

    r = D.worlds()["round"]
    counts = {n: Counter(D._cls(e) for e in r[:n]) for n in D.ROUND_CUTS}
    assert counts[16] == {"ws_loaded|calm": 6, "ws_wide|calm": 5, "ws_loaded|shocked": 3, "ws_wide|shocked": 2}
    assert counts[14] == {"ws_loaded|calm": 5, "ws_wide|calm": 4, "ws_loaded|shocked": 3, "ws_wide|shocked": 2}
    assert counts[12] == {"ws_loaded|calm": 4, "ws_wide|calm": 4, "ws_loaded|shocked": 2, "ws_wide|shocked": 2}


def test_the_clip_trigger_reads_the_orderer(tmp_path: Path) -> None:
    """Round A's orderer records with `eligible_producer_count` (global column 8) at 42, beyond the base normaliser's
    clip: the trigger chooses that column; the same records at 4 (its centre) leave it unchosen and every other
    column's share unchanged."""
    import numpy as np

    from tokenomics.train import rb_imitation as ri
    from tokenomics.train import rb_student as st

    p = dg.base_models_path()
    if not p.exists() or p.stat().st_size < 10_000:  # a missing input fails: a skip must not count as green
        pytest.fail(f"{p} is not present (git lfs content)")
    _sp, so = st.from_base(*ri.load_models(str(p)))
    norm = so.norm
    widths = {k: int(getattr(norm, f"c_{k}").shape[-1]) for k in norm.blocks}

    def files(v: float, name: str) -> list:
        recs = []
        for _ in range(20):
            f = {k: np.zeros((3, w), np.float32) for k, w in widths.items()}
            f["global"] = np.zeros((1, widths["global"]), np.float32)
            f["global"][0, 8] = v
            recs.append((f, []))
        path = tmp_path / name
        with gzip.open(path, "wb") as fh:
            pickle.dump({"producer": [], "orderer": recs}, fh)
        return [("w", path, "rA")]

    hi, n = D.orderer_clip_shares(norm, files(42.0, "hi.pkl.gz"), {"hi.pkl.gz"})  # 42 eligible producers
    lo, _ = D.orderer_clip_shares(norm, files(4.0, "lo.pkl.gz"), {"lo.pkl.gz"})  # the base normaliser's centre
    assert n == 20 and hi["global"][8] == 1.0
    assert 8 in D.clip_columns(hi)["global"] and lo["global"][8] == 0.0
    for k in hi:
        d = np.flatnonzero(hi[k] != lo[k])
        assert list(d) == ([8] if k == "global" else [])
    none, n0 = D.orderer_clip_shares(norm, files(42.0, "x.pkl.gz"), set())  # not round A's: not read
    assert n0 == 0 and none == {}


def test_labelled_cycles() -> None:
    for key in ("a", "b", "roundA:s2|w|1"):
        c8 = D.labelled_cycles(key, 8, 100)
        assert len(c8) in (12, 13) and all(c % 8 == D.offset(key, 8) and 1 <= c <= 100 for c in c8)
        assert D.labelled_cycles(key, 8, 100) == c8  # fixed by the key


def test_the_sparse_labellers_history_is_exact() -> None:
    """A labeller solving only on labelled cycles and recording the rest (`_record` at the first producer turn) holds
    the demand history of a labeller recording at every cycle; its solves are the labelled cycles'."""
    from tokenomics.env.producer_turns import default_accept_policy, default_fund_policy
    from tokenomics.eval.runner import run_episode
    from tokenomics.train import rb_dagger_level as L

    e = [x for x in __import__("tokenomics.train.rb_imitation", fromlist=["x"]).train_list() if "-12-" in str(x.id)][0]
    job = D._job(e, 6, "test") | {"job_id": "test|x", "slots": None}
    lab = {1, 4}
    p0, o0, _a = dg.base_stack()
    snaps: list[tuple[dict, dict]] = []
    with L._Patched():
        env = L.env_for(job)
        sparse, ref = L.make_labeller(job["combo"]), L.make_labeller(job["combo"])
        first: list[Any] = [None]

        def p(env_: Any, agent: str) -> Any:
            c = int(env_.system.cycle_counter)
            if first[0] != c:
                first[0] = c
                ref._record(env_.system)
                if c in lab:
                    sparse.producing(env_, agent)
                    snaps.append((dict(sparse.history), dict(ref.history)))
                else:
                    sparse._record(env_.system)
            return p0(env_, agent)

        run_episode(env, p, o0, seed=int(job["episode"]), action_seed=None, fund_policy=default_fund_policy,
                    accept_policy=default_accept_policy)
    assert len(snaps) == 2 and all(a == b for a, b in snaps)
    assert sparse.history == ref.history and len(sparse.history) == 6
    assert [s["cycle"] for s in sparse.solves] == sorted(lab)


def test_a_sparse_rollout(tmp_path: Path) -> None:
    """Round A's rollout on a short world-episode: records and labels only on the labelled cycles, an intent row per
    producer decision; the reactive driver changes only the expansion bit."""
    p = D.REPO / D.S2
    if not p.exists() or p.stat().st_size < 10_000:  # a missing input fails: a skip must not count as green
        pytest.fail(f"{p} is not present (git lfs content)")
    import json

    e = [x for x in __import__("tokenomics.train.rb_imitation", fromlist=["x"]).train_list() if "-12-" in str(x.id)][0]
    rows = {}
    for d in D.DRIVERS:
        j = D.round_jobs([e], 2, 4)[D.DRIVERS.index(d)] | {"slots": None}
        rows[d] = D.record_sparse((j, str(tmp_path)))
        lab = set(D.labelled_cycles(j["job_id"], 2, 4))
        rec = dg.load_records(D._rec_path(tmp_path, j))
        assert rec["producer"] and {int(y["cycle"]) for _f, y in rec["producer"]} == lab
        assert rows[d]["labeller"]["solves"] == len(lab) and rows[d]["records"]["producer"] == len(rec["producer"])
        work = Path(rows[d]["es_work"])
        assert work.exists()
    assert rows["s2"]["expansion_bits"]["student_on"] == rows["s2"]["expansion_bits"]["reactive_on"]
    assert rows["s2"]["demand_digest"] == rows["reactive"]["demand_digest"]
    assert json.dumps(rows["s2"]["expansion_bits"]["decisions"]) == json.dumps(rows["reactive"]["expansion_bits"]
                                                                               ["decisions"])


def _rows(toggles: list[list[bool]], levels: list[tuple[int, int]]) -> list[dict]:
    out = [{"cycle": 2 + 8 * (i % 2), "dense": {"toggles": [True, False, True], "level": []},
            "sparse": {"toggles": t, "level": []}} for i, t in enumerate(toggles)]
    out[0]["dense"]["level"] = [a for a, _b in levels]
    out[0]["sparse"]["level"] = [b for _a, b in levels]
    return out


def test_the_checks_lines() -> None:
    same = [True, False, True]
    r = D.check_summary(_rows([same] * 20, [(3, 4)] * 19 + [(3, 6)]))
    assert r["toggle_agree"] == [1.0, 1.0, 1.0] and r["level_within_share"] == 0.95 and r["at_line"]
    assert r["toggle_agree_dense_on"] == [1.0, None, 1.0] and r["dense_on"] == [20, 0, 20]
    assert r["toggles_by_cycle"] == {"2": {"dense": [10, 0, 10], "sparse": [10, 0, 10]},
                                     "10": {"dense": [10, 0, 10], "sparse": [10, 0, 10]}}
    assert r["level_total_ratio"] == pytest.approx(82 / 60, abs=1e-4)  # sparse 19 x 4 + 6 over dense 20 x 3
    r = D.check_summary(_rows([same] * 19 + [[True, False, False]], [(3, 3)]))
    assert r["toggle_agree"][2] == 0.95 and r["at_line"]
    r = D.check_summary(_rows([same] * 18 + [[True, False, False]] * 2, [(3, 3)]))
    assert not r["at_line"] and r["toggle_agree_dense_on"][2] == 0.9
    r = D.check_summary(_rows([same] * 20, [(3, 4)] * 18 + [(3, 6)] * 2))
    assert r["level_within_share"] == 0.9 and not r["at_line"] and r["round_b"] == {"spacing": 8, "dense_to_cycle": 16}


def _save(path: Path, n_prod: int, n_ord: int, tag: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as fh:
        pickle.dump({"producer": [(tag, i) for i in range(n_prod)], "orderer": [(tag, i) for i in range(n_ord)]}, fh)
    return path


def test_round_a_is_kept_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dg, "SAMPLE", {"producer": 100, "orderer": 100})
    f12 = [(f"w12-{i}", _save(tmp_path / f"a{i}.pkl.gz", 60, 60, "12")) for i in range(4)]
    f42 = [(f"w42-{i}", _save(tmp_path / f"b{i}.pkl.gz", 10, 30, "42")) for i in range(3)]
    train, hold, counts = D.aggregate(f12, f42, {"w12-0", "w42-0"})
    assert sum(t == "42" for t, _ in train["producer"]) == 20 and sum(t == "42" for t, _ in train["orderer"]) == 60
    assert len(train["producer"]) == 100 and len(train["orderer"]) == 100  # the sample's size kept
    assert counts["round_a"] == {"train": {"producer": 20, "orderer": 60}, "held": {"producer": 10, "orderer": 30}}
    assert len(hold["producer"]) == 70 and dg.SAMPLE == {"producer": 100, "orderer": 100}


def _r(units: float, dead: bool = False) -> dict[str, Any]:
    return {"units": units, "dead": dead, "gate_row": {"orders_full": 1, "orders_placed": 1, "consumer_fill_rate": {}},
            "capacity": {"cap_end": 1.0}}


def test_the_gate() -> None:
    old = {f"w{i}|1": _r(100.0) for i in range(4)}
    assert D.gate_reading({k: _r(101.0) for k in old}, old)["continue"]
    assert not D.gate_reading({k: _r(100.0) for k in old}, old)["continue"]
    assert not D.gate_reading({k: _r(200.0) for k in list(old)[:3]}, old)["continue"]  # a missing play


def test_the_reading_at_42() -> None:
    keys = [f"w{i}|1" for i in range(9)]
    refs = {n: {k: _r(100.0) for k in keys} for n in ("R", "labeller", "base", "s2")}
    rows = {k: _r(96.0 if i < 7 else 50.0) for i, k in enumerate(keys)}
    r = D.v42_reading(rows, refs)
    assert r["reading"] == "holds_at_42" and r["at_line"] == 7 and set(r["paired"]) == set(refs)
    rows6 = dict(rows, **{keys[6]: _r(94.0)})
    assert D.v42_reading(rows6, refs)["reading"] == "not_yet_at_42"
    dead = dict(rows, **{keys[8]: _r(50.0, True)})
    assert D.v42_reading(dead, refs)["reading"] == "not_yet_at_42"


def test_the_reading_at_12(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.train import rb_dagger_level as L

    s2 = {f"w{i}|1": _r(100.0) | {"part": "V", "regime": "calm"} for i in range(8)}
    monkeypatch.setattr(L, "cells_of", lambda rows: {"calm": sorted(rows)})
    same = {k: dict(v) for k, v in s2.items()}
    assert D.v12_reading(same, s2)["reading"] == "no_regression"
    low = {k: dict(v, units=90.0 + (i % 2)) for i, (k, v) in enumerate(s2.items())}
    r = D.v12_reading(low, s2)
    assert r["reading"] == "regression" and r["short_cells"] == ["calm"]


def test_the_size_and_its_cut_order() -> None:
    def timing(solve: float, wall: float) -> dict[str, Any]:
        jobs = [{"class": c, "solve_s": solve} for c in ("ws_loaded|calm", "ws_loaded|shocked", "ws_wide|calm",
                                                          "ws_wide|shocked")]
        return {"jobs": jobs, "wall_s": wall}

    fast = D.size_plan(timing(5.0, 100))
    assert fast["run"] and fast["round_worlds"] == 16 and fast["rollouts"] == 32 and fast["labelled_cycles"] == 13
    assert [t["round_worlds"] for t in fast["tried"]] == [16]
    assert fast["guard_vcpu_h"] == pytest.approx(1.5 * fast["estimate_vcpu_h"], abs=2e-3)
    assert fast["tried"][0]["fit_factor"] > 1.0 and 0 < fast["tried"][0]["share_42"]["orderer"] <= 1.0
    guards = {t["round_worlds"]: t["guard_vcpu_h"] for t in D.size_plan(timing(60.0, 100))["tried"]}
    assert list(guards) == [16, 14, 12] and guards[16] > guards[14] > guards[12] > D.ALLOWANCE
    assert not D.size_plan(timing(60.0, 100))["run"] and D.size_plan(timing(60.0, 100))["round_worlds"] is None
    for s in (14.0, 16.0, 18.0, 20.0, 22.0):  # a cut lands where the guard first fits
        p = D.size_plan(timing(s, 100))
        if p["run"]:
            assert p["guard_vcpu_h"] <= D.ALLOWANCE and all(t["guard_vcpu_h"] > D.ALLOWANCE for t in p["tried"][:-1])


def test_the_preregistration_document_is_stable() -> None:
    import json

    doc = D.document()
    assert json.loads(json.dumps(doc)) == doc
    assert doc["records"]["rounds12_digest"] == D.R12_DIGEST and doc["records"]["s2_fit_counts"] == D.s2_fit_counts()
    assert len(doc["worlds"]["round"]) == 16


def test_the_counts_check_reads_the_12_producer_counts_as_they_are() -> None:
    """EXP-0172 v1's refusal: `rb_dagger.aggregate`'s `train` / `held` count the 12-producer files only; the check
    compares them with `s2`'s fit as they are (v1 subtracted round A from them a second time)."""
    s2 = D.s2_fit_counts()
    counts = {"train": dict(s2["train"]), "held": dict(s2["held"]),  # v1's fit counts, as recorded
              "round_a": {"train": {"orderer": 65661, "producer": 14742}, "held": {"orderer": 11107, "producer": 2100}}}
    assert D.counts_problems(counts) == []
    old = {k: {kk: counts[k][kk] - counts["round_a"][k][kk] for kk in counts[k]} for k in ("train", "held")}
    assert D.counts_problems(old | {"round_a": counts["round_a"]})  # the old double subtraction fails
    assert D.counts_problems(dict(counts, train={"orderer": 1, "producer": 1}))


def test_the_resume(tmp_path: Path) -> None:
    """v2 resumes on v1's kept files by hash: an empty directory names every pinned file; the resume's size (the gate
    and the two V reads only) is inside its allowance."""
    bad = D.resume_problems(tmp_path)
    assert len(bad) == len(D.RESUME_PINS) + 1 and all("missing" in b for b in bad[:-1])
    plan = D.resume_size({"jobs": []})
    assert plan["plays"] == 45 and plan["run"] and plan["guard_vcpu_h"] <= D.RESUME_ALLOWANCE
    assert D.document()["predecessor"] == D.V1
