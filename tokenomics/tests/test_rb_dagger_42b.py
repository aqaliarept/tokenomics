"""EXP-0173's round B at 42 (`train/rb_dagger_42b.py`, rebuild ruling 74): the labelled cycles (dense to 16, then every
eighth), a rollout's per-solve seconds and records, the per-row append (a stop loses only the rollouts still running),
the gate against `s3`'s recorded units, the prices from round A's pinned rows, and the size's cut order."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from tokenomics.train import rb_dagger as dg  # noqa: E402
from tokenomics.train import rb_dagger_42 as D  # noqa: E402
from tokenomics.train import rb_dagger_42b as B  # noqa: E402


def test_the_labelled_cycles() -> None:
    for key in ("a", "roundB:s3|w|1"):
        c = B.labelled_cycles(key, 100)
        assert c[:16] == list(range(1, 17))
        assert all(x % 8 == D.offset(key, 8) for x in c[16:]) and all(x > 16 for x in c[16:])
        assert len(c) in (26, 27) and c == sorted(set(c))


def test_the_jobs() -> None:
    js = B.round_jobs(D.worlds()["round"])
    assert len(js) == 16 and all(j["driver"] == "s3" and j["beta"] == 0.0 and j["slots"] == [1024, 128, 96]
                                 for j in js)
    assert [j["world"] for j in js] == [str(e.id) for e in D.worlds()["round"]]  # the interleaved cut order


def test_a_rollout_writes_every_solve(tmp_path: Path) -> None:
    p = B.REPO / B.S3
    if not p.exists() or p.stat().st_size < 10_000:  # a missing input fails: a skip must not count as green
        pytest.fail(f"{p} is not present (git lfs content)")
    e = [x for x in __import__("tokenomics.train.rb_imitation", fromlist=["x"]).train_list() if "-12-" in str(x.id)][0]
    j = B.round_jobs([e], 3)[0] | {"slots": None}
    r = B.record_b((j, str(tmp_path)))
    assert [s["cycle"] for s in r["solves"]] == [1, 2, 3] and all(s["seconds"] >= 0 for s in r["solves"])
    rec = dg.load_records(B._rec_path(tmp_path, j))
    assert {int(y["cycle"]) for _f, y in rec["producer"]} == {1, 2, 3}
    assert r["records"]["producer"] == len(rec["producer"]) and Path(r["es_work"]).exists()


def _job_ok(x: int) -> dict[str, Any]:
    if x == 3:
        raise RuntimeError("stop")
    return {"job_id": f"j{x}"}


def test_rows_are_appended_as_each_job_ends(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    seen: list[str] = []
    with pytest.raises(RuntimeError):
        B.pool_append(_job_ok, [1, 2, 3, 4], 1, path, lambda r: seen.append(r["job_id"]))
    assert [r["job_id"] for r in dg._read(path)] == ["j1", "j2"] and seen == ["j1", "j2"]


def _g(u: float, d: str = "d") -> dict[str, Any]:
    return {"units": u, "dead": False, "demand_digest": d}


def test_the_gate_against_s3s_recorded_units() -> None:
    s3 = {f"w{i}|1": _g(100.0) for i in range(4)}
    assert B.gate_reading({k: _g(101.0) for k in s3}, s3)["continue"]
    assert not B.gate_reading({k: _g(100.0) for k in s3}, s3)["continue"]
    diff = dict({k: _g(200.0) for k in s3}, **{"w0|1": _g(200.0, "x")})
    r = B.gate_reading(diff, s3)
    assert not r["continue"] and r["digest_differs"] == ["w0|1"]
    rec = B.s3_rows("gate")
    assert len(rec) == 4 and sum(r["units"] for r in rec.values()) == B.S3_GATE_SUM


def test_the_prices_and_the_cut_order(monkeypatch: pytest.MonkeyPatch) -> None:
    pr = B.prices()
    assert set(pr) == set(D.CLASSES) and pr["ws_wide|calm"]["solve_s"] > pr["ws_loaded|calm"]["solve_s"]
    p = B.size_plan()
    assert p["labelled_cycles"] in (26, 27) and p["guard_vcpu_h"] == pytest.approx(1.5 * p["estimate_vcpu_h"], abs=2e-3)
    assert [t["round_worlds"] for t in p["tried"]] == [16, 14][:len(p["tried"])]
    monkeypatch.setattr(B, "ALLOWANCE", 0.1)
    q = B.size_plan()
    assert not q["run"] and q["round_worlds"] is None and [t["round_worlds"] for t in q["tried"]] == [16, 14, 12]
    g = [t["guard_vcpu_h"] for t in q["tried"]]
    assert g[0] > g[1] > g[2]


def test_the_preregistration_document_is_stable() -> None:
    import json

    doc = B.document()
    assert json.loads(json.dumps(doc)) == doc and doc["dense_to"] == 16 and doc["s3_gate_sum"] == 48734.0
    assert len(doc["round_worlds"]) == 16 and doc["records"]["round_a"] == D.RESUME_RECORDS
