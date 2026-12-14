"""add-gate-v4 rulings 5 / 6, task 3.6 (`eval/gate_v4_routing.py`): the arm-free play equals `gate_rebuilt.play` (its
source pinned), a configuration off the gate job's is a contract failure, the plan (one constant arm list, longest
first), `o:mwwk:inputs` routes the producers' orders whole and the consumers' by `s6` (dispatch checked per agent in a
played episode), and ruling 5's label (`undefined` without a labeller value or a positive gap)."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("duckdb")

from tokenomics.eval import gate_cli as g  # noqa: E402
from tokenomics.eval import gate_rebuilt as grb  # noqa: E402
from tokenomics.eval import gate_v4_routing as M  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
# inputs named literally (the suite selector ships their LFS content to a worker)
REGISTRY = REPO / "experiments/EXP-0180-gate-v4-rejudge/artifacts/worlds_v4_draft.json"
EP12 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts/rep12/episodes.csv"
EP42 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts/rep42/episodes.csv"
SPEC12 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts/rep12/spec.json"
SPEC42 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts/rep42/spec.json"
LAB_ROWS = REPO / "experiments/EXP-0182-gate-v4-labeller/artifacts/rows.jsonl"
S6 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt"
HEAD = REPO / "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt"
PLAY_SHA256 = "c8289bf50a30258df1153c590488b65bc35b0b21d5db8fcb43b8b6b6896c21a0"


@pytest.fixture(scope="module", autouse=True)
def _content() -> None:
    for p in (REGISTRY, EP12, EP42, S6, HEAD):
        if p.read_bytes()[:40].startswith(b"version https://git-lfs"):
            pytest.skip(f"{p.name} is an LFS pointer here")


def _job(horizon: int, arm: str | None) -> dict:
    job = next(j for j in M.plan(horizon=horizon, limit=1, sizes=(12,)) if j["arm"] == "o:sampled")
    return job | {"arm": arm}


def test_the_arm_free_play_is_gate_rebuilts(monkeypatch: pytest.MonkeyPatch) -> None:
    assert hashlib.sha256(inspect.getsource(grb.play).encode()).hexdigest() == PLAY_SHA256
    job = _job(4, None)
    g._init_worker(4, None, None, (str(S6), str(HEAD)))
    ref = g.run_job(job)
    monkeypatch.setattr(grb, "play", M.arm_play)
    g._init_worker(4, None, None, (str(S6), str(HEAD)))
    mine = g.run_job(job)
    assert "check" not in ref and ref == mine


def test_a_world_off_the_gate_job_is_a_contract_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(grb, "play", M.arm_play)
    g._init_worker(2, None, None, (str(S6), str(HEAD)))
    row = g.run_job(_job(2, "o:sampled") | {"config_digest": "0" * 64})
    assert row["check"] == "config_digest"


def test_the_plan() -> None:
    jobs = M.plan()
    assert M.ARMS == ("o:sampled", "o:argmax_whole", "o:mwwk:inputs", "o:mwwk")
    assert len(jobs) == 4 * 23 and len({j["key"] for j in jobs}) == len(jobs)
    secs = [M.SECONDS[(int(j["size"]), j["regime"])] for j in jobs]
    assert secs == sorted(secs, reverse=True)
    assert {(j["world"], j["episode"]) for j in jobs if j["arm"] == "o:mwwk"} == {
        (r["world"], r["episode"]) for r in map(json.loads, LAB_ROWS.read_text().splitlines())
        if r["kind"] == "labeller"}


class _Env:
    def __init__(self) -> None:
        self._role = {"order_c1__3": ("order", "c1__3"), "order_p7__2": ("order", "p7__2"),
                      "order_p7": ("order", "p7"), "prod_p7": ("prod", "p7")}

        class S:
            producer_ids = ("p7", "p8")

        self.spec_ = S()


def test_the_producers_agents() -> None:
    env: Any = _Env()
    assert [M.producers_agent(env, a) for a in ("order_c1__3", "order_p7__2", "order_p7", "prod_p7")] == [
        False, True, True, False]


def test_mwwk_inputs_dispatches_consumers_to_s6(monkeypatch: pytest.MonkeyPatch) -> None:
    """In a played episode every consumer ordering agent acts by `s6`'s orderer (its action returned unchanged) and
    every producer's by `mww_keyed`; both kinds act."""
    from tokenomics.eval import routing_diagnostics as rd

    calls: dict[str, set] = {"s6": set(), "mwwk": set()}
    mww = rd.ordering_mww_keyed
    def mwwk(env: Any, a: str) -> Any:
        assert M.producers_agent(env, a), a
        calls["mwwk"].add(a)
        return mww(env, a)

    monkeypatch.setattr(rd, "ordering_mww_keyed", mwwk)
    orig = M.arm_order

    def spy(arm: str | None, order: Any) -> Any:
        def s6(env: Any, a: str) -> Any:
            assert not M.producers_agent(env, a), a
            calls["s6"].add(a)
            return order(env, a)

        return orig(arm, s6)

    monkeypatch.setattr(M, "arm_order", spy)
    monkeypatch.setattr(grb, "play", M.arm_play)
    g._init_worker(3, None, None, (str(S6), str(HEAD)))
    row = g.run_job(_job(3, "o:mwwk:inputs"))
    assert "check" not in row, row
    assert calls["s6"] and calls["mwwk"] and not calls["s6"] & calls["mwwk"]


def test_mwwk_inputs_routes_producer_orders_whole(tmp_path: Path) -> None:
    out = tmp_path / "run"
    M.run(out, "t-routing", 1, 3, "", True, 1, (12,), log=lambda s: None)
    rows = json.loads((out / "queries.json").read_text())["order_split.sql"]["rows"]
    mine = {r["order_kind"]: r for r in rows if r["arm"] == "routing:o:mwwk:inputs"}
    assert mine["replenishment"]["split_share"] == 0 and mine["consumer"]["split_share"] > 0
    assert all(r["split_share"] == 0 for r in rows if r["arm"] in ("routing:o:mwwk", "routing:o:sampled",
                                                                   "routing:o:argmax_whole"))
    assert M.main(["--mode", "recompute", "--out-dir", str(out)]) == 0  # reading, dataset and both queries
    q = json.loads((out / "queries.json").read_text())
    q["order_split.sql"]["rows"][0]["routings"] += 1
    (out / "queries.json").write_text(json.dumps(q))
    assert M.main(["--mode", "recompute", "--out-dir", str(out)]) == 2  # a query differing from queries.json


def _cells(sampled: tuple[float, list], mwwk: float, argmax_clears: bool = True) -> dict:
    def cell(margin: float) -> dict:
        return {"margin": margin, "labeller": 1.1, "gap": 0.07, "arms": {
            "o:sampled": {"clears": sampled[0] >= margin and not sampled[1], "gap_closed": 0.1},
            "o:argmax_whole": {"clears": argmax_clears, "gap_closed": 1.0},
            "o:mwwk:inputs": {"clears": False, "gap_closed": mwwk},
            "o:mwwk": {"clears": False, "gap_closed": 0.2}}}
    return {"42:calm": cell(1.05), "42:shocked": cell(1.10)}


def test_the_label() -> None:
    assert M._label(_cells((1.2, []), 0.0))[0] == "decode"
    assert M._label(_cells((1.2, ["w"]), 0.6))[0] == "orderer"
    assert M._label(_cells((1.0, []), 0.4))[0] == "not_routing"  # o:argmax_whole clearing never decides
    c = _cells((1.0, []), 0.6)
    c["42:shocked"]["arms"]["o:mwwk"] = {"undefined": True}
    assert M._label(c)[0] == "undefined"
    for gap, lab in ((0.0, 1.1), (-0.02, 1.1), (None, None)):  # no positive gap, or no labeller value: undefined
        c = _cells((1.0, []), 0.6)
        c["42:calm"] |= {"gap": gap, "labeller": lab}
        assert M._label(c)[0] == "undefined", (gap, lab)
    c = _cells((1.2, []), 0.0)
    c["42:calm"] |= {"gap": None, "labeller": None}
    assert M._label(c)[0] == "decode"  # decode needs no labeller
