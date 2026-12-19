"""Rebuild ruling 84 (`eval/rb_start_check.py`): the seed's count n_x equals the true cycle on played states (to 14),
the seed / floor values from own state, the start router only in cycles 1 to 15 and only for producers' agents,
`own` equal to `s6`'s EXP-0179 row, the two queries against the rows, the lift tests and the pre-stated label."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("duckdb")

from tokenomics.eval import rb_start_check as M  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
# inputs named literally (the suite selector ships their LFS content to a worker)
S6 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt"
HEAD = REPO / "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt"
V12 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/v12_rows.jsonl"
V42 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/v42_rows.jsonl"
LAB12 = REPO / "experiments/EXP-0166-rb-receipts-v-read/artifacts/run/read/rows.jsonl"
LAB42 = REPO / "experiments/EXP-0166-rb-receipts-v-read/artifacts/run42/read/rows.jsonl"
MAN179 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/events/manifest.json"


@pytest.fixture(scope="module", autouse=True)
def _content() -> None:
    for p in (S6, HEAD, V12, V42, LAB12, LAB42, MAN179):
        if p.read_bytes()[:40].startswith(b"version https://git-lfs"):
            pytest.skip(f"{p.name} is an LFS pointer here")


@pytest.fixture(scope="module")
def dry(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Three arms on one V-12 world-episode at horizon 18 (the router's cut at 15 inside it), recorded."""
    out = tmp_path_factory.mktemp("start") / "run"
    js = M.jobs(18, (12,), 1, ("start:rule", "start:seed", "start:floor", "start:route"))
    assert M.run(out, js, 1, "", True, str(S6), str(HEAD), Path("/nonexistent"), log=lambda s: None) == 0
    return out


def _rows(out: Path) -> dict[str, dict]:
    return {r["arm"]: r for r in map(json.loads, (out / "rows.jsonl").read_text().splitlines())}


def test_n_x_is_the_cycle_played(dry: Path) -> None:
    seen = _rows(dry)["start:seed"]["hook"]["n_seen"]
    assert {c for c, _ in seen} == set(range(1, 19))  # every producing turn, from cycle 1
    assert all(ns == [min(c, M.HISTORY_CAP)] for c, ns in seen)
    assert M.n_seen_problems(list(_rows(dry).values())) == []


def test_hooks_and_router_fired_where_they_should(dry: Path) -> None:
    r = _rows(dry)
    for arm in ("start:rule", "start:seed", "start:floor"):
        assert r[arm]["hook"]["final_changed"] > 0 and r[arm]["route"]["routed"] == 0
    assert r["start:route"]["hook"]["final_calls"] == 0
    assert r["start:route"]["route"]["routed"] > 0 and r["start:route"]["route"]["producers_after"] > 0
    assert json.loads((dry / "reading.json").read_text())["status"] == "valid"


def test_the_queries_agree_with_the_rows(dry: Path) -> None:
    q = json.loads((dry / "queries.json").read_text())["this"]
    rows = {M.arm_of_key(r["job_key"]): r for r in q[M.FILL_QUERY]}
    for arm, row in _rows(dry).items():
        units = sum(float(x["units"]) for x in q[M.FILL_QUERY] if M.arm_of_key(x["job_key"]) == arm)
        ordered = sum(float(x["ordered"]) for x in q[M.FILL_QUERY]
                      if M.arm_of_key(x["job_key"]) == arm)
        assert units == float(row["units"]) and ordered == float(row["gate_row"]["ordered_units"]), arm
        placed = sum(float(x["value"]) for x in q[M.STARTUP_QUERY]
                     if M.arm_of_key(x["job_key"]) == arm and x["measure"] == "consumer_units")
        assert placed == ordered, arm
    assert set(rows) == {"start:rule", "start:seed", "start:floor", "start:route"}
    assert M.main(["--mode", "recompute", "--out-dir", str(dry)]) == 0
    arms = json.loads((dry / "reading.json").read_text())["arms"]
    assert set(next(iter(arms["start:seed"]["gain_by_block"].values()))) == {"1-15", "16-end"}
    assert arms["start:seed"]["base"] == "start:rule" and "gain_by_block_over_base" in arms["start:seed"]
    assert arms["start:route"]["base"] == "s6" and not arms["start:rule"]["deciding"]


def test_own_equals_s6s_exp0179_row(tmp_path: Path) -> None:
    (j,) = [x for x in M.jobs(None, (12,), None, ("own",))]
    r = M.play(j, str(tmp_path), str(S6), str(HEAD), "t-start")
    ref = M.s6_rows()[M._key(j)]
    assert M.own_fields(r) == M.own_fields(ref)
    assert "gate_row" in M.own_fields(r) and "capacity" in M.own_fields(r)


def test_a_stale_work_dir_is_cleared_on_resume(tmp_path: Path) -> None:
    """A play killed after its tables were written but before its row: the resume deletes them and plays again, so no
    table holds the episode twice."""
    js = M.jobs(12, (12,), 1, ("start:floor",))
    out = tmp_path / "run"
    ev = out / "events"
    r = M.play(js[0], str(ev), str(S6), str(HEAD), M.DATASET)  # the tables, no row
    assert Path(r["es_work"]) == M.work_dir(ev, js[0], str(S6)) and Path(r["es_work"]).exists()
    assert M.run(out, js, 1, "", True, str(S6), str(HEAD), Path("/nonexistent"), log=lambda s: None) == 0
    (row,) = map(json.loads, (out / "rows.jsonl").read_text().splitlines())
    con = M._connect(ev / "dataset")
    eid = int(row["es_episode_id"])
    assert con.execute(f"SELECT count(*) FROM episodes WHERE episode_id = {eid}").fetchone()[0] == 1
    placed = con.execute(f"SELECT sum(quantity) FROM order_placed WHERE episode_id = {eid} AND kind = 'consumer'"
                         ).fetchone()[0]
    assert float(placed) == float(row["gate_row"]["ordered_units"])


def _view(rows: list[tuple[int, int, float]], declared: list[tuple[int, int, int, tuple, float]]) -> tuple[Any, Any]:
    """rows: (product, input, units); declared: (product, derived demand, declarers, history, mean)."""
    prods = sorted({p for p, _, _ in rows})
    ins = sorted({g for _, g, _ in rows})
    view = SimpleNamespace(product_rows=[SimpleNamespace(product=p) for p in prods],
                           input_rows=[SimpleNamespace(input_product=g) for g in ins],
                           relations=SimpleNamespace(product_input_required={
                               (prods.index(p), ins.index(g)): u for p, g, u in rows}))
    market = SimpleNamespace(declared=[SimpleNamespace(product=p, derived_demand=d, declarers=n, placed_history=h,
                                                       placed_mean=m) for p, d, n, h, m in declared])
    return view, market


def test_the_share_and_the_seed_from_own_state() -> None:
    pad = (0,) * 11
    view, market = _view([(5, 2, 2.0), (6, 3, 1.0), (7, 2, 1.0)],
                         [(5, 40, 4, pad + (10, 20, 30), 20.0),  # n = 3
                          (6, 10, 2, (0,) * 14, 0.0),  # no placed demand: no share, no seed
                          (7, 9, 3, pad + (0, 6, 0), 2.0)])  # n = 3 (zeros inside the series count)
    share, seeded, ns = M.shares(view, market)
    assert ns == [3, 3] and 3 not in share
    assert share[2] == pytest.approx(40 / 4 * 2 + 9 / 3 * 1)
    assert seeded[2] == pytest.approx(0.7 ** 2 * (20 + 3))
    full = SimpleNamespace(product=5, derived_demand=1, declarers=1, placed_history=(1,) * 14, placed_mean=1.0)
    assert M.cycles_played(full) == 14 and M.seed_weight(14) == 0.0 and M.seed_weight(1) == 1.0


def _r(units: float, dead: bool = False) -> dict:
    return {"units": units, "dead": dead}


def test_lift_at_42() -> None:
    keys = [f"w{i}|1" for i in range(9)]
    s6 = {k: _r(100) for k in keys}
    lab = {k: _r(110) for k in keys}
    fill = {k: {40: (10.0, 10.0)} for k in keys}
    arm = {k: _r(106 if i < 7 else 99) for i, k in enumerate(keys)}  # closes (42 - 2) / 90 = 0.44
    assert not M.lift_42(arm, s6, s6, lab, fill, fill, keys)["lifts"]
    arm = {k: _r(107 if i < 7 else 99) for i, k in enumerate(keys)}  # (49 - 2) / 90 = 0.52, 7 ahead
    assert M.lift_42(arm, s6, s6, lab, fill, fill, keys)["lifts"]
    rule = {k: _r(103) for k in keys}  # against the rule: (47 - 27) / 90 = 0.22, the gap stays s6's
    r = M.lift_42(arm, rule, s6, lab, fill, fill, keys)
    assert not r["lifts"] and r["gap"] == 90 and r["closed"] == pytest.approx((47 - 27) / 90)
    assert not M.lift_42(arm, {k: v for k, v in rule.items() if k != keys[0]}, s6, lab, fill, fill, keys)["lifts"]
    late = {k: {40: (10.0, 9.9)} for k in keys}  # late fill 0.99 vs s6's 1.0: below by more than 0.005
    assert not M.lift_42(arm, s6, s6, lab, late, fill, keys)["lifts"]
    arm[keys[0]] = _r(107, dead=True)
    assert not M.lift_42(arm, s6, s6, lab, fill, fill, keys)["lifts"]


def test_the_label() -> None:
    def L(seed: tuple, floor: tuple, route: tuple, both: tuple, u: tuple = (100.0, 100.0)) -> tuple:
        lifts = {"start:seed": dict(zip((42, 12), seed)), "start:floor": dict(zip((42, 12), floor)),
                 "start:route": dict(zip((42, 12), route)), "start:seed+route": dict(zip((42, 12), both))}
        return M.label(lifts, {"start:seed": u[0], "start:floor": u[1]})[:2]

    T, F = True, False
    assert L((T, T), (F, F), (F, F), (F, F)) == ("start_seed", "start:seed")
    assert L((F, F), (T, T), (F, F), (F, F)) == ("start_seed", "start:floor")
    assert L((T, T), (T, T), (F, F), (F, F), (100.4, 100.0)) == ("start_seed", "start:floor")  # within 0.5%
    assert L((T, T), (T, T), (F, F), (F, F), (101.0, 100.0)) == ("start_seed", "start:seed")
    assert L((F, F), (F, F), (T, F), (F, F)) == ("start_route", None)
    assert L((F, F), (F, F), (F, F), (T, T)) == ("start_route", None)
    assert L((F, F), (F, F), (F, F), (F, F)) == ("start_neither", None)
    assert L((T, F), (F, F), (F, F), (F, F)) == ("unnamed", None)
    assert L((T, F), (F, F), (T, F), (F, F)) == ("unnamed", None)
