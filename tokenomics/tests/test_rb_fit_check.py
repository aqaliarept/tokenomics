"""Rebuild ruling 85 (`eval/rb_fit_check.py`): the routers and the intermediate tier's hook fire where they should (the
start router never after cycle 15, the inputs router never on a consumer's order), n_x equals the cycle on the
intermediate tier, the three queries agree with the rows, recompute, a stale work directory cleared on resume,
`hold_12`'s clauses and the pre-stated label."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("duckdb")

from tokenomics.eval import rb_fit_check as M  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
# inputs named literally (the suite selector ships their LFS content to a worker)
S6 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt"
HEAD = REPO / "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt"
V12 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/v12_rows.jsonl"
V42 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/v42_rows.jsonl"
LAB12 = REPO / "experiments/EXP-0166-rb-receipts-v-read/artifacts/run/read/rows.jsonl"
LAB42 = REPO / "experiments/EXP-0166-rb-receipts-v-read/artifacts/run42/read/rows.jsonl"
ROWS184 = REPO / "experiments/EXP-0184-rb-start-check/artifacts/rows.jsonl"


@pytest.fixture(scope="module", autouse=True)
def _content() -> None:
    for p in (S6, HEAD, V12, V42, LAB12, LAB42, ROWS184):
        if p.read_bytes()[:40].startswith(b"version https://git-lfs"):
            pytest.skip(f"{p.name} is an LFS pointer here")


@pytest.fixture(scope="module")
def dry(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("fit") / "run"
    js = M.jobs(18, (12,), 1, ("start:fit", "fit:inputs", "msplit", "mid:follow"))
    assert M.run(out, js, 1, "", True, str(S6), str(HEAD), Path("/nonexistent"), log=lambda s: None) == 0
    return out


def _rows(out: Path) -> dict[str, dict]:
    return {r["arm"]: r for r in map(json.loads, (out / "rows.jsonl").read_text().splitlines())}


def test_routers_and_hook_fire_where_they_should(dry: Path) -> None:
    r = _rows(dry)
    assert r["start:fit"]["route"]["routed"] > 0 and r["start:fit"]["route"]["routed_after_15"] == 0
    assert r["start:fit"]["route"]["own"] > 0  # s6's orderer after cycle 15
    assert r["fit:inputs"]["route"]["routed_consumer"] == 0 and r["fit:inputs"]["route"]["routed_after_15"] > 0
    assert r["msplit"]["route"]["own"] == 0 and r["msplit"]["route"]["routed_consumer"] > 0
    h = r["mid:follow"]["hook"]
    assert h["tier"] == "intermediate" and h["tier_changed"] > 0 and r["mid:follow"]["route"]["routed"] == 0
    assert {c for c, _ in h["n_seen"]} == set(range(1, 19))
    assert all(ns == [min(c, 14)] for c, ns in h["n_seen"])
    for arm in ("start:fit", "fit:inputs", "msplit"):
        assert r[arm]["hook"]["tier_calls"] == 0
    assert json.loads((dry / "reading.json").read_text())["status"] == "valid"


def test_the_queries_agree_with_the_rows_and_recompute(dry: Path) -> None:
    q = json.loads((dry / "queries.json").read_text())["this"]
    for arm, row in _rows(dry).items():
        units = sum(float(x["units"]) for x in q["fill_by_placement.sql"] if M.arm_of_key(x["job_key"]) == arm)
        assert units == float(row["units"]), arm
        match = [x for x in q["stock_order_match.sql"] if M.arm_of_key(x["job_key"]) == arm]
        assert match and all(float(x["matched"]) <= float(x["colocatable"]) + 1e-9 for x in match)
        assert {x["tier"] for x in match} <= {"intermediate", "final"}
    doc = json.loads((dry / "reading.json").read_text())
    assert any(k.split("|")[2] == "msplit" for k in doc["match"])
    assert M.main(["--mode", "recompute", "--out-dir", str(dry)]) == 0


def test_a_stale_work_dir_is_cleared_on_resume(tmp_path: Path) -> None:
    js = M.jobs(12, (12,), 1, ("fit",))
    out = tmp_path / "run"
    ev = out / "events"
    r = M.play(js[0], str(ev), str(S6), str(HEAD), M.DATASET)  # the tables, no row (a kill before the row)
    assert Path(r["es_work"]) == M.work_dir(ev, js[0], str(S6)) and Path(r["es_work"]).exists()
    assert M.run(out, js, 1, "", True, str(S6), str(HEAD), Path("/nonexistent"), log=lambda s: None) == 0
    (row,) = map(json.loads, (out / "rows.jsonl").read_text().splitlines())
    from tokenomics.eval import rb_start_check as SC

    con = SC._connect(ev / "dataset")
    eid = int(row["es_episode_id"])
    assert con.execute(f"SELECT count(*) FROM episodes WHERE episode_id = {eid}").fetchone()[0] == 1


def test_the_label() -> None:
    def L(lift: dict, hold: dict, u: dict | None = None) -> tuple:
        base = {a: False for a in M.DECIDING}
        return M.label(base | lift, base | hold, {"fit:inputs": 1.0, "fit": 2.0} | (u or {}))[:2]

    T = True
    assert L({"fit": T}, {"fit": T}) == ("route_fits", "fit")
    assert L({"fit": T, "fit:inputs": T}, {"fit": T, "fit:inputs": T}, {"fit:inputs": 3.0}) == ("route_fits",
                                                                                                 "fit:inputs")
    assert L({"mid:follow": T}, {"mid:follow": T}) == ("stock_follows", "mid:follow")
    assert L({"mid:follow": T, "fit": T}, {"mid:follow": T, "fit": T}) == ("both_lift", None)
    assert L({"start:fit": T}, {}) == ("start_only", None)
    assert L({}, {"fit": T}) == ("fit_neither", None)
    assert L({"fit": T}, {}) == ("unnamed", None)  # lifts at 42, does not hold at 12
    assert L({"fit": T, "mid:follow": T}, {"fit": T}) == ("route_fits", "fit")  # mid:follow lifts but does not qualify


def test_msplit_never_decides() -> None:
    assert "msplit" not in M.DECIDING and "msplit" in M.READ


def test_own_equals_s6s_exp0179_row(tmp_path: Path) -> None:
    from tokenomics.eval import rb_start_check as SC

    (j,) = [x for x in M.jobs(None, (12,), None, ("own",))]
    r = M.play(j, str(tmp_path), str(S6), str(HEAD), "t-fit")
    assert SC.own_fields(r) == SC.own_fields(SC.s6_rows()[M._key(j)])
