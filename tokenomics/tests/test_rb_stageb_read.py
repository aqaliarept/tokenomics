"""The stage-B teacher's V read (rebuild ruling 53): jobs, read 2, the death clause, the labeller rule, a dry run."""

from __future__ import annotations

import json

import pytest

from tokenomics.eval import rb_stageb_read as sb
from tokenomics.eval import rb_teacher_read as tr


def _row(world: str, ep: int, arm: str, units: float, dead: bool = False, cap: float = 100.0, size: int = 12,
         part: str = "V", regime: str = "calm") -> dict:
    return {"job_id": f"{arm}|{world}|{ep}", "kind": "x", "arm": arm, "world": world, "episode": ep, "size": size,
            "part": part, "regime": regime, "units": units, "dead": dead, "capacity": {"cap_end": cap}}


def _plan(rows: list[dict]) -> list[dict]:
    return [{k: r[k] for k in ("job_id", "arm", "part", "size", "world", "episode", "regime")} |
            {"kind": "teacher_b" if r["arm"] == sb.ARM else "member" if r["arm"].startswith("ref:") else "teacher",
             "family": "ws_loaded"} for r in rows]


def test_read_two_pairs_per_world_and_reads_by_3_se() -> None:
    b, p = {}, {}
    for i, d in enumerate((100.0, 120.0, 90.0, 110.0)):
        b[f"w{i}|1"] = _row(f"w{i}", 1, sb.ARM, 1000 + d, cap=120)
        p[f"w{i}|1"] = _row(f"w{i}", 1, sb.PRESENT, 1000)
    plan = _plan(list(b.values()))
    r2 = sb.read_two(b, p, plan)
    assert r2["calm"]["label"] == "ahead" and r2["calm"]["worlds"] == 4
    assert r2["calm"]["working_capacity"]["plain_mean"] == pytest.approx(1.2)
    assert r2["calm"]["working_capacity"]["gate_order"] == pytest.approx(1.0) and r2["calm"]["working_capacity"]["not_lower"]
    assert r2["shocked"]["label"] == "undefined"
    b2 = {k: dict(v, units=v["units"] - 2000, capacity={"cap_end": 90}) for k, v in b.items()}
    r2 = sb.read_two(b2, p, plan)
    assert r2["calm"]["label"] == "behind" and not r2["calm"]["working_capacity"]["not_lower"]


def test_a_panel_world_is_the_mean_of_its_episodes() -> None:
    b = {f"p0|{e}": _row("p0", e, sb.ARM, 1000 + 10 * e, part="panel", regime="shocked") for e in (1, 2, 3)}
    b |= {f"p1|{e}": _row("p1", e, sb.ARM, 1000, part="panel", regime="shocked") for e in (1, 2, 3)}
    p = {k: _row(v["world"], v["episode"], sb.PRESENT, 1000, part="panel", regime="shocked") for k, v in b.items()}
    r2 = sb.read_two(b, p, _plan(list(b.values())))
    assert r2["shocked"]["worlds"] == 2 and r2["shocked"]["world_episodes"] == 6
    assert r2["shocked"]["d"] == pytest.approx((20.0 + 0.0) / 2)


def test_the_death_clause() -> None:
    rows = [_row("w0", 1, sb.ARM, 10, dead=True), _row("w0", 1, "ref:m1", 900), _row("w0", 1, "ref:m2", 800),
            _row("w1", 1, sb.ARM, 10, dead=True), _row("w1", 1, "ref:m1", 5, dead=True),
            _row("w2", 1, sb.ARM, 10, dead=True, size=42), _row("w2", 1, "ref:m1", 5, dead=True, size=42)]
    present = {"w1|1": _row("w1", 1, sb.PRESENT, 5, dead=True), "w2|1": _row("w2", 1, sb.PRESENT, 400, size=42)}
    d = sb.death_clause(rows, present, _plan(rows))
    assert d["killed"] == ["w0|1", "w2|1"] and not d["holds"]  # w1: everyone died; w2 at 42: the present teacher lived


def test_the_labeller_names_the_failing_clause() -> None:
    ok2 = {c: {"label": "level", "working_capacity": {"not_lower": True}} for c in ("calm", "shocked")}
    assert sb.labeller({"licence": "secondary_rule"}, ok2, {"holds": True})["labeller"] == "stage_b"
    lab = sb.labeller({"licence": "none"}, ok2 | {"shocked": {"label": "behind", "working_capacity": {"not_lower": True}}},
                      {"holds": True})
    assert lab["labeller"] == "present"
    assert lab["failing"] == ["read 1 licenses (teacher_ahead or secondary_rule)", "read 2 shocked: not behind"]


def test_the_renamed_rows_put_the_stage_b_arm_in_the_deciding_place() -> None:
    rows = [_row("w0", 1, sb.ARM, 10), _row("w0", 1, sb.PRESENT, 9), _row("w0", 1, sb.TWIN_B, 10), _row("w0", 1, "ref:m", 8)]
    rr, rp = sb._renamed(rows, _plan(rows))
    assert sorted(r["arm"] for r in rr) == sorted([tr.DECIDING, tr.TWIN, "ref:m"])
    assert {r["job_id"] for r in rr} == {f"{tr.DECIDING}|w0|1", f"{tr.TWIN}|w0|1", "ref:m|w0|1"}
    assert next(r for r in rr if r["arm"] == tr.DECIDING)["units"] == 10


def _have_inputs() -> bool:
    return not tr.input_problems(names=[n for n in tr.INPUTS if n != "gate_episodes"]) and \
        (sb.REPO / sb.EXP0160_ROWS[0]).exists() and not (sb.REPO / sb.EXP0160_ROWS[0]).read_bytes()[:40].startswith(
            b"version https://git-lfs")


def test_the_jobs_and_their_classes() -> None:
    if not _have_inputs():
        pytest.skip("EXP-0156 / EXP-0160 records are not present (git lfs pull)")
    js = sb.jobs_for(tr.sample(), tr.HORIZON, tr.combination())
    counts: dict[str, int] = {}
    for j in js:
        counts[sb.class_of(j)] = counts.get(sb.class_of(j), 0) + 1
    assert counts["12/V/invest:utilg"] == counts["12/V/rb_teacher"] == 16
    assert counts["12/panel/invest:utilg"] == counts["12/panel/rb_teacher"] == 12
    assert counts["42/V/invest:utilg"] == 6 and counts["42/panel/invest:utilg"] == 3
    assert not any(k.startswith("42/") and k.endswith(("rb_teacher", sb.TWIN_B)) for k in counts)
    assert counts["12/V/" + sb.TWIN_B] == 1 and counts["12/panel/" + sb.TWIN_B] == 1
    assert counts["12/V/member"] == 64 and not any(k.startswith("42/") and k.endswith("/member") for k in counts)
    m_rows, m_plan = sb.exp0160_members_42([j for j in js if j["kind"] == "teacher_b"])
    assert len(m_rows) == len(m_plan) == 45  # EXP-0160's 42-producer member rows, by hash (DEVIATIONS)
    plan = sb.size_plan(js, 0.0)
    assert plan["phases"] == "12 then 42" and plan["to_director"]
    assert set(counts) <= set(sb.PRICES) | {k for k in counts if k.endswith("/member")}
    assert all(k in sb.PRICES for k in counts)


def test_a_dry_run_and_its_recompute(tmp_path) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("scipy")
    if not _have_inputs():
        pytest.skip("EXP-0156 / EXP-0160 records are not present (git lfs pull)")
    out = tmp_path / "dry"
    assert sb.main(["--mode", "run", "--dry-run", "--worlds", "V-12:1", "--episodes", "1", "--horizon", "12",
                    "--out-dir", str(out)]) == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["status"] == "valid" and doc["who_labels_dagger"]["labeller"] in ("stage_b", "present")
    assert doc["reported"]["12/calm"]["restore_sources"]
    assert sb.main(["--mode", "recompute", "--out-dir", str(out)]) == 0
