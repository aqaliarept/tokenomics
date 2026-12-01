"""R9 ruling 18 (add-gate-v3 task 15.5): wave 2's extra members derived from the membership probe's rows, the list
reproducing from the rows, the report (random rows, saturation), and the screen taking the pinned list."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tokenomics.eval import prescreen as p
from tokenomics.eval import wave2_extra as w
from tokenomics.eval.gate import EpisodeRow, row_to_dict
from tokenomics.eval.registry import DEVELOPMENT, Registry, load_registry
from tokenomics.eval.roster import WAVE2_ALWAYS_R9, Roster, RosterMember, contract_for, is_stochastic

PAIRS = (("entity_planner", "round_robin"), ("entity_planner", "random"), ("stock_aware", "proportional"),
         ("random", "random"), ("random", "proportional"), (p.K5, "makeable_split"), (p.K5, "makeable_weighted_whole"))


def _registry(tmp: Path) -> tuple[Registry, Path]:
    """A dry draft with 12- and 42-producer development gate worlds (stub pre-screen, every candidate kept)."""
    out = tmp / "pre"

    def run(job: dict) -> dict[str, str]:
        row = row_to_dict(EpisodeRow(
            world=job["world"], size=job["size"], regime=job["regime"], episode=job["episode"], subject=job["subject"],
            replicate=job["replicate"], units=80.0, dead=False, demand_digest=f"d-{job['world']}-{job['episode']}",
            r_start=1.0, r_end=0.9, consumer_fill_rate={"c0": 0.8}, ordered_units=100.0, fulfilled_units=80.0))
        return {**row, **{c: job[c] for c in ("fund_mechanism", "partial_delivery") if c in job}}

    assert p.run(out, workers=1, horizon=12, dry_run=True, splits=["development"], sizes=[12, 42], regimes=["calm"],
                 scale=8, run_job_fn=run, log=lambda s: None) == 0
    p.write_draft(out / p.SELECTION_FILE, tmp / "d.json", allow_dry_run=True)
    return load_registry(tmp / "d.json"), tmp / "d.json"


def _roster(tmp: Path) -> tuple[Roster, Path]:
    roster = Roster(name="roster-v3-test", replicates=2, members=tuple(
        RosterMember(a, o, contract_for(a, o), is_stochastic(a, o)) for a, o in PAIRS))
    path = tmp / "roster.json"
    path.write_text(roster.to_json())
    return roster, path


def _rows(reg: Registry, roster: Roster, units: dict[str, float], path: Path, **override: object) -> Path:
    with path.open("w") as fh:
        for e in reg.gate_worlds(DEVELOPMENT):
            if e.size != 42:
                continue
            for m in roster.member_ids:
                u = units.get(m, 50.0)
                fh.write(json.dumps({"world": e.id, "member": m, "horizon": 100, "tag": "", "replicate": 0,
                                     "episode": e.episode_seeds[0], "fund_mechanism": reg.fund_mechanism,
                                     "partial_delivery": reg.partial_delivery, "failure": None, "units": u,
                                     "dead": False, "ordered_units": 100.0, "fulfilled_units": min(u, 100.0)}
                                    | override) + "\n")
    return path


def test_the_list_follows_the_rule_and_reproduces_from_the_rows(tmp_path: Path) -> None:
    reg, reg_path = _registry(tmp_path)
    roster, roster_path = _roster(tmp_path)
    rows = _rows(reg, roster, {"random/random": 100.0, "entity_planner/random": 94.0, "stock_aware/proportional": 92.0},
                 tmp_path / "rows.jsonl")
    a = w.build([rows], reg_path, roster_path, 0.93)
    assert a == w.build([rows], reg_path, roster_path, 0.93)  # a pure function of the rows
    doc = json.loads(a)
    assert doc["members"] == ["entity_planner/random", "random/random"]  # 94 and 100 reach 0.93 x 100; 92 does not
    assert json.loads(w.build([rows], reg_path, roster_path, 0.95))["members"] == ["random/random"]
    out = tmp_path / "list.json"
    out.write_bytes(a)
    args = ["--rows", str(rows), "--registry", str(reg_path), "--roster", str(roster_path)]
    assert w.main(["--check", str(out), *args]) == 0
    out.write_bytes(a.replace(b'"entity_planner/random",', b""))
    assert w.main(["--check", str(out), *args]) == 2
    with pytest.raises(ValueError, match="one of"):
        w.build([rows], reg_path, roster_path, 0.9)


def test_ruling_18_reports_the_random_rows_and_saturation(tmp_path: Path) -> None:
    reg, reg_path = _registry(tmp_path)
    roster, roster_path = _roster(tmp_path)
    rows = _rows(reg, roster, {"random/random": 99.0, "entity_planner/random": 96.0, f"{p.K5}/makeable_split": 97.0},
                 tmp_path / "rows.jsonl")
    doc = json.loads(w.build([rows], reg_path, roster_path, 0.93))
    for d in doc["per_world"].values():
        assert d["best"]["member"] == "random/random" and d["best"]["fill"] == pytest.approx(0.99)
        assert d["best_random_producer"]["member"] == "random/random"
        assert d["best_random_router"]["member"] == "random/random"
        assert d["best_neither"]["member"] == f"{p.K5}/makeable_split"
    assert doc["saturated"] == sorted(doc["headroom"]) and all(h["ceiling"] == 0.95 for h in doc["headroom"].values())


def test_a_missing_failed_or_doubled_cell_is_refused(tmp_path: Path) -> None:
    reg, reg_path = _registry(tmp_path)
    roster, roster_path = _roster(tmp_path)
    rows = _rows(reg, roster, {}, tmp_path / "rows.jsonl")
    lines = rows.read_text().splitlines(keepends=True)
    rows.write_text("".join(lines[1:]))
    with pytest.raises(ValueError, match="missing"):
        w.build([rows], reg_path, roster_path, 0.93)
    rows.write_text("".join(lines + lines[:1]))
    with pytest.raises(ValueError, match="twice"):
        w.build([rows], reg_path, roster_path, 0.93)
    bad = _rows(reg, roster, {}, tmp_path / "bad.jsonl", failure={"check": "x"})
    with pytest.raises(ValueError, match="failed"):
        w.build([bad], reg_path, roster_path, 0.93)


def test_the_screen_takes_the_pinned_list(tmp_path: Path) -> None:
    """The listed member plays at 42 although it never wins at 12; the list's sha256 is pinned; without a list the pins
    carry no `wave2_extra` and W2 is ruling 17's set."""
    from tokenomics.eval.gate_cli import run_screen

    reg, reg_path = _registry(tmp_path)
    roster, roster_path = _roster(tmp_path)
    rows = _rows(reg, roster, {"random/random": 100.0}, tmp_path / "rows.jsonl")
    listed = tmp_path / "list.json"
    listed.write_bytes(w.build([rows], reg_path, roster_path, 0.93))
    seen: list[dict] = []

    def run(job: dict) -> dict[str, str]:
        seen.append(job)
        u = 100.0 if job["subject"] == "entity_planner/round_robin" else 50.0
        row = row_to_dict(EpisodeRow(
            world=job["world"], size=job["size"], regime=job["regime"], episode=job["episode"], subject=job["subject"],
            replicate=job["replicate"], units=u, dead=False, demand_digest=f"d-{job['world']}-{job['episode']}",
            r_start=1.0, r_end=0.9, consumer_fill_rate={"c0": 0.5}, ordered_units=200.0, fulfilled_units=u))
        return {**row, **{c: job[c] for c in ("fund_mechanism", "partial_delivery") if c in job}}

    kw = dict(horizon=12, workers=1, registry=reg, roster=roster, dry_run=True, member_waves="v3",
              worlds_per_family=1, episodes_per_world=1, run_job_fn=run, log=lambda s: None)
    run_screen(out_dir=tmp_path / "a", wave2_extra=str(listed), **kw)  # type: ignore[arg-type]
    spec = json.loads((tmp_path / "a" / "spec.json").read_text())
    pin = spec["pins"]["wave2_extra"]
    assert pin["members"] == ["random/random"] and pin["sha256"] == w.sha256_bytes(listed.read_bytes())
    assert pin["name"] == "list.json" and "path" not in pin
    w2 = spec["member_waves"][1]["members"]
    assert set(w2) == {"entity_planner/round_robin", "entity_planner/random", *WAVE2_ALWAYS_R9, "random/random"}
    assert {j["size"] for j in seen if j["subject"] == "random/random"} == {12, 42}
    seen.clear()
    run_screen(out_dir=tmp_path / "b", **kw)  # type: ignore[arg-type]
    spec_b = json.loads((tmp_path / "b" / "spec.json").read_text())
    assert "wave2_extra" not in spec_b["pins"]
    assert "random/random" not in spec_b["member_waves"][1]["members"]
    assert {j["size"] for j in seen if j["subject"] == "random/random"} == {12}
    with pytest.raises(ValueError, match="different pins"):  # the list is part of the pins
        run_screen(out_dir=tmp_path / "b", wave2_extra=str(listed), **kw)  # type: ignore[arg-type]


def test_a_world_whose_best_delivers_nothing_selects_nobody(tmp_path: Path) -> None:
    """15.5 review 3: on a world where every member delivers 0 units, 0.93 x 0 would admit every member; the world
    is skipped and named; a list with a threshold outside ruling 18's is refused by the screen."""
    reg, reg_path = _registry(tmp_path)
    roster, roster_path = _roster(tmp_path)
    rows = _rows(reg, roster, {"random/random": 100.0}, tmp_path / "rows.jsonl")
    first = next(e.id for e in reg.gate_worlds(DEVELOPMENT) if e.size == 42)
    lines = [json.loads(ln) for ln in rows.read_text().splitlines()]
    rows.write_text("".join(json.dumps(r | ({"units": 0.0, "fulfilled_units": 0.0} if r["world"] == first else {}))
                            + "\n" for r in lines))
    doc = json.loads(w.build([rows], reg_path, roster_path, 0.93))
    assert doc["zero_best_worlds"] == [first] and doc["per_world"][first]["reach"] == []
    assert doc["members"] == ["random/random"] and "approximation" in doc
    listed = tmp_path / "list.json"
    listed.write_text(json.dumps(doc | {"threshold": 0.9}))
    with pytest.raises(ValueError, match="threshold"):
        w.load_extra(listed, reg, roster, dry_run=True)
