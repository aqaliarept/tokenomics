"""`gate_cli --mode rederive` (add-gate-v3 17.2, design.md R11 ruling 3): a finished two-wave screen derived again
from its recorded rows, playing nothing; refusals name the differing file or key; recompute fails on a tampered play
record or written file."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from tokenomics.eval.gate import EpisodeRow, content_hash, row_to_dict
from tokenomics.eval.gate_cli import (
    CONTRACT_INVALID,
    main,
    recompute_rederive,
    run_rederive_v3,
    run_screen,
)
from tokenomics.eval.registry import build_worlds_v3, load_registry, save_registry
from tokenomics.eval.roster import Roster, RosterMember, contract_for, is_stochastic, load_roster, save_roster

UNITS = {"entity_planner/round_robin": 100.0, "entity_planner/makeable_split": 106.0,
         "entity_planner/makeable_weighted_whole": 90.0, "always_restore/even_split": 50.0,
         "stock_aware/proportional": 101.0}
ARGS = dict(horizon=12, dry_run=True, worlds_per_family=1, shock_profile="shocks-i-smoke")


def _stub(job: dict) -> dict:
    row = row_to_dict(EpisodeRow(
        world=job["world"], size=job["size"], regime=job["regime"], episode=job["episode"], subject=job["subject"],
        replicate=job["replicate"], units=UNITS.get(job["subject"], 10.0) + job["replicate"], dead=False,
        demand_digest=f"d{job['episode']}", r_start=1.0, r_end=0.9 - 0.01 * job["replicate"],
        consumer_fill_rate={"c0": 0.7}, ordered_units=100.0, fulfilled_units=50.0))
    return {**row, **{c: job[c] for c in ("fund_mechanism", "partial_delivery") if c in job}}


@pytest.fixture(scope="module")
def screen(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("rederive")
    reg_path, ros_path = d / "draft_worlds.json", d / "draft_roster.json"
    save_registry(build_worlds_v3(), reg_path)
    save_roster(Roster(name="roster-v3-test", replicates=2, members=tuple(
        RosterMember(*m.split("/"), contract_for(*m.split("/")), is_stochastic(*m.split("/"))) for m in UNITS)),
        ros_path)
    out = d / "screen"
    _, status = run_screen(out_dir=out, workers=1, registry=load_registry(reg_path), roster=load_roster(ros_path),
                           member_waves="v3", run_job_fn=_stub, log=lambda s: None, **ARGS)
    assert status == 0 and (out / "frozen" / "side_effect_params_v3.json").exists()
    return {"screen": out, "registry": reg_path, "roster": ros_path}


def _rederive(screen: dict[str, Path], src: Path, out: Path, **kw: object) -> tuple[int, list[str]]:
    return run_rederive_v3(from_dir=src, out_dir=out, registry_path=screen["registry"],
                           roster_path=screen["roster"], log=lambda s: None, **{**ARGS, **kw})  # type: ignore[arg-type]


def _files(d: Path) -> dict[str, bytes]:
    return {str(p.relative_to(d)): p.read_bytes() for p in d.rglob("*") if p.is_file()}


def test_a_screen_rederived_from_its_own_rows_writes_the_same_files(screen: dict[str, Path], tmp_path: Path) -> None:
    """The writer moved unchanged: a dry screen written by `run_screen_v3`, rederived from its own rows, gives
    byte-identical files; only spec.json (and the RESULT.md skeleton's title) differs (mode, kind, play record, inputs, arguments, provenance), and
    episodes.csv / contract_failures.csv stay with the play record."""
    src, out = screen["screen"], tmp_path / "r"
    code, problems = _rederive(screen, src, out)
    assert (code, problems) == (0, [])
    a, b = _files(src), _files(out)
    assert set(a) - set(b) == {"episodes.csv", "contract_failures.csv"} and set(b) <= set(a)
    for name in set(b) - {"spec.json", "RESULT.md"}:  # RESULT.md: a skeleton titled by its own directory
        assert a[name] == b[name], name
    assert b["RESULT.md"].startswith(b"# r\n")
    spec = json.loads((out / "spec.json").read_text())
    assert spec["mode"] == "rederive" and spec["kind"] == "dry-run"
    assert spec["play_record"]["episodes_sha256"] == content_sha(src / "episodes.csv")
    assert set(spec["inputs"]) == {"registry", "roster"}
    assert recompute_rederive(out, log=lambda s: None) == (True, [])


def content_sha(p: Path) -> str:
    import hashlib

    return hashlib.sha256(p.read_bytes()).hexdigest()


def _as_written_before_r11(src: Path, dst: Path) -> Path:
    """A copy of the screen as the code before 17.1 wrote it (EXP-0154's case): no margins in the parameter file,
    no stand-in table."""
    shutil.copytree(src, dst)
    p = dst / "frozen" / "side_effect_params_v3.json"
    d = json.loads(p.read_text())
    for k in ("run_down_margin", "worst_fill_margin", "content_hash"):
        d.pop(k)
    d["content_hash"] = content_hash(d)
    p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
    for name in ("screening.json",):
        s = json.loads((dst / name).read_text())
        s.pop("paired_stand_in")
        (dst / name).write_text(json.dumps(s, indent=2, sort_keys=True) + "\n")
    spec = json.loads((dst / "spec.json").read_text())
    spec["result"].pop("paired_stand_in")
    spec["frozen"]["side_effect_params_v3.json"] = d["content_hash"]
    (dst / "spec.json").write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    (dst / "paired_stand_in.csv").unlink()
    return dst


def test_the_declared_differences_are_exactly_the_margins_and_the_stand_in_table(
        screen: dict[str, Path], tmp_path: Path) -> None:
    old = _as_written_before_r11(screen["screen"], tmp_path / "old")
    out = tmp_path / "r"
    assert _rederive(screen, old, out) == (0, [])
    p = json.loads((out / "frozen" / "side_effect_params_v3.json").read_text())
    assert (p["run_down_margin"], p["worst_fill_margin"]) == (0.95, 0.95)
    assert "paired_stand_in" in json.loads((out / "screening.json").read_text())
    for name in ("frozen/worlds_v3.json", "frozen/roster_v3.json", "headroom.csv"):
        assert (out / name).read_bytes() == (old / name).read_bytes()


@pytest.mark.parametrize("tamper,named", [
    ("roster", "frozen/roster_v3.json: bytes differ"),
    ("screening", "screening.json: key 'w2' differs"),
    ("params", "frozen/side_effect_params_v3.json: key 'q' differs"),
])
def test_a_difference_beyond_the_declared_ones_refuses(screen: dict[str, Path], tmp_path: Path, tamper: str,
                                                       named: str) -> None:
    src = tmp_path / "src"
    shutil.copytree(screen["screen"], src)
    if tamper == "roster":
        p = src / "frozen" / "roster_v3.json"
        p.write_text(p.read_text() + " ")
    elif tamper == "screening":
        s = json.loads((src / "screening.json").read_text())
        s["w2"] = s["w2"][:-1]
        (src / "screening.json").write_text(json.dumps(s, indent=2, sort_keys=True) + "\n")
    else:
        p = src / "frozen" / "side_effect_params_v3.json"
        d = json.loads(p.read_text())
        d["q"] = 0.1
        p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
    out = tmp_path / "r"
    code, problems = _rederive(screen, src, out)
    assert code == CONTRACT_INVALID and named in problems
    assert not out.exists() and not list(tmp_path.glob(".r.*"))  # nothing moved, no frozen/, no staging left


def test_other_pins_or_rows_refuse(screen: dict[str, Path], tmp_path: Path) -> None:
    code, problems = _rederive(screen, screen["screen"], tmp_path / "a", q=0.1)
    assert code == CONTRACT_INVALID and problems == ["spec.json: pins differ from the play record's (q)"]
    src = tmp_path / "src"
    shutil.copytree(screen["screen"], src)
    lines = (src / "episodes.csv").read_text().splitlines(keepends=True)
    (src / "episodes.csv").write_text("".join(lines[:-1]))
    code, problems = _rederive(screen, src, tmp_path / "b")
    assert code == CONTRACT_INVALID and problems[0].startswith("episodes.csv")
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_recompute_fails_on_a_tampered_play_record(screen: dict[str, Path], tmp_path: Path) -> None:
    src = tmp_path / "src"
    shutil.copytree(screen["screen"], src)
    out = tmp_path / "r"
    assert _rederive(screen, src, out) == (0, [])
    with (src / "episodes.csv").open("a") as fh:
        fh.write("\n")
    ok, problems = recompute_rederive(out, log=lambda s: None)
    assert not ok and problems[0].startswith("play record episodes.csv: sha256 differs")


def test_recompute_fails_on_a_tampered_written_file(screen: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "r"
    assert _rederive(screen, screen["screen"], out) == (0, [])
    (out / "notes.md").write_text("a note beside the record is not compared\n")
    assert recompute_rederive(out, log=lambda s: None) == (True, [])
    (out / "headroom.csv").write_text((out / "headroom.csv").read_text() + "x\n")
    ok, problems = recompute_rederive(out, log=lambda s: None)
    assert not ok and problems == ["headroom.csv: bytes differ"]


def test_the_cli_rederives_and_recomputes(screen: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "cli"
    base = ["--registry", str(screen["registry"]), "--roster", str(screen["roster"]), "--horizon", "12",
            "--dry-run", "--worlds-per-family", "1", "--shock-profile", "shocks-i-smoke"]
    assert main(["--mode", "rederive", "--from", str(screen["screen"]), "--out-dir", str(out), *base]) == 0
    assert main(["--mode", "recompute", "--out-dir", str(out)]) == 0
    (out / "routing.csv").write_text("tampered\n")
    assert main(["--mode", "recompute", "--out-dir", str(out)]) == CONTRACT_INVALID


# --- the 17.2 review's fixes ---


def test_the_out_dir_may_not_be_the_play_record_or_inside_it(screen: dict[str, Path], tmp_path: Path) -> None:
    src = tmp_path / "src"
    shutil.copytree(screen["screen"], src)
    before = _files(src)
    for out in (src, src / "inner"):
        code, problems = _rederive(screen, src, out)
        assert code == CONTRACT_INVALID and "is the play record" in problems[0]
    assert _files(src) == before


def test_a_non_empty_out_dir_without_a_rederive_spec_refuses(screen: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "busy"
    out.mkdir()
    (out / "notes.txt").write_text("x")
    code, problems = _rederive(screen, screen["screen"], out)
    assert code == CONTRACT_INVALID and "holds no re-derivation's spec.json" in problems[0]
    assert _rederive(screen, screen["screen"], tmp_path / "r") == (0, [])
    assert _rederive(screen, screen["screen"], tmp_path / "r") == (0, [])  # a re-derivation's own dir: rewritten


def test_contract_failures_refuse_and_a_missing_file_is_not_zero(screen: dict[str, Path], tmp_path: Path) -> None:
    src = tmp_path / "src"
    shutil.copytree(screen["screen"], src)
    with (src / "contract_failures.csv").open("a") as fh:
        fh.write(",".join(["x"] * len((src / "contract_failures.csv").read_text().splitlines()[0].split(","))) + "\n")
    code, problems = _rederive(screen, src, tmp_path / "a")
    assert code == CONTRACT_INVALID and "contract failure row" in problems[0]
    (src / "contract_failures.csv").unlink()
    code, problems = _rederive(screen, src, tmp_path / "b")
    assert code == CONTRACT_INVALID and problems == ["contract_failures.csv: missing in the play record"]


def test_a_dry_run_pin_mismatch_refuses(screen: dict[str, Path], tmp_path: Path) -> None:
    code, problems = _rederive(screen, screen["screen"], tmp_path / "a", dry_run=False)
    assert code == CONTRACT_INVALID and problems[0].startswith("spec.json: pin 'dry_run'")


def test_a_missing_play_record_file_refuses_naming_it(screen: dict[str, Path], tmp_path: Path) -> None:
    src = tmp_path / "src"
    shutil.copytree(screen["screen"], src)
    (src / "screening.json").unlink()
    code, problems = _rederive(screen, src, tmp_path / "a")
    assert code == CONTRACT_INVALID and "screening.json" in problems[0] and "FileNotFoundError" in problems[0]
    assert not (tmp_path / "a").exists() and not list(tmp_path.glob(".a.*"))


def test_the_stand_in_csv_is_compared_when_the_play_record_has_it(screen: dict[str, Path], tmp_path: Path) -> None:
    src = tmp_path / "src"
    shutil.copytree(screen["screen"], src)
    (src / "paired_stand_in.csv").write_text((src / "paired_stand_in.csv").read_text() + "x\n")
    code, problems = _rederive(screen, src, tmp_path / "a")
    assert code == CONTRACT_INVALID and "paired_stand_in.csv: bytes differ" in problems


def test_the_screen_hooks_at_none_or_as_no_ops_change_no_file(screen: dict[str, Path], tmp_path: Path) -> None:
    """add-gate-v4 9.2 (the superviser): `run_screen_v3`'s hooks (`mark_jobs`, `after_wave`, `before_wave`) are None
    by default; a v3 screen played with them as no-ops writes the same files as without them, and its re-derivation
    the same files as the hookless screen's (EXP-0154's path)."""
    from tokenomics.eval.gate_cli import run_screen_v3

    seen: list[str] = []
    out = tmp_path / "screen"
    _, status = run_screen_v3(
        out_dir=out, workers=1, registry=load_registry(screen["registry"]), roster=load_roster(screen["roster"]),
        run_job_fn=_stub, log=lambda s: None, mark_jobs=lambda jobs: (seen.append("mark"), jobs)[1],
        after_wave=lambda: seen.append("after"), before_wave=lambda plan, rows: seen.append("before"),
        **ARGS)  # type: ignore[arg-type]
    assert status == 0 and {"mark", "after", "before"} <= set(seen)
    a, b = _files(screen["screen"]), _files(out)
    assert set(a) == set(b)
    for name in set(a) - {"spec.json", "RESULT.md"}:
        assert a[name] == b[name], name
    sa, sb = (json.loads(x["spec.json"]) for x in (a, b))
    for s in (sa, sb):
        s.pop("provenance", None)
        s.pop("started", None)  # the wall-clock start
    assert sa == sb
    ra, rb = _rederive(screen, screen["screen"], tmp_path / "ra"), _rederive(screen, out, tmp_path / "rb")
    assert ra == rb == (0, [])
    fa, fb = _files(tmp_path / "ra"), _files(tmp_path / "rb")
    assert set(fa) == set(fb)
    for name in set(fa) - {"spec.json", "RESULT.md"}:
        assert fa[name] == fb[name], name
