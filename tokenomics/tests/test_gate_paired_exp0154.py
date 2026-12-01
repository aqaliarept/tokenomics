"""add-gate-v3 R11 ruling 4 (task 17.1): the stand-in table `gate.paired_stand_in` builds from EXP-0154's recorded rows
equals, to the printed three decimals, the director's paired table in
`experiments/EXP-0154-gate-v3-screen/director/guard_options_0154.txt` (6 stand-ins x 8 cells x 2 ratios = 96 values)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tokenomics.eval.gate import paired_stand_in
from tokenomics.eval.gate_cli import read_rows
from tokenomics.eval.registry import load_registry
from tokenomics.eval.roster import load_roster

REPO = Path(__file__).resolve().parents[2]
# one literal per path, so the suite selector takes these files as the inputs, not the whole EXP folder (17.1 review)
SCREEN = REPO / "experiments/EXP-0154-gate-v3-screen/artifacts/screen"
DIRECTOR = REPO / "experiments/EXP-0154-gate-v3-screen/director/guard_options_0154.txt"
K = "entity_planner_buyahead_"
CELLS = [(st, size, regime) for st in ("gate", "guard") for size in (12, 42) for regime in ("calm", "shocked")]


def _lfs_present(p: Path) -> bool:
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


def _director_table() -> dict[tuple[str, str], list[str]]:
    """(stand-in, 'run-down' | 'worst fill') -> the 8 printed values, columns ga-12-calm .. gu-42-shoc."""
    text = DIRECTOR.read_text()
    block = text[text.index("(3) paired"):]
    out: dict[tuple[str, str], list[str]] = {}
    member = None
    for line in block.splitlines()[2:]:
        m = re.match(r"\s{4}(\S+)?\s+(run-down|worst fill)\s+(.*)$", line)
        if not m:
            break
        member = m.group(1) or member
        out[(member, m.group(2))] = [v.strip() for v in m.group(3).split("|")]
    return out


@pytest.mark.skipif(not (_lfs_present(SCREEN / "episodes.csv") and DIRECTOR.exists()),
                    reason="EXP-0154 rows (LFS content) or the director's read absent")
def test_stand_in_table_equals_the_directors_read_on_exp0154() -> None:
    reg = load_registry(SCREEN / "frozen" / "worlds_v3.json")
    roster = load_roster(SCREEN / "frozen" / "roster_v3.json")
    statuses = {e.id: e.status for e in reg.entries if e.split == "development" and e.status in ("gate", "guard")}
    kept = set(roster.member_ids)
    rows = [r for r in read_rows(SCREEN / "episodes.csv") if r.world in statuses and r.subject in kept]
    got = {(d["member"], d["status"], d["size"], d["regime"]): d for d in paired_stand_in(rows, roster, statuses)}
    want = _director_table()
    assert len(want) == 12  # 6 stand-ins x 2 ratios
    checked = 0
    for (member, ratio), values in want.items():
        full = member if member.startswith("random/") else K + member
        for cell, printed in zip(CELLS, values, strict=True):
            d = got[(full, *cell)]
            v = d["run_down_ratio" if ratio == "run-down" else "worst_fill_ratio"]
            assert f"{v:.3f}" == printed, (member, ratio, cell, v, printed)
            checked += 1
    assert checked == 96
