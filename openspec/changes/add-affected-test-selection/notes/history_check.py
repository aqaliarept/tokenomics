"""add-affected-test-selection 1.2, the history check: for each pair of consecutive kept worker suites (earlier A, later
B), every test file whose result differs between A and B must be among the files whose inputs (D2, as the tree has them
now) have another blob at B than at A. A miss is printed and makes the exit status 3.
Usage (repo root): ./.venv/bin/python openspec/changes/add-affected-test-selection/notes/history_check.py"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("suite", ROOT / "scripts/suite/suite.py")
S = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
sys.modules["suite"] = S
spec.loader.exec_module(S)  # type: ignore[union-attr]

RUNS = [  # (label, commit, suite log dir) in commit order
    ("EXP-0148", "34e67874232106ce38f2419cf6241de298ecf818", "experiments/EXP-0148-gate-v3-pilot/artifacts/suite"),
    ("EXP-0149", "e8b952a1cf447678df5a991dc7b14795db33a650", "experiments/EXP-0149-gate-v3-prescreen/artifacts/suite"),
    ("EXP-0150", "27818977342ac94c21e94616d1e0cc5d4322046a", "experiments/EXP-0150-gate-v3-widening/artifacts/suite"),
    ("EXP-0151", "01364769cc91aa6d29fcf88dfdad89dfd07e1d5a", "experiments/EXP-0151-gate-v3-screen/artifacts/suite"),
    ("EXP-0152", "c27fcd22c041c7b06182948e679a7a263a934452", "experiments/EXP-0152-gate-v3-expansion/artifacts/suite"),
    ("EXP-0153a1", "adce9b85d914c67d5e1054cac0da52ddbf310b5f",
     "experiments/EXP-0153-gate-v3-prescreen-r10/artifacts/attempt-1/suite"),
    ("EXP-0153", "80826b349efcea1e15ff37aba033cd507e6972d1", "experiments/EXP-0153-gate-v3-prescreen-r10/artifacts/suite"),
    ("EXP-0154", "15414054d6a467b47154a7b04ef325fb1d593b3e", "experiments/EXP-0154-gate-v3-screen/artifacts/suite"),
]


def results(d: Path) -> dict[str, tuple[int, ...]]:
    out = {}
    for f in d.glob("test_*.log"):
        lines = [ln for ln in f.read_text(errors="ignore").splitlines() if ln.strip()]
        tail = lines[-1] if lines else ""
        out[f.stem] = tuple(int(m.group(1)) if (m := re.search(rf"(\d+) {w}", tail)) else 0
                            for w in ("passed", "failed", "error", "skipped"))
    return out


def main() -> int:
    repo = S.Repo.default()
    g = S.build_graph(repo)
    ins = {t.stem: S.inputs(repo, g, t) for t in S.test_files(repo)}
    misses = 0
    for (la, ca, da), (lb, cb, db) in zip(RUNS, RUNS[1:]):
        ra, rb = results(ROOT / da), results(ROOT / db)
        a, b = S.blobs_at(repo, ca), S.blobs_at(repo, cb)
        changed = {t for t, i in ins.items() if any(a.get(p) != b.get(p) for p in i)}
        differs = {t for t in set(ra) | set(rb) if ra.get(t) != rb.get(t)}
        miss = sorted(differs - changed)
        misses += len(miss)
        print(f"{la} -> {lb}: {len(differs)} file(s) with another result, {len(changed)} affected, misses {miss}")
    return 3 if misses else 0


if __name__ == "__main__":
    sys.exit(main())
