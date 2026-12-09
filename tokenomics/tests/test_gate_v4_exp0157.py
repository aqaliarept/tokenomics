"""add-gate-v4 1.1 / 1.4 (the review): EXP-0157's re-derivation recomputes MATCH at this commit, so the v3 set's
frozen files still come out of EXP-0154's rows through the edited rule paths (`gate_cli.rule_pin`, `rule_problems`,
the registry rebuilds, the spec). Needs EXP-0154's `episodes.csv` content (LFS): the suite selector holds this file for
a worker when that input is a pointer here."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tokenomics.eval.gate_cli import recompute_rederive

REPO = Path(__file__).resolve().parents[2]
# one literal per input path, so the suite selector takes them (and holds the file when one is an LFS pointer)
EXP0157 = REPO / "experiments/EXP-0157-gate-v3-rederive"
EXP0154_EPISODES = REPO / "experiments/EXP-0154-gate-v3-screen/artifacts/screen/episodes.csv"
EXP0154_SPEC = REPO / "experiments/EXP-0154-gate-v3-screen/artifacts/screen/spec.json"
# EXP-0157's recorded inputs (its spec.json `inputs`): named literally, or a worker holds the LFS one as a pointer
INPUT_REGISTRY = REPO / "experiments/EXP-0153-gate-v3-prescreen-r10/artifacts/worlds_v3_draft.json"
INPUT_ROSTER = REPO / "openspec/changes/add-gate-v3/drafts/roster_v3_draft.json"
INPUT_WAVE2 = REPO / "experiments/EXP-0154-gate-v3-screen/inputs/wave2_extra_0.99.json"


def test_exp0157_recomputes_match(tmp_path: Path) -> None:
    for f in (EXP0154_EPISODES, INPUT_REGISTRY):
        if f.read_bytes()[:40].startswith(b"version https://git-lfs"):
            pytest.skip(f"{f.name} is an LFS pointer here")
    out = tmp_path / EXP0157.name
    shutil.copytree(EXP0157, out)  # the recompute stages beside its directory; keep the repository untouched
    assert recompute_rederive(out, log=lambda s: None) == (True, [])
