"""Every live rebuild pre-registration's pin check passes at this commit (rebuild ruling 75's review; DIAGNOSTICS 68): a
frozen pre-registration hashes files whole (a module, a schema, an input), and an edit to such a file must fail the
suite, not only a later real run's refusal. A module whose pre-registration is not frozen yet (no pin, no file) is
listed apart and skipped; every other must report no problem."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

pytest.importorskip("torch")

PKG = Path(__file__).resolve().parents[1] / "tokenomics"


def _modules() -> list[str]:
    return sorted({".".join(("tokenomics", *p.relative_to(PKG).with_suffix("").parts))
                   for p in PKG.rglob("rb_*.py") if "def prereg_problems" in p.read_text()})


def test_every_live_rebuild_pin_passes() -> None:
    mods = _modules()
    assert len(mods) >= 19  # the rebuild's drivers (a shrinking list is a removed pin check: look before relaxing)
    problems, unfrozen = {}, []
    for m in mods:
        mod = importlib.import_module(m)
        if not getattr(mod, "PREREG_SHA256", "") and not Path(mod.PREREG).exists():
            unfrozen.append(m)
            continue
        got = mod.prereg_problems()
        if got:
            problems[m] = got
    assert problems == {}, problems
    assert len(unfrozen) <= 2, unfrozen  # at most the pre-registrations being written
