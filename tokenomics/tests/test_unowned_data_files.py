"""The guard on unowned package data files (DIAGNOSTICS 69; the director, 2026-12-09, option (A)).

The test selector (`scripts/suite/suite.py`, `data_inputs`) gives a package data file that no module names (its file
name as a string) to every module under its package directory. Such a file joining or leaving that state shifts
dozens of test files' input sets with no content changed, and the ledger then re-runs them all (7 of 8 large ledgers
in 36 hours, about 6.5 vCPU-h). This test keeps the set of unowned files equal to a committed allow-list:

- **A new data file nobody names fails here.** Its author names it literally (its full file name as a string) in the
  module that reads it, in the same commit that adds it.
- **An entry leaves the allow-list only with the commit that names the file,** and that commit's message says a
  one-time re-run is expected (naming it moves it out of every module's inputs under its directory, once).
- Superseding a pinned file (a pre-registration `v1` -> `v2`): keep the old file's full name as a string in the module,
  so it does not become unowned.

**Why the two imports:** a file nobody names is an input of every module under its package directory; importing one
module of `eval/events` (whose parents are `eval` and the package root) and one of `train` puts every unowned data
file of those directories into this test's own inputs, so the selector re-runs this test whenever such a file appears
or stops being unowned (else the guard would wait for a `full`).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from tokenomics.eval.events import store  # noqa: F401  (see the docstring: the guard's own inputs)
from tokenomics.train import retired  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "scripts" / "suite" / "suite.py"

ALLOWED = {  # unowned today (2026-12-09); the four registry files are read by a computed name and stay unnamed
    "tokenomics/tokenomics/eval/events/analyses/ask_batches.sql",
    "tokenomics/tokenomics/eval/events/analyses/bid_lists.sql",
    "tokenomics/tokenomics/eval/events/analyses/burnt_vs_granted.sql",
    "tokenomics/tokenomics/eval/events/analyses/expansion_trigger.sql",
    "tokenomics/tokenomics/eval/events/analyses/fund_idle.sql",
    "tokenomics/tokenomics/eval/events/analyses/market_observations.sql",
    "tokenomics/tokenomics/eval/manifests/heldout_v1_base.json",
    "tokenomics/tokenomics/train/registry/m6_prereg_v12.json",
    "tokenomics/tokenomics/train/registry/m6_prereg_v13.json",
    "tokenomics/tokenomics/train/registry/m6_prereg_v14.json",
    "tokenomics/tokenomics/train/registry/rb_prereg_dagger_42_v1.json",
}


def _suite() -> object:
    spec = importlib.util.spec_from_file_location("suite_selector_for_guard", SUITE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve the module by name
    spec.loader.exec_module(mod)
    return mod


def unowned() -> set[str]:
    """The tracked package data files no package module names (the selector's own naming rule)."""
    s = _suite()
    repo = s.Repo.default()
    mods = s.package_modules(repo)
    pkg = repo.rel(repo.pkg)
    data = [p for p in repo.tracked() if p.startswith(pkg + "/") and not p.endswith(".py")
            and Path(p).suffix in s.DATA_SUFFIXES]
    src = [p.read_text(errors="ignore") for p in mods.values()]
    return {d for d in data if not any(Path(d).name in t for t in src)}


def test_the_unowned_data_files_are_the_allow_list() -> None:
    got = unowned()
    new = sorted(got - ALLOWED)
    named = sorted(ALLOWED - got)
    assert not new, f"unowned package data files (name each in the module that reads it, same commit): {new}"
    assert not named, (f"now named by a module, so remove from ALLOWED in this commit and say in its message that a "
                       f"one-time re-run is expected: {named}")
