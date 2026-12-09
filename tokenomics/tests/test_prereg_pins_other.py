"""Every frozen pin outside the rebuild's `rb_*` modules passes at this commit (add-gate-v4 task 1.1, the superviser's
ruling 1 on the step-0 pin check, `openspec/changes/add-gate-v4/notes/pin-check.md`). `test_prereg_pins.py` covers
`rb_*.py` only, so a pin held by another module (e.g. `eval/plan_ceiling_read.py`, whose pre-registration hashes
`gate_cli._worker_init`, `gate_cli._policies` and `runner.run_episode`) failed only at that driver's next real run. Here
every module defining `prereg_problems()` or `code_fingerprints()` outside `rb_*.py` is checked: a check callable
without arguments must report no problem (a retired version passes through `train/registry/retired.json`); the two that
take their inputs as arguments are checked statically on their pinned files."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
from pathlib import Path

import pytest

pytest.importorskip("torch")

PKG = Path(__file__).resolve().parents[1] / "tokenomics"
NEEDS_ARGUMENTS = {"tokenomics.train.m6_final_read", "tokenomics.train.order_es"}  # checked statically below


def _modules() -> list[str]:
    return sorted({".".join(("tokenomics", *p.relative_to(PKG).with_suffix("").parts)) for p in PKG.rglob("*.py")
                   if not p.name.startswith("rb_")
                   and ("def prereg_problems" in (t := p.read_text()) or "def code_fingerprints" in t)})


def _callable_without_arguments(f: object) -> bool:
    return not any(p.default is inspect.Parameter.empty
                   and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
                   for p in inspect.signature(f).parameters.values())  # type: ignore[arg-type]


def _retired_drivers() -> set[str]:
    from tokenomics.train import retired as rt

    return {v["driver"] for v in json.loads(rt.RETIRED_PATH.read_text())["versions"].values()}


def test_every_other_pin_passes() -> None:
    mods = _modules()
    assert len(mods) >= 28, mods  # a shrinking list is a removed pin check: look before relaxing
    retired = _retired_drivers()
    problems: dict[str, object] = {}
    skipped = []
    for m in mods:
        mod = importlib.import_module(m)
        check = getattr(mod, "prereg_problems", None)
        if check is None or not _callable_without_arguments(check):
            skipped.append(m)
            continue
        got = check()
        if got:
            problems[m] = got
        fp = getattr(mod, "code_fingerprints", None)
        if fp is not None and m not in retired and _callable_without_arguments(fp):
            fp()  # the fingerprinted objects still exist (a retired version's pinned code is gone by decision)
    assert problems == {}, problems
    assert set(skipped) == NEEDS_ARGUMENTS, skipped  # a new check taking arguments must be added below


def test_checks_taking_arguments_hold_their_pinned_files() -> None:
    from tokenomics.train import m6_final_read as fr
    from tokenomics.train import order_es as oe

    assert hashlib.sha256(fr.PREREG_V20_PATH.read_bytes()).hexdigest() == fr.PREREG_V20_SHA256
    paths = [v for k, v in vars(oe).items() if k.startswith("PREREG") and k.endswith("PATH")]
    assert len(paths) >= 4
    for p in paths:
        assert isinstance(json.loads(Path(p).read_text()), dict), p


def test_the_gate_functions_the_ceiling_read_pins_are_checked_here() -> None:
    """The step-0 finding: `rb_prereg_ceiling_v1` hashes these three; an edit to one must fail this file."""
    from tokenomics.eval import plan_ceiling_read as pc

    assert "tokenomics.eval.plan_ceiling_read" in _modules()
    src = inspect.getsource(pc.code_fingerprints)
    for name in ("g._policies", "g._worker_init", "run_episode"):
        assert name in src, name
    assert pc.prereg_problems() == []
