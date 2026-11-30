from __future__ import annotations

"""Guard on `order_es_worlds.fresh_candidates`' reserved default (add-fund-rule-confirmation,
director's ruling on v34): v29 pins the function, so its `reserved=None` default still means
the two-tier union and cannot learn `post_v29_reserved_seeds`. Every package call must pass
`reserved` explicitly (training draws: `training_reserved_union()`)."""

import ast
from pathlib import Path

import tokenomics

PACKAGE = Path(tokenomics.__file__).parent
RESERVED_POSITION = 3  # fresh_candidates(start, pool, shock_profile, reserved, ...)


def _calls_without_reserved(source: str) -> list[int]:
    """Line numbers of `fresh_candidates(...)` calls that leave `reserved` to its default."""
    missing: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name != "fresh_candidates":
            continue
        has_kw = any(k.arg == "reserved" for k in node.keywords)
        has_pos = len(node.args) > RESERVED_POSITION
        if not (has_kw or has_pos):
            missing.append(node.lineno)
    return missing


def test_package_calls_to_fresh_candidates_pass_reserved() -> None:
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        lines = _calls_without_reserved(path.read_text())
        offenders += [f"{path.relative_to(PACKAGE)}:{n}" for n in lines]
    assert offenders == [], f"fresh_candidates called without reserved: {offenders}"


def test_guard_catches_a_default_call() -> None:
    assert _calls_without_reserved("fresh_candidates(0, 10)") == [1]
    assert _calls_without_reserved("m.fresh_candidates(0, 10, None)") == [1]
    assert _calls_without_reserved("fresh_candidates(0, 10, None, r)") == []
    assert _calls_without_reserved("fresh_candidates(0, reserved=r)") == []
