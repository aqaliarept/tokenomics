"""Stage 3b, DAgger (`train/rb_dagger.py`): the base stack (rebuild ruling 51 (b))."""

from __future__ import annotations

import json

import pytest

from tokenomics.train import rb_dagger as dg

ATT5 = dg.REPO / "experiments/EXP-0158-rb-imitation/artifacts/attempt-5/run/imit/monitor_rows.jsonl"


def _have(p) -> bool:  # type: ignore[no-untyped-def]
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


def test_the_base_is_the_default_accept_stack_with_the_better_units() -> None:
    """D8.4: the stage-1 stack with the better units under ruling 46's default accept turn (attempt 5's V at 12)."""
    if not _have(ATT5):
        pytest.skip("EXP-0158 attempt 5's rows are not present (git lfs pull)")
    units: dict[str, list[float]] = {}
    for line in ATT5.open():
        r = json.loads(line)
        if str(r["size"]) == "12" and str(r["arm"]).endswith("_def"):
            units.setdefault(r["arm"], []).append(float(r["fulfilled_units"]))
    best = max(units, key=lambda s: sum(units[s]) / len(units[s]))
    assert best == f"rb_imit_{dg.BASE_DECODE}_def" and dg.BASE_MODELS.endswith(f"models_rb_imit_{dg.BASE_DECODE}.pt")


def test_the_base_stack_loads_its_pinned_checkpoint_and_plays_the_default_accept_turn(
        monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    if not _have(dg.REPO / dg.BASE_MODELS):
        pytest.skip("EXP-0158 attempt 5's models are not present (git lfs pull)")
    import tokenomics.env.producer_turns as pt

    sentinel = object()
    monkeypatch.setattr(pt, "default_accept_policy", lambda env, agent: sentinel)
    _p, _o, a = dg.base_stack()
    assert a(None, "prod_p0_0") is sentinel  # the accept turn is the domain's default, never the learned head


def test_a_checkpoint_that_differs_from_the_pin_is_refused(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / dg.BASE_MODELS
    p.parent.mkdir(parents=True)
    p.write_bytes(b"not the stage-1 stack")
    with pytest.raises(ValueError, match="pinned"):
        dg.base_models_path(tmp_path)
