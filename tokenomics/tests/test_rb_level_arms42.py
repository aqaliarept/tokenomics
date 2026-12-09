"""EXP-0178's level arms (`eval/rb_level_arms42.py`, rebuild ruling 80, in preparation): the decode copy's drift guard,
the hooks (final tier only; `scale` multiplies L-hat; `follow` reads the producer's own view) and `routed_need`."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from tokenomics.eval import rb_level_arms42 as M  # noqa: E402


def test_the_copy_matches_the_pinned_decode() -> None:
    assert M.copied_problems() == []
    assert M.level_hook("own") is None


def _view() -> SimpleNamespace:
    rows = [SimpleNamespace(recent_routed_qty=2.0), SimpleNamespace(recent_routed_qty=1.0)]
    inputs = [SimpleNamespace(input_product=100), SimpleNamespace(input_product=101)]
    rel = SimpleNamespace(product_input_required={(0, 0): 3, (1, 0): 1, (1, 1): 2})
    return SimpleNamespace(product_rows=rows, input_rows=inputs, relations=rel)


def test_routed_need_and_the_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    assert M.routed_need(_view()) == {100: 7.0, 101: 2.0}
    monkeypatch.setattr(M, "_finals", lambda env, cache: {"p_final"})
    env = SimpleNamespace(system=SimpleNamespace(producer_entity_view=lambda pid: _view()))
    lev = np.asarray([4.0, 5.0])
    f = {"inputs": [100, 101]}
    assert np.allclose(M.level_hook("scale:1.5")(env, "p_final", f, lev), [6.0, 7.5])
    assert np.allclose(M.level_hook("follow:1")(env, "p_final", f, lev), [21.0, 6.0])  # 3 x the per-cycle need
    assert np.allclose(M.level_hook("follow:1.5")(env, "p_mid", f, lev), lev)  # not the final tier: unchanged
