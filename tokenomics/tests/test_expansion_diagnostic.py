"""The inventory-expansion ablation driver (EXP-0151's hold): the diagnostic producer forces only the expansion gate,
lives outside the roster and the baselines, and the world set is every development gate world plus 4 guards a size."""

from __future__ import annotations

import numpy as np
import pytest

from tokenomics.eval import baselines as bl
from tokenomics.eval import expansion_diagnostic as ia


def test_the_forced_producer_sets_only_the_expansion_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    base = lambda env, agent: np.full(7, -1.0, np.float32)  # noqa: E731 - 4 inputs + 3 gates
    env = SimpleNamespace(spec_=SimpleNamespace(num_inputs=4))
    a = ia.forced_expansion(base)(env, "prod_p0")
    assert a[:6].tolist() == [-1.0] * 6 and a[6] > 0


def test_the_diagnostic_producer_stays_outside_the_roster_and_the_baselines(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.eval.roster import load_roster

    monkeypatch.setattr(bl, "EXTRA_PRODUCING", dict(bl.EXTRA_PRODUCING))
    ia.register()
    ia.register()  # idempotent
    assert ia.FORCED in bl.EXTRA_PRODUCING and ia.FORCED not in bl.PRODUCING_BASELINES
    assert ia.FORCED not in {m.producing for m in load_roster(ia.ROSTER).members}


def test_the_world_set_is_every_gate_world_and_four_guards_a_size() -> None:
    from tokenomics.eval.registry import DEVELOPMENT, load_registry

    reg = load_registry(ia.REGISTRY)
    ws = ia.worlds(reg)
    assert {e.id for e in ws if e.status == "gate"} == {e.id for e in reg.gate_worlds(DEVELOPMENT)}
    guards = [e for e in ws if e.status == "guard"]
    assert sorted((e.size, e.regime) for e in guards) == sorted([(s, r) for s in (12, 42) for r in
                                                                 ("calm", "calm", "shocked", "shocked")])
