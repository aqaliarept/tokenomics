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


def test_k5_rf5x_is_the_forced_arm_under_its_roster_name() -> None:
    """add-gate-v3 R10 ruling 1 (ADR-0071): on a played horizon-12 episode `k5_rf5x`'s action equals EXP-0152's forced
    arm's (`diag_k5_exp`) byte for byte, and `k5_rf5`'s but for the expansion toggle at +B; it is an extra producer,
    never a `PRODUCING_BASELINES` entry."""
    from tokenomics.eval.joint_stack import joint_stack_env
    from tokenomics.eval.registry import WS_LOADED
    from tokenomics.eval.runner import run_episode

    assert bl.K5_RF5X == "entity_planner_buyahead_k5_rf5_ex" and bl.K5_RF5X in bl.EXTRA_PRODUCING
    assert bl.K5_RF5X not in bl.PRODUCING_BASELINES
    from tokenomics.eval import prescreen as p

    d = next(x for x in p.draws("development", WS_LOADED, 12, "calm") if x.candidate is not None)
    e = p.candidate_entry("development", WS_LOADED, 12, "calm", d)
    env = joint_stack_env(e.config(), 12)
    base, ex, forced = (bl.producing_policy(ia.K5), bl.producing_policy(bl.K5_RF5X),
                        ia.forced_expansion(bl.producing_policy(ia.K5)))
    seen: list[bool] = []

    def prod(env_: object, agent: str) -> np.ndarray:
        b, x, f = base(env_, agent), ex(env_, agent), forced(env_, agent)
        k = env_.spec_.num_inputs + 2  # type: ignore[attr-defined]
        seen.append(x.dtype == f.dtype and x.tobytes() == f.tobytes()
                    and np.array_equal(np.delete(np.asarray(b, np.float32), k), np.delete(x, k))
                    and x[k] == bl.ACTION_LOGIT_BOUND)
        return x

    run_episode(env, prod, bl.ORDERING_BASELINES["proportional"], seed=e.episode_seeds[0])
    assert seen and all(seen)
