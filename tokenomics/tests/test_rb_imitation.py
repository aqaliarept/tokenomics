"""The rebuilt stack's networks and imitation (rebuild-learned-stack D2, D8.1, task 1.2; notes/1.2.md)."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from tokenomics.train import m6_gnn as g  # noqa: E402
from tokenomics.train import rb_nets as rn  # noqa: E402


def _market_env(horizon: int = 4) -> Any:
    from tokenomics.eval.joint_stack import joint_stack_env
    from tokenomics.eval.market_env import enable_market_view
    from tokenomics.train import rb_worlds as rb

    e = rb.train_list({12: {"ws_loaded": (1, 0)}})[0]
    env = enable_market_view(joint_stack_env(e.config(), horizon))
    env.reset(seed=e.episode_seeds[0])
    return env


def test_the_v5_producer_net_reads_the_market_view_and_keeps_the_m6_heads() -> None:
    env = _market_env()
    pid = sorted(env.system.producing_agents)[0]
    f = g.features_for(env.system.producer_entity_view(pid), g.producer_context(env, pid), g.FEATURES_V5)
    assert {k: f[k].shape[1] for k in rn.V5_DIMS} == rn.V5_DIMS
    net = rn.RbProducerNet()
    gates, frac = net(f)
    assert gates.shape == (3,) and frac.shape == (len(f["inputs"]),) and bool(((frac > 0) & (frac < 1)).all())
    assert net.embed(f).shape == (4 * g.HIDDEN,)
    net.add_turn_heads()
    assert net.turn is not None
    with pytest.raises(NotImplementedError):
        g.ProducerGNN(features=g.FEATURES_V5)  # m6_gnn is not edited: v5 is this class's


def test_the_orderer_scores_each_edge_with_its_size_against_makeable() -> None:
    from tokenomics.eval.rotation_routers import _slots

    env = _market_env(horizon=3)
    net = rn.RbOrdererNet()
    seen = 0
    for agent in env.agent_iter():
        if env.terminations.get(agent) or env.truncations.get(agent):
            env.step(None)
            continue
        role, aid = env._role[agent]
        if role == "order" and env.system.cycle_counter >= 1:
            slots = _slots(env, agent)
            if slots:
                view = env.system.product_stream_view(aid)
                f = g.orderer_features(view, slots, env.spec_.producer_ids)
                f["edge"] = rn.orderer_edges(view, slots, f)
                out = net(f)
                assert [len(x) for x in out] == [len(el) for el in f["elig"]]
                assert all(e.shape == (len(el), rn.EDGE_DIM) for e, el in zip(f["edge"], f["elig"]))
                seen += 1
        env.step(env.action_space(agent).sample() * 0)
    assert seen
