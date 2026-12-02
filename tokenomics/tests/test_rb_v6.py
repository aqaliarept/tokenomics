"""Feature version v6 (rebuild-learned-stack ruling 24, ADR-0073): the market view's placed-demand series, the v6
features and the v5 network carried over with zero weights on the new columns."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

H = 18  # past the 14-cycle window, so the series drops its oldest cycle


def _views(horizon: int = H) -> list[tuple[int, Any, Any]]:
    """(cycle, system, the first producer's view) at every producing turn of the first producer, under k5_rf5x x
    makeable_split, on a 12-producer T world with the market view on."""
    from tokenomics.env.producer_turns import default_accept_policy, default_fund_policy
    from tokenomics.eval.baselines import producing_policy
    from tokenomics.eval.routing_audit import ordering_policy
    from tokenomics.eval.runner import run_episode
    from tokenomics.train import rb_imitation as ri
    from tokenomics.train import rb_worlds as rw

    e = next(x for x in rw.train_list() if x.size == 12 and x.family == "ws_loaded")
    ep = int(e.episode_seeds[0])
    env = ri.make_env(e, ep, 0, horizon)
    base = producing_policy(ri.TEACHER_PRODUCER)
    seen: list[tuple[int, Any, Any]] = []
    placed: dict[int, dict[str, int]] = {}

    def prod(en: Any, agent: str) -> np.ndarray:
        pid = en._role[agent][1]
        t = en.system.cycle_counter
        if t not in placed:
            placed[t] = {}
            for o in en.system.orders.values():
                if o.consumer_request is not None and o.placement_cycle == t:
                    placed[t][o.product] = placed[t].get(o.product, 0) + o.quantity
        if pid == en.spec_.producer_ids[0]:
            from tokenomics.train import m6_gnn as g
            from tokenomics.train import rb_v6

            view = ri._turn_view(en, pid)
            ctx = g.producer_context(en, pid)
            seen.append((t, en.system.market_view(pid),
                         (g.producer_features_v5(view, ctx), rb_v6.producer_features_v6(view, ctx))))
        return base(en, agent)

    run_episode(env, prod, ordering_policy("makeable_split"), seed=ep, action_seed=None,
                fund_policy=default_fund_policy, accept_policy=default_accept_policy)
    return [(t, m, v, placed, env.system.market.structure) for t, m, v in seen]  # type: ignore[misc]


def test_the_placed_series_is_t_minus_13_to_t_with_its_mean() -> None:
    """ADR-0073: per declared product, the derived demand of the consumer orders placed in each of the last 14 cycles,
    the current one last, zero before the first cycle; the mean over the cycles played, at most 14."""
    from tokenomics.domain.market_view import DEMAND_HISTORY

    rows = _views()
    assert len(rows) == H
    for t, m, _f, placed, st in rows:
        for d in m.declared:
            want = []
            for c in range(t - DEMAND_HISTORY + 1, t + 1):
                q = sum(n * st.content.get(f, {f: 1}).get(d.product, 0) for f, n in placed.get(c, {}).items())
                want.append(q)
            assert list(d.placed_history) == want, (t, d.product)
            played = [w for c, w in zip(range(t - DEMAND_HISTORY + 1, t + 1), want) if c >= min(placed)]
            assert d.placed_mean == pytest.approx(sum(played) / len(played))
    assert any(any(d.placed_history) for _, m, _, _, _ in rows for d in m.declared)


def test_v6_is_v5_plus_the_placed_columns_and_v5_is_unchanged() -> None:
    """v6 = v5 with the 15 placed-demand columns appended to the product rows; every v5 block is unchanged."""
    from tokenomics.train import rb_v6

    for _t, _m, (f5, f6), _p, _st in _views(6):
        n5 = f5["product"].shape[1]
        assert f6["product"].shape[1] == n5 + len(rb_v6.V6_PRODUCT_COLS) == rb_v6.V6_DIMS["product"]
        assert np.array_equal(f6["product"][:, :n5], f5["product"])
        assert all(np.array_equal(f6[k], f5[k]) for k in ("global", "capacity", "input", "slot", "supplier"))


def test_a_v5_network_with_zero_weights_on_the_new_columns_gives_equal_outputs() -> None:
    """Ruling 24: a network fitted on v5 takes v6 inputs with the new columns' weights at zero, and its function is
    unchanged: equal gates, input fractions, accept logits and priorities."""
    from tokenomics.train import rb_imitation as ri
    from tokenomics.train import rb_nets as rn
    from tokenomics.train import rb_v6

    rec = ri.record_job(ri.jobs([_world()], [], 6)["record"][0])
    torch.manual_seed(3)
    v5 = rn.RbProducerNet()
    v5.add_turn_heads()
    v5.norm.fit([f for f, _ in rec["producer"]])
    v6 = rb_v6.widen_v5(v5)
    for (f, _), (fa, t, _) in zip(rec["producer"][:20], rec["accept"][:20]):
        f6 = f | {"product": np.concatenate([f["product"], np.full((f["product"].shape[0], 15), 3.0, np.float32)], 1)}
        g5, fr5 = v5(f)
        g6, fr6 = v6(f6)
        assert torch.allclose(g5, g6, rtol=0, atol=1e-6) and torch.allclose(fr5, fr6, rtol=0, atol=1e-6)
        fa6 = fa | {"product": np.concatenate([fa["product"], np.ones((fa["product"].shape[0], 15), np.float32)], 1)}
        for x5, x6 in zip(v5.accept_outputs(fa, t), v6.accept_outputs(fa6, t)):
            assert torch.allclose(x5, x6, rtol=0, atol=1e-6)


def _world() -> Any:
    from tokenomics.train import rb_worlds as rw

    return next(x for x in rw.train_list() if x.size == 12 and x.family == "ws_loaded")
