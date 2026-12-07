"""The replenishment bound (ADR-0074, rebuild ruling 37): unset is today's encoding byte for byte; under `headroom` an
input ask may exceed `max_replenish` (the scale's unit unchanged) up to the inventory headroom, the box's edge is
watched, no decoded command ever exceeds the headroom, and the `random` producer keeps the legacy range."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from tokenomics.domain.config import load_config
from tokenomics.env.aec_env import EDGE_STATS, TokenomicsAECEnv
from tokenomics.env.decode import decode_producing, replenish_edge_asks
from tokenomics.env.spaces import ACTION_LOGIT_BOUND as B
from tokenomics.env.spaces import REPLENISH_SCALE_MAX as K
from tokenomics.env.spaces import build_spec, config_fingerprint
from tokenomics.eval.baselines import ORDERING_BASELINES, PRODUCING_BASELINES
from tokenomics.eval.events.world import config_from_json, config_json
from tokenomics.eval.runner import run_episode


def _config(bound: str | None = None):  # noqa: ANN202
    from pathlib import Path

    base = load_config(Path(__file__).resolve().parents[1] / "tokenomics" / "config" / "phase1.json")
    return base if bound is None else dataclasses.replace(base, replenish_bound=bound)


def _views(env: TokenomicsAECEnv) -> list:
    env.reset(seed=3)
    return [(pid, p.view()) for pid, p in sorted(env.system.producing_agents.items())
            if env.spec_.producer_inputs[pid]]


def test_unset_is_todays_encoding_and_digest() -> None:
    base = _config()
    spec = build_spec(base)
    assert spec.replenish_bound == "max_replenish"
    space = spec.producing_action_space()
    assert float(space.low.min()) == -B and float(space.high.max()) == B
    # an explicit default loads as unset: the same fingerprint and the same stored world
    text = config_json(base)
    assert "replenishBound" not in text
    import json

    d = json.loads(text)
    d["replenishBound"] = "max_replenish"
    again = config_from_json(json.dumps(d))
    assert again.replenish_bound is None and config_fingerprint(again) == config_fingerprint(base)
    with pytest.raises(ValueError):
        d["replenishBound"] = "unbounded"
        config_from_json(json.dumps(d))


def test_headroom_widens_only_the_replenish_components_and_round_trips() -> None:
    cfg = _config("headroom")
    spec = build_spec(cfg)
    space = spec.producing_action_space()
    g = spec.num_inputs
    assert np.all(space.high[:g] == K * B) and np.all(space.high[g:] == B) and np.all(space.low == -B)
    assert config_fingerprint(cfg) != config_fingerprint(_config())  # a headroom checkpoint is its own economy
    back = config_from_json(config_json(cfg))
    assert back.replenish_bound == "headroom" and config_fingerprint(back) == config_fingerprint(cfg)


def test_the_scale_is_unchanged_and_asks_may_exceed_the_cap_up_to_headroom() -> None:
    cap, head = TokenomicsAECEnv(config=_config()), TokenomicsAECEnv(config=_config("headroom"))
    for (pid, v_cap), (_, v_head) in zip(_views(cap), _views(head)):
        g, mr = cap.spec_.num_inputs, cap.spec_.max_replenish[pid]
        prod = cap.spec_.producer_inputs[pid][0]
        a = np.full(g + 3, -1.0)
        a[cap.spec_.input_index[prod]] = 0.5 * B  # within the cap: the same ask in both bounds
        assert decode_producing(cap.spec_, a, v_cap) == decode_producing(head.spec_, a, v_head)
        a[cap.spec_.input_index[prod]] = 3 * B  # three max_replenish: capped at one today, three under headroom
        q_cap = decode_producing(cap.spec_, a, v_cap).replenishments.get(prod, 0)
        q_head = decode_producing(head.spec_, a, v_head).replenishments.get(prod, 0)
        assert q_cap == min(mr, max(0, v_cap.headroom))
        assert q_head == min(3 * mr, max(0, v_head.headroom))
        assert replenish_edge_asks(head.spec_, a, v_head) == (0, 0)
        a[cap.spec_.input_index[prod]] = K * B * 2  # beyond the box: read at its edge, and counted
        assert replenish_edge_asks(head.spec_, a, v_head) == (1, K * mr)
        assert replenish_edge_asks(cap.spec_, a, v_cap) == (0, 0)


@pytest.mark.parametrize("bound", [None, "headroom"])
def test_no_decoded_command_exceeds_the_headroom(bound: str | None) -> None:
    """The ruling's condition 3: `ProducingAgent.handle_cmd` never checks an ask against headroom; decode's joint rule
    is the enforcement point (ADR-0074), in both bounds."""
    env = TokenomicsAECEnv(config=_config(bound))
    rng = np.random.default_rng(0)
    views = _views(env)
    for _ in range(400):
        for pid, v in views:
            g = env.spec_.num_inputs
            a = rng.uniform(-B, K * B * 1.5, size=g + 3)
            hr = int(rng.integers(0, 3 * K * env.spec_.max_replenish[pid]))
            vv = dataclasses.replace(v, headroom=hr) if dataclasses.is_dataclass(v) else v
            cmd = decode_producing(env.spec_, a, vv)
            assert sum(cmd.replenishments.values()) <= max(0, vv.headroom)


def test_random_producer_rows_unchanged_under_headroom() -> None:
    """The ruling's condition 2: `random` samples the legacy range in both bounds, so its episode is today's."""
    rows = []
    for bound in (None, "headroom"):
        env = TokenomicsAECEnv(config=_config(bound), horizon=20)
        st = run_episode(env, PRODUCING_BASELINES["random"], ORDERING_BASELINES["even_split"], seed=5, action_seed=11)
        rows.append({k: v for k, v in env.episode_stats.items() if k not in EDGE_STATS})
        if bound == "headroom":
            assert env.episode_stats["replenish_edge_asks"] == 0 and env.episode_stats["replenish_edge_units"] == 0
        else:
            assert not set(EDGE_STATS) & set(env.episode_stats)
    assert rows[0] == rows[1]


def test_capped_member_rows_unchanged_under_headroom_and_the_uncapped_member_asks_above_the_cap() -> None:
    """Rebuild ruling 37 step 2: `k5_rf5x` plays the same episode under either bound (its raw asks never exceed B);
    `k5_rf5x_nocap` asks above one `max_replenish` where its headroom allows, and only under `headroom` does decode let
    it through."""
    from tokenomics.eval.baselines import K5_RF5X, K5_RF5X_NOCAP, producing_policy

    rows = []
    for bound in (None, "headroom"):
        env = TokenomicsAECEnv(config=_config(bound), horizon=20)
        run_episode(env, producing_policy(K5_RF5X), ORDERING_BASELINES["even_split"], seed=5)
        rows.append({k: v for k, v in env.episode_stats.items() if k not in EDGE_STATS})
    assert rows[0] == rows[1]
    above, through = 0, 0
    for bound in (None, "headroom"):
        base = _config(bound)  # a small per-ask cap so the planner wants more than one `max_replenish`
        cfg = dataclasses.replace(base, producer_configs=[dataclasses.replace(p, max_replenish=2)
                                                          for p in base.producer_configs])
        env = TokenomicsAECEnv(config=cfg, horizon=20)
        env.reset(seed=5)
        pol = producing_policy(K5_RF5X_NOCAP)
        for agent in env.agent_iter():
            if env.terminations[agent] or env.truncations[agent]:
                env.step(None)
                continue
            role, pid = env._role[agent]
            if role == "prod":
                a = pol(env, agent)
                view = env.system.producing_agents[pid].view()
                cmd = decode_producing(env.spec_, a, view)
                assert sum(cmd.replenishments.values()) <= max(0, view.headroom)
                mr = env.spec_.max_replenish[pid]
                above += int(any(a[env.spec_.input_index[g]] > B + 1e-6 for g in env.spec_.producer_inputs[pid]))
                through += int(bound == "headroom" and any(q > mr for q in cmd.replenishments.values()))
                env.step(a)
            else:
                env.step(ORDERING_BASELINES["even_split"](env, agent) if role == "order" else None)
    assert above > 0 and through > 0


def test_the_unset_setting_leaves_every_digest_and_the_registry_replay_unchanged() -> None:
    """The director, 2026-12-07: with the setting unset `config_digest` is today's (the registry's replay check reads
    it), and the packaged registries still load (their recorded config sha256 replay); set, the digest moves."""
    from tokenomics.eval import registry as reg
    from tokenomics.eval.routing_audit import config_digest

    cfg = _config()
    assert config_digest(cfg) == config_digest(dataclasses.replace(cfg, replenish_bound=None))
    assert config_digest(dataclasses.replace(cfg, replenish_bound="headroom")) != config_digest(cfg)
    loaded = 0
    for name in ("REGISTRY_V2", "REGISTRY_V3"):
        path = getattr(reg, name, None)
        if path is None or not Path(path).exists() or Path(path).read_bytes()[:40].startswith(b"version https://git-lfs"):
            continue
        reg.load_registry(path)  # runs `check_replay`: every recorded config sha256 replays
        loaded += 1
    if not loaded:
        pytest.skip("no packaged registry content here (git lfs pull)")


def test_the_uncapped_member_drops_the_fund_over_cost_cap() -> None:
    """The director's audit D1: the capped planner cuts its asks to int(fund // replenish_cost_per_unit); the uncapped
    member does not (its asks are min(short, room)), while the capped member is unchanged."""
    from tokenomics.eval.baselines import K5_RF5X, K5_RF5X_NOCAP, planner_funding_budget, producing_policy

    base = _config("headroom")
    # a unit cost so high that fund // cost is 1 unit: the capped planner may ask one unit a cycle at most
    env0 = TokenomicsAECEnv(config=base, horizon=20)
    env0.reset(seed=5)
    fund = float(planner_funding_budget(env0.system, "p3")) or float(base.cycle_emission) / 2
    cost = max(1, int(fund // 1.5))
    cfg = dataclasses.replace(base, producer_configs=[
        dataclasses.replace(p, replenish_cost_per_unit=cost) for p in base.producer_configs])
    asked = {}
    for name in (K5_RF5X, K5_RF5X_NOCAP):
        env = TokenomicsAECEnv(config=cfg, horizon=20)
        env.reset(seed=5)
        pol, total, capped_room = producing_policy(name), 0, 0
        for agent in env.agent_iter():
            if env.terminations[agent] or env.truncations[agent]:
                env.step(None)
                continue
            role, pid = env._role[agent]
            if role == "prod":
                a = pol(env, agent)
                if env.spec_.producer_inputs[pid]:
                    view = env.system.producing_agents[pid].view()
                    q = sum(decode_producing(env.spec_, a, view).replenishments.values())
                    cap = int(float(planner_funding_budget(env.system, pid)) // cost)
                    total = max(total, q - cap)
                env.step(a)
            else:
                env.step(ORDERING_BASELINES["even_split"](env, agent) if role == "order" else None)
        asked[name] = total
    assert asked[K5_RF5X] <= 0 < asked[K5_RF5X_NOCAP]


def test_the_uncapped_member_decides_investments_as_the_capped_one_when_asks_do_not_bind() -> None:
    """The superviser's fix after the review: the uncapped member lifts only the cuts on its asks (the per-ask cap and
    the fund-over-cost cut); the cost stays set, so on the same state, where the capped member's asks hit neither cut,
    its restoration, upgrade and expansion bits equal the capped member's."""
    from tokenomics.eval.baselines import K5_RF5X, K5_RF5X_NOCAP, planner_funding_budget, producing_policy

    env = TokenomicsAECEnv(config=_config("headroom"), horizon=30)
    env.reset(seed=7)
    capped, nocap = producing_policy(K5_RF5X), producing_policy(K5_RF5X_NOCAP)
    compared = 0
    for agent in env.agent_iter():
        if env.terminations[agent] or env.truncations[agent]:
            env.step(None)
            continue
        role, pid = env._role[agent]
        if role != "prod":
            env.step(ORDERING_BASELINES["even_split"](env, agent) if role == "order" else None)
            continue
        a, b = capped(env, agent), nocap(env, agent)
        sp, g = env.spec_, env.spec_.num_inputs
        view = env.system.producing_agents[pid].view()
        q = decode_producing(sp, a, view).replenishments
        unit = sp.producer_mechanics[pid].replenish_cost_per_unit
        cost_room = int(float(planner_funding_budget(env.system, pid)) // float(unit)) if unit else None
        binds = any(v >= sp.max_replenish[pid] for v in q.values()) or sum(q.values()) >= max(0, view.headroom) or \
            (cost_room is not None and sum(q.values()) >= cost_room)
        if not binds:
            compared += 1
            assert list(a[g:g + 3] > 0) == list(b[g:g + 3] > 0), (pid, a[g:], b[g:])
        env.step(a)
    assert compared > 0
