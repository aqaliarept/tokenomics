"""Heuristic (non-RL) policies that act through the env action API (ADR-0025).

White-box for measurement — they read `env.system` directly rather than decoding
the observation vector. A policy is `callable(env, agent) -> np.ndarray` in the
env's action space: both roles are now continuous `Box` actions (ADR-0026), so a
baseline emits the *raw* vector decode interprets.

Producing action = Box(G + 3): G replenishment dims then [restoration, upgrade,
inventory_expansion] toggles. A positive raw value fires a toggle; a full
(+BOUND) replenish dim asks for the per-cycle ceiling (decode caps it to
headroom). Ordering action = Box(K*P): per slot, a raw logit per producer; decode
restricts to the order's eligible producers and softmaxes.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from ..domain.common import is_nan
import math
import weakref
from dataclasses import replace

from ..domain.producer_planner import (
    DEFAULT_INPUT_STOCK_TARGET,
    plan_producer_command,
    score_producer_entity_view,
)
from ..domain.producer_view import ProducerEntityView
from ..domain.producing_agent import ProducingAgentCommand
from ..env.spaces import ACTION_LOGIT_BOUND, OBS_CLIP, EnvSpec
from .rotation_routers import (
    ordering_even_split_rotating,
    ordering_makeable_split,
    ordering_makeable_weighted_whole,
    ordering_random_whole,
    ordering_round_robin,
)

if TYPE_CHECKING:
    from ..env import TokenomicsAECEnv

# A policy maps (env, agent name) -> a raw env-space action vector.
Policy = Callable[["TokenomicsAECEnv", str], np.ndarray]


# --- observation-compatible baselines (NEXT STEPS stage 1) ---
# Unlike the white-box baselines above, these decide from ONLY the observation
# vector the RL policy sees — never env.system. The decision is a pure function of
# (spec, obs): the spec supplies the *static* layout + normalization constants
# (cap/inv refs, replenish ceiling) that interpret the obs, exactly what a trained
# net learns implicitly. This makes them the fair "observation-compatible baseline"
# the release bar is measured against.
def decide_producing_obs(
    spec: EnvSpec,
    obs: np.ndarray,
    pid: str,
    *,
    threshold: float,
    stock_target: int,
) -> np.ndarray:
    """Obs-only analog of `producing_stock_aware`: restore when an observed capacity
    ratio drops below `threshold`. Reads current/max capacity straight from the
    producing obs layout (encode.encode_producing)."""
    t = spec.num_types
    caps = obs[0:t]
    maxs = obs[t : 2 * t]
    act = np.zeros(spec.producing_action_dim, dtype=np.float32)
    low = any(maxs[i] > 0 and caps[i] < threshold * maxs[i] for i in range(t))
    if low:
        act[spec.num_inputs + 0] = ACTION_LOGIT_BOUND  # restoration toggle

    # top each relevant input toward `stock_target`, reading observed stock from the
    # inventory section of the obs (denormalized by inv_ref) and mapping the wanted
    # quantity back to its raw value (raw/BOUND*max_r -> qty, mirrors decode).
    inv_start = 2 * t + 4  # after caps(2T), requested(1), 3 invest-running flags
    inbound_start = inv_start + spec.num_inputs  # in-flight replenishment (ADR-0041)
    max_r = max(1, spec.max_replenish[pid])
    for prod in spec.producer_inputs[pid]:
        gi = spec.input_index[prod]
        # count in-flight inbound so we do not re-order stock already on the way —
        # mirrors the white-box `producing_stock_aware`; without it a deep pipeline
        # never primes (Finding A).
        have = (obs[inv_start + gi] + obs[inbound_start + gi]) * spec.inv_ref
        want = stock_target - have
        if want > 0:
            act[gi] = min(1.0, want / max_r) * ACTION_LOGIT_BOUND
    return act


def _ordering_obs_price_action(spec: EnvSpec, prices: np.ndarray) -> np.ndarray:
    logits = np.where(prices > 0.0, -prices, -ACTION_LOGIT_BOUND).astype(np.float32)
    mat = np.tile(logits, (spec.k_stream, 1))  # k_stream == k except corrected v4 (O0)
    return np.clip(mat, -ACTION_LOGIT_BOUND, ACTION_LOGIT_BOUND).astype(np.float32).flatten()


def decide_ordering_obs(spec: EnvSpec, obs: np.ndarray) -> np.ndarray:
    """Obs-only ordering router: the ordering obs hides producer capacity (ADR-0029),
    so the only routing signal available is each producer's cut-off price. Route
    toward the *cheapest* (lowest cut-off price = most spare/least contested
    capacity) by emitting a per-producer logit of -price, replicated across slots;
    decode masks each slot to its eligible producers and softmaxes."""
    # version-aware: the cut-off price block moved under enriched v2 obs (strided in the
    # per-producer block), so read it via the spec's indices, not a hardcoded v1 offset —
    # keeps obs_price identical across v1/v2 (the search candidate held fixed).
    prices = np.asarray(obs[spec.ordering_price_indices()], dtype=np.float32)
    # prefer lower cut-off price (slack capacity), BUT a 0 price is "no production
    # yet" (UNDEFINED -> 0 in encode), not "cheapest" — often a producer that cannot
    # produce (capacity hidden, ADR-0029). Park unproven producers at the floor so a
    # proven cheap one always wins; at cold start all-0 collapses to an even split.
    return _ordering_obs_price_action(spec, prices)


def producing_obs_stock_aware(threshold: float = 0.6, stock_target: int = 3) -> Policy:
    """Observation-compatible counterpart of `producing_stock_aware`: same restore-
    when-low + top-up-inputs behavior, but decided from `env.observe(agent)` alone —
    never `env.system`. The fair producing bar for the RL policy."""

    def policy(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
        _, pid = env._role[agent]
        return decide_producing_obs(
            env.spec_, env.observe(agent), pid, threshold=threshold, stock_target=stock_target
        )

    return policy


def ordering_obs_price(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
    """Observation-compatible ordering baseline: routes by observed cut-off price
    (no capacity/throughput, unlike the white-box `ordering_proportional`)."""
    return decide_ordering_obs(env.spec_, env.observe(agent))


def ordering_obs_price_from_state(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
    """Fast search equivalent of `ordering_obs_price`.

    Ordering observations encode only the latest producer cut-off prices for this
    baseline. During ordering, `system.producer_infos` is the same snapshot used by
    `env.observe()`, so the action is identical without constructing the full
    product-stream/enriched observation. Keep `ORDERING_BASELINES["obs_price"]`
    observation-only; use this only in search internals.
    """
    prices = np.asarray([
        0.0 if is_nan(env.system.producer_infos[pid].cut_off_price)
        else np.clip(
            env.system.producer_infos[pid].cut_off_price / env.spec_.price_ref,
            0.0, OBS_CLIP,
        )
        for pid in env.spec_.producer_ids
    ], dtype=np.float32)
    return _ordering_obs_price_action(env.spec_, prices)


def _producing(
    env: "TokenomicsAECEnv",
    agent: str,
    *,
    restore: bool,
    upgrade: bool = False,
    stock_target: int = 0,
) -> np.ndarray:
    sp = env.spec_
    _, pid = env._role[agent]
    p = env.system.producing_agents[pid]
    act = np.zeros(sp.producing_action_dim, dtype=np.float32)
    if stock_target > 0:
        # top each relevant input up toward `stock_target` (current + inbound),
        # mapping the desired quantity back to its raw value (raw/BOUND*max -> qty).
        max_r = max(1, sp.max_replenish[pid])
        for g in sp.producer_inputs[pid]:
            have = p.inventory.get(g, 0) + p.outstanding_inbound.get(g, 0)
            want = max(0, stock_target - have)
            if want > 0:
                act[sp.input_index[g]] = min(1.0, want / max_r) * ACTION_LOGIT_BOUND
    if restore:
        act[sp.num_inputs + 0] = ACTION_LOGIT_BOUND
    if upgrade:
        act[sp.num_inputs + 1] = ACTION_LOGIT_BOUND
    return act


def _low_capacity(env: "TokenomicsAECEnv", pid: str, threshold: float) -> bool:
    p = env.system.producing_agents[pid]
    return any(p.capacities[t] < threshold * p.max_capacities[t] for t in p.capacities)


# --- producing policies ---
def producing_noop(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
    return _producing(env, agent, restore=False)


def producing_always_restore(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
    return _producing(env, agent, restore=True)


def producing_always_both(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
    return _producing(env, agent, restore=True, upgrade=True)


def producing_restore_when_low(threshold: float = 0.6) -> Policy:
    """Restore when any owned capacity drops below `threshold` of its max; never
    replenishes — so it survives but cannot feed composite assembly."""

    def policy(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
        _, pid = env._role[agent]
        return _producing(env, agent, restore=_low_capacity(env, pid, threshold))

    return policy


def producing_stock_aware(threshold: float = 0.6, stock_target: int = 3) -> Policy:
    """Restore when low AND keep input stock topped up to `stock_target` — the only
    producing baseline that keeps composite assembly fed, so consumer demand can be
    met. Tops up toward the target (not the ceiling) to avoid flooding the fund with
    unfundable replenishment orders."""

    def policy(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
        _, pid = env._role[agent]
        return _producing(
            env, agent, restore=_low_capacity(env, pid, threshold), stock_target=stock_target
        )

    return policy


def _action_from_producing_command(
    spec: EnvSpec, pid: str, cmd: ProducingAgentCommand
) -> np.ndarray:
    """Map a domain command back into the env's raw Box action contract."""
    act = np.zeros(spec.producing_action_dim, dtype=np.float32)
    max_r = max(1, spec.max_replenish[pid])
    for product, qty in cmd.replenishments.items():
        if product in spec.input_index and qty > 0:
            act[spec.input_index[product]] = min(1.0, qty / max_r) * ACTION_LOGIT_BOUND
    if cmd.do_restoration:
        act[spec.num_inputs + 0] = ACTION_LOGIT_BOUND
    if cmd.do_upgrade:
        act[spec.num_inputs + 1] = ACTION_LOGIT_BOUND
    if cmd.do_inventory_expansion:
        act[spec.num_inputs + 2] = ACTION_LOGIT_BOUND
    return act


def planner_funding_budget(system: Any, pid: str) -> int:
    """What the hand-written planner may spend on funded asks this cycle: the whole fund, under every fund rule and
    mechanism. Under a budget-first mechanism the budget prices a producer's orders; a configured cost never caps a
    quantity (ADR-0068, after EXP-0145 found the planner cap of add-budget-first-fund-diagnostic ruling 6 to be the
    cause of EXP-0144's stop)."""
    return system.investment_fund


def producing_entity_planner(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
    """EXP-0010B deterministic producer planner.

    White-box adapter: reads the domain-owned ProducerEntityView, plans a
    ProducingAgentCommand, then emits the existing raw env action. No learned actor
    and no producer command/auction changes.
    """
    _, pid = env._role[agent]
    mechanics = env.spec_.producer_mechanics[pid]
    cmd = plan_producer_command(
        env.system.producer_entity_view(pid),
        max_replenish=env.spec_.max_replenish[pid],
        replenish_cost_per_unit=mechanics.replenish_cost_per_unit,
        funding_budget=planner_funding_budget(env.system, pid),
        inventory_expansion_increases=mechanics.inventory_expansion_increases,
        inventory_expansion_cost=mechanics.inventory_expansion_cost,
    )
    return _action_from_producing_command(env.spec_, pid, cmd)


BUYAHEAD_K = 1  # task 7.18: registered stock of k cycles of recent input use (k = 2 reported)


def recent_input_use(view: ProducerEntityView) -> dict:
    """Units of each input this producer consumed per cycle, recently: sum over its products x
    of the telemetry EMA of its own completed units of x (past cycles only, folded at cycle
    end) times the recipe's input per unit I[x, g]. Every completion (an immediate composite
    or an assembled reservation) consumes its inputs, so this is the EMA of its own input use.
    Agent-local, no same-cycle visibility (ADR-0058)."""
    use: dict = {}
    for (xi, gi), n in view.relations.product_input_required.items():
        g = view.input_rows[gi].input_product
        use[g] = use.get(g, 0.0) + view.product_rows[xi].recent_completed_qty * n
    return use


def buyahead_view(view: ProducerEntityView, ahead_cycles: float) -> ProducerEntityView:
    """The view the buy-ahead planner plans its replenishment from: each input row's demand
    pressure raised by ceil(k x recent input use), so `entity_planner`'s target
    max(3, pressure + blocked) becomes max(3, pressure + blocked + ceil(k x use)): stock for k
    more cycles of its own recent use. A new view (the domain's may be cached); k <= 0 returns
    the view itself."""
    if ahead_cycles <= 0:
        return view
    use = recent_input_use(view)
    rows = [replace(r, downstream_demand_pressure=r.downstream_demand_pressure
                    + math.ceil(ahead_cycles * use.get(r.input_product, 0.0)))
            for r in view.input_rows]
    return replace(view, input_rows=rows)


def producing_entity_planner_buyahead(ahead_cycles: float = BUYAHEAD_K) -> Policy:
    """`entity_planner` that buys inputs ahead of demand (add-m4-orderer-redesign task 7.18;
    EXP-0074 / EXP-0075: most lost consumer units are inputs that arrive too late). Restoration,
    upgrade, inventory expansion and the input priority (scores) are `entity_planner`'s, from
    the unmodified view. Only the replenishment target adds k cycles of its own recent input
    use (`buyahead_view`); inventory headroom, the per-cycle replenish ceiling and the fund gate
    stay the planner's. k = 0 is `entity_planner` exactly."""

    def policy(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
        _, pid = env._role[agent]
        mechanics = env.spec_.producer_mechanics[pid]
        view = env.system.producer_entity_view(pid)
        cmd = plan_producer_command(
            buyahead_view(view, ahead_cycles),
            max_replenish=env.spec_.max_replenish[pid],
            replenish_cost_per_unit=mechanics.replenish_cost_per_unit,
            funding_budget=planner_funding_budget(env.system, pid),
            scores=score_producer_entity_view(view, input_stock_target=DEFAULT_INPUT_STOCK_TARGET),
            inventory_expansion_increases=mechanics.inventory_expansion_increases,
            inventory_expansion_cost=mechanics.inventory_expansion_cost,
        )
        return _action_from_producing_command(env.spec_, pid, cmd)

    policy.ahead_cycles = ahead_cycles  # type: ignore[attr-defined]  (k, for tests / records)
    return policy


RF_ALPHA = 0.3  # task 7.22: EMA weight of the kept-room estimate (the telemetry's alpha)


def _with_inbound(view: ProducerEntityView, extra: dict, headroom: int) -> ProducerEntityView:
    """`view` with `extra` units counted as already inbound and `headroom` left (so a planner
    pass plans on top of what earlier passes ordered). A new view; the domain's may be cached."""
    rows = [replace(r, outstanding_inbound=r.outstanding_inbound + extra.get(r.input_product, 0))
            for r in view.input_rows]
    return replace(view, input_rows=rows,
                   globals=replace(view.globals, inventory_headroom=max(0, headroom)))


def blocked_shortfall(view: ProducerEntityView) -> dict:
    """Per input: units its live reservations still need beyond stock and inbound."""
    return {r.input_product: max(0, r.blocked_reservation_qty - r.inventory - r.outstanding_inbound)
            for r in view.input_rows}


def plan_reservations_first(view: ProducerEntityView, *, ahead_cycles: float, max_replenish: int,
                            replenish_cost_per_unit, funding_budget, kept_room: int,
                            inventory_expansion_increases: int, inventory_expansion_cost,
                            blocked_first: bool = True, keep_room: bool = True,
                            expand_early: bool = True,
                            plan_view: ProducerEntityView | None = None) -> ProducingAgentCommand:
    """"Reservations first" (add-m4-orderer-redesign task 7.22, notes/7.22.md) on top of buy-ahead:
    (1) the cycle's headroom and per-input ceiling go first to inputs live reservations still lack
    (`blocked_shortfall`, by input value); (2) the buy-ahead k-term may not use the last
    `kept_room` units of headroom; (3) an inventory expansion is also requested when headroom is
    below the total blocked shortfall. Restoration, upgrade and the input priority are the
    buy-ahead planner's. With (1)-(3) off this is `producing_entity_planner_buyahead` exactly.
    `plan_view` (M5 task 2.1): the view the base plans its buying from instead of
    `buyahead_view(view, ahead_cycles)` (the input priority is still scored from `view`); None keeps
    every existing caller unchanged."""
    scores = score_producer_entity_view(view, input_stock_target=DEFAULT_INPUT_STOCK_TARGET)
    kw = dict(max_replenish=max_replenish, replenish_cost_per_unit=replenish_cost_per_unit,
              funding_budget=funding_budget, scores=scores,
              inventory_expansion_increases=inventory_expansion_increases,
              inventory_expansion_cost=inventory_expansion_cost)
    base = plan_producer_command(
        buyahead_view(view, ahead_cycles) if plan_view is None else plan_view, **kw)
    if not (blocked_first or keep_room or expand_early):
        return base
    # the buy-ahead planner's own replenishment budget: headroom, capped by the fund after the
    # restoration it chose (its own order of spending)
    restore_cost = next((int(r.restore_cost) for r in view.capacity_rows if r.restore_cost > 0), 0)
    budget = None if funding_budget is None else float(max(0, funding_budget))
    if budget is not None and base.do_restoration:
        budget -= max(0, restore_cost)
    room = max(0, view.globals.inventory_headroom)
    if budget is not None and replenish_cost_per_unit:
        room = min(room, int(budget // float(replenish_cost_per_unit)))
    short = blocked_shortfall(view)
    order: dict = {}
    if not (blocked_first or keep_room):  # (3) alone (M5 1.1): buying stays the buy-ahead plan's
        order = dict(base.replenishments)
    if blocked_first:  # (1)
        for g in sorted((g for g, q in short.items() if q > 0),
                        key=lambda g: (-scores.input_value.get(g, 0.0), str(g))):
            q = min(short[g], max_replenish, room)
            if q > 0:
                order[g] = q
                room -= q
    if blocked_first or keep_room:  # the staged plan of (1) / (2)
        plain = dict(kw, scores=scores, funding_budget=None, replenish_cost_per_unit=None)
        # entity_planner's own target on top of (1), then the k-term on top, minus kept room
        step2 = plan_producer_command(_with_inbound(view, order, room), **plain).replenishments
        for g, q in step2.items():
            order[g] = order.get(g, 0) + q
        room -= sum(step2.values())
        reserve = kept_room if keep_room else 0
        step3 = plan_producer_command(
            buyahead_view(_with_inbound(view, order, room - reserve), ahead_cycles),
            **plain).replenishments
        for g, q in step3.items():
            order[g] = order.get(g, 0) + q
        order = {g: min(q, max_replenish) for g, q in order.items() if q > 0}
    # upgrade and expansion as the planner spends: after restoration and replenishment
    if budget is not None and replenish_cost_per_unit:
        budget -= sum(order.values()) * float(replenish_cost_per_unit)
    upgrade_cost = next((int(r.upgrade_cost) for r in view.capacity_rows if r.upgrade_cost > 0), 0)
    upgrade = base.do_upgrade and (budget is None or upgrade_cost <= 0 or budget >= upgrade_cost)
    if upgrade and budget is not None:
        budget -= max(0, upgrade_cost)
    expand = base.do_inventory_expansion
    if (expand_early and not expand and view.globals.active_investments[2] == 0.0
            and inventory_expansion_increases > 0
            and view.globals.inventory_headroom < sum(short.values())):  # (3)
        expand = budget is None or inventory_expansion_cost <= 0 or budget >= inventory_expansion_cost
    return ProducingAgentCommand(do_restoration=base.do_restoration, do_upgrade=upgrade,
                                 do_inventory_expansion=expand, replenishments=order)


def over_sustainable_max(view: ProducerEntityView) -> bool:
    """M5 task 4.2f (DIAGNOSTICS 29, the upgrade trap): the upgraded type's degradation after the
    upgrade would exceed what one restoration returns. Degradation is a percentage of max; the view
    holds this cycle's ceil(d% x max / 100), so the post-upgrade degradation is estimated as
    ceil(degradation x (max + upgrade_effect) / max), never below the exact value (supervisor
    decision: view only). A type the restoration does not target (restore_effect 0) gets no cap
    (supervisor decision: degradation stays proportional to max, so an upgrade barely changes its
    time to zero). Both in notes/4.2f.md."""
    for r in view.capacity_rows:
        if r.upgrade_effect > 0 and r.restore_effect > 0 and r.max > 0:
            if math.ceil(r.degradation * (r.max + r.upgrade_effect) / r.max) > r.restore_effect:
                return True
    return False


def over_sustainable_max_exact(view: ProducerEntityView) -> bool:
    """rf5 (producer finalization, supervisor decision 2026-11-05): `over_sustainable_max` with the
    producer's own degradation rate (`CapacityRow.degradation_rate`) instead of the estimate from
    `degradation`, which errs at a small max (DIAGNOSTICS 29: atlas 12-0391's p1_1 at max 1). The
    post-upgrade degradation is ceil(rate x (max + upgrade_effect) / 100), exactly the domain's
    `degradation_for`; no cap when restore_effect = 0, as rf4."""
    for r in view.capacity_rows:
        if r.upgrade_effect > 0 and r.restore_effect > 0:
            if math.ceil(r.degradation_rate * (r.max + r.upgrade_effect) / 100) > r.restore_effect:
                return True
    return False


def producing_entity_planner_buyahead_rf(ahead_cycles: float = 4, *, blocked_first: bool = True,
                                         keep_room: bool = True,
                                         expand_early: bool = True,
                                         upgrade_cap: bool | str = False) -> Policy:
    """`entity_planner_buyahead` at k plus "reservations first" (task 7.22). The kept room R is
    the ceiling of an EMA (alpha `RF_ALPHA`) of this producer's past cycles' total blocked
    shortfall, kept per (system, producer) in the policy and read before the current cycle's value
    enters it (agent-local, past cycles only; ADR-0058). The state is keyed by the `System` object
    itself (weakly), never by its address: a new episode always starts at R = 0, whatever ran
    earlier in the process (review m4-orderer-7-22); a cycle counter below the stored one (the
    same system replayed) also restarts it. `upgrade_cap` (M5 task 4.2f, rf4): an upgrade the plan
    chose is dropped when `over_sustainable_max(view)` (rf5: `upgrade_cap="exact"`,
    `over_sustainable_max_exact`); the rest of the command is unchanged (the
    budget is not re-spent, as the EXP-0083 diagnostic's veto). Blocked upgrades are counted per
    system in `policy.upgrades_blocked`."""
    state: "weakref.WeakKeyDictionary[object, dict]" = weakref.WeakKeyDictionary()
    blocked: "weakref.WeakKeyDictionary[object, int]" = weakref.WeakKeyDictionary()

    def policy(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
        _, pid = env._role[agent]
        mechanics = env.spec_.producer_mechanics[pid]
        view = env.system.producer_entity_view(pid)
        per_system = state.setdefault(env.system, {})
        cycle = env.system.cycle_counter
        last_cycle, ema = per_system.get(pid, (None, 0.0))
        if last_cycle is not None and cycle < last_cycle:
            last_cycle, ema = None, 0.0
        cmd = plan_reservations_first(
            view, ahead_cycles=ahead_cycles, max_replenish=env.spec_.max_replenish[pid],
            replenish_cost_per_unit=mechanics.replenish_cost_per_unit,
            funding_budget=planner_funding_budget(env.system, pid), kept_room=math.ceil(ema),
            inventory_expansion_increases=mechanics.inventory_expansion_increases,
            inventory_expansion_cost=mechanics.inventory_expansion_cost,
            blocked_first=blocked_first, keep_room=keep_room, expand_early=expand_early)
        if upgrade_cap and cmd.do_upgrade and (
                over_sustainable_max_exact(view) if upgrade_cap == "exact"
                else over_sustainable_max(view)):
            cmd = replace(cmd, do_upgrade=False)
            blocked[env.system] = blocked.get(env.system, 0) + 1
        if cycle != last_cycle:
            per_system[pid] = (cycle, RF_ALPHA * sum(blocked_shortfall(view).values())
                               + (1.0 - RF_ALPHA) * ema)
        return _action_from_producing_command(env.spec_, pid, cmd)

    policy.ahead_cycles = ahead_cycles  # type: ignore[attr-defined]
    policy.rf_parts = (blocked_first, keep_room, expand_early)  # type: ignore[attr-defined]
    policy.rf_state = state  # type: ignore[attr-defined]  (for tests)
    if upgrade_cap:
        policy.upgrades_blocked = blocked  # type: ignore[attr-defined]
    return policy


def producing_entity_planner_from_scorer(scorer, *, replenish_tie_rel_tol: float = 0.0) -> Policy:
    """Build an EXP-0010C producer policy from a local scorer closure.

    The closure receives the domain `ProducerEntityView` and returns
    `ProducerLocalScores`; this adapter keeps feasibility and raw action encoding in
    the existing deterministic planner path. `replenish_tie_rel_tol` lets the planner
    treat near-equal learned input values as tied and split scarce headroom evenly
    (fork/join paired inputs, EXP-0017); 0.0 keeps exact-tie behavior.
    """

    def policy(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
        _, pid = env._role[agent]
        view = env.system.producer_entity_view(pid)
        mechanics = env.spec_.producer_mechanics[pid]
        cmd = plan_producer_command(
            view,
            max_replenish=env.spec_.max_replenish[pid],
            replenish_cost_per_unit=mechanics.replenish_cost_per_unit,
            funding_budget=planner_funding_budget(env.system, pid),
            scores=scorer(view),
            inventory_expansion_increases=mechanics.inventory_expansion_increases,
            inventory_expansion_cost=mechanics.inventory_expansion_cost,
            replenish_tie_rel_tol=replenish_tie_rel_tol,
        )
        return _action_from_producing_command(env.spec_, pid, cmd)

    return policy


# --- ordering policies: raw logit vector of length k*P ---
def ordering_even_split(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
    # zero logits -> uniform softmax over each order's eligible producers
    return np.zeros(env.spec_.ordering_action_dim, dtype=np.float32)


def ordering_proportional(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
    """Weight each *eligible* producer by its throughput for the order's required
    bundle — units it could make this cycle, `min_t(capacity[t] // unit[t])` — so
    spare capacity in *irrelevant* types does not inflate its share. Logit =
    log(throughput), clamped to the action bound; softmax recovers the proportions."""
    sp = env.spec_
    _, aid = env._role[agent]
    view = env.system.ordering_agents[aid].view(env.system.producer_infos)
    mat = np.zeros((sp.k_stream, sp.num_producers), dtype=np.float32)  # corrected v4 bound (O0)
    for k, oid in enumerate(sorted(view.incoming)):
        if k >= sp.k_stream:
            break
        oi = view.incoming[oid]
        # OrderInfo no longer carries capacity (ADR-0029); a white-box baseline
        # reads the recipe straight from the process sheet to gauge throughput.
        require = env.system.process_sheets[oi.product].require
        for pid in view.eligible[oid]:
            p = env.system.producing_agents[pid]  # white-box: capacity net of reservations
            reserved = p.reserved_capacity()
            avail = {t: p.capacities[t] - reserved.get(t, 0) for t in require}
            throughput = min(avail[t] // c for t, c in require.items())
            # A producer that can make 0 units must rank well below one that can make
            # 1 (log(max(.,1)) collapsed both to 0): floor it at -BOUND -> ~0 share.
            if throughput <= 0:
                logit = -ACTION_LOGIT_BOUND
            else:
                logit = min(float(np.log(throughput)), ACTION_LOGIT_BOUND)
            mat[k, sp.producer_ids.index(pid)] = logit
    return mat.flatten()


def ordering_blend(alpha: float) -> Policy:
    """Logit-space blend `alpha*even_split + (1-alpha)*proportional` (Stage A1b vocabulary).

    even_split emits zero logits, so the blend is a temperature on the proportional logits —
    softmax shares ~ throughput^(1-alpha), spanning uniform (alpha=1) to proportional (alpha=0).
    Chosen over probability-space mixing because it is exactly the family a per-stream blend
    head can emit at deploy time, so the search vocabulary and the deployable head coincide."""
    def policy(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
        blend = (alpha * ordering_even_split(env, agent)
                 + (1.0 - alpha) * ordering_proportional(env, agent))
        return blend.astype(np.float32)
    return policy


_blend_half = ordering_blend(0.5)

# A producer whose recent rejected-or-failed quantity of a product exceeds this fraction of its
# recent routed quantity is excluded from that product's orders (add-shocks-i-drift D9).
SHOCK_REACTIVE_REJECT_FRACTION = 0.5
# Longest producer outage in the "shocks-i" profile (D7: duration U{3..6}): an excluded
# producer must be re-admitted within this many cycles of its last routing.
SHOCK_REACTIVE_READMIT_CYCLES = 6


def shock_reactive_fresh_floor(alpha: float) -> float:
    """Minimum share of a product's recent routed flow (`routed_ema(pid, x)` over the sum across
    the order's eligible producers) for a producer's rejection record to count as fresh evidence
    (add-shocks-i-drift D9, the decayed-routes floor).

    Without it an excluded producer is never re-admitted: it gets ~no units, so its routed and
    rejected EMAs decay by the same (1 - alpha) per cycle and their ratio stays above the
    threshold. With it: n cycles after its last routing the producer's routed EMA is at most
    (1 - alpha)^n of its level then, which is at most the product's routed flow then; while that
    flow does not shrink (the others absorb it), its share is at most (1 - alpha)^n. A floor of
    (1 - alpha)^READMIT_CYCLES therefore re-admits it within READMIT_CYCLES cycles (telemetry
    alpha 0.3: floor 0.7^6 ~ 0.118). A shrinking flow can take longer."""
    return (1.0 - alpha) ** SHOCK_REACTIVE_READMIT_CYCLES


def ordering_shock_reactive(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
    """Roster v2's reactive router (add-shocks-i-drift D9, ADR-0055): `blend_0.5`'s logits, with
    every eligible producer of an order set to -BOUND while it has fresh evidence of failing:
    its `rejected_or_failed_ema(pid, product)` exceeds half its `routed_ema(pid, product)`, and
    its share of the product's routed flow is at least `shock_reactive_fresh_floor`. Once an
    excluded producer's share decays below the floor it is re-admitted as a probe, and excluded
    again only if the new routing is again mostly rejected or failed. An order whose every
    eligible producer is excluded keeps the base logits, so it is still routed.

    It reads only the legacy ordering-agent view (as `blend_0.5` does) and the domain-owned
    telemetry, both present under the legacy and the joint-stack contract, and never any shock
    state: it can react only to a shock's observed consequences, so it is a fair bar."""
    sp = env.spec_
    _, aid = env._role[agent]
    mat = _blend_half(env, agent).reshape(sp.k_stream, sp.num_producers)
    view = env.system.ordering_agents[aid].view(env.system.producer_infos)
    telemetry = env.system.telemetry
    floor = shock_reactive_fresh_floor(telemetry._alpha)  # white-box: the EMA rate (no public field)
    for k, oid in enumerate(sorted(view.incoming)):
        if k >= sp.k_stream:
            break
        product = view.incoming[oid].product
        eligible = view.eligible[oid]
        routed = {pid: telemetry.routed_ema(pid, product) for pid in eligible}
        flow = sum(routed.values())
        excluded = [
            pid for pid in eligible
            if flow > 0
            and routed[pid] >= floor * flow
            and telemetry.rejected_or_failed_ema(pid, product)
            > SHOCK_REACTIVE_REJECT_FRACTION * routed[pid]
        ]
        if len(excluded) == len(eligible):
            continue  # nobody left to route to: keep the base logits
        for pid in excluded:
            mat[k, sp.producer_ids.index(pid)] = -ACTION_LOGIT_BOUND
    return mat.flatten()


def random_action(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
    """A uniform draw from the agent's action space. Under the `headroom` replenishment bound (ADR-0074, rebuild ruling
    37) a producing agent's replenish components keep the legacy range [-B, B] (the same draws from the same generator,
    so its asks mean what they meant under the cap); otherwise it would ask about 32 x `max_replenish` on average."""
    space = env.action_space(agent)
    if getattr(env.spec_, "replenish_bound", "max_replenish") == "headroom" and \
            getattr(env, "_role", {}).get(agent, ("",))[0] == "prod":
        from gymnasium import spaces as gym_spaces

        legacy = gym_spaces.Box(-ACTION_LOGIT_BOUND, ACTION_LOGIT_BOUND, shape=space.shape, dtype=space.dtype)
        legacy._np_random = space.np_random  # the space's own generator, drawn exactly as under the cap
        return legacy.sample()
    return space.sample()


PRODUCING_BASELINES: dict[str, Policy] = {
    "noop": producing_noop,
    "always_restore": producing_always_restore,
    "always_both": producing_always_both,
    "restore_when_low": producing_restore_when_low(0.6),
    "stock_aware": producing_stock_aware(0.6),
    "entity_planner": producing_entity_planner,
    # observation-compatible bar (NEXT STEPS stage 1): obs-only, no env.system.
    "obs_stock_aware": producing_obs_stock_aware(0.6),
    "random": random_action,
}

# Producers outside PRODUCING_BASELINES (task 7.18): the roster drafts v1-v3 cross every entry
# there (`roster._cross`), so a new entry would change those drafts and the frozen gate sets
# screened on them, a human gate. Drivers resolve a producer through `producing_policy`.
EXTRA_PRODUCING: dict[str, Policy] = {
    "entity_planner_buyahead": producing_entity_planner_buyahead(BUYAHEAD_K),  # k = 1 registered
    "entity_planner_buyahead_k2": producing_entity_planner_buyahead(2),  # k = 2 reported
    "entity_planner_buyahead_k3": producing_entity_planner_buyahead(3),  # task 7.20: buffer sweep
    "entity_planner_buyahead_k4": producing_entity_planner_buyahead(4),
    # task 7.22: "reservations first" on top of k = 4 (the registered rule), and its reported
    # ablations: (1) alone, (1) + (2)
    "entity_planner_buyahead_k4_rf": producing_entity_planner_buyahead_rf(4),
    "entity_planner_buyahead_k4_rf1": producing_entity_planner_buyahead_rf(
        4, keep_room=False, expand_early=False),
    "entity_planner_buyahead_k4_rf12": producing_entity_planner_buyahead_rf(4, expand_early=False),
    # M5 task 1.1 (design D8): k = 4 with only part 3, the earlier inventory expansion; its buying
    # is k = 4's exactly
    "entity_planner_buyahead_k4_rf3": producing_entity_planner_buyahead_rf(
        4, blocked_first=False, keep_room=False),
    # M5 task 4.2f: rf3 + never upgrade past the sustainable max (DIAGNOSTICS 29)
    "entity_planner_buyahead_k4_rf4": producing_entity_planner_buyahead_rf(
        4, blocked_first=False, keep_room=False, upgrade_cap=True),
    # producer finalization (supervisor decision 2026-11-05): rf3 + the exact cap (own rate)
    "entity_planner_buyahead_k4_rf5": producing_entity_planner_buyahead_rf(
        4, blocked_first=False, keep_room=False, upgrade_cap="exact"),
    # producer finalization PF-5 (EXP-0088): the buffer re-sweep on rf5, k = 3 / 5 / 6
    **{f"entity_planner_buyahead_k{k}_rf5": producing_entity_planner_buyahead_rf(
        k, blocked_first=False, keep_room=False, upgrade_cap="exact") for k in (3, 5, 6)},
}

K5_RF5X = "entity_planner_buyahead_k5_rf5_ex"  # `k5_rf5x` (ADR-0071; add-gate-v3 R10 ruling 1)


def producing_expanding(base: Policy) -> Policy:
    """`base`'s action with the inventory-expansion toggle (the third of the three gates) at +B in every cycle;
    nothing else changes (ADR-0071: held stock is free; add-gate-v3 R10 ruling 1). EXP-0152's forced arm
    (`expansion_diagnostic.forced_expansion`) under its roster name, the same float32 action. The env's decode still
    refuses the toggle while an expansion runs. A baseline only: never tuned, no second variant."""

    def policy(env: TokenomicsAECEnv, agent: str) -> np.ndarray:
        a = np.array(base(env, agent), dtype=np.float32, copy=True)
        a[env.spec_.num_inputs + 2] = ACTION_LOGIT_BOUND
        return a

    return policy


EXTRA_PRODUCING[K5_RF5X] = producing_expanding(EXTRA_PRODUCING["entity_planner_buyahead_k5_rf5"])


class _NoCapSpec:
    """The spec a capped planner reads, with one producer's `max_replenish` replaced by `limit` (ADR-0074): with the
    fund-over-cost cut lifted (`_no_cost_cut`), the planner then caps its asks at the inventory headroom alone. Only the planner reads it; the action is re-encoded against the
    real spec's `max_replenish`, the scale's unit."""

    def __init__(self, spec: EnvSpec, pid: str, limit: int) -> None:
        self._spec, self._pid, self._limit = spec, pid, limit

    def __getattr__(self, name: str) -> Any:
        if name == "max_replenish":
            m = dict(self._spec.max_replenish)
            if m.get(self._pid, 0) > 0:  # a producer without a replenish unit asks nothing in either bound
                m[self._pid] = max(m[self._pid], self._limit)
            return m
        return getattr(self._spec, name)


class _NoCapEnv:
    """The env as the wrapped planner sees it: everything the real env's, but `spec_` (`_NoCapSpec`)."""

    def __init__(self, env: "TokenomicsAECEnv", spec: _NoCapSpec) -> None:
        self._env, self.spec_ = env, spec

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)


@contextmanager
def _no_cost_cut() -> Iterator[None]:
    """The audit's D1 (the director, 2026-12-07; the superviser's fix after the review): the planner's asks are cut to
    int(funding budget // `replenish_cost_per_unit`) in `producer_planner._plan_replenishments`, a quantity cap ADR-0068
    forbids. Within this context that function runs with no funding budget, so the cut is lifted for the asks only; the
    cost stays set, and `plan_producer_command` still charges the asks to its budget before its upgrade and expansion
    gates (the investments a capped and an uncapped member decide on the same state are the same). The pinned function
    is called unchanged; `plan_producer_command` looks it up at call time; restored in a `finally`. For `k5_rf5x` this is
    the only fund-over-cost cut on asks (`plan_reservations_first`'s own cut runs only in its blocked-first / kept-room
    stages, which `k5_rf5x` leaves off)."""
    from ..domain import producer_planner as pp

    orig = pp._plan_replenishments

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        return orig(*args, **(kwargs | {"funding_budget": None}))

    pp._plan_replenishments = wrapped  # type: ignore[assignment]
    try:
        yield
    finally:
        pp._plan_replenishments = orig  # type: ignore[assignment]


def producing_uncapped(base: Policy) -> Policy:
    """`base` without the per-ask cap (ADR-0074, rebuild ruling 37), for a planner whose only use of `max_replenish` is
    a min() cap on its asks and the unit of its action's encoding (`entity_planner`, the buy-ahead and
    reservations-first planners, `producing_expanding` of them): the planner reads a spec whose `max_replenish` is the
    producer's inventory headroom (so its asks are bounded by the headroom alone, as its own program bounds them), and
    its asks are re-encoded against the real `max_replenish`, above B where it asks more, up to the box's edge
    REPLENISH_SCALE_MAX x B. The investment toggles are the base's. The planner's code is unchanged (pre-registrations
    fingerprint it). Its asks exceed one `max_replenish` only under the `headroom` bound; under today's bound decode
    clips them at one."""
    from ..env.spaces import REPLENISH_SCALE_MAX

    def policy(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
        _, pid = env._role[agent]
        limit = max(1, env.system.producing_agents[pid].headroom())
        wide = _NoCapSpec(env.spec_, pid, limit)
        with _no_cost_cut():
            a = np.array(base(_NoCapEnv(env, wide), agent), dtype=np.float32, copy=True)
        unit_wide = max(1, wide.max_replenish[pid])
        unit = max(1, env.spec_.max_replenish[pid])
        for prod in env.spec_.producer_inputs[pid]:
            k = env.spec_.input_index[prod]
            qty = 0 if a[k] <= 0 else int(round(min(float(a[k]), ACTION_LOGIT_BOUND) / ACTION_LOGIT_BOUND * unit_wide))
            a[k] = min(float(REPLENISH_SCALE_MAX), qty / unit) * ACTION_LOGIT_BOUND if qty > 0 else 0.0
        return a

    policy.uncapped = True  # type: ignore[attr-defined]
    return policy


K5_RF5X_NOCAP = "entity_planner_buyahead_k5_rf5_ex_nocap"  # `k5_rf5x_nocap` (ADR-0074; rebuild ruling 37)
EXTRA_PRODUCING[K5_RF5X_NOCAP] = producing_uncapped(EXTRA_PRODUCING[K5_RF5X])
# Rebuild ruling 43 (provisional name `k5_rf3x_nocap`): `k5_rf5x_nocap` with rf5's upgrade refusal off, i.e. the rf3 rule
# at k = 5 (`upgrade_cap` False: an upgrade the plan chooses is never dropped at the sustainable max), the expansion
# toggle and the uncapped asks as `k5_rf5x_nocap`; nothing else changed. The refusal kept r = current / max up, the old
# run-down statistic; the user's guard reads working capacity now (ruling 35). A check's member, not a product.
K5_RF3X_NOCAP = "entity_planner_buyahead_k5_rf3_ex_nocap"
EXTRA_PRODUCING[K5_RF3X_NOCAP] = producing_uncapped(producing_expanding(
    producing_entity_planner_buyahead_rf(5, blocked_first=False, keep_room=False)))


def producing_policy(name: str) -> Policy:
    """A producing policy by name: PRODUCING_BASELINES first, then EXTRA_PRODUCING."""
    if name in PRODUCING_BASELINES:
        return PRODUCING_BASELINES[name]
    return EXTRA_PRODUCING[name]


ORDERING_BASELINES: dict[str, Policy] = {
    "even_split": ordering_even_split,
    "proportional": ordering_proportional,
    "obs_price": ordering_obs_price,  # observation-compatible (cut-off price routing)
    # gate roster v1 member (design D5, add-measurement-gate-harness): the midpoint of the
    # even_split..proportional family, so the hindsight baseline covers a tempered router too.
    "blend_0.5": ordering_blend(0.5),
    # gate roster v2 member (add-shocks-i-drift D9): blend_0.5 that stops routing to producers
    # whose recent sub-orders were mostly rejected or failed.
    "shock_reactive": ordering_shock_reactive,
    "random": random_action,
    # gate roster v3 draft (add-gate-v3 D1): routers promoted from `routing_diagnostics`, same
    # names and function objects (`eval/rotation_routers.py`), so their actions are unchanged.
    "round_robin": ordering_round_robin,
    "even_split_rotating": ordering_even_split_rotating,
    "random_whole": ordering_random_whole,
    "makeable_weighted_whole": ordering_makeable_weighted_whole,
    "makeable_split": ordering_makeable_split,
}

# Baselines whose actions draw from the env action-space RNG (seeded per replicate by the
# gate): a roster member with either policy here runs R replicates (add-gate-v3 D1;
# gate-harness "Random-baseline replicates").
STOCHASTIC_BASELINES: frozenset[str] = frozenset({"random", "random_whole",
                                                  "makeable_weighted_whole"})
