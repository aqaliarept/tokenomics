"""The M6 team potential Φ (add-m6-joint-mpg-gnn D1): the RL stage's identical-interest reward.

Per played cycle t:

    Φ_t = s · units_t − λ · Σ_p max(0, X − ρ_p,t) − μ · starving_t − ν · death_t

with s the world-episode's unit scale (the RL stage's normalisation, supervisor decision 2026-11-06:
s = H / B_we, B_we = the base's episode units on that world-episode, so a base cycle earns ≈ 1 and ν = H
charges a death one base episode, M5 v4's penalised death); s = 1 gives raw units.

- `units_t`: consumer units completed in cycle t (`CycleResult.consumer_completed_units`);
- `ρ_p,t`: producer p's capacity ratio after cycle t (mean over owned types of current / max), read from
  the domain's end-of-cycle snapshot (`CycleResult.end_capacities`), as `r_end` is. It is a per-cycle,
  per-producer signal, not the episode-end snapshot: M5's v8 term used end-ρ, whose noise (SD 0.034)
  swamped a 0.01 shift (EXP-0097);
- `starving_t`: consumers whose fill rate so far (fulfilled / ordered units over the played-cycle cohort
  up to t, the side-effect tracker's cohort) is below Y; consumers that ordered nothing are skipped;
- `death_t`: 1 on the cycle the system dies.

X and Y are the frozen side-effect params v2, passed in (the env does not read `eval/`). λ, μ and ν are
set by the RL pre-registration (M5's noise-scaled rule for λ and μ; ν ≈ the episode's base units). The
tracker only reads: it wraps `System.complete_cycle` like the routing tracer and changes no reward the env
emits, so every existing reader and reward stays as it was. The domain stays pure.

Per-producer terms (add-signal-by-term D2), additive: per played cycle each producer's own run-down
term max(0, X − ρ_p,t) and the consumer units it completed. A consumer order's units are credited in
the cycle the ORDER completes (the cycle `units_t` counts them), each producer by its completed
sub-orders of that order; a rejected order's partly delivered units credit nobody (director decision
2026-11-28, design D2). So both per-producer terms sum exactly to the team terms on every cycle (D8).
`producer_neighbours` gives the κ = 1 neighbourhood the `k1` credit rule reads (D2, D4), and with
`investment=True` the reported `k1i` neighbourhood (recipe + investment purchases).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..domain.common import ConsumerId, OrderId, ProducerId, Product
from ..domain.config import Configuration, ProducingAgentConfig
from ..domain.system import CycleResult, System

if TYPE_CHECKING:
    from .aec_env import TokenomicsAECEnv


@dataclass(frozen=True)
class PotentialWeights:
    """D1's weights and thresholds. `x` / `y` = the side-effect params' X / Y."""

    lam: float
    mu: float
    nu: float
    x: float
    y: float


@dataclass(frozen=True)
class PotentialTerms:
    """One cycle's raw terms; `phi` applies the weights."""

    units: float
    rundown: float  # Σ_p max(0, X − ρ_p,t)
    starving: int
    death: int

    def phi(self, w: PotentialWeights, unit_scale: float = 1.0) -> float:
        return (unit_scale * self.units - w.lam * self.rundown - w.mu * self.starving
                - w.nu * self.death)


def producer_ratio(capacities: dict, max_capacities: dict) -> float | None:
    """One producer's ρ: mean over owned types (max > 0) of current / max; None if none."""
    terms = [capacities[t] / m for t, m in max_capacities.items() if m > 0]
    return sum(terms) / len(terms) if terms else None


@dataclass
class PotentialTracker:
    """Per-episode Φ terms. `attach(env)` before the episode; `terms` holds one `PotentialTerms` per
    played cycle, in order. Re-attaching (or the env's reset) restarts the episode."""

    weights: PotentialWeights
    terms: list[PotentialTerms] = field(default_factory=list)
    # D2, additive, one dict per played cycle (parallel to `terms`), keyed by every producer in
    # producer order: own run-down term (0.0 if it owns no type) and consumer units credited
    producer_rundown: list[dict[ProducerId, float]] = field(default_factory=list)
    producer_units: list[dict[ProducerId, int]] = field(default_factory=list)
    # consumer units each producer delivered per still-open consumer order (the completion ledger)
    _delivered: dict[OrderId, dict[ProducerId, int]] = field(default_factory=dict)
    _ordered: dict[ConsumerId, int] = field(default_factory=dict)
    _fulfilled: dict[ConsumerId, int] = field(default_factory=dict)

    def attach(self, env: "TokenomicsAECEnv") -> None:
        original_reset = env.reset

        def reset(*args: object, **kwargs: object) -> object:
            out = original_reset(*args, **kwargs)
            self._start(env)
            return out

        env.reset = reset  # type: ignore[method-assign]

    def _start(self, env: "TokenomicsAECEnv") -> None:
        self.terms = []
        self.producer_rundown, self.producer_units, self._delivered = [], [], {}
        self._ordered, self._fulfilled = {}, {}
        system: System = env.system
        original: Callable[[], CycleResult] = system.complete_cycle

        def complete_cycle() -> CycleResult:
            # the cohort the env counts: orders first played in this cycle (`_units_placed_for`)
            placed = env._units_placed_for(system.cycle_counter)
            result = original()
            self._observe(placed, result, system.is_dead())
            return result

        system.complete_cycle = complete_cycle  # type: ignore[method-assign]

    def _observe(self, placed: dict[ConsumerId, int], result: CycleResult, dead: bool) -> None:
        for cid, q in placed.items():
            self._ordered[cid] = self._ordered.get(cid, 0) + q
        for out in result.consumer_outcomes:
            if out.completed:
                self._fulfilled[out.consumer_id] = self._fulfilled.get(out.consumer_id, 0) + out.quantity
        w = self.weights
        rundown = 0.0
        own_rundown: dict[ProducerId, float] = {}
        for snap in result.end_capacities:
            r = producer_ratio(snap.capacities, snap.max_capacities)
            own_rundown[snap.producer_id] = 0.0
            if r is not None:
                rundown += max(0.0, w.x - r)
                own_rundown[snap.producer_id] = max(0.0, w.x - r)
        self.producer_rundown.append(own_rundown)
        self.producer_units.append(self._credit_units(result))
        starving = sum(1 for cid, q in self._ordered.items()
                       if q > 0 and self._fulfilled.get(cid, 0) / q < w.y)
        self.terms.append(PotentialTerms(float(result.consumer_completed_units), rundown, starving,
                                         int(dead)))

    def _credit_units(self, result: CycleResult) -> dict[ProducerId, int]:
        """This cycle's consumer units per producer under the completion rule (module docstring).
        Every sub_completed is a `completed` BidOutcome, so a completed order's ledger sums to its
        quantity and the credited units sum to `consumer_completed_units`."""
        for b in result.bid_outcomes:
            if b.order_kind == "consumer" and b.outcome == "completed":
                per = self._delivered.setdefault(b.order_id, {})
                per[b.producer_id] = per.get(b.producer_id, 0) + b.quantity
        units = {snap.producer_id: 0 for snap in result.end_capacities}
        for res in result.order_resolutions:
            if res.order_kind != "consumer":
                continue
            per = self._delivered.pop(res.order_id, {})  # resolved: a rejected order's units drop
            if res.completed:
                for pid, q in per.items():
                    units[pid] = units.get(pid, 0) + q
        return units

    def rewards(self, unit_scale: float = 1.0) -> list[float]:
        """Φ_t per played cycle (the identical-interest team reward), units scaled by `unit_scale`."""
        return [t.phi(self.weights, unit_scale) for t in self.terms]

    def totals(self) -> dict[str, float]:
        """Episode sums of each raw term (the calibration input of λ / μ)."""
        return {"units": sum(t.units for t in self.terms),
                "rundown": sum(t.rundown for t in self.terms),
                "starving": float(sum(t.starving for t in self.terms)),
                "death": float(sum(t.death for t in self.terms))}


def fold_sum(values: Iterable[float]) -> float:
    """Left fold from 0.0, the team run-down's own summation order: Σ of `producer_rundown[t]` in
    producer order equals `terms[t].rundown` exactly. Python >= 3.12's `sum()` of floats is
    compensated (Neumaier) and can differ in the last bit, so D8's equality check uses this."""
    total = 0.0
    for v in values:
        total += v
    return total


def investment_products(pc: ProducingAgentConfig) -> tuple[Product, ...]:
    """The means-of-production products a producer buys: its restoration, upgrade and (if any)
    inventory-expansion products."""
    out = [pc.restoration.require, pc.upgrade.require]
    if pc.inventory_expansion is not None:
        out.append(pc.inventory_expansion.require)
    return tuple(dict.fromkeys(out))


def producer_neighbours(config: Configuration, investment: bool = False
                        ) -> dict[ProducerId, tuple[ProducerId, ...]]:
    """Each producer's direct (κ = 1) neighbours from a world configuration (add-signal-by-term D2):
    the producers declaring (`produces`, ADR-0028) a product that p's recipes consume, and the
    producers whose recipes consume a product p declares (the **recipe neighbours**, `k1`, the
    deciding local rule). Recipes = the process sheets of declared products. With `investment`
    (`k1i`, reported only; director 2026-11-28) also the **investment neighbours**: the producers
    declaring a restoration, upgrade or inventory-expansion product p buys, and the producers that
    buy such a product from p. Symmetric by construction; a producer is never its own neighbour.
    Neighbours are listed in the configuration's producer order."""
    inputs_of: dict[Product, set[Product]] = {}
    for sheet in config.process_sheets:
        inputs_of.setdefault(sheet.product, set()).update(sheet.inputs)
    declarers: dict[Product, list[ProducerId]] = {}
    for pc in config.producer_configs:
        for product in pc.produces:
            declarers.setdefault(product, []).append(pc.id)
    found: dict[ProducerId, set[ProducerId]] = {pc.id: set() for pc in config.producer_configs}

    def link(buyer: ProducerId, bought: Iterable[Product]) -> None:
        for inp in bought:
            for supplier in declarers.get(inp, ()):
                if supplier != buyer:
                    found[buyer].add(supplier)
                    found[supplier].add(buyer)

    for pc in config.producer_configs:
        for product in pc.produces:
            link(pc.id, inputs_of.get(product, ()))
        if investment:
            link(pc.id, investment_products(pc))
    order = {pc.id: i for i, pc in enumerate(config.producer_configs)}
    return {pid: tuple(sorted(n, key=order.__getitem__)) for pid, n in found.items()}


def neighbour_sets(config: Configuration) -> dict[str, dict[ProducerId, tuple[ProducerId, ...]]]:
    """{"k1": the recipe neighbours (deciding), "k1i": recipe + investment neighbours (reported)}."""
    return {"k1": producer_neighbours(config), "k1i": producer_neighbours(config, investment=True)}
