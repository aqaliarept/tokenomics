"""Configuration model + loader.

Port of emulation/domain/configuration.go and producing_agent.go config types.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .common import Capacity, CapacityType, Product, Tokens
from .shocks import ProducerFacts, ShockModel, shock_model_from_dict, validate_shock_model



DEFAULT_ORDER_TTL = 2  # = order.ORDER_TTL (the order lifetime the domain was built on)
MAX_ORDER_TTL = 10  # the largest TTL a world may set (task 7.12: 4; ADR-0063: 10, a reported limit case)
# Diagnostic investment-fund rules (ADR-0064, add-fund-rule-diagnostic D1). `cutoff` = today's stages 1 and 2
# (the default; normalised to unset); `cutoff_spill` adds stage 3 (the tokens stage 2 left ungranted top up the
# asks still below target); `all_asks` grants every target whatever the fund holds: a ceiling, never a candidate
# rule. No gate world, registry or roster sets it.
DEFAULT_FUND_RULE = "cutoff"
FUND_RULES = ("cutoff", "cutoff_spill", "all_asks")
# Diagnostic budget-first fund mechanisms (ADR-0066, add-budget-first-fund-diagnostic D1), a setting of their own beside
# `fund_rule` (whose validation pre-registration v33 pins). Each producer's budget is set at the start of the cycle,
# before it orders, and spent whole over its asks in proportion to their funding targets. `spend_cutoff`: shares by the
# previous round's cut-off price (1 / N without price history); `spend_receipts`: by averaged receipts with an equal
# floor. Unset = today's fund (default; left out of every digest). No gate world, registry or roster sets it.
FUND_MECHANISMS = ("spend_cutoff", "spend_receipts")
# The use factor's readings (rebuild rulings 58, 61; ADR-0076): a refinement of `spend_receipts`, a world value of its
# own beside `fund_mechanism` (whose validation and constants pre-registrations with data pin). `asked` is the rule of
# new world sets (ADR-0076); `need` and `burnt` are diagnostic values. Unset = plain receipts.
FUND_USES = ("asked", "need", "burnt")
# Partial delivery (ADR-0069): `by_part` delivers every completed sub-order of an order in the cycle it completes,
# whatever happens to the order's other parts. Unset = all-or-nothing, today's rule.
PARTIAL_DELIVERY_RULES = ("by_part",)
# The replenishment bound of a producing action (ADR-0074, rebuild ruling 37): `max_replenish` = today's encoding, each
# input ask at most the producer's `max_replenish` (the default; normalised to unset); `headroom` = an ask may exceed it,
# up to the inventory headroom (decode's joint rule, ADR-0025). An action-encoding setting, not a world rule: the
# configured `max_replenish` stays the unit of the action's scale in both.
DEFAULT_REPLENISH_BOUND = "max_replenish"
REPLENISH_BOUNDS = ("max_replenish", "headroom")
# The accept turn's slot counts (ADR-0062; rebuild ruling 41, add-sized-investments D12 as the form): bids, carried
# reservations, pending claims. Unset = the domain's K_BID / K_RES / K_PEND (64 / 48 / 48), today's action; set, larger
# counts only (a list that fits the default slots decodes the same). An action-encoding setting, not a world rule.
DEFAULT_ACCEPT_SLOTS = (64, 48, 48)

@dataclass(frozen=True)
class ProcessSheet:
    """Recipe: product -> required capacity per type, plus input products it
    consumes (ADR-0025). Primal = no inputs; composite = has inputs. Exogenous,
    fixed."""

    product: Product
    require: dict[CapacityType, Capacity]
    inputs: dict[Product, int] = field(default_factory=dict)

    @property
    def is_composite(self) -> bool:
        return len(self.inputs) > 0

    @property
    def is_primal(self) -> bool:
        return not self.is_composite


@dataclass(frozen=True)
class Restoration:
    require: Product
    restores: Capacity
    type: CapacityType  # which owned capacity type it restores (ADR-0025)
    cost: Tokens | None = None  # fund target for a restoration order (ADR-0027)


@dataclass(frozen=True)
class Upgrade:
    require: Product
    increases: Capacity
    type: CapacityType  # which owned capacity type it expands (ADR-0025)
    cost: Tokens | None = None  # fund target for an upgrade order (ADR-0027)


@dataclass(frozen=True)
class InventoryExpansion:
    require: Product
    increases: int  # units the inventory-unit limit grows (ADR-0025)
    cost: Tokens | None = None  # fund target for an expansion order (ADR-0027)


@dataclass(frozen=True)
class ProducingAgentConfig:
    """A producer owns one or more capacity types (ADR-0025)."""

    id: str
    capacities: dict[CapacityType, Capacity]
    degradation: int  # DegradationRate, percent of max capacity per cycle
    restoration: Restoration
    upgrade: Upgrade
    # products this producer is eligible to make (ADR-0028). Authoritative: the
    # ordering side reads this set, not capacity ownership. validate() guarantees a
    # producer only lists products whose required capacity types it owns.
    produces: frozenset[Product] = frozenset()
    inventory_limit: int = 0  # max input-product units held (ADR-0025); 0 = none
    inventory_expansion: InventoryExpansion | None = None
    # fund target per replenished unit (ADR-0027); None = unbounded
    replenish_cost_per_unit: Tokens | None = None
    # per-input per-cycle replenishment ceiling (ADR-0025 B5); None = inventory_limit
    max_replenish: int | None = None


@dataclass(frozen=True)
class ConsumerConfig:
    """Phase 1 scripted demand. Not present in the Go config — added here.

    Each consumer places one order every cycle, funded by its share of the emission
    (cycleEmission/2/num_consumers). By default the order is the fixed `product` at
    quantity 1. B9 seeded randomization: when `products` lists >1 product or
    `quantity_max > quantity_min`, the env samples a per-episode (product, quantity)
    schedule from its seeded RNG (the domain itself stays RNG-free, CLAUDE.md).

    An explicit `schedule` (design D8, add-measurement-gate-harness) takes precedence
    over both: the consumer replays it cyclically, one entry per cycle, in every
    episode regardless of the episode seed, and the env ignores `product` and the B9
    bounds. A calm world sets it so its demand carries no stochastic machinery.
    """

    id: str
    product: Product
    # demand-randomization bounds (B9). Empty `products` -> fixed `product`; default
    # quantity range [1, 1] -> fixed quantity 1 (canonical, deterministic).
    products: tuple[Product, ...] = ()
    quantity_min: int = 1
    quantity_max: int = 1
    # explicit cyclic (product, quantity) demand (design D8). Empty -> B9/fixed path.
    schedule: tuple[tuple[Product, int], ...] = ()

    @property
    def product_pool(self) -> tuple[Product, ...]:
        """Products the consumer may demand: the distinct products of an explicit
        `schedule` (first-appearance order), else the `products` list, else the single
        fixed `product`. Product streams (ADR-0052) and validation read this."""
        if self.schedule:
            return tuple(dict.fromkeys(product for product, _ in self.schedule))
        return self.products if self.products else (self.product,)

    @property
    def is_randomized(self) -> bool:
        """True iff the demand needs the seeded RNG — a multi-product pool or a
        non-degenerate quantity range. A fixed single product at fixed quantity is
        deterministic and keeps the canonical ScriptedConsumer path. An explicit
        `schedule` is fixed demand (D8), never seeded, so it is never randomized."""
        if self.schedule:
            return False
        return len(self.product_pool) > 1 or self.quantity_max > self.quantity_min


@dataclass(frozen=True)
class DemandDrift:
    """Smooth demand drift (ADR-0055, add-shocks-i-drift D4): between consecutive cycles at
    most floor(j * N) of the N B9-randomized consumers change their order. The env draws
    it; this is the parameter only."""

    j: float

    def __post_init__(self) -> None:
        # An exact int j becomes float, so equal configs (j=1 vs the JSON loader's 1.0)
        # serialize and fingerprint identically; bool and other types are left for validate.
        if type(self.j) is int:
            object.__setattr__(self, "j", float(self.j))


PATTERN_BURST = "burst"
PATTERN_HIT = "hit"
PATTERN_SEASONAL = "seasonal"
PATTERN_SWITCH = "switch"
PATTERN_KINDS = (PATTERN_BURST, PATTERN_HIT, PATTERN_SEASONAL, PATTERN_SWITCH)


@dataclass(frozen=True)
class DemandPattern:
    """A demand pattern on the B9-randomized consumers (add-m3-development-audit design D11;
    stochastic-environment "Demand patterns"). Demand, not a shock: it is part of the demand
    schedule and stays in the shock-free twin. The env draws it (`env/demand_patterns.py`); this
    is the parameter record only. Only the fields of `kind` are read; the others keep their
    defaults (and the fingerprint covers them all).

    - burst: each order is a burst with probability `burst_p`; a burst multiplies its quantity by
      an integer factor uniform in [`burst_factor_min`, `burst_factor_max`];
    - hit: popularity weight rank^(-`hit_alpha`) over a seeded ranking of the patterned
      consumers' products, shifted by one rank every `hit_period` cycles;
    - seasonal: quantity x (1 + `amplitude` * sin(2 pi (t + `phase`) / `period`)), stochastic
      rounding, never below the consumer's `quantity_min`;
    - switch: a seeded half of the products favoured (weight 1, the rest `low_weight`);
      `switch_count` switches at cycles in [`switch_window_min`, `switch_window_max`] at least
      `switch_min_gap` apart, each swapping the favoured half and its complement."""

    kind: str
    burst_p: float = 0.05
    burst_factor_min: int = 5
    burst_factor_max: int = 10
    hit_alpha: float = 1.0
    hit_period: int = 10
    amplitude: float = 0.5
    period: int = 20
    phase: float = 0.0
    switch_count: int = 1
    switch_window_min: int = 11
    switch_window_max: int = 90
    switch_min_gap: int = 10
    low_weight: float = 0.1

    def validate(self) -> None:
        """Rejects an unknown kind or out-of-range parameters of `kind`, naming them."""
        def number(name: str, lo: float, hi: float, *, lo_open: bool = False) -> None:
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
                    or v < lo or v > hi or (lo_open and v == lo):
                raise ValueError(f"demand pattern {self.kind} {name} must be in "
                                 f"{'(' if lo_open else '['}{lo}, {hi}], got {v!r}")

        def integer(name: str, lo: int) -> None:
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < lo:
                raise ValueError(f"demand pattern {self.kind} {name} must be an integer >= {lo}, "
                                 f"got {v!r}")

        if self.kind not in PATTERN_KINDS:
            raise ValueError(f"unknown demand pattern kind {self.kind!r}; known: {PATTERN_KINDS}")
        if self.kind == PATTERN_BURST:
            number("burst_p", 0.0, 1.0)
            integer("burst_factor_min", 1)
            integer("burst_factor_max", self.burst_factor_min)
        elif self.kind == PATTERN_HIT:
            number("hit_alpha", 0.0, math.inf, lo_open=True)
            integer("hit_period", 1)
        elif self.kind == PATTERN_SEASONAL:
            number("amplitude", 0.0, 1.0)
            integer("period", 1)
            number("phase", -math.inf, math.inf)
        else:
            integer("switch_count", 1)
            integer("switch_window_min", 2)  # cycle 1 is never changed (as for shocks)
            integer("switch_window_max", self.switch_window_min)
            integer("switch_min_gap", 1)
            number("low_weight", 0.0, 1.0)
            span = self.switch_window_max - self.switch_window_min + 1
            if span - (self.switch_count - 1) * (self.switch_min_gap - 1) < self.switch_count:
                raise ValueError(
                    f"demand pattern switch: {self.switch_count} switches at least "
                    f"{self.switch_min_gap} apart do not fit the window "
                    f"[{self.switch_window_min}, {self.switch_window_max}]")


@dataclass(frozen=True)
class Configuration:
    cycle_emission: Tokens
    process_sheets: list[ProcessSheet]
    producer_configs: list[ProducingAgentConfig]
    consumers: list[ConsumerConfig] = field(default_factory=list)
    # Supply shocks (ADR-0055, add-shocks-i-drift D1): explicit events and/or seeded
    # generators. None = no shocks; the fingerprint then omits the field (D5).
    shocks: ShockModel | None = None
    # Demand drift (D4) over the B9-randomized consumers. None = per-cycle independent
    # B9 sampling, unchanged; the fingerprint then omits the field (D5).
    demand_drift: DemandDrift | None = None
    # Demand pattern (add-m3-development-audit D11) over the B9-randomized consumers, replacing
    # drift there (a world has at most one demand process). None = unchanged; the fingerprint
    # then omits the field.
    demand_pattern: DemandPattern | None = None
    # Order TTL in cycles, one value for the whole world (task 7.12 of add-m4-orderer-redesign).
    # None = the default 2 (`order.ORDER_TTL`); an explicit 2 is normalised to None so every
    # default-TTL fingerprint and digest stays unchanged (the field is omitted when unset).
    order_ttl: int | None = None
    # Investment-fund rule (ADR-0064), a diagnostic setting. None = `cutoff`, today's rule; an explicit
    # `cutoff` is normalised to None so every default fingerprint and digest stays unchanged (omitted when unset).
    fund_rule: str | None = None
    # Budget-first fund mechanism (ADR-0066), a diagnostic setting. None = today's fund; validated by
    # `validate_fund_mechanism` (not by `validate`, which v33 pins). Exclusive with `fund_rule`.
    fund_mechanism: str | None = None
    # The use factor on receipts (rebuild ruling 58, ADR-0076; `domain/fund_use.py`): `asked` / `need` / `burnt` weight
    # each producer's receipts by the part of its budget it used. Needs `fund_mechanism = spend_receipts`. None = plain
    # receipts (omitted from digests, fingerprints and the stored world when unset); validated by `validate_fund_use`.
    fund_use: str | None = None
    # Partial delivery (ADR-0069). None = all-or-nothing, today's rule (omitted from digests when unset); validated by
    # `validate_partial_delivery` (not by `validate`, which v33 pins). Composes with both fund settings.
    partial_delivery: str | None = None
    # Replenishment bound of a producing action (ADR-0074). None = `max_replenish`, today's encoding (omitted from digests
    # when unset; an explicit default is normalised to None by the loader); validated by `validate_replenish_bound`.
    replenish_bound: str | None = None
    # Accept-turn slot counts (bids, reservations, pending; ruling 41). None = 64 / 48 / 48 (omitted from digests when
    # unset; an explicit default is normalised to None by the loader); validated by `validate_accept_slots`.
    accept_slots: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        if self.order_ttl == DEFAULT_ORDER_TTL:
            object.__setattr__(self, "order_ttl", None)
        if self.fund_rule == DEFAULT_FUND_RULE:
            object.__setattr__(self, "fund_rule", None)

    @property
    def ttl(self) -> int:
        """The world's order TTL (cycles an order may stay in progress before rejection)."""
        return DEFAULT_ORDER_TTL if self.order_ttl is None else self.order_ttl

    def validate(self) -> None:
        """Port of Configuration.Validate."""
        if not (isinstance(self.ttl, int) and 1 <= self.ttl <= MAX_ORDER_TTL):
            raise ValueError(f"order TTL must be an int in [1, {MAX_ORDER_TTL}], got {self.ttl}")
        if self.fund_rule is not None and self.fund_rule not in FUND_RULES:
            raise ValueError(f"fund rule must be one of {FUND_RULES}, got {self.fund_rule!r}")
        if self.cycle_emission <= 0:
            raise ValueError(f"cycle emission must be positive, got {self.cycle_emission}")

        process_products: set[Product] = set()
        process_capacities: set[CapacityType] = set()
        for sheet in self.process_sheets:
            if not sheet.require:
                raise ValueError(f"process sheet for product {sheet.product} has no capacity requirements")
            if sheet.product in process_products:
                raise ValueError(f"duplicate product {sheet.product} in process sheets")
            process_products.add(sheet.product)
            for in_prod, qty in sheet.inputs.items():
                if qty <= 0:
                    raise ValueError(f"input quantity must be positive, got {qty} for product {in_prod}")
            for cap_type, cap in sheet.require.items():
                if cap <= 0:
                    raise ValueError(f"capacity requirement must be positive, got {cap} for type {cap_type}")
                process_capacities.add(cap_type)

        for sheet in self.process_sheets:
            for in_prod in sheet.inputs:
                if in_prod not in process_products:
                    raise ValueError(
                        f"product {sheet.product} requires input product {in_prod} with no process sheet"
                    )

        producer_ids: set[str] = set()
        producer_cap_types: set[CapacityType] = set()
        for cfg in self.producer_configs:
            if cfg.id in producer_ids:
                raise ValueError(f"duplicate producer id {cfg.id}")
            producer_ids.add(cfg.id)
            if not cfg.capacities:
                raise ValueError(f"producer {cfg.id} owns no capacity type")
            for ct, cap in cfg.capacities.items():
                if cap <= 0:
                    raise ValueError(f"producer {cfg.id} capacity must be positive, got {cap} for type {ct}")
                producer_cap_types.add(ct)
            for inv_type in (cfg.restoration.type, cfg.upgrade.type):
                if inv_type not in cfg.capacities:
                    raise ValueError(f"producer {cfg.id} invests in unowned capacity type {inv_type}")
            # Funding targets / ceilings, when set, must be positive (ADR-0027/0030):
            # a zero/negative target funds nothing or corrupts apportionment.
            costs = [("restoration", cfg.restoration.cost), ("upgrade", cfg.upgrade.cost)]
            if cfg.inventory_expansion is not None:
                costs.append(("inventory expansion", cfg.inventory_expansion.cost))
            for label, c in costs:
                if c is not None and c <= 0:
                    raise ValueError(f"producer {cfg.id} {label} cost must be positive, got {c}")
            if cfg.replenish_cost_per_unit is not None and cfg.replenish_cost_per_unit <= 0:
                raise ValueError(
                    f"producer {cfg.id} replenish_cost_per_unit must be positive, "
                    f"got {cfg.replenish_cost_per_unit}"
                )
            if cfg.max_replenish is not None and cfg.max_replenish <= 0:
                raise ValueError(
                    f"producer {cfg.id} max_replenish must be positive, got {cfg.max_replenish}"
                )

        for cap_type in process_capacities:
            if cap_type not in producer_cap_types:
                raise ValueError(f"capacity type {cap_type} required by process sheets but no producer provides it")

        # Eligibility is authoritative (ADR-0028): each producer *declares* the
        # products it makes via `produces`. A producer may only list a product whose
        # recipe it can satisfy — it must own every capacity type the recipe
        # requires — and every process-sheet product must be produced by at least
        # one producer, else it can never be ordered (and env decode would later
        # crash on an empty eligible set).
        produced: set[Product] = set()
        for cfg in self.producer_configs:
            for prod in cfg.produces:
                if prod not in process_products:
                    raise ValueError(f"producer {cfg.id} produces product {prod} with no process sheet")
                missing = set(self.process_sheet(prod).require) - cfg.capacities.keys()
                if missing:
                    raise ValueError(
                        f"producer {cfg.id} produces product {prod} but does not own required "
                        f"capacity type(s) {sorted(missing)}"
                    )
                produced.add(prod)
        for sheet in self.process_sheets:
            if sheet.product not in produced:
                raise ValueError(
                    f"product {sheet.product} has no producer: no producer produces it"
                )

        # Consumers (Phase 1 extension): products must have a process sheet, and
        # consumer ids must be unique and disjoint from producer ids — both share
        # the ordering-agent / env-agent namespace, so a collision would create
        # duplicate PettingZoo agents that double-step a single ordering agent.
        consumer_ids: set[str] = set()
        for c in self.consumers:
            # Every product the consumer may demand (fixed or randomized pool, B9)
            # must have a process sheet, else it can never be produced.
            for prod in c.product_pool:
                if prod not in process_products:
                    raise ValueError(f"consumer {c.id} demands product {prod} with no process sheet")
            for prod, qty in c.schedule:
                if qty < 1:
                    raise ValueError(
                        f"consumer {c.id} schedule quantity must be >= 1, got {qty} for product {prod}"
                    )
            if c.quantity_min < 1:
                raise ValueError(f"consumer {c.id} quantity_min must be >= 1, got {c.quantity_min}")
            if c.quantity_max < c.quantity_min:
                raise ValueError(
                    f"consumer {c.id} quantity_max {c.quantity_max} < quantity_min {c.quantity_min}"
                )
            if c.id in consumer_ids:
                raise ValueError(f"duplicate consumer id {c.id}")
            consumer_ids.add(c.id)
            if c.id in producer_ids:
                raise ValueError(f"consumer id {c.id} collides with producer id {c.id}")

        if self.demand_drift is not None:
            j = self.demand_drift.j
            if isinstance(j, bool) or not isinstance(j, (int, float)) or not math.isfinite(j) \
                    or not 0.0 <= j <= 1.0:
                raise ValueError(f"demand drift j must be a number in [0, 1], got {j!r}")

        if self.demand_pattern is not None:
            if not isinstance(self.demand_pattern, DemandPattern):
                raise ValueError(f"demand_pattern must be a DemandPattern, got "
                                 f"{type(self.demand_pattern).__name__}")
            self.demand_pattern.validate()
            if self.demand_drift is not None:
                raise ValueError("a configuration has at most one demand process: demand_drift "
                                 "and demand_pattern are both set")

        # Shocks (design D1): kind table, start cycle >= 2, unbuilt kinds rejected by name.
        if self.shocks is not None:
            validate_shock_model(self.shocks, {
                cfg.id: ProducerFacts(frozenset(cfg.capacities), cfg.produces)
                for cfg in self.producer_configs
            })

    def process_sheet(self, product: Product) -> ProcessSheet:
        for ps in self.process_sheets:
            if ps.product == product:
                return ps
        raise KeyError(product)

    def inputs_of(self, product: Product) -> dict[Product, int]:
        """Direct input products (and quantities) the recipe consumes; empty for
        primal products."""
        return dict(self.process_sheet(product).inputs)

    def recipe_inputs_closure(self, product: Product) -> set[Product]:
        """All input products transitively reachable from `product` (excluding
        itself). Cycle-safe via a visited set — recipes may be circular across
        producers (ADR-0025)."""
        seen: set[Product] = set()
        stack = list(self.inputs_of(product))
        while stack:
            p = stack.pop()
            if p in seen:
                continue
            seen.add(p)
            stack.extend(self.inputs_of(p))
        return seen


def _load_producer(p: dict) -> ProducingAgentConfig:
    """Build a producer config. Accepts the new multi-type form
    (`"capacities": {type: cap}`) or the legacy single-type form
    (`"type"` + `"capacity"`); legacy investment defaults to the sole type."""
    if "capacities" in p:
        capacities = {k: v for k, v in p["capacities"].items()}
        default_type = None
    else:
        capacities = {p["type"]: p["capacity"]}
        default_type = p["type"]
    r, u = p["restoration"], p["upgrade"]
    exp = p.get("inventoryExpansion")
    return ProducingAgentConfig(
        id=p["id"],
        capacities=capacities,
        degradation=p["degradation"],
        restoration=Restoration(
            require=r["product"], restores=r["restores"], type=r.get("type", default_type), cost=r.get("cost")
        ),
        upgrade=Upgrade(
            require=u["product"], increases=u["capacity"], type=u.get("type", default_type), cost=u.get("cost")
        ),
        # JSON `produces` is an array of int product ids; absent -> makes nothing.
        produces=frozenset(p.get("produces", [])),
        inventory_limit=p.get("inventoryLimit", 0),
        inventory_expansion=(
            InventoryExpansion(require=exp["product"], increases=exp["increases"], cost=exp.get("cost"))
            if exp else None
        ),
        replenish_cost_per_unit=p.get("replenishCostPerUnit"),
        max_replenish=p.get("maxReplenish"),
    )


def _load_drift(d: dict) -> DemandDrift:
    """`DemandDrift` itself turns an integer j into a float (one fingerprint per value);
    anything else is kept for validation to reject."""
    return DemandDrift(j=d["j"])


def _load_pattern(d: dict) -> DemandPattern:
    """Optional top-level `demandPattern`: the `DemandPattern` fields by their (snake_case) names,
    as `eval/scale.config_to_dict` writes them; an unknown key raises TypeError."""
    return DemandPattern(**d)


def load_config(path: str | Path) -> Configuration:
    """Parse the JSON config (same schema as emulation/config.json, plus an
    optional top-level `consumers` array)."""
    data = json.loads(Path(path).read_text())
    sheets = [
        ProcessSheet(
            product=ps["product"],
            require={k: v for k, v in ps["require"].items()},
            # JSON object keys are strings; product ids are ints.
            inputs={int(k): v for k, v in ps.get("inputs", {}).items()},
        )
        for ps in data["processSheets"]
    ]
    producers = [_load_producer(p) for p in data["producerConfigs"]]
    consumers = [
        ConsumerConfig(
            id=c["id"],
            product=c["product"],
            products=tuple(c.get("products", ())),
            quantity_min=c.get("quantityMin", 1),
            quantity_max=c.get("quantityMax", 1),
            # JSON `schedule` is an array of [product, quantity] pairs (design D8).
            schedule=tuple((product, quantity) for product, quantity in c.get("schedule", ())),
        )
        for c in data.get("consumers", [])
    ]
    cfg = Configuration(
        cycle_emission=data["cycleEmission"],
        process_sheets=sheets,
        producer_configs=producers,
        consumers=consumers,
        # optional top-level `shocks` object (design D1); absent -> no shocks.
        shocks=shock_model_from_dict(data["shocks"]) if "shocks" in data else None,
        # optional top-level `demandDrift: {"j": ...}` (design D4); absent -> no drift.
        demand_drift=_load_drift(data["demandDrift"]) if "demandDrift" in data else None,
        # optional top-level `demandPattern` (add-m3-development-audit D11); absent -> none.
        demand_pattern=_load_pattern(data["demandPattern"]) if "demandPattern" in data else None,
        # optional top-level `orderTtl` (task 7.12); absent -> the default 2.
        order_ttl=data.get("orderTtl"),
        # optional top-level `fundRule` (ADR-0064, diagnostic); absent -> today's rule.
        fund_rule=data.get("fundRule"),
        # optional top-level `fundMechanism` (ADR-0066, diagnostic); absent -> today's fund.
        fund_mechanism=data.get("fundMechanism"),
        # optional top-level `fundUse` (rebuild ruling 58; `domain/fund_use.py`); absent -> plain receipts.
        fund_use=data.get("fundUse"),
        # optional top-level `partialDelivery` (ADR-0069); absent -> all-or-nothing.
        partial_delivery=data.get("partialDelivery"),
        # optional top-level `replenishBound` (ADR-0074); absent or `max_replenish` -> today's encoding.
        replenish_bound=None if data.get("replenishBound") == DEFAULT_REPLENISH_BOUND else data.get("replenishBound"),
        # optional top-level `acceptSlots` [bids, reservations, pending] (ruling 41); absent or the default -> unset.
        accept_slots=_accept_slots(data.get("acceptSlots")),
    )
    cfg.validate()
    validate_fund_mechanism(cfg)
    validate_fund_use(cfg)
    validate_partial_delivery(cfg)
    validate_replenish_bound(cfg)
    validate_accept_slots(cfg)
    return cfg


def _accept_slots(raw: object) -> tuple[int, int, int] | None:
    if raw is None:
        return None
    t = tuple(int(x) for x in raw)  # type: ignore[union-attr]
    return None if t == DEFAULT_ACCEPT_SLOTS else t  # type: ignore[return-value]


def validate_fund_mechanism(cfg: Configuration) -> None:
    """ADR-0066: the budget-first mechanism is one of `FUND_MECHANISMS` or unset, and never set beside a fund rule (both
    replace the fund pass). Kept out of `Configuration.validate`, whose source pre-registration v33 hashes."""
    m = cfg.fund_mechanism
    if m is None:
        return
    if m not in FUND_MECHANISMS:
        raise ValueError(f"fund mechanism must be one of {FUND_MECHANISMS}, got {m!r}")
    if cfg.fund_rule is not None:
        raise ValueError(f"fund mechanism {m!r} and fund rule {cfg.fund_rule!r} are exclusive")


def validate_fund_use(cfg: Configuration) -> None:
    """Rebuild ruling 58: the use factor is one of `FUND_USES` or unset, and refines only `spend_receipts`."""
    u = cfg.fund_use
    if u is None:
        return
    if u not in FUND_USES:
        raise ValueError(f"fund use must be one of {FUND_USES} (`asked` the rule of new world sets, ADR-0076; `need` "
                         f"and `burnt` diagnostic), got {u!r}")
    if cfg.fund_mechanism != "spend_receipts":
        raise ValueError(f"fund use {u!r} refines spend_receipts; the fund mechanism is {cfg.fund_mechanism!r}")


def validate_partial_delivery(cfg: Configuration) -> None:
    """ADR-0069: the partial-delivery rule is one of `PARTIAL_DELIVERY_RULES` or unset. Kept out of
    `Configuration.validate`, whose source pre-registration v33 hashes."""
    rule = cfg.partial_delivery
    if rule is not None and rule not in PARTIAL_DELIVERY_RULES:
        raise ValueError(f"partial delivery must be one of {PARTIAL_DELIVERY_RULES}, got {rule!r}")


def validate_replenish_bound(cfg: Configuration) -> None:
    """ADR-0074: the replenishment bound is `headroom` or unset (`max_replenish`, today's encoding, is stored unset so
    every default digest holds). Kept out of `Configuration.validate`, whose source pre-registration v33 hashes."""
    b = cfg.replenish_bound
    if b is not None and b not in REPLENISH_BOUNDS[1:]:
        raise ValueError(f"replenish bound must be one of {REPLENISH_BOUNDS} (the default stored unset), got {b!r}")


def validate_accept_slots(cfg: Configuration) -> None:
    """Ruling 41: three counts (bids, reservations, pending), each at least the default (64 / 48 / 48), so a list that
    fits today's slots decodes the same; the default itself is stored unset so every digest holds. Kept out of
    `Configuration.validate`, whose source pre-registration v33 hashes."""
    s = cfg.accept_slots
    if s is None:
        return
    if len(s) != 3 or any(not isinstance(x, int) for x in s):
        raise ValueError(f"accept slots must be three integers (bids, reservations, pending), got {s!r}")
    if s == DEFAULT_ACCEPT_SLOTS:
        raise ValueError("accept slots equal to the default are stored unset (None)")
    if any(x < d for x, d in zip(s, DEFAULT_ACCEPT_SLOTS)):
        raise ValueError(f"accept slots must be at least {DEFAULT_ACCEPT_SLOTS}, got {s!r}")
