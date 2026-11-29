"""Fund accounting recorder (add-supply-cause-by-ttl task 1.4b, design.md D2; reported only): whether the investment
fund binds, and whether tokens go unspent at some producers while others' needs go unfunded, plus the cut-off price
that sets each producer's stage-1 share.

`FundObserver` wraps, read-only and outside `domain/`, `System.start_ordering` (the fund runs there:
`distribute_investment_fund`, ADR-0025 / ADR-0027) and each producer's `produce` (where the cut-off price is set).

Per producer and cycle, read just before and just after `start_ordering`:
- the stage-1 budget: `domain.system.funding_budgets(system.orders, system.investment_fund)` before the call (the
  same pure function `distribute_investment_fund` spends); whether the producer had a cut-off price (the stamp on
  its orders, `Order.cut_off_price()`, is NaN only for a producer that never accepted a bid; it gets only the
  rounding remainder);
- the tokens its new orders asked for (`Order.funding_target()`, the orders in `funding_groups`) and the tokens
  granted (`Order.tokens` of the ones `Order.funded` after the call). An unbounded target (None, "take the whole
  remaining budget") asks for what it was granted: it never counts as asked-not-granted; such orders are counted
  apart (`orders_unbounded`; no EXP-0139 world has one);
- the blocked shortfall: per input g of its declared recipes, the units its waiting reservations still need beyond
  stock and inbound, as `eval/baselines.blocked_shortfall` defines it (sum of `bid.inputs[g]` over reservations -
  inventory - outstanding inbound, floored at 0), with inbound taken BEFORE this cycle's own replenishment orders
  (`handle_cmd` adds them to `outstanding_inbound` at placement), so the shortfall does not depend on what the
  policy chose to ask for; costed at the producer's `replenish_cost_per_unit`.

Per producer and cycle, around `produce`:
- the cut-off price the next cycle's stage-1 share uses (`ProducingAgent.cut_off_price` after `produce`: the
  capacity-unit price of the cheapest bid accepted in the cycle, over every product and order kind; kept when no bid
  is accepted, so it is stale);
- the bid that set it (the auction sets the price of each accepted bid in descending order, so the last accepted
  bid at the lowest price; the acceptance-rule and accept-turn paths keep a strict minimum, so the first one), its
  order kind (consumer / input / investment) and product;
- the volume-weighted mean capacity-unit price of all bids accepted (weights: their capacity units) and their count.

Producer role by the recipe depth of what it declares (`chain_timing.recipe_levels`; a producer's depth is the
deepest product it declares): `raw` depth 0, `final` the deepest depth in the world, `intermediate` in between.

Nothing is written back and nothing is drawn. DIAGNOSTIC ONLY: the tables describe today's stacks under today's
fund rule and test no alternative.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..domain.order import Order
from ..domain.requests import ReplenishmentRequest
from ..domain.system import funding_budgets, funding_groups
from .chain_timing import recipe_levels

ROLES = ("final", "intermediate", "raw")
KIND_OF_ORDER = {"consumer": "consumer", "replenishment": "input", "investment": "investment"}
SETTING_KINDS = ("consumer", "input", "investment")
SHORTFALL_SPLIT = ("over_budget", "within_budget_not_ordered", "ordered_not_funded", "ordered_and_funded")
AUCTION, POLICY, SCHEDULED = "auction", "policy", "scheduled"
FT_FUND = "ft_fund"                # JSON: the episode's sums, global and by role
FT_PROBLEMS = "ft_problems"        # check counter: the recorder's own checks that failed
FT_PROBLEM_TEXT = "ft_problem_text"  # JSON: the first failing checks (diagnosis only)
FT_COLUMNS = (FT_FUND, FT_PROBLEMS, FT_PROBLEM_TEXT)
FT_CHECK_COUNTERS = (FT_PROBLEMS,)
MAX_PROBLEM_TEXT = 5

GLOBAL_FIELDS = ("cycles", "fund", "budget", "unallocated", "asked", "granted", "unmet", "unspent", "overlap",
                 "cycles_no_orders", "cycles_unmet", "cycles_unmet_and_unspent")
ROLE_FIELDS = (
    "producers", "producer_cycles", "stage1_cycles", "budget", "asked", "granted", "unmet", "unspent", "overlap",
    "orders", "orders_funded", "orders_partial", "orders_unbounded",
    "asked_input", "granted_input", "asked_investment", "granted_investment",
    "no_cutoff", "with_cutoff", "cutoff_sum", "stale", "set_by_consumer", "set_by_input", "set_by_investment",
    "accept_cycles", "accepted_bids", "weighted_price_sum", "accepted_capacity", "capacity_price_sum",
    "setting_ties", "multi_setting_cycles", "multi_setting_not_top",
    "shortfall_cycles", "shortfall_units", "shortfall_uncosted_units", "shortfall_cost",
    "sf_over_budget", "sf_within_budget_not_ordered", "sf_ordered_not_funded", "sf_ordered_and_funded",
    "shortfall_cost_outside_stage1")


def _nan(x: float) -> bool:
    return isinstance(x, float) and math.isnan(x)


def _same_price(a: float, b: float) -> bool:
    return (_nan(a) and _nan(b)) or a == b


def production_path(p: Any) -> str:
    """Which branch `produce` will take (read before the call; as `slack_trace.production_path`)."""
    if getattr(p, "turn", None) is not None:
        return SCHEDULED
    return POLICY if getattr(p, "acceptance", None) is not None else AUCTION


def setting_index(prices: Sequence[float], path: str) -> int:
    """The accepted bid whose price the domain keeps as the cut-off: the auction assigns each accepted bid's price in
    descending order (the last one at the lowest price), the other paths keep a strict minimum (the first one)."""
    low = min(prices)
    at = [i for i, x in enumerate(prices) if x == low]
    return at[-1] if path == AUCTION else at[0]


def producer_roles(system: Any) -> dict[Any, str]:
    sheets: dict[Any, Any] = {}
    for p in system.producing_agents.values():
        sheets.update(getattr(p, "sheets", {}) or {})
    sheets.update(getattr(system, "process_sheets", {}) or {})
    levels = recipe_levels(sheets)
    top = max(levels.values(), default=0)
    out = {}
    for pid, p in system.producing_agents.items():
        d = max((levels.get(x, 0) for x in p.produces), default=0)
        out[pid] = "raw" if d == 0 else "final" if d == top else "intermediate"
    return out


def input_products(p: Any) -> list[Any]:
    """Input products of the producer's declared recipes (the entity view's input rows)."""
    out: set[Any] = set()
    for x in p.produces:
        out.update(p.sheets[x].inputs)
    return sorted(out, key=str)


def pre_order_shortfall(p: Any, ordered: Mapping[Any, int]) -> dict[Any, int]:
    """`eval/baselines.blocked_shortfall` per input, with inbound before this cycle's own orders (`ordered`)."""
    out = {}
    for g in input_products(p):
        blocked = sum(r.bid.inputs.get(g, 0) for r in p.reservations)
        inbound = p.outstanding_inbound.get(g, 0) - ordered.get(g, 0)
        out[g] = max(0, blocked - p.inventory.get(g, 0) - inbound)
    return out


def shortfall_split(cost: float, funded: float, ordered: float, budget: float) -> dict[str, float]:
    """Split a producer-cycle's blocked-shortfall cost (all in tokens): ordered and funded first; of the rest, the
    part beyond the producer's stage-1 budget is over budget (taken from the unordered part first, then from the
    ordered but unfunded); what is left is within budget, not ordered or ordered and not funded. Sums to `cost`."""
    funded = min(funded, cost)
    ordered = min(max(ordered, funded), cost)
    unfunded, not_ordered = ordered - funded, cost - ordered
    over = min(cost - funded, max(0.0, cost - budget))
    over_n = min(not_ordered, over)
    return {"over_budget": over, "within_budget_not_ordered": not_ordered - over_n,
            "ordered_not_funded": unfunded - (over - over_n), "ordered_and_funded": funded}


def _zero(fields: Sequence[str]) -> dict[str, float]:
    return {k: 0.0 for k in fields}


class FundObserver:
    """Read-only fund recorder of one episode (module docstring). `attach(env)` before the episode (beside the supply
    observer: both only read); `cells()` after it."""

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self.glob = _zero(GLOBAL_FIELDS)
        self.by_role = {r: _zero(ROLE_FIELDS) for r in ROLES}
        self.roles: dict[Any, str] = {}
        self.last_set: dict[Any, tuple[int, str, Any, float]] = {}  # pid -> (cycle, kind, product, price)
        self.problems = 0
        self.problem_text: list[str] = []

    def _problem(self, text: str) -> None:
        self.problems += 1
        if len(self.problem_text) < MAX_PROBLEM_TEXT:
            self.problem_text.append(text)

    # --- wiring ---
    def attach(self, env: Any) -> None:
        original_reset = env.reset

        def reset(*args: Any, **kwargs: Any) -> Any:
            out = original_reset(*args, **kwargs)
            self.attach_system(env.system)
            return out

        env.reset = reset

    def attach_system(self, system: Any) -> None:
        """Observe a bare `System` from its current cycle on (a reset starts afresh)."""
        self._reset()
        self.roles = producer_roles(system)
        for pid in system.producing_agents:
            self.by_role[self.roles[pid]]["producers"] += 1
        for pid, p in system.producing_agents.items():
            self.watch_producer(system, pid, p)
        original: Callable[[], Any] = system.start_ordering

        def start_ordering() -> Any:
            before = self._before_fund(system)
            out = original()
            self._after_fund(system, before)
            return out

        system.start_ordering = start_ordering

    def watch_producer(self, system: Any, pid: Any, p: Any) -> None:
        original: Callable[..., Any] = p.produce

        def produce(outage: bool = False) -> Any:
            cycle = int(system.cycle_counter)
            path = production_path(p)
            before = p.cut_off_price
            res = original(outage=outage)
            self._after_produce(system, cycle, pid, p, path, before, res)
            return res

        p.produce = produce

    # --- the fund ---
    def _before_fund(self, system: Any) -> dict[str, Any]:
        fund = int(system.investment_fund)
        groups = funding_groups(system.orders)
        budgets = funding_budgets(system.orders, fund)
        orders = {pid: [(o, o.funding_target()) for o in os] for pid, os in groups.items()}
        return {"cycle": int(system.cycle_counter), "fund": fund, "budgets": budgets, "orders": orders}

    def _would_be_budget(self, system: Any, pid: Any, p: Any, g: Any, fund: int) -> int:
        """A producer with no order this cycle has no stage-1 share; the share it would have had, had it alone
        asked: `funding_budgets` on the orders plus one synthetic order of it (never added to the system)."""
        req = ReplenishmentRequest(pid, g, 1, p.cut_off_price, p.replenish_cost_per_unit)
        key = ("fund_trace", pid)
        synthetic = Order.new_replenishment_order(key, system.process_sheets[g], req)  # type: ignore[arg-type]
        return int(funding_budgets({**system.orders, key: synthetic}, fund).get(pid, 0))

    def _after_fund(self, system: Any, before: Mapping[str, Any]) -> None:
        c, fund, budgets = before["cycle"], before["fund"], before["budgets"]
        g_ = self.glob
        g_["cycles"] += 1
        g_["fund"] += fund
        if sum(budgets.values()) > fund:
            self._problem(f"cycle {c}: stage-1 budgets {sum(budgets.values())} exceed the fund {fund}")
        g_["budget"] += sum(budgets.values())
        g_["unallocated"] += fund - sum(budgets.values())
        if not before["orders"]:
            g_["cycles_no_orders"] += 1
        per: dict[Any, dict[str, float]] = {}
        for pid, os in before["orders"].items():
            p = system.producing_agents[pid]
            role = self.by_role[self.roles[pid]]
            b = float(budgets.get(pid, 0))
            asked = granted = 0.0
            stamp = os[0][0].cut_off_price()
            if not all(_same_price(o.cut_off_price(), stamp) for o, _ in os) or not _same_price(stamp, p.cut_off_price):
                self._problem(f"cycle {c} {pid}: order cut-off stamp {stamp} != producer cut-off {p.cut_off_price}")
            for o, target in os:
                got = float(o.tokens) if o.funded else 0.0
                want = got if target is None else float(target)
                if target is not None and got > want:
                    self._problem(f"cycle {c} {pid}: order {o.id} granted {got} > target {want}")
                kind = "input" if o.replenishment_request is not None else "investment"
                role[f"asked_{kind}"] += want
                role[f"granted_{kind}"] += got
                role["orders"] += 1
                role["orders_funded"] += o.funded
                role["orders_partial"] += o.funded and target is not None and got < want
                role["orders_unbounded"] += target is None
                asked += want
                granted += got
            if granted > b:
                self._problem(f"cycle {c} {pid}: granted {granted} > stage-1 budget {b}")
            per[pid] = {"unmet": max(0.0, asked - granted), "unspent": max(0.0, b - granted)}
            role["stage1_cycles"] += 1
            role["budget"] += b
            role["asked"] += asked
            role["granted"] += granted
            role["unmet"] += per[pid]["unmet"]
            role["unspent"] += per[pid]["unspent"]
            self._cutoff(c, pid, p, role)
            g_["asked"] += asked
            g_["granted"] += granted
        # asked-not-granted against budget left unspent at the other producers this cycle (U - own unspent)
        u_all = sum(v["unspent"] for v in per.values())
        raw = {pid: min(v["unmet"], u_all - v["unspent"]) for pid, v in per.items()}
        scale = min(1.0, u_all / sum(raw.values())) if sum(raw.values()) > 0 else 0.0
        unmet_all = sum(v["unmet"] for v in per.values())
        g_["unmet"] += unmet_all
        g_["unspent"] += u_all
        g_["overlap"] += sum(raw.values()) * scale
        g_["cycles_unmet"] += unmet_all > 0
        g_["cycles_unmet_and_unspent"] += unmet_all > 0 and u_all > 0
        for pid, x in raw.items():
            self.by_role[self.roles[pid]]["overlap"] += x * scale
        for pid, p in system.producing_agents.items():
            self.by_role[self.roles[pid]]["producer_cycles"] += 1
            self._shortfall(system, c, pid, p, before, budgets, fund)

    def _cutoff(self, c: int, pid: Any, p: Any, role: dict[str, float]) -> None:
        price = p.cut_off_price
        if _nan(price):
            role["no_cutoff"] += 1
            return
        last = self.last_set.get(pid)
        if last is None or not _same_price(last[3], price):
            self._problem(f"cycle {c} {pid}: cut-off {price} not the price of the last setting bid {last}")
            return
        role["with_cutoff"] += 1
        role["cutoff_sum"] += float(price)
        role["stale"] += last[0] < c - 1
        role[f"set_by_{last[1]}"] += 1

    def _shortfall(self, system: Any, c: int, pid: Any, p: Any, before: Mapping[str, Any],
                   budgets: Mapping[Any, int], fund: int) -> None:
        if not getattr(p, "sheets", None):
            return
        os = before["orders"].get(pid, [])
        ordered: dict[Any, int] = {}
        funded: dict[Any, int] = {}
        for o, _ in os:
            r = o.replenishment_request
            if r is None:
                continue
            ordered[r.product] = ordered.get(r.product, 0) + int(r.quantity)
            if o.funded:
                funded[r.product] = funded.get(r.product, 0) + int(r.quantity)
        for g, q in ordered.items():
            if p.outstanding_inbound.get(g, 0) < q:
                self._problem(f"cycle {c} {pid}: inbound {p.outstanding_inbound.get(g, 0)} of {g} < ordered {q}")
        short = {g: s for g, s in pre_order_shortfall(p, ordered).items() if s > 0}
        if not short:
            return
        role = self.by_role[self.roles[pid]]
        units = sum(short.values())
        role["shortfall_cycles"] += 1
        role["shortfall_units"] += units
        k = p.replenish_cost_per_unit
        if k is None:
            role["shortfall_uncosted_units"] += units
            return
        k = float(k)
        if os:
            b = float(budgets.get(pid, 0))
        else:
            b = float(self._would_be_budget(system, pid, p, sorted(short, key=str)[0], fund))
        cost = k * units
        split = shortfall_split(cost, k * sum(min(s, funded.get(g, 0)) for g, s in short.items()),
                                k * sum(min(s, ordered.get(g, 0)) for g, s in short.items()), b)
        role["shortfall_cost"] += cost
        if not os:
            role["shortfall_cost_outside_stage1"] += cost
        for name, v in split.items():
            role[f"sf_{name}"] += v

    # --- the cut-off ---
    def _after_produce(self, system: Any, cycle: int, pid: Any, p: Any, path: str, before: float, res: Any) -> None:
        if not res.accepted:
            if not _same_price(p.cut_off_price, before):
                self._problem(f"cycle {cycle} {pid}: cut-off moved with no accepted bid")
            return
        role = self.by_role[self.roles[pid]]
        prices = [b.capacity_unit_price() for b in res.accepted]
        caps = [float(b.total_capacity()) for b in res.accepted]
        i = setting_index(prices, path)
        if not _same_price(p.cut_off_price, prices[i]):
            self._problem(f"cycle {cycle} {pid}: cut-off {p.cut_off_price} != the setting bid's {prices[i]}")
        kinds = [KIND_OF_ORDER[system.orders[b.order_id].kind()] for b in res.accepted]
        bid = res.accepted[i]
        self.last_set[pid] = (cycle, kinds[i], bid.product, prices[i])
        low = prices[i]
        if len({(kinds[j], res.accepted[j].product) for j, x in enumerate(prices) if x == low}) > 1:
            role["setting_ties"] += 1
        total = sum(caps)
        wsum = sum(cp * float(x) for cp, x in zip(caps, prices))
        role["accept_cycles"] += 1
        role["accepted_bids"] += len(prices)
        role["accepted_capacity"] += total
        role["capacity_price_sum"] += wsum
        role["weighted_price_sum"] += wsum / total if total else 0.0
        if len(p.produces) > 1:
            by_product: dict[Any, float] = {}
            for b, cp in zip(res.accepted, caps):
                by_product[b.product] = by_product.get(b.product, 0.0) + cp
            role["multi_setting_cycles"] += 1
            role["multi_setting_not_top"] += by_product[bid.product] < max(by_product.values())

    # --- the cells ---
    def sums(self) -> dict[str, Any]:
        return {"global": dict(self.glob), "by_role": {r: dict(v) for r, v in self.by_role.items()}}

    def cells(self) -> dict[str, str]:
        return {FT_FUND: json.dumps(self.sums(), sort_keys=True, separators=(",", ":")),
                FT_PROBLEMS: repr(float(self.problems)),
                FT_PROBLEM_TEXT: json.dumps(self.problem_text)}


# --- checks and tables (pure) ---


def fund_problems(row: Mapping[str, Any]) -> list[str]:
    """A row's recorder checks: the check counter is zero (its first failing checks named)."""
    if float(row.get(FT_PROBLEMS, "nan")) == 0.0:
        return []
    return [f"{row.get(FT_PROBLEMS)} fund checks failed, e.g. {json.loads(row.get(FT_PROBLEM_TEXT) or '[]')[:2]}"]


def pool(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The rows' sums (global and by role)."""
    out = {"global": _zero(GLOBAL_FIELDS), "by_role": {r: _zero(ROLE_FIELDS) for r in ROLES}}
    for r in rows:
        d = json.loads(r[FT_FUND])
        for k, v in d["global"].items():
            out["global"][k] += v
        for role, vals in d["by_role"].items():
            for k, v in vals.items():
                out["by_role"][role][k] += v
    return out


def _div(a: float, b: float) -> float | None:
    return a / b if b else None


def _role_table(v: Mapping[str, float], tot: Mapping[str, float]) -> dict[str, Any]:
    sf = v["shortfall_cost"]
    return {
        "producers_per_episode": None,  # filled by fund_tables
        "stage1_cycles": v["stage1_cycles"], "stage1_share_of_producer_cycles": _div(v["stage1_cycles"],
                                                                                     v["producer_cycles"]),
        "budget": v["budget"], "asked": v["asked"], "granted": v["granted"],
        "spent_of_budget": _div(v["granted"], v["budget"]),
        "unmet": v["unmet"], "unmet_share_of_asked": _div(v["unmet"], v["asked"]),
        "unspent": v["unspent"], "overlap": v["overlap"], "overlap_share_of_unmet": _div(v["overlap"], v["unmet"]),
        "asked_input": v["asked_input"], "granted_input": v["granted_input"],
        "asked_investment": v["asked_investment"], "granted_investment": v["granted_investment"],
        "orders": v["orders"], "orders_funded_share": _div(v["orders_funded"], v["orders"]),
        "orders_partial": v["orders_partial"], "orders_unbounded": v["orders_unbounded"],
        "shortfall": {"cost": sf, "units": v["shortfall_units"], "uncosted_units": v["shortfall_uncosted_units"],
                      "producer_cycles": v["shortfall_cycles"],
                      "outside_stage1_cost_share": _div(v["shortfall_cost_outside_stage1"], sf),
                      "shares": {k: _div(v[f"sf_{k}"], sf) for k in SHORTFALL_SPLIT}},
        "cutoff": {"mean": _div(v["cutoff_sum"], v["with_cutoff"]),
                   "no_cutoff_share": _div(v["no_cutoff"], v["stage1_cycles"]),
                   "stale_share": _div(v["stale"], v["with_cutoff"]),
                   "set_by": {k: _div(v[f"set_by_{k}"], v["with_cutoff"]) for k in SETTING_KINDS}},
        "accepted": {"mean_weighted_price": _div(v["weighted_price_sum"], v["accept_cycles"]),
                     "pooled_weighted_price": _div(v["capacity_price_sum"], v["accepted_capacity"]),
                     "bids": v["accepted_bids"], "producer_cycles": v["accept_cycles"],
                     "bids_per_cycle": _div(v["accepted_bids"], v["accept_cycles"]),
                     "setting_ties": v["setting_ties"]},
        "shares": {"fund": _div(v["granted"], tot["granted"]), "asked": _div(v["asked"], tot["asked"]),
                   "shortfall_cost": _div(sf, tot["shortfall_cost"])},
        "multi_product": {"setting_cycles": v["multi_setting_cycles"],
                          "setting_not_top": v["multi_setting_not_top"],
                          "setting_not_top_share": _div(v["multi_setting_not_top"], v["multi_setting_cycles"])},
    }


def fund_tables(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The fund tables of one arm and TTL (reported only, design.md D2)."""
    s = pool(rows)
    g, br = s["global"], s["by_role"]
    tot = {k: sum(br[r][k] for r in ROLES) for k in ("granted", "asked", "shortfall_cost")}
    split = {k: sum(br[r][f"sf_{k}"] for r in ROLES) for k in SHORTFALL_SPLIT}
    sf_out = sum(br[r]["shortfall_cost_outside_stage1"] for r in ROLES)
    by_role = {}
    for r in ROLES:
        by_role[r] = _role_table(br[r], tot)
        by_role[r]["producers_per_episode"] = _div(br[r]["producers"], len(rows))
    return {
        "episodes": len(rows), "cycles": g["cycles"],
        "fund": {"total": g["fund"], "budget_share": _div(g["budget"], g["fund"]),
                 "unallocated_share": _div(g["unallocated"], g["fund"]), "spent_share": _div(g["granted"], g["fund"]),
                 "spent_of_budget": _div(g["granted"], g["budget"]),
                 "cycles_no_orders_share": _div(g["cycles_no_orders"], g["cycles"])},
        "asked": {"asked": g["asked"], "granted": g["granted"], "unmet": g["unmet"],
                  "unmet_share_of_asked": _div(g["unmet"], g["asked"]), "unmet_per_cycle": _div(g["unmet"], g["cycles"]),
                  "cycles_unmet_share": _div(g["cycles_unmet"], g["cycles"])},
        "unspent_elsewhere": {"unspent": g["unspent"], "unspent_per_cycle": _div(g["unspent"], g["cycles"]),
                              "overlap": g["overlap"], "overlap_share_of_unmet": _div(g["overlap"], g["unmet"]),
                              "overlap_share_of_unspent": _div(g["overlap"], g["unspent"]),
                              "cycles_unmet_and_unspent_share": _div(g["cycles_unmet_and_unspent"], g["cycles"])},
        "shortfall": {"cost": tot["shortfall_cost"],
                      "outside_stage1_cost_share": _div(sf_out, tot["shortfall_cost"]),
                      "shares": {k: _div(v, tot["shortfall_cost"]) for k, v in split.items()}},
        "by_role": by_role,
    }
