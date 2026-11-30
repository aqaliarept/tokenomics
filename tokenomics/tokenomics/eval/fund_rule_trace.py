"""Fund accounting under a diagnostic fund rule (add-fund-rule-diagnostic task 1.2, design.md D3.4 / D5; ADR-0064).

`RuleFundObserver` extends EXP-0142's `eval.fund_trace.FundObserver` by subclassing it (that module is pinned by
pre-registration v32 and is not edited). It keeps every base cell (`ft_*`) and adds, read-only:

- **The fund identities of D3.4, per cycle** (`fr_identity`, a counter; any miss makes the run invalid), read from
  `System.last_fund_grants` (the rule path's record per ask) and the orders' tokens after the fund:
  `cutoff` a producer's grants <= its stage-1 budget; `cutoff_spill` a producer's stage-2 grants <= its stage-1
  budget, total grants <= the fund, no order above its target, a stage-3 grant only to an order stage 2 left below its
  target; `all_asks` every order with a target at its target; under a new rule a pass with asks but no records is a
  miss (the rule path records every ask). On today's path (`cutoff`, `last_fund_grants` empty) the stage-2 grant is
  the order's tokens and the extra grant 0.
- **The stage-3 / ceiling accounting** (`fr_fund`, JSON; reported only): per cycle the fund, stage-1 budgets, stage-2
  and extra grants, the pool (fund - stage-2 grants), asks still unmet after stage 2 and after the rule, cycles where
  the pool did not cover every unmet ask, tokens granted beyond the fund (`all_asks`), orders topped up / newly funded
  by the rule, globally and by the asking producer's role and the order kind (input / investment); plus the base
  recorder's cut-off sums by role (they stay valid under every rule).
- **Outbidding at the supplier's auction** (`fr_outbid`, JSON; reported only): per supplier role and order kind
  (consumer / input / investment) the bids accepted (count, capacity units, Σ price x capacity), the bids rejected as
  displaced or no-fit, and the displaced bids below an accepted input bid (an input bid accepted at a strictly higher
  capacity-unit price in the same auction) or beside one (any input bid accepted there). A topped-up input order
  carries more tokens, so its bids price higher (notes/1.1.md, "For the supervisor" 3).
- **Its own checks** (`fr_problems`, a recorder counter; a failure drops this cell's fund and outbid tables, never a
  reading or validity): the rule path's records cover exactly the cycle's asks, each record's grants equal the
  order's tokens, and every base check other than the stage-1 budget one. The base recorder's "granted > stage-1
  budget" check fires on every new-rule cell by design (design.md D3, last paragraph); those messages are counted
  apart (`fr_budget_flags`) and the base tables of a new-rule cell are superseded by these.

Nothing is written back and nothing is drawn. DIAGNOSTIC ONLY.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from .fund_trace import KIND_OF_ORDER, ROLES, FundObserver, _div

CUTOFF, SPILL, ALL_ASKS = "cutoff", "cutoff_spill", "all_asks"
RULES = (CUTOFF, SPILL, ALL_ASKS)
CEILING = ALL_ASKS  # never a candidate rule (design.md D1)
KINDS = ("consumer", "input", "investment")
ASK_KINDS = ("input", "investment")
BUDGET_FLAG = " > stage-1 budget "  # the base recorder's message the new rules trip by design (fund_trace.py:262)
FR_FUND, FR_OUTBID = "fr_fund", "fr_outbid"
FR_IDENTITY, FR_IDENTITY_TEXT = "fr_identity", "fr_identity_text"  # D3.4: validity
FR_PROBLEMS, FR_PROBLEM_TEXT = "fr_problems", "fr_problem_text"  # this recorder's own checks
FR_BUDGET_FLAGS, FR_RULE_SEEN = "fr_budget_flags", "fr_rule_seen"
FR_COLUMNS = (FR_FUND, FR_OUTBID, FR_IDENTITY, FR_IDENTITY_TEXT, FR_PROBLEMS, FR_PROBLEM_TEXT, FR_BUDGET_FLAGS,
              FR_RULE_SEEN)
MAX_TEXT = 5
TOL = 1e-9

FUND_FIELDS = ("cycles", "cycles_with_asks", "fund", "budget", "stage2", "extra", "granted", "asked", "pool",
               "unmet_after_stage2", "unmet_after", "beyond_fund", "cycles_unmet_after_stage2", "cycles_pool_short",
               "cycles_with_extra", "cycles_beyond_fund", "orders", "orders_funded", "orders_full", "orders_topped_up",
               "orders_new_by_rule", "orders_untargeted")
ROLE_FUND_FIELDS = ("budget", "stage2", "extra", "granted", "asked", "unmet_after_stage2", "unmet_after", "orders",
                    "orders_funded", "orders_full", "orders_topped_up", "orders_new_by_rule",
                    *(f"{k}_{x}" for k in ASK_KINDS for x in ("asked", "stage2", "extra", "granted", "orders",
                                                             "orders_funded")))
CUTOFF_FIELDS = ("no_cutoff", "with_cutoff", "cutoff_sum", "stale", "set_by_consumer", "set_by_input",
                 "set_by_investment")
OUTBID_FIELDS = (*(f"{x}_{k}" for k in KINDS for x in (
    "accepted_bids", "accepted_capacity", "accepted_pricecap", "displaced_bids", "displaced_capacity",
    "displaced_pricecap", "no_fit_bids", "displaced_below_input_bids", "displaced_below_input_capacity",
    "displaced_beside_input_bids")), "auctions", "auctions_with_input_accepted", "unknown_kind_bids")


def norm_rule(rule: str | None) -> str:
    """Unset is today's rule (`cutoff`)."""
    r = CUTOFF if rule in (None, "") else str(rule)
    if r not in RULES:
        raise ValueError(f"unknown fund rule {rule!r}")
    return r


def _zero(fields: Sequence[str]) -> dict[str, float]:
    return {k: 0.0 for k in fields}


class RuleFundObserver(FundObserver):
    """`FundObserver` plus the D3.4 identities, the stage-3 / ceiling accounting and the outbid table (module
    docstring). `rule` is the rule the job plays (None = `cutoff`); the system's own `fund_rule` is recorded too."""

    def __init__(self, rule: str | None = None) -> None:
        self.rule = norm_rule(rule)
        super().__init__()

    def _reset(self) -> None:
        super()._reset()
        self.fr = _zero(FUND_FIELDS)
        self.fr_role = {r: _zero(ROLE_FUND_FIELDS) for r in ROLES}
        self.outbid = {r: _zero(OUTBID_FIELDS) for r in ROLES}
        self.identity = 0
        self.identity_text: list[str] = []
        self.own = 0
        self.own_text: list[str] = []
        self.budget_flags = 0
        self.rule_seen: str | None = None

    # --- the base recorder's checks: the stage-1 budget one is superseded under a new rule ---
    def _problem(self, text: str) -> None:
        if self.rule != CUTOFF and BUDGET_FLAG in text:
            self.budget_flags += 1
            return
        super()._problem(text)
        self._own(f"base: {text}")

    def _own(self, text: str) -> None:
        self.own += 1
        if len(self.own_text) < MAX_TEXT:
            self.own_text.append(text)

    def _miss(self, text: str) -> None:
        self.identity += 1
        if len(self.identity_text) < MAX_TEXT:
            self.identity_text.append(text)

    def attach_system(self, system: Any) -> None:
        super().attach_system(system)
        self.rule_seen = norm_rule(getattr(system, "fund_rule", None))
        if self.rule_seen != self.rule:
            self._miss(f"the system plays fund rule {self.rule_seen!r}, the job {self.rule!r}")

    # --- the fund (D3.4 and the accounting) ---
    def _after_fund(self, system: Any, before: Mapping[str, Any]) -> None:
        super()._after_fund(system, before)
        self.account(before["cycle"], int(before["fund"]), dict(before["budgets"]), before["orders"],
                     tuple(getattr(system, "last_fund_grants", ()) or ()))

    def account(self, c: int, fund: int, budgets: Mapping[Any, int],
                orders: Mapping[Any, Sequence[tuple[Any, Any]]], records: Sequence[Any]) -> None:
        """One fund pass: `orders` = {producer: [(order, funding target)]} before the pass (the asks), the orders'
        tokens after it, `records` = `System.last_fund_grants` (empty on today's path)."""
        asks = [(pid, o, t) for pid, os in orders.items() for o, t in os]
        rec = {g.order_id: g for g in records}
        if self.rule != CUTOFF and asks and not records:  # D3.4: the rule path records every ask it saw
            self._miss(f"cycle {c}: {len(asks)} asks but no fund records (System.last_fund_grants) under {self.rule}")
        if records and set(rec) != {o.id for _, o, _ in asks}:
            self._own(f"cycle {c}: fund records {sorted(map(str, rec))[:4]} != the asks "
                      f"{sorted(str(o.id) for _, o, _ in asks)[:4]}")
        g_ = self.fr
        g_["cycles"] += 1
        g_["fund"] += fund
        g_["budget"] += sum(budgets.values())
        g_["cycles_with_asks"] += bool(asks)
        s2_by: dict[Any, float] = {}
        gr_by: dict[Any, float] = {}
        tot = {"stage2": 0.0, "extra": 0.0, "granted": 0.0, "unmet2": 0.0, "unmet": 0.0}
        for pid, o, target in asks:
            got = float(o.tokens) if o.funded else 0.0
            r = rec.get(o.id)
            if r is not None:
                s2, ex = float(r.stage2), float(r.extra)
                if abs(s2 + ex - got) > TOL:
                    self._own(f"cycle {c} {pid}: order {o.id} records {s2} + {ex} != its tokens {got}")
            elif records:
                s2, ex = got, 0.0
            else:  # today's path: no record; everything granted is stage 2
                s2, ex = got, 0.0
            if self.rule == CUTOFF and ex > TOL:
                self._miss(f"cycle {c} {pid}: order {o.id} granted {ex} beyond stage 2 under cutoff")
            want = got if target is None else float(target)
            if target is not None and got > want + TOL:
                self._miss(f"cycle {c} {pid}: order {o.id} granted {got} > target {want}")
            if ex > TOL and (target is None or s2 >= float(target) - TOL):
                self._miss(f"cycle {c} {pid}: order {o.id} granted {ex} by the rule though stage 2 left it at "
                           f"{s2} of target {target}")
            if self.rule == ALL_ASKS and target is not None and abs(got - float(target)) > TOL:
                self._miss(f"cycle {c} {pid}: all_asks left order {o.id} at {got} of target {target}")
            s2_by[pid] = s2_by.get(pid, 0.0) + s2
            gr_by[pid] = gr_by.get(pid, 0.0) + got
            unmet2 = 0.0 if target is None else max(0.0, float(target) - s2)
            unmet = 0.0 if target is None else max(0.0, float(target) - got)
            tot["stage2"] += s2
            tot["extra"] += ex
            tot["granted"] += got
            tot["unmet2"] += unmet2
            tot["unmet"] += unmet
            kind = "input" if o.replenishment_request is not None else "investment"
            role = self.fr_role[self.roles[pid]]
            for name, v in (("budget", 0.0), ("stage2", s2), ("extra", ex), ("granted", got), ("asked", want),
                            ("unmet_after_stage2", unmet2), ("unmet_after", unmet), ("orders", 1.0),
                            ("orders_funded", float(got > 0)),
                            ("orders_full", float(target is not None and got >= float(target) - TOL)),
                            ("orders_topped_up", float(s2 > 0 and ex > 0)),
                            ("orders_new_by_rule", float(s2 <= 0 and ex > 0))):
                role[name] += v
            for name, v in (("asked", want), ("stage2", s2), ("extra", ex), ("granted", got), ("orders", 1.0),
                            ("orders_funded", float(got > 0))):
                role[f"{kind}_{name}"] += v
            g_["asked"] += want
            g_["orders"] += 1
            g_["orders_funded"] += got > 0
            g_["orders_full"] += target is not None and got >= float(target) - TOL
            g_["orders_topped_up"] += s2 > 0 and ex > 0
            g_["orders_new_by_rule"] += s2 <= 0 and ex > 0
            g_["orders_untargeted"] += target is None
        for pid in orders:
            self.fr_role[self.roles[pid]]["budget"] += float(budgets.get(pid, 0))
        # D3.4 per producer
        for pid, s2 in s2_by.items():
            b = float(budgets.get(pid, 0))
            if self.rule == CUTOFF and gr_by[pid] > b + TOL:
                self._miss(f"cycle {c} {pid}: granted {gr_by[pid]} > stage-1 budget {b} under cutoff")
            if self.rule == SPILL and s2 > b + TOL:
                self._miss(f"cycle {c} {pid}: stage-2 grants {s2} > stage-1 budget {b} under cutoff_spill")
        if self.rule in (CUTOFF, SPILL) and tot["granted"] > fund + TOL:
            self._miss(f"cycle {c}: total grants {tot['granted']} > the fund {fund} under {self.rule}")
        g_["stage2"] += tot["stage2"]
        g_["extra"] += tot["extra"]
        g_["granted"] += tot["granted"]
        g_["pool"] += max(0.0, fund - tot["stage2"])
        g_["unmet_after_stage2"] += tot["unmet2"]
        g_["unmet_after"] += tot["unmet"]
        g_["beyond_fund"] += max(0.0, tot["granted"] - fund)
        g_["cycles_unmet_after_stage2"] += tot["unmet2"] > TOL
        g_["cycles_pool_short"] += tot["unmet2"] > TOL and tot["unmet"] > TOL
        g_["cycles_with_extra"] += tot["extra"] > TOL
        g_["cycles_beyond_fund"] += tot["granted"] > fund + TOL

    # --- the supplier's auction (outbidding) ---
    def _after_produce(self, system: Any, cycle: int, pid: Any, p: Any, path: str, before: float, res: Any) -> None:
        super()._after_produce(system, cycle, pid, p, path, before, res)
        self.auction(system, pid, res)

    def _kind(self, system: Any, bid: Any) -> str | None:
        o = system.orders.get(bid.order_id)
        return None if o is None else KIND_OF_ORDER.get(o.kind())

    def auction(self, system: Any, pid: Any, res: Any) -> None:
        if not res.accepted and not res.rejected:
            return
        t = self.outbid[self.roles[pid]]
        t["auctions"] += 1
        acc = []
        for b in res.accepted:
            k = self._kind(system, b)
            if k is None:
                t["unknown_kind_bids"] += 1
                continue
            price, cap = float(b.capacity_unit_price()), float(b.total_capacity())
            acc.append((k, price))
            t[f"accepted_bids_{k}"] += 1
            t[f"accepted_capacity_{k}"] += cap
            t[f"accepted_pricecap_{k}"] += price * cap
        input_prices = [x for k, x in acc if k == "input"]
        t["auctions_with_input_accepted"] += bool(input_prices)
        reasons = list(getattr(res, "rejection_reasons", []) or [])
        for i, b in enumerate(res.rejected):
            why = reasons[i] if i < len(reasons) else None
            if why not in ("displaced", "no_fit"):
                continue
            k = self._kind(system, b)
            if k is None:
                t["unknown_kind_bids"] += 1
                continue
            price, cap = float(b.capacity_unit_price()), float(b.total_capacity())
            if why == "no_fit":
                t[f"no_fit_bids_{k}"] += 1
                continue
            t[f"displaced_bids_{k}"] += 1
            t[f"displaced_capacity_{k}"] += cap
            t[f"displaced_pricecap_{k}"] += price * cap
            if input_prices:
                t[f"displaced_beside_input_bids_{k}"] += 1
            if any(x > price for x in input_prices):
                t[f"displaced_below_input_bids_{k}"] += 1
                t[f"displaced_below_input_capacity_{k}"] += cap

    # --- the cells ---
    def rule_sums(self) -> dict[str, Any]:
        cut = {r: {k: float(self.by_role[r][k]) for k in CUTOFF_FIELDS} for r in ROLES}
        return {"rule": self.rule, "global": dict(self.fr), "by_role": {r: dict(v) for r, v in self.fr_role.items()},
                "cutoff": cut}

    def cells(self) -> dict[str, str]:
        return {**super().cells(),
                FR_FUND: json.dumps(self.rule_sums(), sort_keys=True, separators=(",", ":")),
                FR_OUTBID: json.dumps({r: dict(v) for r, v in self.outbid.items()}, sort_keys=True,
                                      separators=(",", ":")),
                FR_IDENTITY: repr(float(self.identity)), FR_IDENTITY_TEXT: json.dumps(self.identity_text),
                FR_PROBLEMS: repr(float(self.own)), FR_PROBLEM_TEXT: json.dumps(self.own_text),
                FR_BUDGET_FLAGS: repr(float(self.budget_flags)), FR_RULE_SEEN: str(self.rule_seen)}


# --- checks and tables (pure) ---


def identity_problems(row: Mapping[str, Any]) -> list[str]:
    """D3.4 on one row: the identity counter is zero (validity)."""
    v = row.get(FR_IDENTITY)
    if v in (None, ""):
        return ["no fund identity counter (fr_identity)"]
    if float(v) == 0.0:
        return []
    return [f"{v} fund identity misses, e.g. {json.loads(row.get(FR_IDENTITY_TEXT) or '[]')[:2]}"]


def recorder_problems(row: Mapping[str, Any]) -> list[str]:
    """This recorder's own checks (drops the cell's fund and outbid tables only)."""
    v = row.get(FR_PROBLEMS)
    if v in (None, ""):
        return ["no fund-rule recorder counter (fr_problems)"]
    if float(v) == 0.0:
        return []
    return [f"{v} fund-rule recorder checks failed, e.g. {json.loads(row.get(FR_PROBLEM_TEXT) or '[]')[:2]}"]


def new_pool() -> dict[str, Any]:
    return {"rows": 0, "global": _zero(FUND_FIELDS), "by_role": {r: _zero(ROLE_FUND_FIELDS) for r in ROLES},
            "cutoff": {r: _zero(CUTOFF_FIELDS) for r in ROLES}, "outbid": {r: _zero(OUTBID_FIELDS) for r in ROLES}}


def add_row(acc: dict[str, Any], row: Mapping[str, Any]) -> None:
    """Add one row's `fr_fund` / `fr_outbid` to a pool (streaming: one row at a time)."""
    d = json.loads(row[FR_FUND])
    ob = json.loads(row[FR_OUTBID])
    acc["rows"] += 1
    for k, v in d["global"].items():
        acc["global"][k] = acc["global"].get(k, 0.0) + v
    for part in ("by_role", "cutoff"):
        for r, vals in d[part].items():
            for k, v in vals.items():
                acc[part][r][k] = acc[part][r].get(k, 0.0) + v
    for r, vals in ob.items():
        for k, v in vals.items():
            acc["outbid"][r][k] = acc["outbid"][r].get(k, 0.0) + v


def pool(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    acc = new_pool()
    for r in rows:
        add_row(acc, r)
    return acc


def fund_table(acc: Mapping[str, Any], rule: str | None = None) -> dict[str, Any]:
    """D5's fund table of one rule, arm and size from a pool (reported only)."""
    g, br = acc["global"], acc["by_role"]
    tot_granted = sum(br[r]["granted"] for r in ROLES)
    by_role = {}
    for r in ROLES:
        v, c = br[r], acc["cutoff"][r]
        by_role[r] = {
            "budget": v["budget"], "stage2": v["stage2"], "extra": v["extra"], "granted": v["granted"],
            "asked": v["asked"], "fund_share": _div(v["granted"], tot_granted),
            "budget_share": _div(v["budget"], g["budget"]), "spent_of_budget": _div(v["granted"], v["budget"]),
            "unmet_share_after_stage2": _div(v["unmet_after_stage2"], v["asked"]),
            "unmet_share_after": _div(v["unmet_after"], v["asked"]),
            "orders": v["orders"], "orders_funded_share": _div(v["orders_funded"], v["orders"]),
            "orders_topped_up": v["orders_topped_up"], "orders_new_by_rule": v["orders_new_by_rule"],
            "by_kind": {k: {"asked": v[f"{k}_asked"], "stage2": v[f"{k}_stage2"], "extra": v[f"{k}_extra"],
                            "granted": v[f"{k}_granted"], "orders": v[f"{k}_orders"],
                            "never_funded_share": _div(v[f"{k}_orders"] - v[f"{k}_orders_funded"], v[f"{k}_orders"])}
                        for k in ASK_KINDS},
            "cutoff": {"mean": _div(c["cutoff_sum"], c["with_cutoff"]),
                       "stale_share": _div(c["stale"], c["with_cutoff"]),
                       "no_cutoff_share": _div(c["no_cutoff"], c["no_cutoff"] + c["with_cutoff"])}}
    return {
        "rule": rule, "ceiling": rule == CEILING, "episodes": acc["rows"], "cycles": g["cycles"],
        "fund": {"total": g["fund"], "spent_share": _div(g["granted"], g["fund"]),
                 "stage2_share": _div(g["stage2"], g["fund"]), "extra_share": _div(g["extra"], g["fund"]),
                 "pool_share": _div(g["pool"], g["fund"]), "beyond_fund": g["beyond_fund"],
                 "beyond_fund_share": _div(g["beyond_fund"], g["fund"]),
                 "cycles_beyond_fund_share": _div(g["cycles_beyond_fund"], g["cycles"])},
        "asks": {"asked": g["asked"], "unmet_after_stage2": g["unmet_after_stage2"], "unmet_after": g["unmet_after"],
                 "unmet_share_after_stage2": _div(g["unmet_after_stage2"], g["asked"]),
                 "unmet_share_after": _div(g["unmet_after"], g["asked"]),
                 "pool_short_share": _div(g["cycles_pool_short"], g["cycles_unmet_after_stage2"]),
                 "cycles_with_extra_share": _div(g["cycles_with_extra"], g["cycles"]),
                 "orders": g["orders"], "orders_funded_share": _div(g["orders_funded"], g["orders"]),
                 "orders_topped_up": g["orders_topped_up"], "orders_new_by_rule": g["orders_new_by_rule"],
                 "orders_untargeted": g["orders_untargeted"]},
        "by_role": by_role}


def outbid_table(acc: Mapping[str, Any], rule: str | None = None) -> dict[str, Any]:
    """D5's outbid table: per supplier role and order kind, accepted and displaced bids with their mean
    capacity-unit price, and the displaced bids below / beside an accepted input bid (reported only; investment orders
    displaced at the supplier role where investment bids actually land, raw if all go to raw, are read next to the
    run-down guard)."""
    out: dict[str, Any] = {"rule": rule, "ceiling": rule == CEILING}
    for r in ROLES:
        t = acc["outbid"][r]
        out[r] = {"auctions": t["auctions"],
                  "auctions_with_input_accepted_share": _div(t["auctions_with_input_accepted"], t["auctions"]),
                  "unknown_kind_bids": t["unknown_kind_bids"]}
        for k in KINDS:
            out[r][k] = {
                "accepted_bids": t[f"accepted_bids_{k}"], "accepted_capacity": t[f"accepted_capacity_{k}"],
                "accepted_mean_price": _div(t[f"accepted_pricecap_{k}"], t[f"accepted_capacity_{k}"]),
                "displaced_bids": t[f"displaced_bids_{k}"], "displaced_capacity": t[f"displaced_capacity_{k}"],
                "displaced_mean_price": _div(t[f"displaced_pricecap_{k}"], t[f"displaced_capacity_{k}"]),
                "no_fit_bids": t[f"no_fit_bids_{k}"],
                "displaced_below_input_bids": t[f"displaced_below_input_bids_{k}"],
                "displaced_below_input_capacity": t[f"displaced_below_input_capacity_{k}"],
                "displaced_beside_input_bids": t[f"displaced_beside_input_bids_{k}"],
                "displaced_below_input_share": _div(t[f"displaced_below_input_bids_{k}"], t[f"displaced_bids_{k}"])}
    return out


__all__ = ["RuleFundObserver", "identity_problems", "recorder_problems", "pool", "new_pool", "add_row",
           "fund_table", "outbid_table", "RULES", "CEILING", "FR_COLUMNS", "norm_rule"]
