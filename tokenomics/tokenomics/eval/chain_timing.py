"""Chain timing recorder (add-supply-cause-by-ttl task 1.2, design.md D2): how long each step of the supply chain
took, next to the minimum the calendar allows.

`ChainTimingObserver` is a `supply_trace.SupplyObserver` (same wrapper, same `st_*` cells, byte for byte) that also
records, read-only, from the events the observer already sees:
- per consumer order: cycles from placement until a producer first holds it (a bid of it accepted or completed;
  under learned turn heads an accepted claim may wait without capacity and still counts), and until completion or
  loss;
- per input (replenishment) order, by the recipe level of its product (`raw` = primal, `intermediate` = depth 1,
  `depth<n>` deeper): cycles from placement to funding, to the first acceptance by a supplier and to delivery, plus
  the orders never funded and never accepted;
- per lost consumer unit of class (b2): the cycle its missing input was ordered, counted from the cycle the
  assembler first held the order (the observer's window start), and the cycle the input arrived, counted from the
  order's last cycle (the cycle it was lost). The input order is the observer's own link: the buyer's latest input
  order of the first missing input live in the reservation's window (stock is fungible; design.md Risks). The same
  two lags for the earliest such order are kept beside it (`ordered_first`, `arrival_first`), reported only.

Event sources (all outside `domain/`): placement = the first `System.complete_cycle` the order is live in (the
observer's `created`; a consumer order's `placement_cycle` is checked equal); funding = the first cycle whose
`complete_cycle` finds `Order.funded` set (the fund runs in `start_ordering`, before it); acceptance = the cycle's
`bid_outcomes` (accepted / completed); delivery and loss = the cycle's `order_resolutions`. A delivered input is
usable one cycle later. Nothing is written back and nothing is drawn. DIAGNOSTIC ONLY.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Mapping, Sequence

from .supply_trace import B2, HISTORY_CYCLES, SupplyObserver

# the minimum the calendar allows per lag, in cycles (design.md D2); a delivered input is usable one cycle later
CALENDAR_MIN: dict[str, int] = {"consumer_held": 0, "consumer_resolved": 0, "input_funding": 0,
                                "input_accept": 0, "input_delivery": 0, "input_use_after_delivery": 1}
NEVER, OPEN, REJECTED = "never", "open", "rejected"
CT_CONSUMER_HELD = "ct_consumer_held"          # {lag | never | open: orders}
CT_CONSUMER_RESOLVED = "ct_consumer_resolved"  # {completed: {lag: orders}, lost: {lag: orders}, open: orders}
CT_INPUT = "ct_input"                          # {level: {placed, never_funded, never_accepted, funded_never_accepted,
#                                                         funding, accept, delivery: {lag | ...: orders}}}
CT_B2 = "ct_b2"                                # {units, ordered: {rel: units}, arrival: {rel | rejected | open: units},
#                                                 ordered_first, arrival_first (same, earliest live order), level}
CT_B2_UNITS = "ct_b2_units"                    # check: equals the observer's b2 classes' units
CT_PLACEMENT_MISMATCH = "ct_placement_mismatch"  # check counter: consumer placement_cycle != first cycle seen
CT_COLUMNS = (CT_CONSUMER_HELD, CT_CONSUMER_RESOLVED, CT_INPUT, CT_B2, CT_B2_UNITS, CT_PLACEMENT_MISMATCH)
CT_CHECK_COUNTERS = (CT_PLACEMENT_MISMATCH,)


def recipe_levels(sheets: Mapping[object, object]) -> dict[object, int]:
    """Recipe depth per product: 0 primal, else 1 + the deepest input (a cycle in the recipes stops at depth 0)."""
    depth: dict[object, int] = {}

    def d(x: object, seen: frozenset) -> int:
        if x in depth:
            return depth[x]
        sheet = sheets.get(x)
        inputs = getattr(sheet, "inputs", {}) or {}
        if x in seen or not inputs:
            return 0
        v = 1 + max(d(g, seen | {x}) for g in inputs)
        depth[x] = v
        return v

    for x in sheets:
        depth[x] = d(x, frozenset())
    return depth


def level_name(depth: int) -> str:
    return "raw" if depth == 0 else "intermediate" if depth == 1 else f"depth{depth}"


def _hist(values: Sequence[object], weights: Sequence[int] | None = None) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for i, v in enumerate(values):
        out[str(v)] += 1 if weights is None else int(weights[i])
    return dict(out)


def _dump(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


class ChainTimingObserver(SupplyObserver):
    """The supply observer plus the chain timing of design.md D2 (module docstring); `cells()` = the `st_*` cells
    unchanged plus the `ct_*` cells."""

    def __init__(self, history_cycles: int = HISTORY_CYCLES) -> None:
        super().__init__(history_cycles)
        self.funded_at: dict[object, int] = {}
        self.held_at: dict[object, int] = {}
        self.levels: dict[object, int] = {}
        # (observer's link = latest live input order, earliest live input order, window start, last cycle, units)
        self.b2_links: list[tuple[object, object, int, int, int]] = []
        self.placement_mismatch = 0

    def attach_system(self, system: object) -> None:
        super().attach_system(system)
        sheets: dict[object, object] = {}
        for p in system.producing_agents.values():  # type: ignore[attr-defined]
            sheets.update(getattr(p, "sheets", {}) or {})
        sheets.update(getattr(system, "process_sheets", {}) or {})
        self.levels = recipe_levels(sheets)

    def before(self, system: object) -> None:
        super().before(system)  # registers new orders (created = this cycle)
        c = self.cycle
        for oid, order in system.orders.items():  # type: ignore[attr-defined]
            info = self.orders.get(oid)
            if info is None:
                continue
            if info["kind"] == "replenishment" and order.funded and oid not in self.funded_at:
                self.funded_at[oid] = c
            if info["created"] == c and info["kind"] == "consumer":
                placed = getattr(order, "placement_cycle", None)
                if placed is not None and int(placed) != c:
                    self.placement_mismatch += 1

    def after(self, result: object) -> None:
        c = self.cycle
        for o in result.bid_outcomes:  # type: ignore[attr-defined]
            if o.outcome in ("accepted", "completed") and o.order_id in self.orders:
                self.held_at.setdefault(o.order_id, c)
        super().after(result)

    def _input_class(self, pid: str, at: int, start: int, need: Mapping[object, int],
                     snap: Mapping, lost: int) -> str | None:
        cls = super()._input_class(pid, at, start, need, snap, lost)
        if cls is None or cls.startswith("b2_"):
            # (b2): no missing input was b3 or b1, so the observer took the first missing input's link; the same rule
            # on the same (unchanged) state
            g0 = sorted((g for g, n in need.items() if snap["inv"].get(g, 0) < n), key=str)[0]
            live = [o for o in self.repl.get((pid, g0), ())
                    if self.orders[o]["created"] <= at
                    and (self.orders[o]["resolved"] is None or self.orders[o]["resolved"] >= start)]
            def order_key(o: object) -> tuple[int, str]:
                return self.orders[o]["created"], str(o)

            self.b2_links.append((max(live, key=order_key), min(live, key=order_key), start, self.cycle, lost))
        return cls

    # --- the cells ---
    def timing(self) -> dict[str, object]:
        """The chain timing of this episode (plain data; `cells()` serialises it)."""
        held, done_lag, lost_lag = [], [], []
        open_n = 0
        inputs: dict[str, dict] = {}
        for oid, info in self.orders.items():
            created, resolved = info["created"], info["resolved"]
            if info["kind"] == "consumer":
                h = self.held_at.get(oid)
                held.append(h - created if h is not None else (NEVER if resolved is not None else OPEN))
                if resolved is None:
                    open_n += 1
                elif info["completed"]:
                    done_lag.append(resolved - created)
                else:
                    lost_lag.append(resolved - created)
            elif info["kind"] == "replenishment":
                lvl = level_name(self.levels.get(info["product"], 0))
                row = inputs.setdefault(lvl, {"placed": 0, "never_funded": 0, "never_accepted": 0,
                                              "funded_never_accepted": 0,
                                              "funding": [], "accept": [], "delivery": []})
                row["placed"] += 1
                f, a = self.funded_at.get(oid), self.held_at.get(oid)
                gone = resolved is not None
                row["funding"].append(f - created if f is not None else (NEVER if gone else OPEN))
                row["accept"].append(a - created if a is not None else (NEVER if gone else OPEN))
                row["delivery"].append(resolved - created if gone and info["completed"]
                                       else REJECTED if gone else OPEN)
                if f is None and gone:
                    row["never_funded"] += 1
                if a is None and gone:
                    row["never_accepted"] += 1
                    if f is not None:
                        row["funded_never_accepted"] += 1
        b2: dict[str, list] = {k: [] for k in ("ordered", "arrival", "ordered_first", "arrival_first", "level")}
        b2_w = []

        def arrival(r: Mapping, last: int) -> object:
            return (r["resolved"] - last if r["resolved"] is not None and r["completed"]
                    else REJECTED if r["resolved"] is not None else OPEN)

        for link, first, start, last, units in self.b2_links:
            r, f = self.orders[link], self.orders[first]
            b2["ordered"].append(r["created"] - start)
            b2["arrival"].append(arrival(r, last))
            b2["ordered_first"].append(f["created"] - start)
            b2["arrival_first"].append(arrival(f, last))
            b2["level"].append(level_name(self.levels.get(r["product"], 0)))
            b2_w.append(units)
        return {
            "consumer_held": _hist(held),
            "consumer_resolved": {"completed": _hist(done_lag), "lost": _hist(lost_lag), OPEN: open_n},
            "input": {lvl: {**{k: v for k, v in row.items() if isinstance(v, int)},
                            **{k: _hist(row[k]) for k in ("funding", "accept", "delivery")}}
                      for lvl, row in sorted(inputs.items())},
            "b2": {"units": sum(b2_w), **{k: _hist(v, b2_w) for k, v in b2.items()}},
        }

    def ct_cells(self) -> dict[str, str]:
        t = self.timing()
        return {CT_CONSUMER_HELD: _dump(t["consumer_held"]), CT_CONSUMER_RESOLVED: _dump(t["consumer_resolved"]),
                CT_INPUT: _dump(t["input"]), CT_B2: _dump(t["b2"]),
                CT_B2_UNITS: repr(float(t["b2"]["units"])),  # type: ignore[index]
                CT_PLACEMENT_MISMATCH: repr(float(self.placement_mismatch))}

    def cells(self) -> dict[str, str]:
        return {**super().cells(), **self.ct_cells()}


# --- checks and pooling (pure) ---


def b2_units_observed(row: Mapping[str, str]) -> float:
    """The observer's (b2) units on a row (every `st_b2_*` class, open included)."""
    return sum(float(row[f"st_{k}"]) for k in B2)


def timing_problems(row: Mapping[str, str]) -> list[str]:
    """A row's recorder checks: the b2 units it timed equal the observer's b2 units; check counters zero."""
    bad = []
    if float(row[CT_B2_UNITS]) != b2_units_observed(row):
        bad.append(f"b2 timed {row[CT_B2_UNITS]} != observer b2 {b2_units_observed(row)}")
    bad += [f"{k} {row[k]}" for k in CT_CHECK_COUNTERS if float(row[k])]
    return bad


def _add(into: dict, d: Mapping) -> None:
    for k, v in d.items():
        if isinstance(v, Mapping):
            _add(into.setdefault(k, {}), v)
        else:
            into[k] = into.get(k, 0) + v


def pool(rows: Sequence[Mapping[str, str]]) -> dict[str, object]:
    """The rows' timing tables summed, with the input shares never funded / never accepted per level (over placed
    orders) and never accepted among funded ones."""
    out: dict[str, dict] = {"consumer_held": {}, "consumer_resolved": {}, "input": {}, "b2": {}}
    for r in rows:
        for key, col in (("consumer_held", CT_CONSUMER_HELD), ("consumer_resolved", CT_CONSUMER_RESOLVED),
                         ("input", CT_INPUT), ("b2", CT_B2)):
            _add(out[key], json.loads(r[col]))
    for row in out["input"].values():
        placed, funded = row.get("placed", 0), row.get("placed", 0) - row.get("never_funded", 0)
        row["share_never_funded"] = row.get("never_funded", 0) / placed if placed else None
        row["share_never_accepted"] = row.get("never_accepted", 0) / placed if placed else None
        row["share_funded_never_accepted"] = row.get("funded_never_accepted", 0) / funded if funded else None
    return {**out, "calendar_min": dict(CALENDAR_MIN)}
