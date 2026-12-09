"""Rebuild ruling 79's read of round C's record, no play: is the level taught to the wrong producers?

**Data:** EXP-0176's dataset (verified against its committed manifest first; a miss = `invalid`, exit 2): round C's
labelled states (the 16 rollouts, `episodes.job_key` `roundC:...`; `label_decision` holds every labelled producer
decision with its level labels, so the label records are in the event store) and `s5`'s V plays at 42 (`v42:...`).

**Queries** (committed, named here): `label_assignment.sql` (per labelled final-tier producer decision and input product
g: the level label L and the input need of g of the bids routed to that producer in the label's window, cycles c .. c +
2) and `declined_even_share.sql` (per declined sub-order: its input need against the mean stock of that input held by
the product's declarers at the end of the previous cycle).

**Measures:**
1. **Per product:** per world-episode and input product g, r = (the final tier's summed labels) / (the input need of g
   routed to the tier in the labels' windows), over round C's labelled cycles; summarised by the received-weighted mean
   of |r - 1| over the (world-episode, product) cells.
2. **Within a product:** per world-episode, cycle and g, the label against the need each producer received (the
   within-group Pearson correlation, pooled over the groups by de-meaning each group; groups with fewer than two
   producers or no spread in the orders received are left out; labels flat in every group read 0); and the label
   mass on producers that received none.
3. **`s5`'s V plays:** per supplier tier and world-episode, the share of declined sub-orders an even share of the tier's
   stock could not make (`even_short / declined`).

**Pre-stated reading (ruling 79; committed before the query first runs):** **`assignment`** when the per-product sums
agree within 15% (`AGREE`: the received-weighted mean of |r - 1| at most 0.15) **and** the within-product correlation of
label with orders received is under `CORR_LINE` (0.30); else **`to_director`** with the tables.

**The window, named:** the level is the plan's consumption over three cycles from the state it is asked on (ruling 77),
so the routed need is summed over cycles c .. c + 2. **Caveat found on the first run (reported, never deciding):** a
declined sub-order is routed again the next cycle while its order lives, so the routed need counts such an order once
per routing (`reroute_share.sql`).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .rb_record_read78 import REPO, query

FORMAT = "rb-record-read79-v1"
AGREE = 0.15
CORR_LINE = 0.30
DATASET = Path("/srv/research/event-data/EXP-0176-rb-dagger42c/run/read/events/dataset")  # outside git
MANIFEST = "experiments/EXP-0176-rb-dagger42c/artifacts/run/events/manifest.json"
QUERIES = ("label_assignment.sql", "declined_even_share.sql", "reroute_share.sql", "label_assignment_first.sql")
TOTAL_LINES = (0.85, 1.15)  # ruling 80, committed before the repaired measure's first run


def _key(r: Mapping[str, Any]) -> str:
    return f"{r['world']}|{int(r['episode'])}"


def per_product(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Measure 1 over `label_assignment.sql` rows."""
    cells: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        c = cells[(_key(r), int(r["input_product"]))]
        c[0] += float(r["label"])
        c[1] += float(r["received"])
    out = {f"{k[0]}|g{k[1]}": {"labels": v[0], "received": v[1], "ratio": v[0] / v[1] if v[1] else None}
           for k, v in sorted(cells.items())}
    w = [(v["received"], abs(v["ratio"] - 1.0)) for v in out.values() if v["ratio"] is not None]
    dev = sum(a * b for a, b in w) / sum(a for a, _ in w) if w and sum(a for a, _ in w) else None
    tot_l, tot_r = sum(v[0] for v in cells.values()), sum(v[1] for v in cells.values())
    return {"cells": out, "weighted_abs_dev": dev, "pooled_ratio": tot_l / tot_r if tot_r else None,
            "agree": dev is not None and dev <= AGREE}


def within_product(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Measure 2: the pooled within-group correlation and the label mass on producers that received none."""
    groups: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    for r in rows:
        groups[(_key(r), int(r["cycle"]), int(r["input_product"]))].append((float(r["label"]), float(r["received"])))
    sxy = sxx = syy = 0.0
    used = 0
    for pts in groups.values():
        if len(pts) < 2:
            continue
        mx = sum(x for x, _ in pts) / len(pts)
        my = sum(y for _, y in pts) / len(pts)
        dx = [x - mx for x, _ in pts]
        dy = [y - my for _, y in pts]
        if not any(dy):  # no spread in the orders received: nothing to follow
            continue
        used += 1
        sxy += sum(a * b for a, b in zip(dx, dy))
        sxx += sum(a * a for a in dx)
        syy += sum(b * b for b in dy)
    # labels flat within every group that has a spread in orders: they do not follow the orders (correlation 0)
    corr = (sxy / (sxx * syy) ** 0.5 if sxx > 0 else 0.0) if syy > 0 else None
    mass = sum(float(r["label"]) for r in rows)
    zero = sum(float(r["label"]) for r in rows if float(r["received"]) == 0)
    return {"corr": corr, "groups_used": used, "groups": len(groups), "label_mass": mass,
            "label_mass_on_none_received": zero / mass if mass else None,
            "under_line": corr is not None and corr < CORR_LINE}


def even_share(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Measure 3 over `declined_even_share.sql` rows, per supplier tier and world-episode."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        c = out.setdefault(str(r["supplier_tier"]), {}).setdefault(_key(r),
                                                                    {"declined": 0, "units": 0, "even_short": 0})
        c["declined"] += int(r["declined"])
        c["units"] += int(r["declined_units"])
        c["even_short"] += int(r["even_short"])
    for tiers in out.values():
        for c in tiers.values():
            c["share"] = c["even_short"] / c["declined"] if c["declined"] else None
    return out


def total(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Ruling 80's repair of measure (1): each order counted once, at its first routing (`label_assignment_first.sql`).
    Pre-stated on the pooled ratio of the final tier's summed labels to that need: within [0.85, 1.15] **`split_only`**
    (the total is right, the fault is the split); under 0.85 **`total_short`**; above 1.15 **`total_over`**."""
    m = per_product(rows)
    r = m["pooled_ratio"]
    label = None if r is None else "split_only" if TOTAL_LINES[0] <= r <= TOTAL_LINES[1] else \
        "total_short" if r < TOTAL_LINES[0] else "total_over"
    return {"reading": label, "pooled_ratio": r, "lines": list(TOTAL_LINES), "weighted_abs_dev": m["weighted_abs_dev"],
            "cells": m["cells"]}


def reroute(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Reported, never deciding (added after the first run): per order kind over round C's rollouts, the share of the
    routed quantity that is an order routed again in a later cycle; measure 1's routed need counts it each time."""
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        if not str(r["job_key"]).startswith("roundC:"):
            continue
        c = out.setdefault(str(r["order_kind"]), {"routed": 0.0, "rerouted": 0.0})
        c["routed"] += float(r["routed_qty"] or 0)
        c["rerouted"] += float(r["rerouted_qty"] or 0)
    return {k: v | {"share": v["rerouted"] / v["routed"] if v["routed"] else None} for k, v in out.items()}


def reading(la: Sequence[Mapping[str, Any]], de: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rc = [r for r in la if str(r["job_key"]).startswith("roundC:")]
    m1, m2 = per_product(rc), within_product(rc)
    ok = m1["agree"] and m2["under_line"]
    return {"reading": "assignment" if ok else "to_director",
            "deciding": {"weighted_abs_dev": m1["weighted_abs_dev"], "agree_line": AGREE, "corr": m2["corr"],
                         "corr_line": CORR_LINE},
            "per_product": m1, "within_product": m2,
            "even_share_s5_v42": even_share([r for r in de if str(r["job_key"]).startswith("v42:")]),
            "rows": {"label_rows": len(rc), "round_c_episodes": len({r["episode_id"] for r in rc})}}


def read(dataset: Path = DATASET) -> dict[str, Any]:
    from .events import driver_tables, store

    if not dataset.exists():
        return {"format": FORMAT, "status": "invalid", "invalid": [f"dataset missing: {dataset}"]}
    con = store.connect()
    con.execute("SET threads = 1; SET memory_limit = '1500MB'")
    man = json.loads((REPO / MANIFEST).read_text())
    bad = store.verify(con, dataset, man)
    if bad:
        return {"format": FORMAT, "status": "invalid", "invalid": [f"dataset: {x}" for x in bad]}
    store.attach_views(con, str(dataset))
    driver_tables.attach_views(con, str(dataset))
    res = {q: query(con, q) for q in QUERIES}
    doc = reading(res["label_assignment.sql"], res["declined_even_share.sql"])
    doc["reroute_share"] = reroute(res["reroute_share.sql"])
    doc["total"] = total([r for r in res["label_assignment_first.sql"] if str(r["job_key"]).startswith("roundC:")])
    return {"format": FORMAT, "status": "valid", "invalid": [], "manifest_sha256": store.manifest_sha256(man),
            "queries": list(QUERIES),
            "label_records": "in the event store (label_decision); no enrichment needed"} | doc


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "recompute"), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dataset", default=str(DATASET))
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    doc = read(Path(a.dataset))
    body = json.dumps(doc, sort_keys=True, default=str)
    if a.mode == "run":
        (out / "reading.json").write_text(json.dumps(doc | {"host": platform.node(),
                                                            "seconds": round(time.time() - t0, 1)},
                                                     indent=1, sort_keys=True, default=str) + "\n")
        print(doc.get("reading"), doc["status"], doc.get("deciding"))
        return 0 if doc["status"] == "valid" else 2
    old = json.loads((out / "reading.json").read_text())
    same = json.dumps({k: v for k, v in old.items() if k not in ("host", "seconds")}, sort_keys=True,
                      default=str) == body
    print("MATCH" if same else "MISMATCH")
    return 0 if same else 2


if __name__ == "__main__":
    sys.exit(main())
