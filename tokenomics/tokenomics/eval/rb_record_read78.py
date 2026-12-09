"""Rebuild ruling 78's read of the record, no play: where `s5` (EXP-0176) leaves units and full orders at 42 on
`ws_wide` calm-001, calm-005 and the shocked panel world (its three episodes), against the labeller's and the base
stack's recorded plays of the same world-episodes, by reason and tier; and whether a like supplier could have made what
was lost (`like_supplier_slack.sql`).

**Datasets** (each verified against its committed manifest first; a miss = `invalid`, exit 2):
- `s5`: EXP-0176's (`episodes.job_key` `v42:s5:acc:exp|...`);
- the labeller (the stage-B teacher `invest:utilg`): EXP-0166's 42-producer step (`run42`);
- the base stack and `s2`: EXP-0170's.
**R's plays are not in the record:** R is EXP-0166's best roster member per world-episode, whose plays at 42 were not
recorded; R enters only through its recorded rows (units, full-order share), not by reason or tier.

**Queries:** `lost_by_reason.sql` (unfilled units by the last failing bid's group), `level_cut_by_tier.sql`,
`failed_ttl_inputs.sql`, `like_supplier_slack.sql` (the addition).

**The pre-stated branch** (ruling 78; `ROUTING_SHARE` committed with the query): on `s5`'s read world-episodes, when
more than 0.50 of the unfilled units of consumer and input orders sit with a last failing bid of group
`rejected:declined` and a like supplier that could have made a unit (`like_stock`, `like_capacity_inputs` or
`like_capacity`, as ruled), the reading is **`routing`** (the play-only orderer check follows); otherwise
**`to_director`**. The stricter share (`like_stock` or `like_capacity_inputs`: the like supplier also held the inputs,
net of its reservations' promised inputs) is reported beside it, and the same shares for the labeller and the base
stack (by tier and class, and in absolute units per world-episode next to each stack's unit gap to R), so the measure's
discrimination can be read: the criterion alone does not discriminate (with twelve like suppliers one nearly always
has free capacity; the superviser), and the orderer check goes ahead only on the director's call.

**Recorded plainly (the superviser's (a)):** the query ran once on `s5`'s dataset (91% / 89% on these world-episodes)
before the threshold was committed; the threshold is the ruling's "most" (0.50), unchanged.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
FORMAT = "rb-record-read78-v1"
WORLD_EPISODES = ("rb-v-ws_wide-42-calm-001|953654830", "rb-v-ws_wide-42-calm-005|1791322632",
                  "dev-ws_loaded-42-shocked-00|1778699018", "dev-ws_loaded-42-shocked-00|533770213",
                  "dev-ws_loaded-42-shocked-00|652186053")
ROUTING_SHARE = 0.50  # ruling 78: "most of the lost quantity"
LIKE_RULED = ("like_stock", "like_capacity_inputs", "like_capacity")
LIKE_STRICT = ("like_stock", "like_capacity_inputs")
EV = "/srv/research/event-data"
DATASETS: dict[str, dict[str, Any]] = {
    "s5": {"dataset": f"{EV}/EXP-0176-rb-dagger42c/run/read/events/dataset",
           "manifest": "experiments/EXP-0176-rb-dagger42c/artifacts/run/events/manifest.json",
           "pick": lambda r: str(r.get("job_key") or "").startswith("v42:") or r.get("arm") == "s5:acc:exp"},
    "labeller": {"dataset": f"{EV}/EXP-0166-rb-receipts-v-read/run42/events42/dataset",
                 "manifest": "experiments/EXP-0166-rb-receipts-v-read/artifacts/run42/events/manifest.json",
                 "pick": lambda r: r.get("arm") == "invest:utilg"},
    "base": {"dataset": f"{EV}/EXP-0170-rb-transfer42/run/read/events/dataset",
             "manifest": "experiments/EXP-0170-rb-transfer42/artifacts/run/events/manifest.json",
             "pick": lambda r: r.get("arm") == "base"},
    "s2": {"dataset": f"{EV}/EXP-0170-rb-transfer42/run/read/events/dataset",
           "manifest": "experiments/EXP-0170-rb-transfer42/artifacts/run/events/manifest.json",
           "pick": lambda r: r.get("arm") == "s2:acc:exp"},
}
QUERIES = ("lost_by_reason.sql", "level_cut_by_tier.sql", "failed_ttl_inputs.sql", "like_supplier_slack.sql")


def _key(r: Mapping[str, Any]) -> str:
    return f"{r['world']}|{int(r['episode'])}"


def query(con: Any, name: str) -> list[dict[str, Any]]:
    from .events import store

    sql = (Path(store.__file__).parent / "analyses" / name).read_text().rstrip().rstrip(";")
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def shares(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The branch's shares over `like_supplier_slack.sql` rows (consumer and input orders)."""
    tot = sum(int(r["unfilled"]) for r in rows)
    dec = [r for r in rows if r["grp"] == "rejected:declined"]
    ruled = sum(int(r["unfilled"]) for r in dec if r["class"] in LIKE_RULED)
    strict = sum(int(r["unfilled"]) for r in dec if r["class"] in LIKE_STRICT)
    by: dict[str, int] = {}
    for r in rows:
        k = f"{r['kind']}|{r['grp']}|{r['supplier_tier']}|{r['class']}"
        by[k] = by.get(k, 0) + int(r["unfilled"])
    return {"unfilled": tot, "declined_like_ruled": ruled, "declined_like_strict": strict,
            "share_ruled": ruled / tot if tot else None, "share_strict": strict / tot if tot else None,
            "by_kind_group_tier_class": dict(sorted(by.items()))}


def unit_rows() -> dict[str, dict[str, Mapping[str, Any]]]:
    """Each stack's recorded V-42 rows (units, deaths) and R's: `s5` (EXP-0176), the labeller, the base stack and `s2`
    (`rb_dagger_42.v42_refs`)."""
    from ..train import rb_dagger as dg
    from ..train import rb_dagger_42 as D

    refs = D.v42_refs()
    s5 = {_key(r): r for r in dg._read(REPO / "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/v42_rows.jsonl")}
    return {"s5": s5, "labeller": refs["labeller"], "base": refs["base"], "s2": refs["s2"], "R": refs["R"]}


def read(datasets: Mapping[str, Mapping[str, Any]] = DATASETS) -> dict[str, Any]:
    from .events import driver_tables, store

    problems: list[str] = []
    out: dict[str, Any] = {}
    cache: dict[str, Any] = {}
    for name, spec in datasets.items():
        ds = Path(spec["dataset"])
        if not ds.exists():
            problems.append(f"{name}: dataset missing ({ds})")
            continue
        if spec["dataset"] not in cache:
            con = store.connect()
            con.execute("SET threads = 1; SET memory_limit = '1500MB'")
            man = json.loads((REPO / spec["manifest"]).read_text())
            bad = store.verify(con, ds, man)
            if bad:
                problems += [f"{name}: {x}" for x in bad]
                continue
            store.attach_views(con, str(ds))
            driver_tables.attach_views(con, str(ds))
            cache[spec["dataset"]] = {q: query(con, q) for q in QUERIES} | {
                "manifest_sha256": store.manifest_sha256(man)}
        res = cache[spec["dataset"]]
        sel = {q: [r for r in res[q] if _key(r) in WORLD_EPISODES and spec["pick"](r)] for q in QUERIES}
        keys = sorted({_key(r) for r in sel["like_supplier_slack.sql"]})
        units = unit_rows()

        def gap(k: str) -> dict[str, Any]:
            st, R = units[name].get(k), units["R"].get(k)
            return {"units": st and float(st["units"]), "R_units": R and float(R["units"]),
                    "gap_to_R": (float(R["units"]) - float(st["units"])) if st and R else None}
        out[name] = {"manifest_sha256": res["manifest_sha256"], "world_episodes": keys,
                     "like_supplier": shares(sel["like_supplier_slack.sql"]),
                     "per_world_episode": {k: shares([r for r in sel["like_supplier_slack.sql"] if _key(r) == k])
                                           | gap(k) for k in keys},
                     "lost_by_reason": sel["lost_by_reason.sql"], "level_cut_by_tier": sel["level_cut_by_tier.sql"],
                     "failed_ttl_inputs": sel["failed_ttl_inputs.sql"]}
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if problems else "valid", "invalid": problems,
                           "world_episodes": list(WORLD_EPISODES), "routing_share": ROUTING_SHARE,
                           "r_plays": "not in the record (EXP-0166's roster plays at 42 were not recorded)"}
    s5 = out.get("s5", {}).get("like_supplier", {})
    if not problems and s5.get("share_ruled") is not None:
        doc["reading"] = "routing" if s5["share_ruled"] > ROUTING_SHARE else "to_director"
        doc["deciding"] = {"share_ruled": s5["share_ruled"], "share_strict": s5["share_strict"],
                           "line": ROUTING_SHARE}
    return doc | {"arms": out}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "recompute"), required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    doc = read()
    doc |= {"host": platform.node(), "seconds": round(time.time() - t0, 1)}
    body = json.dumps({k: v for k, v in doc.items() if k not in ("host", "seconds")}, sort_keys=True, default=str)
    if a.mode == "run":
        (out / "reading.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
        print(doc.get("reading"), doc["status"], doc.get("deciding"))
        return 0 if doc["status"] == "valid" else 2
    old = json.loads((out / "reading.json").read_text())
    same = json.dumps({k: v for k, v in old.items() if k not in ("host", "seconds")}, sort_keys=True,
                      default=str) == body
    print("MATCH" if same else "MISMATCH")
    return 0 if same else 2


if __name__ == "__main__":
    sys.exit(main())
