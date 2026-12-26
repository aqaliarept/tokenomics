"""add-champion-iteration-2 D2, the director's read of EXP-0197 (91136636): EXP-0198, where `s7` is behind a
hand-written member. Play only; not an acceptance read.

**The question.** On 14 of EXP-0197's worlds at 12 producers a member beats `s7` by more than 5% (`s7`'s units after W
under 1 / 1.05 of the best member's, on a `room` world), or `s7` died. On those worlds the composite tiers ask upstream
for 2 to 3 times what the raw tier can make. The director's hypothesis: each tier's floor is computed on asks already
inflated by the tier below, and the unfilled gap is asked again every cycle. Is the shortfall `s7`'s floor's
(`floor_caused`), or is `s6` already behind there (`inherited`)?

**The plays** (recorded, on EXP-0197's world-episodes and set v4's rule values, `champion2_map._base`): the buffer check's
four arms on `s6` (`own` = `s6`, `buf:peak`, `buf:peak:final`, `buf:peak:mid`; `eval/buffer_check.arm_play`) and `s7`,
5 x 14 = 70 plays. The reference is EXP-0197's member rows (the best of the five per world, units after W), by hash.

**The readings** (stated before the play; `reading.json`):
- on the 13 worlds where `s7` survives (`SURVIVED`): `floor_caused` when `own`'s fill after W is within 0.05 of the best
  member's (best - own ≤ 0.05) on at least 10; `inherited` when it is more than 0.05 behind on at least 10; else
  `mixed`;
- the dead world (`DEAD`) read apart: which arms die, and what runs out first, per arm the producers whose capacity
  reaches 0 in cycle order (`champion2_behind_death.sql`);
- reported beside: every arm's fill and its gap to the best member per world.

**Validity** (a miss: `invalid`, exit 2): no failed play; every `s7` play equal to its EXP-0197 row; the dataset verifies;
every recorded row's units equal the event query.

**Size:** each play priced at its world's EXP-0197 `s7` seconds; wall = max(CPU-s / workers, the longest) x 1.2 + setup
+ tail; an estimate over `LINE` (3 vCPU-h) refuses the run (exit 3); the stop is 1.5 x the estimate.

    python -m tokenomics.eval.champion2_behind --mode run|recompute|price --out-dir D [...]"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import buffer_check as B
from . import champion2_map as M
from . import gate_v4_labeller as LB

DRIVER = "tokenomics.eval.champion2_behind"
FORMAT = "champion2-behind-v1"
DATASET = "EXP-0198-champion2-behind"
REPO = LB.REPO
EXP0197 = REPO / "experiments/EXP-0197-champion2-map/artifacts"
EXP0197_ROWS_SHA256 = "96925a6e56eba658744141e56c03c05d19d92f2c4b2a83298bcb713fed9cf3a2"
EXP0197_MEMBERS_SHA256 = "fe8adb599b653ba67019645194cefcd31bf7aeb93308f25a3caba78f98ff7d08"
SURVIVED = ("ws-champion2-map-12-0025", "ws-champion2-map-12-0028", "ws-champion2-map-12-0123",
            "ws-champion2-map-12-0153", "ws-champion2-map-12-0158", "ws-champion2-map-12-0160",
            "ws-champion2-map-12-0166", "ws-champion2-map-12-0194", "ws-champion2-map-12-0214",
            "ws-champion2-map-12-0218", "ws-champion2-map-12-0226", "ws-champion2-map-12-0253",
            "ws-champion2-map-heavy-calm-12-0000")
DEAD = ("ws-champion2-map-12-0229",)
WORLDS = SURVIVED + DEAD
ARMS = ("own", "buf:peak", "buf:peak:final", "buf:peak:mid", B.S7_ARM)
GAP, COUNT = 0.05, 10
DEATH_QUERY = LB.ANALYSES / "champion2_behind_death.sql"
LINE, STOP_FACTOR, MARGIN = 3.0, 1.5, 1.2
SETUP_S, TAIL_S = 420.0, 600.0


def _lines(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def behind_worlds(reading: Mapping[str, Any]) -> list[str]:
    """EXP-0197's 12-producer worlds where a member beats `s7` by more than 5% on a `room` world, or `s7` died."""
    return sorted(w["world"] for w in reading["worlds"] if w["size"] == 12 and (
        w["class"] == "dead" or (w["class"] == "room" and w["over_best"] is not None and w["over_best"] < 1 / 1.05)))


def jobs(worlds: Sequence[str] = WORLDS) -> list[dict]:
    from . import gate_cli as g

    by = {p.world_id: p for p in M.points()}
    out = []
    for w in worlds:
        p = by[w]
        for arm in ARMS:
            j = M._base(p) | {"subject": g.CANDIDATE, "replicate": 0, "producing": g.REBUILT, "ordering": g.REBUILT,
                              "contract": g.JOINT_STACK, "action_seed": None, "arm": arm, "kind": "arm",
                              "family": M.W.sample_of(p), "twin": False}
            if arm == B.S7_ARM:
                j["s7_models"] = str(M.S7_PT)
            out.append(j | {"key": B.key_of(j)})
    return out


def reference() -> tuple[dict[str, dict], dict[str, dict]]:
    """EXP-0197's `s7` rows and best member per world (units after W, fill), by hash."""
    from . import gate as G

    for f, want in (("rows.jsonl", EXP0197_ROWS_SHA256), ("members.jsonl", EXP0197_MEMBERS_SHA256)):
        if LB._sha(EXP0197 / f) != want:
            raise ValueError(f"EXP-0197's {f} does not hash to its pin {want[:12]}")
    s7 = {r["world"]: r for r in _lines(EXP0197 / "rows.jsonl") if r["world"] in WORLDS}
    best: dict[str, dict] = {}
    for m in _lines(EXP0197 / "members.jsonl"):
        if m["world"] not in WORLDS:
            continue
        r = G.row_from_dict(m["row"])
        fill = float(r.aw_units) / float(r.aw_ordered_units) if r.aw_ordered_units else None
        if m["world"] not in best or float(r.aw_units) > best[m["world"]]["aw_units"]:
            best[m["world"]] = {"member": m["subject"], "aw_units": float(r.aw_units), "fill": fill}
    return s7, best


def price(type_: str = "ccx23") -> dict[str, Any]:
    s7, _ = reference()
    secs = [float(s7[w]["seconds"]) for w in WORLDS for _ in ARMS]
    w = M.VCPU[type_]
    wall = max(sum(secs) / w, max(secs)) * MARGIN + SETUP_S + TAIL_S
    est = wall * w / 3600
    return {"type": type_, "workers": w, "cpu_s": round(sum(secs), 1), "longest_s": round(max(secs), 1),
            "wall_s": round(wall, 1), "estimate_vcpu_h": round(est, 3), "stop_vcpu_h": round(STOP_FACTOR * est, 3),
            "tail_s": TAIL_S, "line": LINE, "run": est <= LINE}


def _fill(row: Mapping[str, Any]) -> float | None:
    from . import gate as G

    r = G.row_from_dict(row)
    return float(r.aw_units) / float(r.aw_ordered_units) if r.aw_ordered_units else None


def reading(rows: Sequence[Mapping[str, Any]], fails: Sequence[Mapping[str, Any]],
            death_rows: Sequence[Mapping[str, Any]], full: bool = True, worlds: Sequence[str] = WORLDS
            ) -> dict[str, Any]:
    from . import gate as G

    s7_ref, best = reference()
    survived = [w for w in worlds if w in SURVIVED]
    by = {(r["world"], r["arm"]): r for r in rows}
    problems = [f"play failed: {f['key']} {f.get('check')}" for f in fails]
    problems += [f"{w} {a}: no row" for w in worlds for a in ARMS if (w, a) not in by]
    if full:  # every `s7` play equal to its EXP-0197 row (play neutrality across the two runs)
        for w in worlds:
            r = by.get((w, B.S7_ARM))
            if r is not None and json.dumps(r["row"], sort_keys=True) != json.dumps(s7_ref[w]["row"], sort_keys=True):
                diff = sorted(k for k in set(r["row"]) | set(s7_ref[w]["row"])
                              if r["row"].get(k) != s7_ref[w]["row"].get(k))
                problems.append(f"{w}: s7 differs from EXP-0197's row in {diff[:6]}")
    doc: dict[str, Any] = {"format": f"{FORMAT}-reading", "status": "invalid" if problems else "valid",
                           "problems": problems[:50]}
    if problems:
        return doc
    table = {}
    for w in worlds:
        table[w] = {"best": best[w], "arms": {}}
        for a in ARMS:
            r = by[(w, a)]
            f = _fill(r["row"])
            table[w]["arms"][a] = {"fill": f, "dead": bool(G.row_from_dict(r["row"]).dead),
                                   "gap": (best[w]["fill"] - f) if (f is not None and best[w]["fill"] is not None)
                                   else None}
    gaps = [table[w]["arms"]["own"]["gap"] for w in survived]
    within = sum(1 for g in gaps if g is not None and g <= GAP)
    behind = sum(1 for g in gaps if g is not None and g > GAP)
    label = "floor_caused" if within >= COUNT else "inherited" if behind >= COUNT else "mixed"
    dead = {"world": DEAD[0], "dies": {a: table[DEAD[0]]["arms"][a]["dead"] for a in ARMS},
            "first_out": {a: [r for r in death_rows if r["arm"] == a][:6] for a in ARMS}} if DEAD[0] in table else None
    return doc | {"reading": label, "own_within": within, "own_behind": behind, "worlds": table, "dead_world": dead,
                  "by_arm_within": {a: sum(1 for w in survived if (table[w]["arms"][a]["gap"] is not None
                                                                   and table[w]["arms"][a]["gap"] <= GAP))
                                    for a in ARMS}}


def death_rows(con: Any, rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    eids = {int(r["es_episode_id"]): r["arm"] for r in rows if r["world"] in DEAD}
    con.execute("SET enable_progress_bar = false")
    con.execute("DROP TABLE IF EXISTS ep")  # the arm from this run's rows: the dataset's `episodes.arm` is the subject
    con.execute("CREATE TEMP TABLE ep AS SELECT e.episode_id, a.arm, e.world, e.episode_seed FROM episodes e "
                "JOIN (SELECT unnest(?) AS episode_id, unnest(?) AS arm) a ON a.episode_id = e.episode_id",
                [list(eids), [eids[k] for k in eids]])
    cur = con.execute(DEATH_QUERY.read_text())
    cols = [d[0] for d in cur.description]
    out = []
    for r in cur.fetchall():
        d = dict(zip(cols, r))
        out.append({k: (int(v) if isinstance(v, int) else str(v) if v is not None else None) for k, v in d.items()})
    return out


def _read(out: Path, con: Any) -> dict[str, Any]:
    from . import gate_events as ge
    from .events import store

    pins = json.loads((out / "plan.json").read_text())["pins"]
    rows, fails = LB._rows(out), _lines(out / B.FAILURES)
    bad = ge.verify(out, con)
    bad += B.unit_problems(out, con, rows)
    store.attach_views(con, out / "events" / "dataset")
    dr = death_rows(con, rows) if not bad else []
    doc = reading(rows, fails, dr, full=pins["horizon"] == M.HORIZON and not pins["dry_run"], worlds=pins["worlds"])
    doc["dataset_problems"] = bad[:50]
    if bad:
        doc["status"] = "invalid"
    return doc


def run(out: Path, *, workers: int, type_: str, source_commit: str, dataset: str, dry_run: bool = False,
        horizon: int = M.HORIZON, warmup: int | None = None, worlds: Sequence[str] | None = None,
        log: Callable[[str], None] = print) -> int:
    from .events import store

    if not dry_run and (horizon != M.HORIZON or warmup is not None or worlds is not None):
        raise ValueError("another horizon, warm-up or world list needs --dry-run")
    wl = list(worlds) if worlds is not None else list(WORLDS)
    if any(w not in WORLDS for w in wl):
        raise ValueError(f"not a stated world: {[w for w in wl if w not in WORLDS]}")
    if not dry_run and (len(source_commit) != 40 or any(c not in "0123456789abcdef" for c in source_commit)):
        raise ValueError("a real run needs a full 40-hex --source-commit")
    if not dry_run and platform.machine() not in ("x86_64", "AMD64"):
        raise ValueError(f"a real run needs an x86 host, got {platform.machine()}")
    if behind_worlds(json.loads((EXP0197 / "reading.json").read_text())) != sorted(WORLDS):
        raise ValueError("the world list differs from EXP-0197's reading under the stated rule")
    sp = price(type_)
    if not sp["run"] and not dry_run:
        out.mkdir(parents=True, exist_ok=True)
        B._write(out / "sizes.json", sp)
        return 3
    if warmup is not None:
        M._W[0] = int(warmup)
    js = jobs(wl)
    out.mkdir(parents=True, exist_ok=True)
    pins = {"format": FORMAT, "driver": DRIVER, "dataset": dataset, "worlds": wl, "arms": list(ARMS),
            "horizon": horizon, "warmup": M._W[0], "dry_run": dry_run, "source_commit": source_commit,
            "exp0197": [EXP0197_ROWS_SHA256, EXP0197_MEMBERS_SHA256], "line": LINE,
            "query_sha256": LB._sha(DEATH_QUERY)}
    plan_p = out / "plan.json"
    if plan_p.exists() and json.loads(plan_p.read_text())["pins"] != pins:
        raise ValueError(f"{out} holds a run with other pins; refusing to resume")
    if not plan_p.exists():
        B._write(plan_p, {"pins": pins, "host": {"machine": platform.machine(), "node": platform.node()}})
    B._write(out / "sizes.json", sp)
    con = store.connect(memory="2GB")
    LB._close(out, con, [r["es_episode_id"] for r in LB._rows(out)], log)
    B.convert_driver(out, con)
    done = {r["key"] for r in LB._rows(out)} | {f["key"] for f in _lines(out / B.FAILURES)}
    todo = [j for j in js if j["key"] not in done]
    if todo:
        B._play_all(out, todo, dataset, workers, horizon, (str(M.S6), str(M.HEAD)), con, log)
    B.finish_events(out, con, source_commit, dataset)
    doc = _read(out, con) | {"source_commit": source_commit, "time": datetime.now(timezone.utc).isoformat()}
    B._write(out / "reading.json", doc)
    log(f"[behind] {doc['status']}: {doc.get('reading')} own within {doc.get('own_within')} / behind "
        f"{doc.get('own_behind')}")
    return 0 if doc["status"] == "valid" else 2


READ_KEYS = ("status", "reading", "own_within", "own_behind", "worlds", "dead_world", "by_arm_within", "problems")


def recompute(out: Path) -> list[str]:
    """The reading rebuilt equal, the dataset verified, one episode per arm replayed exactly. Empty: MATCH."""
    from . import gate_events as ge
    from .events import store

    pins = json.loads((out / "plan.json").read_text())["pins"]
    M._W[0] = int(pins["warmup"])
    con = store.connect(memory="2GB")
    doc = _read(out, con)
    old = json.loads((out / "reading.json").read_text())
    problems = [f"reading.json differs in {k}" for k in READ_KEYS
                if json.dumps(doc.get(k), sort_keys=True, default=str) != json.dumps(old.get(k), sort_keys=True,
                                                                                    default=str)]
    if doc["status"] != "valid":
        problems.append(f"the run is {doc['status']}")
    rows = LB._rows(out)
    for a in ARMS:
        r = next((x for x in rows if x["arm"] == a), None)
        if r is None:
            problems.append(f"no episode to replay: {a}")
        elif not problems:
            problems += [f"replay {a}: {p}" for p in ge.replay_problems(out, con, int(r["es_episode_id"]))]
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=DRIVER, allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "recompute", "price"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--type", default="ccx23", choices=sorted(M.VCPU))
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=M.HORIZON)
    ap.add_argument("--warmup", type=int, help="dry run: another warm-up")
    ap.add_argument("--worlds", help="dry run: a comma-separated subset of the stated worlds")
    a = ap.parse_args(argv)
    if a.mode == "price":
        print(json.dumps(price(a.type), indent=1))
        return 0
    if not a.out_dir:
        ap.error("--out-dir is required")
    out = Path(a.out_dir)
    (out / f"{a.mode}.exit").unlink(missing_ok=True)
    try:
        if a.mode == "recompute":
            problems = recompute(out)
            print("[behind] recompute " + ("MATCH" if not problems else f"MISMATCH {problems[:5]}"))
            code = 0 if not problems else 2
        else:
            code = run(out, workers=a.workers, type_=a.type, source_commit=a.source_commit, dataset=a.dataset,
                       dry_run=a.dry_run, horizon=a.horizon, warmup=a.warmup,
                       worlds=a.worlds.split(",") if a.worlds else None)
    except ValueError as exc:
        print(f"[behind] refused: {exc}", file=sys.stderr)
        B._exit_marker(out, a.mode, 2, str(exc))
        return 2
    except Exception as exc:  # noqa: BLE001 - the marker names the error, then it re-raises
        B._exit_marker(out, a.mode, 1, repr(exc))
        raise
    B._exit_marker(out, a.mode, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
