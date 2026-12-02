"""The forecast planner's T-world runs before the 3.2 form (rebuild-learned-stack task 3.1, ruling 23; notes/3.1.md R4-R6).

Three modes, each on T worlds only (`train.rb_worlds.train_list`), never V or the panel:
- `grid`: the 8 combinations of notes/3.1.md R4 (rule x H x w, gamma 0.9) and the reference R (`k5_rf5x` x
  `makeable_split` and x MWWk, the larger per world-episode) on every 12-producer T world, first episode, replicate 0,
  horizon 100. The choice (`choice.json`): the highest mean delivered units; a combination within 3 SE of it (paired per
  world-episode) ties, and among ties the simplest wins (`mean` before `periodic`, then H 5 before 8, then w 0.5
  before 0.9).
- `swap`: the swap table (ruling 23, the second loss) with the chosen combination on the same world-episodes: buying
  (planner P / reference K) x routing (P / reference R) x accept (P / R). Reference buying with the planner's routing
  plays `kbuy` (the reference's asks fixed in the program). `swap.json` reports each planner decision against the
  reference's under equal buying, paired per world-episode, flagged beyond 3 SE; the cell K|R|R must equal R's
  `makeable_split` rows.
- `timing`: at 42 producers, two T world-episodes, the chosen combination as `forecast`, `kbuy` and `future`, plus
  `visible` and the reference; seconds per episode for 3.2's size rule.
`select-hard` (ruling 24): T-hard, the `ws_loaded` 12-producer T worlds that pass the pre-screen's keep rule `r10`
(by import: `prescreen.selection_jobs` / `prescreen.judge`) on their three selection seeds. T's 48 draws (32 calm,
16 shocked) are judged first; if fewer than 12 are kept, T's streams continue in draw order beyond them, two calm draws
to one shocked (T's own ratio), every draw checked against the reserved union, until 16 are kept or 192 further
candidates are played; the extension worlds join T (`t_hard.json`, locked by its sha256; `train_list` is unchanged).
Fewer than 8 kept: exit 3, nothing chosen. The grid then reads `--t-subset hard-r10`: it plays every T world and the
extension (all-T table, reported) and chooses on T-hard.

The T worlds read are a pinned parameter (`--t-subset`, recorded in each mode's `spec.json`): `hard-r10` (above), `all` (every
12-producer T world), `family:<name>`, `list:<path>` (a JSON list of world ids, pinned by its sha256), or
`hard:<rate>` (R is played on every 12-producer T world first; the combinations and the swap cells then play only the
worlds where the reference member that sets R rejects at least that share of consumer orders). `recompute` rebuilds `choice.json` / `swap.json` / `timing.json` from the rows (MATCH 0 / MISMATCH 2). Rows are
written as jobs complete, 12 producers first; a rerun on the same `--out-dir` plays only the missing jobs. Every mode
writes `<mode>.exit` last.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FORMAT = "rb-teacher-grid-v1"
HORIZON = 100
GAMMA = 0.9
GRID = [(rule, h, w) for rule in ("mean", "periodic") for h in (5, 8) for w in (0.5, 0.9)]  # notes/3.1.md R4
REFS = ("makeable_split", "mww_keyed")
HARD_RULE = "r10"  # ruling 24: the pre-screen's keep rule, by import
HARD_SUBSET = "hard-r10"
HARD_MIN, HARD_WANT, HARD_MAX_EXTRA = 12, 16, 192  # ruling 24: continue below 12, stop at 16 or 192 more candidates
HARD_FLOOR = 8  # fewer kept: stop and report
HARD_BATCH = 4  # extension candidates played per wave at least (wall time only; decisions read in draw order)
HARD_FILE, HARD_LOCK = "t_hard.json", "t_hard_lock.json"
FLOOR_SE = 3.0
CELLS = [(b, r, a) for b in "PK" for r in "PR" for a in "PR"]


def combo_arm(rule: str, h: int, w: float) -> str:
    return f"forecast|{rule}|{h}|{w}"


def simplicity(arm: str) -> tuple:
    _, rule, h, w = arm.split("|")
    return (("mean", "periodic").index(rule), int(h), float(w))


def _job(e: Any, horizon: int, arm: str, combo: str | None = None) -> dict[str, Any]:
    from ..train import rb_imitation as ri

    j = ri._job(e, int(e.episode_seeds[0]), 0, horizon, "rb_imit_split", "teacher", None)
    return j | {"job_id": f"{arm}|{e.id}|{j['episode']}", "arm": arm, "combo": combo, "family": e.family}


def play(job: dict) -> dict[str, Any]:
    """One episode of one arm; the row: units, side effects, seconds, the planner's solve statistics and declines."""
    from ..env.producer_turns import default_accept_policy, default_fund_policy
    from ..train import rb_imitation as ri
    from .baselines import producing_policy
    from .rb_teacher import Teacher
    from .routing_audit import ordering_policy
    from .runner import run_episode

    env = ri.make_env(ri._entry(job), job["episode"], job["replicate"], job["horizon"])
    arm, teacher = job["arm"], None
    if arm.startswith("ref:"):
        p, o, a = producing_policy(ri.TEACHER_PRODUCER), ordering_policy(arm[4:]), default_accept_policy
    else:
        kind = arm.split("|")[0]
        spec = (job["combo"] or arm).split("|")
        rule, h, w = (spec[1], int(spec[2]), float(spec[3])) if len(spec) == 4 else ("periodic", None, 0.5)
        if kind == "swap":
            _, buy, route, acc = arm.split("|")
            teacher = Teacher(mode="forecast" if buy == "P" else "kbuy", rule=rule, horizon=h, w_forecast=w, gamma=GAMMA)
            p = teacher.producing
            o = teacher.ordering if route == "P" else ordering_policy("makeable_split")
            a = teacher.accept if acc == "P" else default_accept_policy
        else:
            mode = {"forecast": "forecast", "kbuy": "kbuy", "future": "future", "visible": "visible"}[kind]
            teacher = Teacher(mode=mode, rule=rule, horizon=None if mode == "visible" else h, w_forecast=w, gamma=GAMMA)
            p, o, a = teacher.producing, teacher.ordering, teacher.accept
    t0 = time.perf_counter()
    run_episode(env, p, o, seed=job["episode"], action_seed=None, fund_policy=default_fund_policy, accept_policy=a)
    st = env.episode_stats
    u = st["consumer_fulfilled_units"]
    row = {"job_id": job["job_id"], "arm": arm, "world": job["world"], "size": job["size"], "family": job["family"],
           "regime": job["regime"], "episode": job["episode"], "units": float(sum(u.values()) if isinstance(u, dict) else u),
           "dead": bool(st["dead"]), "r_end": st.get("r_end"), "held": st.get("holding_units_per_cycle"),
           "consumer_rejection_rate": st.get("consumer_rejection_rate"),
           "investment_rejection_rate": st.get("investment_rejection_rate"),
           "seconds": round(time.perf_counter() - t0, 3)}
    if teacher is not None:
        row |= {"solve_s": round(sum(s["seconds"] for s in teacher.solves), 3),
                "unsolved": sum(1 for s in teacher.solves if s["status"] != "optimal"),
                "max_vars": max((s["variables"] for s in teacher.solves), default=0), "declines": dict(teacher.declines)}
    return row


# --- the readings ---


def _paired(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, Any]:
    keys = sorted(set(a) & set(b))
    d = [a[k] - b[k] for k in keys]
    n = len(d)
    if not n:
        return {"n": 0, "mean": None, "se": None}
    m = sum(d) / n
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n) if n > 1 else None
    return {"n": n, "mean": m, "se": se}


def _by_we(rows: Sequence[Mapping[str, Any]], arm: str, key: str = "units") -> dict[str, float]:
    return {f"{r['world']}|{r['episode']}": float(r[key] or 0.0) for r in rows if r["arm"] == arm}


def kept_worlds(rows: Sequence[Mapping[str, Any]], subset: str) -> list[str]:
    """The T worlds the readings use under `subset`, from the reference rows (every subset plays R on its worlds;
    `hard:<rate>` keeps a world when the member that sets R there rejects at least `rate` of consumer orders)."""
    worlds = sorted({r["world"] for r in rows if r["arm"].startswith("ref:")})
    if subset == HARD_SUBSET:
        raise ValueError("hard-r10 reads its worlds from t_hard.json (`choice(..., hard=...)`)")
    if not subset.startswith("hard:"):
        return worlds
    rate = float(subset.split(":", 1)[1])
    out = []
    for w in worlds:
        refs = [r for r in rows if r["world"] == w and r["arm"].startswith("ref:")]
        top = max(refs, key=lambda r: (float(r["units"]), r["arm"]))
        if float(top.get("consumer_rejection_rate") or 0.0) >= rate:
            out.append(w)
    return out


def choice(rows: Sequence[Mapping[str, Any]], subset: str = "all", hard: Sequence[str] | None = None) -> dict[str, Any]:
    """notes/3.1.md R4's rule, from the grid's rows, on the worlds `subset` keeps (`hard-r10`: the locked T-hard
    worlds `hard`; then the same table on every world played is reported beside it, never deciding)."""
    if subset == HARD_SUBSET:
        if hard is None:
            raise ValueError("hard-r10 needs the locked T-hard worlds")
        kept = set(hard)
        decided = _choice_on([r for r in rows if r["world"] in kept], subset, kept)
        return decided | {"table_all_t": _choice_on(rows, "all", set(kept_worlds(rows, "all")))["table"]}
    kept = set(kept_worlds(rows, subset))
    return _choice_on([r for r in rows if r["world"] in kept], subset, kept)


def _choice_on(rows: Sequence[Mapping[str, Any]], subset: str, kept: set) -> dict[str, Any]:
    refs = [_by_we(rows, f"ref:{o}") for o in REFS]
    r = {k: max(x[k] for x in refs if k in x) for k in set().union(*refs)}
    arms = [combo_arm(*c) for c in GRID]
    mean = {a: (sum(v.values()) / len(v) if (v := _by_we(rows, a)) else None) for a in arms}
    played = [a for a in arms if mean[a] is not None]
    if not played:
        return {"format": FORMAT + "-choice", "chosen": None, "table": {}, "subset": subset, "kept_worlds": sorted(kept)}
    best = max(played, key=lambda a: (mean[a], -arms.index(a)))
    table = {}
    for a in arms:
        if mean[a] is None:
            table[a] = {"played": False}
            continue
        mine = [x for x in rows if x["arm"] == a]
        vs_best = _paired(_by_we(rows, a), _by_we(rows, best))
        tie = a == best or (vs_best["se"] is not None and vs_best["mean"] >= -FLOOR_SE * vs_best["se"])
        table[a] = {"mean_units": mean[a], "vs_best": vs_best, "ties_best": tie, "vs_R": _paired(_by_we(rows, a), r),
                    "deaths": sum(1 for x in mine if x["dead"]),
                    "held_mean": sum(float(x["held"] or 0) for x in mine) / len(mine),
                    "solve_s_mean": sum(float(x.get("solve_s") or 0) for x in mine) / len(mine),
                    "unsolved": sum(int(x.get("unsolved") or 0) for x in mine)}
    chosen = min((a for a in played if table[a]["ties_best"]), key=simplicity)
    return {"format": FORMAT + "-choice", "rule": "highest mean units; within 3 SE of it (paired) ties; among ties "
            "mean < periodic, then H 5 < 8, then w 0.5 < 0.9", "best": best, "chosen": chosen,
            "R_mean": sum(r.values()) / len(r) if r else None, "world_episodes": len(r), "table": table,
            "subset": subset, "kept_worlds": sorted(kept)}


def swap_read(rows: Sequence[Mapping[str, Any]], ref_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Each planner decision against the reference's under equal buying (paired per world-episode, 3 SE)."""
    cell = {c: _by_we(rows, "swap|" + "|".join(c)) for c in CELLS}
    held = {c: _by_we(rows, "swap|" + "|".join(c), "held") for c in CELLS}
    out: dict[str, Any] = {"format": FORMAT + "-swap", "cells": {}, "comparisons": [], "losing": []}
    for c in CELLS:
        v = cell[c]
        out["cells"]["|".join(c)] = {"n": len(v), "mean_units": sum(v.values()) / len(v) if v else None,
                                     "held_mean": sum(held[c].values()) / len(held[c]) if held[c] else None}
    for b in "PK":
        for fixed in "PR":
            for what, pc, rc in (("routing", (b, "P", fixed), (b, "R", fixed)),
                                 ("accept", (b, fixed, "P"), (b, fixed, "R"))):
                d = _paired(cell[pc], cell[rc])
                loses = d["se"] is not None and d["mean"] < -FLOOR_SE * d["se"]
                entry = {"buying": b, "decision": what, "other_fixed": fixed, "planner": "|".join(pc),
                         "reference": "|".join(rc), **d, "planner_loses": loses}
                out["comparisons"].append(entry)
                if loses:
                    out["losing"].append(entry)
    ref = _by_we(ref_rows, "ref:makeable_split")
    krr = cell[("K", "R", "R")]
    eq = {"n": len(krr), "equal": sum(1 for k in krr if k in ref and ref[k] == krr[k])}
    eq["holds"] = bool(krr) and eq["equal"] == eq["n"]  # the swap is invalid unless K|R|R is R everywhere
    out["K|R|R_equals_R_makeable_split"] = eq
    return out


def timing_read(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"format": FORMAT + "-timing", "arms": {}}
    for arm in sorted({r["arm"] for r in rows}):
        mine = [r for r in rows if r["arm"] == arm]
        out["arms"][arm] = {"episodes": len(mine), "seconds": [r["seconds"] for r in mine],
                            "max_vars": max((int(r.get("max_vars") or 0) for r in mine), default=0),
                            "units": [r["units"] for r in mine]}
    return out


# --- jobs and the runner ---


# --- T-hard (ruling 24) ---


def hard_candidates(n_t: int | None = None) -> tuple[list[tuple[str, Any]], list[tuple[str, Any]]]:
    """(T's own ws_loaded 12 draws in T's order: calm then shocked; the extension in draw order beyond them, two calm
    to one shocked), each as (regime, Draw). `n_t` (dry run): the first n of T's draws, split calm / shocked 2:1."""
    from ..train import rb_worlds as rw

    c_n, s_n = rw.T_COUNTS[12]["ws_loaded"]
    if n_t is not None:
        s_n = max(1, n_t // 3)
        c_n = max(1, n_t - s_n)
    calm = [d for d in rw.draws(rw.TRAIN_ATLAS, "ws_loaded", 12, rw.CALM) if d.candidate is not None]
    shocked = [d for d in rw.draws(rw.TRAIN_ATLAS, "ws_loaded", 12, rw.SHOCKED) if d.candidate is not None]
    own = [(rw.CALM, d) for d in calm[:c_n]] + [(rw.SHOCKED, d) for d in shocked[:s_n]]
    ec, es_, ext = calm[rw.T_COUNTS[12]["ws_loaded"][0]:], shocked[rw.T_COUNTS[12]["ws_loaded"][1]:], []
    while ec or es_:
        for _ in range(2):
            if ec:
                ext.append((rw.CALM, ec.pop(0)))
        if es_:
            ext.append((rw.SHOCKED, es_.pop(0)))
    return own, ext


def _hid(regime: str, d: Any) -> str:
    from ..train import rb_worlds as rw

    return rw.world_id("t", "ws_loaded", 12, regime, d.index)


def select_hard(out: Path, *, workers: int, horizon: int = HORIZON, source_commit: str | None = None,
                dry_run: bool = False, n_t: int | None = None,
                limits: tuple[int, int, int, int] = (HARD_MIN, HARD_WANT, HARD_MAX_EXTRA, HARD_FLOOR),
                run_job_fn: Any = None, log: Any = print) -> int:
    """T-hard's selection (ruling 24): the pre-screen's jobs and keep rule `r10` by import, T's draws first, then the
    extension in waves, decisions read in draw order; writes the locked `t_hard.json`. 0 = locked with at least the
    floor kept; 3 = fewer than the floor (written, nothing to choose on); 2 = contract failure."""
    from ..train import rb_worlds as rw
    from ..train.order_es_worlds import every_reserved_seeds
    from . import gate_cli as g
    from .prescreen import KEEP, judge, selection_jobs, selection_rosters, selection_runs
    from .provenance import source_fingerprint

    lo, want, extra, floor = limits
    own, ext = hard_candidates(n_t)
    reserved = {x: src for src, seeds in every_reserved_seeds().items() for x in seeds}
    for regime, d in own + ext[:extra]:  # every candidate checked before any play, as T's draws are
        rw._check(rw.entry(rw.TRAIN_ATLAS, "ws_loaded", 12, regime, d, selection=True), reserved, "T-hard candidate")
        rw._check(rw.entry(rw.TRAIN_ATLAS, "ws_loaded", 12, regime, d), reserved, "T-hard candidate")
    source = source_fingerprint(source_commit or None)
    pins = json.loads(json.dumps({
        "format": FORMAT + "-hard", "rule": HARD_RULE, "limits": list(limits), "horizon": horizon, "dry_run": dry_run,
        "n_t": n_t, "selection_episodes": rw.R9_SELECTION_EPISODES, "extension_order": "2 calm : 1 shocked",
        "source": {"tree_sha256": source["tree_sha256"], "commit": source["commit"]}}))
    out.mkdir(parents=True, exist_ok=True)
    sp = out / "spec.json"
    old = json.loads(sp.read_text()) if sp.exists() else None
    if old is not None and old.get("pins") != pins:
        raise ValueError(f"{out} holds a T-hard selection with other pins; refusing to resume")
    if (out / "episodes.csv").exists() and old is None:
        raise ValueError(f"{out}/episodes.csv exists without spec.json; refusing to resume")
    spec = g._open_spec(out, old, workers, {"experiment": out.name, "driver": "tokenomics.eval.rb_teacher_grid",
                                            "mode": "select-hard", "pins": pins, "source": source,
                                            "rosters": [r.payload() | {"content_hash": r.version}
                                                        for r in selection_rosters(HARD_RULE)]})
    g._write_spec(out, spec)
    g.ensure_failures_file(out)
    need = selection_runs(HARD_RULE) * rw.R9_SELECTION_EPISODES
    episodes = out / "episodes.csv"
    decided: dict[str, dict] = {}

    def read() -> list:
        rows = g.read_rows(episodes) if episodes.exists() and episodes.stat().st_size else []
        by: dict[str, list] = {}
        for r in rows:
            by.setdefault(r.world, []).append(r)
        for regime, d in own + ext:
            wid = _hid(regime, d)
            if wid not in decided and len(by.get(wid, [])) == need:
                decided[wid] = judge(by[wid], regime, HARD_RULE)
        return rows

    def play(batch: list) -> bool:
        rows = read()
        jobs = [j for regime, d in batch
                for j in selection_jobs(rw.entry(rw.TRAIN_ATLAS, "ws_loaded", 12, regime, d, selection=True), HARD_RULE)]
        keys = {g.job_key(j["world"], j["episode"], j["subject"], j["replicate"]) for j in jobs}
        g._execute(out, spec, rows, jobs, keys, workers, (horizon, None, None), run_job_fn or g.run_job, log)
        read()
        return not g.read_failures(out)

    log(f"[rb_teacher_grid] T-hard: {len(own)} of T's draws")
    if not play([x for x in own if _hid(*x) not in decided]):
        spec["status"] = g.INVALID
        g._write_spec(out, spec)
        return 2
    kept_own = [_hid(*x) for x in own if decided[_hid(*x)]["decision"] == KEEP]
    used_ext: list = []
    if len(kept_own) < lo:
        while True:
            prefix = []
            for x in ext[:extra]:
                if _hid(*x) not in decided:
                    break
                prefix.append(x)
            n_keep = len(kept_own) + sum(decided[_hid(*x)]["decision"] == KEEP for x in prefix)
            if n_keep >= want or len(prefix) >= min(extra, len(ext)):
                break
            todo = [x for x in ext[len(prefix):extra] if _hid(*x) not in decided]
            batch = todo[:max(HARD_BATCH, 2 * (want - n_keep))]
            log(f"[rb_teacher_grid] T-hard extension wave: {len(batch)} candidates ({n_keep} kept)")
            if not play(batch):
                spec["status"] = g.INVALID
                g._write_spec(out, spec)
                return 2
        n = len(kept_own)
        for x in prefix:
            used_ext.append(x)
            n += decided[_hid(*x)]["decision"] == KEEP
            if n >= want:
                break
    kept_ext = [x for x in used_ext if decided[_hid(*x)]["decision"] == KEEP]
    kept = kept_own + [_hid(*x) for x in kept_ext]

    def doc_of(regime: str, d: Any) -> dict:
        return {"id": _hid(regime, d), "regime": regime, "index": d.index, "seed": d.seed, "choice": d.choice,
                "rho": d.rho, **decided[_hid(regime, d)]}

    doc = {"format": FORMAT + "-hard", "pins": pins, "t_candidates": [doc_of(*x) for x in own],
           "extension_played": [doc_of(*x) for x in ext if _hid(*x) in decided],
           "extension_used": [_hid(*x) for x in used_ext], "kept": kept,
           "extension_entries": [rw.entry(rw.TRAIN_ATLAS, "ws_loaded", 12, r, d).to_dict()
                                 | {"fund_mechanism": rw.V3_FUND_MECHANISM, "partial_delivery": rw.V3_PARTIAL_DELIVERY}
                                 for r, d in kept_ext],
           "below_floor": len(kept) < floor}
    text = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()
    digest = hashlib.sha256(text).hexdigest()
    lock = out / HARD_LOCK
    if lock.exists():
        if json.loads(lock.read_text())["sha256"] != digest:
            raise ValueError(f"{lock} locks another T-hard selection; refusing to overwrite")
    else:
        (out / HARD_FILE).write_bytes(text)
        lock.write_text(json.dumps({"format": FORMAT + "-hard-lock", "sha256": digest, "dry_run": dry_run,
                                    "locked_at": datetime.now(timezone.utc).isoformat()}, indent=1) + "\n")
    spec["status"] = "complete"
    spec["result"] = {"t_hard_sha256": digest, "kept": len(kept), "kept_from_t": len(kept_own),
                      "extension_played": len(doc["extension_played"]), "below_floor": doc["below_floor"]}
    g._write_spec(out, spec)
    log(f"[rb_teacher_grid] T-hard {digest[:12]}: {len(kept)} kept ({len(kept_own)} from T, {len(kept_ext)} added)")
    return 3 if doc["below_floor"] else 0


def load_hard(out: Path) -> dict:
    """The locked T-hard selection (`hard/t_hard.json` under the run's out dir), checked against its lock."""
    p, lock = out / "hard" / HARD_FILE, out / "hard" / HARD_LOCK
    if not p.exists() or not lock.exists():
        raise ValueError(f"{p}: no locked T-hard selection (run --mode select-hard first)")
    if hashlib.sha256(p.read_bytes()).hexdigest() != json.loads(lock.read_text())["sha256"]:
        raise ValueError(f"{p} is not the locked T-hard selection")
    doc = json.loads(p.read_text())
    if doc["below_floor"]:
        raise ValueError(f"T-hard kept {len(doc['kept'])} worlds, below the floor: nothing to choose on")
    return doc


def hard_problems(out: Path) -> list[str]:
    """Recompute's re-check of T-hard: the lock, and every recorded decision judged again from `episodes.csv`
    (`prescreen.judge`, rule r10); the kept list = the decisions read in draw order."""
    from . import gate_cli as g
    from .prescreen import KEEP, judge

    try:
        doc = json.loads((out / "hard" / HARD_FILE).read_text())
        if hashlib.sha256((out / "hard" / HARD_FILE).read_bytes()).hexdigest() != \
                json.loads((out / "hard" / HARD_LOCK).read_text())["sha256"]:
            return ["t_hard.json is not the locked one"]
    except (OSError, ValueError, KeyError) as exc:
        return [f"T-hard: {exc}"]
    by: dict[str, list] = {}
    for r in g.read_rows(out / "hard" / "episodes.csv"):
        by.setdefault(r.world, []).append(r)
    bad = []
    for c in doc["t_candidates"] + doc["extension_played"]:
        again = judge(by.get(c["id"], []), c["regime"], HARD_RULE) if by.get(c["id"]) else None
        if again is None or again["decision"] != c["decision"]:
            bad.append(f"{c['id']}: recorded {c['decision']}, rows give {again and again['decision']}")
    want = [c["id"] for c in doc["t_candidates"] if c["decision"] == KEEP]
    played = {c["id"]: c for c in doc["extension_played"]}
    want += [i for i in doc["extension_used"] if played[i]["decision"] == KEEP]
    if want != doc["kept"]:
        bad.append("the kept list is not the decisions read in draw order")
    return bad


def _extension(out: Path) -> list[Any]:
    from dataclasses import replace

    from .registry import WorldEntry

    return [replace(WorldEntry.from_dict(d), fund_mechanism=d.get("fund_mechanism"),
                    partial_delivery=d.get("partial_delivery")) for d in load_hard(out)["extension_entries"]]


def t_worlds(size: int, n: int | None, subset: str = "all") -> list[Any]:
    """The T worlds of a size; `family:` and `list:` subsets filter here (`hard:` filters on R's rows, `kept_worlds`)."""
    from ..train import rb_worlds as rw

    es = [e for e in rw.train_list() if e.size == size]
    if subset.startswith("family:"):
        es = [e for e in es if e.family == subset.split(":", 1)[1]]
    elif subset.startswith("list:"):
        ids = set(json.loads(Path(subset.split(":", 1)[1]).read_text()))
        es = [e for e in es if e.id in ids]
    elif subset not in ("all", HARD_SUBSET) and not subset.startswith("hard:"):
        raise ValueError(f"unknown --t-subset {subset!r}")
    return es[:n] if n else es


def jobs_for(mode: str, out: Path, n: int | None, horizon: int, n42: int, subset: str = "all",
             refs_only: bool = False) -> list[dict]:
    if mode == "grid":
        es = t_worlds(12, n, subset) + (_extension(out) if subset == HARD_SUBSET else [])
        js = [_job(e, horizon, f"ref:{o}") for e in es for o in REFS]
        if refs_only:
            return js
        if subset.startswith("hard:"):
            keep = set(kept_worlds(_read_sorted(out / "grid" / "rows.jsonl"), subset))
            es = [e for e in es if e.id in keep]
        return js + [_job(e, horizon, combo_arm(*c)) for e in es for c in GRID]
    doc = json.loads((out / "grid" / "choice.json").read_text())
    ch = doc["chosen"]
    if ch is None:
        raise ValueError("the grid chose nothing")
    if mode == "swap":
        keep = set(doc["kept_worlds"])
        ext = _extension(out) if doc.get("subset") == HARD_SUBSET else []
        return [_job(e, horizon, "swap|" + "|".join(c), ch) for e in t_worlds(12, n) + ext if e.id in keep  # the grid's
                for c in CELLS]
    seen: dict[str, Any] = {}
    for e in t_worlds(42, None):
        seen.setdefault(e.family, e)
    es = list(seen.values())[:n42]
    _, rule, h, w = ch.split("|")
    return [_job(e, horizon, arm, ch) for e in es
            for arm in (ch, f"kbuy|{rule}|{h}|{w}", f"future|{rule}|{h}|{w}", "visible", "ref:makeable_split")]


def _run(js: Sequence[dict], workers: int, rows_path: Path) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from ..train import rb_imitation as ri

    done = {r["job_id"] for r in ri._read(rows_path)}
    todo = sorted((j for j in js if j["job_id"] not in done), key=lambda j: j["size"])
    if workers <= 1:
        for j in todo:
            ri._append_row(rows_path, play(j))
        return
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(play, j) for j in todo]
        for f in as_completed(futs):
            ri._append_row(rows_path, f.result())


def _read_sorted(path: Path) -> list[dict]:
    from ..train import rb_imitation as ri

    return sorted(ri._read(path), key=lambda r: r["job_id"])


def _derive(mode: str, out: Path) -> dict[str, Any]:
    rows = _read_sorted(out / mode / "rows.jsonl")
    if mode == "grid":
        sub = json.loads((out / "grid" / "spec.json").read_text())["t_subset"]
        return choice(rows, sub, load_hard(out)["kept"] if sub == HARD_SUBSET else None)
    if mode == "swap":
        return swap_read(rows, _read_sorted(out / "grid" / "rows.jsonl"))
    return timing_read(rows)


READ_NAME = {"grid": "choice.json", "swap": "swap.json", "timing": "timing.json"}


def _plan_problems(mode: str, out: Path) -> list[str]:
    """Recompute's re-check of a mode's run: its spec's pins (format, the grid, gamma, the references, the floor, the
    subset's list hash) against the code, the swap's K|R|R check, and its rows against the plan its pins rebuild
    (no missing, doubled or foreign job)."""
    from ..train import rb_imitation as ri

    spec = json.loads((out / mode / "spec.json").read_text())
    want = {"format": FORMAT, "grid": [list(c) for c in GRID], "gamma": GAMMA, "refs": list(REFS), "floor_se": FLOOR_SE}
    out_p = [f"spec {k} {spec.get(k)!r} is not the code's {v!r}" for k, v in want.items() if spec.get(k) != v]
    sub = spec["t_subset"]
    if sub.startswith("list:") and hashlib.sha256(Path(sub[5:]).read_bytes()).hexdigest() != spec["t_subset_list_sha256"]:
        out_p.append("the subset list is not the pinned one")
    js = jobs_for(mode, out, spec["worlds"], spec["horizon"], spec["worlds_42"], sub)
    raw = ri._read(out / mode / "rows.jsonl")
    ids = [r["job_id"] for r in raw]
    planned = {j["job_id"] for j in js}
    missing, foreign = planned - set(ids), set(ids) - planned
    doubled = len(ids) - len(set(ids))
    out_p += [f"{len(missing)} planned jobs without a row"] if missing else []
    out_p += [f"{len(foreign)} rows of no planned job"] if foreign else []
    out_p += [f"{doubled} doubled rows"] if doubled else []
    if mode == "swap" and not swap_read(_read_sorted(out / "swap" / "rows.jsonl"),
                                        _read_sorted(out / "grid" / "rows.jsonl"))["K|R|R_equals_R_makeable_split"]["holds"]:
        out_p.append("K|R|R differs from R's makeable_split rows")
    return out_p


def _exit(out: Path | None, mode: str, code: int, error: str = "") -> None:
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{mode}.exit.tmp"
    tmp.write_text(json.dumps({"format": FORMAT + "-exit", "exit_code": code, "error": error, "host": platform.node(),
                               "time": datetime.now(timezone.utc).isoformat()}) + "\n")
    tmp.replace(out / f"{mode}.exit")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("select-hard", "grid", "swap", "timing", "recompute"), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1, help="0 = every usable vCPU")
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", type=int, help="dry run: the first n 12-producer T worlds")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--worlds-42", type=int, default=2)
    ap.add_argument("--t-subset", default="all",
                    help="hard-r10 | all | family:<name> | list:<path> | hard:<rate> (pinned)")
    ap.add_argument("--hard-t", type=int, help="dry run (select-hard): the first n of T's ws_loaded 12 draws")
    ap.add_argument("--hard-limits", help="dry run (select-hard): min,want,max_extra,floor (default 12,16,192,8)")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    try:
        if a.mode == "recompute":
            code = 0
            if (out / "hard" / HARD_FILE).exists():
                hp = hard_problems(out)
                print(f"[rb_teacher_grid] select-hard: {'MATCH' if not hp else hp}")
                code = 2 if hp else 0
            for mode, name in READ_NAME.items():
                p = out / mode / name
                if p.exists():
                    problems = _plan_problems(mode, out)
                    if problems:
                        print(f"[rb_teacher_grid] {mode}: {problems}")
                        code = 2
                    old = json.loads(p.read_text())
                    new = _derive(mode, out) | ({"note_dry": old["note_dry"]} if "note_dry" in old else {})
                    same = json.dumps(new, sort_keys=True) == json.dumps(old, sort_keys=True)
                    print(f"[rb_teacher_grid] {mode}: {'MATCH' if same else 'MISMATCH'}")
                    code = code if same else 2
            print("MATCH" if code == 0 else "MISMATCH")
            _exit(out, a.mode, code)
            return code
        if not a.dry_run and (not a.source_commit or len(a.source_commit) != 40 or a.worlds or
                              a.horizon != HORIZON or platform.machine() not in ("x86_64", "AMD64") or
                              a.worlds_42 != 2):
            raise ValueError("a real run needs a 40-hex --source-commit, an x86 host and no filter")
        workers = a.workers or len(os.sched_getaffinity(0))
        if a.mode == "select-hard":
            if not a.dry_run and (a.hard_t or a.hard_limits):
                raise ValueError("a real T-hard selection takes no filter")
            lim = tuple(int(x) for x in a.hard_limits.split(",")) if a.hard_limits else \
                (HARD_MIN, HARD_WANT, HARD_MAX_EXTRA, HARD_FLOOR)
            code = select_hard(out / "hard", workers=workers, horizon=a.horizon, source_commit=a.source_commit,
                               dry_run=a.dry_run, n_t=a.hard_t, limits=lim)  # type: ignore[arg-type]
            _exit(out, a.mode, code)
            return code
        d = out / a.mode
        d.mkdir(parents=True, exist_ok=True)
        spec = {"format": FORMAT, "mode": a.mode, "dry_run": a.dry_run, "source_commit": a.source_commit,
                "horizon": a.horizon, "worlds": a.worlds, "worlds_42": a.worlds_42, "grid": [list(c) for c in GRID],
                "gamma": GAMMA, "refs": list(REFS), "floor_se": FLOOR_SE, "host_arch": platform.machine(),
                "t_subset": a.t_subset, "t_subset_list_sha256": (hashlib.sha256(Path(a.t_subset[5:]).read_bytes())
                                                                 .hexdigest() if a.t_subset.startswith("list:") else None)}
        sp = d / "spec.json"
        if sp.exists():
            old = json.loads(sp.read_text())
            if {k: v for k, v in old.items() if k != "workers"} != spec:
                raise ValueError(f"{d} holds a run with other pins; refusing to resume")
        else:
            sp.write_text(json.dumps(spec | {"workers": workers}, indent=1, sort_keys=True) + "\n")
        if a.mode == "grid" and a.t_subset.startswith("hard:"):  # R on every world first: it decides the subset
            _run(jobs_for(a.mode, out, a.worlds, a.horizon, a.worlds_42, a.t_subset, refs_only=True), workers,
                 d / "rows.jsonl")
        js = jobs_for(a.mode, out, a.worlds, a.horizon, a.worlds_42, a.t_subset)
        _run(js, workers, d / "rows.jsonl")
        rows = _read_sorted(d / "rows.jsonl")
        missing = sorted({j["job_id"] for j in js} - {r["job_id"] for r in rows})
        if missing:
            raise ValueError(f"{len(missing)} jobs have no row, e.g. {missing[0]}")
        doc = _derive(a.mode, out) | ({"note_dry": "dry run: not a choice"} if a.dry_run else {})
        (d / READ_NAME[a.mode]).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        if a.mode == "swap" and not doc["K|R|R_equals_R_makeable_split"]["holds"]:
            raise ValueError(f"K|R|R differs from R's makeable_split rows: {doc['K|R|R_equals_R_makeable_split']}")
        print(json.dumps({k: doc[k] for k in ("best", "chosen", "losing", "K|R|R_equals_R_makeable_split")
                          if k in doc}, default=str)[:2000])
        _exit(out, a.mode, 0)
        return 0
    except ValueError as exc:
        print(f"[rb_teacher_grid] refused: {exc}", file=sys.stderr)
        _exit(out, a.mode, 2, str(exc))
        return 2
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        _exit(out, a.mode, 1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
