"""rebuild-learned-stack tasks 5.6 / 5.8 (rebuild ruling 88, ce10bf17 and 3c208570): `s7`'s round and fit.

**The round** (`--mode round`): the arm `buf:peak` (`eval/buffer_check.arm_play`, `s6` with the floor and the 0.8
rule) on the fresh training draws of `rb_s7_worlds` (24 world-episodes a cell at 12, 8 at 42; `ws_heavy` and
`sparse_wide`, calm and shocked), through the gate's job runner under set v4's rule values. Every play is recorded
(events with `decision_intent`) and writes its training records (`records/<episode id>.pkl.gz`: the features with
`peak14`, the labels = what the arm played). A timing step prices the rest against the allowance (`--line`); above
it, exit 3.

**The fit** (`--mode fit`): `s6` widened to `s7` (`rb_s7.widen_s7`, the units at their start: equal to `s6` bit for
bit), the six unit parameters fitted on the round's records (`rb_s7.fit_units`), every other weight frozen; held
records = every eighth world in key order; `s7.pt` and `fit.json` (the units, the learned threshold -b / w, the held
loss per epoch, the representability on held records: the level against the label, the press where the arm pressed).

Ruling 88's order: the round and the fit launch only after EXP-0193 reads `target_clears` (or the director's
amendment). Fidelity is read inside `s7`'s development read by reuse (`eval/buffer_check.py --mode read`)."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..eval import buffer_check as B
from ..eval import gate_v4_labeller as LB
from . import rb_s7_worlds as W

DRIVER = "tokenomics.train.rb_s7_run"
ROUND_FORMAT = "rb-s7-round-v1"
FIT_FORMAT = "rb-s7-fit-v1"
ARM = "buf:peak"
HELD_EVERY = 8
TRAIN_SPLIT, TRAIN_STATUS = "training", "training"  # the review of 5.6: never a development or gate world
ROUTED_QUERY = Path(__file__).resolve().parents[1] / "eval" / "events" / "analyses" / "s7_routed_inputs.sql"  # named
LABEL_TOL = 1e-3  # the intent rounds its numbers to 4 decimals


def entry(d: W.Draw) -> Any:
    """The draw as a world the gate's job runner plays: set v4's generators and rule values, W 30."""
    from ..eval.registry import (RULE_FIELDS, V4_HEAVY_RULES, V4_HEAVY_WARMUP, WORLD_SPACE_GENERATOR, WorldEntry,
                                 slots_for)
    from ..eval.shock_profiles import SHOCKS_I

    if d.family == "ws_heavy":
        p = d.point
        params: dict = {"producers": d.size, "levers": p.levers.to_dict(), "shock_window": list(p.shock_window)}
        if d.regime == "shocked":
            params["shock_profile"] = SHOCKS_I
        gen = {"generator": WORLD_SPACE_GENERATOR, "params": params}
    else:
        params = {"fanout": 2, "producers": d.size, "regime": d.regime}
        params |= {"schedule_length": 7} if d.regime == "calm" else {"shock_profile": SHOCKS_I}
        gen = {"generator": "sparse_wide_family", "params": params}
    return WorldEntry(id=d.world_id, split=TRAIN_SPLIT, family=d.family, size=d.size, regime=d.regime,
                      world_seed=d.seed, episode_seeds=(d.episode,), generator=gen, status=TRAIN_STATUS,
                      warmup_cycles=V4_HEAVY_WARMUP,
                      **{f: V4_HEAVY_RULES.get(f) for f in RULE_FIELDS if f != "accept_slots"},  # type: ignore[arg-type]
                      accept_slots=slots_for(V4_HEAVY_RULES["accept_slots"], d.size))  # type: ignore[arg-type]


def others_reserved() -> set[int]:
    """Every reserved seed but the stream's own source (3c208570: the registration never excludes it from training)."""
    from .order_es_worlds import every_reserved_seeds

    return set().union(*(v for k, v in every_reserved_seeds().items() if k != W.SOURCE))


def draws(filters: Mapping[str, Any] | None = None) -> list[W.Draw]:
    """Every cell's kept draws; a real round needs each cell full (`COUNTS`), else it is refused."""
    f = filters or {}
    others = others_reserved()
    out = []
    for fam in f.get("families") or W.FAMILIES:
        for size in f.get("sizes") or W.SIZES:
            for regime in f.get("regimes") or W.REGIMES:
                k = W.kept(fam, int(size), regime, others)
                if len(k) != W.COUNTS[int(size)]:
                    raise ValueError(f"{fam} {size} {regime}: {len(k)} kept draws, {W.COUNTS[int(size)]} planned")
                out += k[: f.get("per_cell") or None]
    return out


def clash_table() -> dict[str, list[str]]:
    """The eligible draws another source holds, left out, per cell (named in `round.json`)."""
    others = others_reserved()
    return {f"{fam}|{z}|{r}": W.clashes(fam, z, r, others) for fam in W.FAMILIES for z in W.SIZES for r in W.REGIMES}


def round_plan(horizon: int, filters: Mapping[str, Any] | None = None) -> list[dict]:
    from ..eval import gate_cli as g
    from ..eval import gate_rebuilt as grb
    from ..eval.events.world import config_digest as world_digest
    from ..eval.gate import CANDIDATE
    from ..eval.roster import Roster, RosterMember
    from ..eval.routing_audit import config_digest

    one = Roster(name="s7-round", replicates=1, members=(
        RosterMember("entity_planner_buyahead_k5_rf5_ex", "makeable_split", "joint_stack", False),))
    jobs = []
    for d in draws(filters):
        e = entry(d)
        (j,) = [x for x in g.build_jobs([e], one, grb.SUBJECT) if x["subject"] == CANDIDATE]
        job = dict(j) | {"arm": ARM, "kind": "arm", "family": d.family, "twin": False, "records": True,
                         "config_digest": config_digest(e.config()), "world_digest": world_digest(e.config())}
        jobs.append(job | {"key": B.key_of(job)})
    return jobs


def run_round(out: Path, *, workers: int, type_: str, source_commit: str, models: str, head: str, dataset: str,
              line: float, dry_run: bool = False, horizon: int = 100, filters: Mapping[str, Any] | None = None,
              log: Callable[[str], None] = print, fit_s: float = 0.0) -> int:
    import shutil

    from ..eval.events import store
    from ..eval.gate_rebuilt import checkpoint_problems

    filters = dict(filters or {})
    if not dry_run and (filters or horizon != 100):
        raise ValueError("filters or another horizon need --dry-run")
    if not dry_run and (len(source_commit) != 40 or any(c not in "0123456789abcdef" for c in source_commit)):
        raise ValueError("a real round needs a full 40-hex --source-commit")
    pair = (str(models), str(head))
    bad = checkpoint_problems({"rebuilt_models": pair[0], "rebuilt_head": pair[1]},
                              {"rebuilt_models": LB._sha(Path(models)), "rebuilt_head": LB._sha(Path(head))})
    if bad:
        raise ValueError(f"the checkpoint pair is not s6's: {bad}")
    jobs = round_plan(horizon, filters)
    out.mkdir(parents=True, exist_ok=True)
    pins = {"format": ROUND_FORMAT, "driver": DRIVER, "dataset": dataset, "horizon": horizon, "dry_run": dry_run,
            "fit_s": fit_s,
            "filters": filters, "arm": ARM, "window": B.WINDOW, "peak": B.PEAK, "expand_at": B.EXPAND_AT,
            "atlas": W.ATLAS, "counts": {str(k): v for k, v in W.COUNTS.items()}, "line": line,
            "source_commit": source_commit, "jobs": [j["key"] for j in jobs]}
    plan_p = out / "plan.json"
    if plan_p.exists() and json.loads(plan_p.read_text())["pins"] != pins:
        raise ValueError(f"{out} holds a round with other pins; refusing to resume")
    if not plan_p.exists():
        B._write(plan_p, {"pins": pins, "host": {"machine": platform.machine(), "node": platform.node()}})
    con = store.connect(memory="2GB")
    done = LB._rows(out)
    LB._close(out, con, [r["es_episode_id"] for r in done], log)
    B.convert_driver(out, con)
    staged = out / "events" / LB.STAGING
    if staged.is_dir():
        shutil.rmtree(staged)
    tj = B.read_timing_jobs(jobs)
    tkeys = [j["key"] for j in tj]
    t_todo = [j for j in tj if j["key"] not in {r["key"] for r in done}]
    timing_p = out / "timing_close.json"
    if t_todo:
        log(f"[s7] round timing: {len(t_todo)} plays")
        failed, close_s, closed = B._play_all(out, t_todo, dataset, workers, horizon, pair, con, log)
        B._write(timing_p, {"close_s": round(close_s, 4), "episodes": closed})
        if failed:
            return 2
    done = LB._rows(out)
    sizes_p = out / "sizes.json"
    if not sizes_p.exists():
        per: dict[tuple[int, str, str], list[float]] = defaultdict(list)
        for r in done:
            if r["key"] in tkeys:
                per[B._read_key(r)].append(float(r["seconds"]))
        secs = {k: statistics.fmean(v) for k, v in per.items()}
        tc = json.loads(timing_p.read_text()) if timing_p.exists() else {}
        close = tc["close_s"] / tc["episodes"] if tc.get("episodes") else None
        sp = B.read_price(jobs, secs, type_, sum(float(r["seconds"]) for r in done if r["key"] in tkeys), tkeys,
                          close or 0.0)
        if fit_s:  # the fit runs on the same worker after the round and its recompute: priced into the stop
            wall = sp["wall_s"] + fit_s * B.MARGIN
            est = wall * sp["workers"] / 3600
            sp |= {"fit_s": fit_s, "wall_s": round(wall, 1), "estimate_vcpu_h": round(est, 3),
                   "stop_vcpu_h": round(B.STOP_FACTOR * est, 3)}
        sp |= {"line": line, "run": sp["estimate_vcpu_h"] <= line and not sp["missing"]}
        if close is None and not dry_run:
            sp["run"], sp["missing"] = False, sorted(set(sp["missing"]) | {"close_s"})
        if dry_run:
            sp["run"] = True
        B._write(sizes_p, sp | {"seconds": {"|".join(map(str, k)): round(v, 3) for k, v in secs.items()}})
    sp = json.loads(sizes_p.read_text())
    if not sp["run"]:
        log(f"[s7] no round: estimate {sp['estimate_vcpu_h']} over {line} ({sp.get('missing', [])[:3]})")
        return 3
    log(f"[s7] round estimate {sp['estimate_vcpu_h']} vCPU-h, stop {sp['stop_vcpu_h']}")
    rest = [j for j in jobs if j["key"] not in {r["key"] for r in LB._rows(out)}]
    B._play_all(out, rest, dataset, workers, horizon, pair, con, log)
    return finalise_round(out, dataset, source_commit, con, log)


def round_problems(out: Path, con: Any) -> list[str]:
    from ..eval import gate_events as ge

    pins = json.loads((out / "plan.json").read_text())["pins"]
    rows = LB._rows(out)
    bad = ge.verify(out, con)
    have = ge.episode_ids(out, con)
    want = {int(r["es_episode_id"]) for r in rows}
    bad += [f"row without an episode: {e}" for e in sorted(want - have)[:20]]
    bad += [f"episode without a row: {e}" for e in sorted(have - want)[:20]]
    bad += [f"unplayed: {k}" for k in sorted(set(pins["jobs"]) - {r["key"] for r in rows})[:20]]
    ok = {r["key"] for r in rows}
    bad += [f"contract failure: {f['key']} {f.get('check')}" for f in B._lines(out / B.FAILURES) if f["key"] not in ok]
    bad += B.unit_problems(out, con, rows)
    for r in rows:
        p = out / "records" / f"{r['es_episode_id']}.pkl.gz"
        if not p.is_file() or not r.get("records"):
            bad.append(f"no records: {r['key']}")
        if not r.get("intent_rows"):
            bad.append(f"no decision_intent rows: {r['key']}")
    if not bad:
        bad += record_problems(out, con, rows)
    return bad


def record_problems(out: Path, con: Any, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """The review of 5.6: every training record against the event record of what was played, per producer-cycle:
    the level label x m equals `decision_intent`'s target per input, the toggle label its `fired` (with `pressed`),
    and `peak14` the largest routed need of the 14 cycles before, re-derived from `bid_routed`
    (`s7_routed_inputs.sql`). A miss makes the round invalid."""
    from ..train import m6_event_slice as es
    from . import rb_dagger as dg

    ds = out / "events" / es.DATASET_DIR
    intent = {(int(e), int(c), str(a)): json.loads(t) for e, c, a, t in con.execute(
        f"SELECT episode_id, cycle, agent, intent FROM read_parquet('{ds}/decision_intent/*.parquet')").fetchall()}
    need: dict[tuple[int, str], dict[int, dict[int, int]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    from ..eval.events import store

    store.attach_views(con, ds)
    for e, prod, c, inputs in con.execute(ROUTED_QUERY.read_text()).fetchall():
        for i, u in (json.loads(inputs) if inputs else []):  # [[input, units], ...]
            need[(int(e), str(prod))][int(c)][int(i)] += int(u)
    bad = []
    for r in rows:
        eid = int(r["es_episode_id"])
        for f, y in dg.load_records(out / "records" / f"{eid}.pkl.gz")["producer"]:
            pid, c = str(y["pid"]), int(y["cycle"])
            where = f"{r['key']} {pid} c{c}"
            it = intent.get((eid, c, pid))
            if it is None:
                bad.append(f"{where}: no decision_intent row")
                continue
            m = max(1.0, float(round(np.expm1(float(np.asarray(f["global"], np.float64)[0, 9])))))
            hist = need.get((eid, pid), {})
            for j, gp in enumerate(f["inputs"]):
                g = str(int(gp))
                if abs(float(y["level"][j]) * m - float(it["target"][g])) > LABEL_TOL * max(1.0, abs(it["target"][g])):
                    bad.append(f"{where}: input {g} label {float(y['level'][j]) * m:.4f}, intent {it['target'][g]}")
                peak = max((hist.get(t, {}).get(int(gp), 0) for t in range(max(1, c - B.WINDOW), c)), default=0)
                if float(f["peak14"][j]) != float(peak):
                    bad.append(f"{where}: input {g} peak14 {float(f['peak14'][j])}, bid_routed {peak}")
            if [bool(x) for x in np.asarray(y["toggles"]) > 0.5] != list(it["fired"]) or \
                    bool(y.get("pressed")) != bool(it.get("pressed")):
                bad.append(f"{where}: toggles {list(y['toggles'])} / pressed {y.get('pressed')}, intent "
                           f"{it['fired']} / {it.get('pressed')}")
            if len(bad) > 50:
                return bad
    return bad


def finalise_round(out: Path, dataset: str, source_commit: str, con: Any, log: Callable[[str], None] = print) -> int:
    B.finish_events(out, con, source_commit, dataset)
    bad = round_problems(out, con)
    rows = LB._rows(out)
    hashes = {r["es_episode_id"]: LB._sha(out / "records" / f"{r['es_episode_id']}.pkl.gz") for r in rows
              if (out / "records" / f"{r['es_episode_id']}.pkl.gz").is_file()}
    doc = {"format": ROUND_FORMAT, "status": "valid" if not bad else "invalid", "problems": bad[:50],
           "plays": len(rows), "records": sum(int(r.get("records") or 0) for r in rows), "clashes": clash_table(),
           "records_sha256": hashes, "time": datetime.now(timezone.utc).isoformat()}
    B._write(out / "round.json", doc)
    log(f"[s7] round {doc['status']}: {doc['plays']} plays, {doc['records']} records")
    return 0 if not bad else 2


def recompute_round(out: Path) -> list[str]:
    from ..eval import gate_events as ge
    from ..eval.events import store

    con = store.connect(memory="2GB")
    problems = round_problems(out, con)
    old = json.loads((out / "round.json").read_text())
    rows = LB._rows(out)
    for r in rows:
        p = out / "records" / f"{r['es_episode_id']}.pkl.gz"
        if p.is_file() and old["records_sha256"].get(r["es_episode_id"]) != LB._sha(p):
            problems.append(f"records differ: {r['key']}")
    picks = {f"arm@{z}": next((r for r in rows if int(r["size"]) == z), None) for z in sorted({int(r["size"])
                                                                                              for r in rows})}
    for name, r in picks.items():
        if r is not None and not problems:
            problems += [f"replay {name}: {p}" for p in ge.replay_problems(out, con, int(r["es_episode_id"]))]
    return problems


# --- the fit ---


def load_round(round_dir: Path) -> tuple[dict[str, list], dict[str, list], dict[str, Any]]:
    """The round's producer records: train and held (every `HELD_EVERY`-th world in key order held)."""
    from . import rb_dagger as dg

    rows = sorted(LB._rows(round_dir), key=lambda r: r["key"])
    train: dict[str, list] = {"producer": [], "orderer": []}
    held: dict[str, list] = {"producer": [], "orderer": []}
    worlds = sorted({r["world"] for r in rows})
    held_w = set(worlds[::HELD_EVERY])
    for r in rows:
        rec = dg.load_records(round_dir / "records" / f"{r['es_episode_id']}.pkl.gz")["producer"]
        (held if r["world"] in held_w else train)["producer"].extend(rec)
    return train, held, {"worlds": len(worlds), "held_worlds": sorted(held_w),
                         "train": len(train["producer"]), "held": len(held["producer"])}


def representability(net: Any, recs: Sequence) -> dict[str, Any]:
    """On records: the level output against the label (max relative error on masked rows) and, where the arm pressed,
    the share of decisions the press fires at p > 0.5."""
    import torch

    from . import rb_dagger_level as L
    from . import rb_s7 as S

    if not recs:
        return {"decisions": 0}
    fs = [f for f, _ in recs]  # records hold the view without its copies (the heads append them)
    with torch.no_grad():
        g, r, _p, _m = S.heads_batch(net, fs)
        y = net.level_over_m(r).numpy()
    lab = np.concatenate([yy["level"] for _, yy in recs])
    mask = np.concatenate([yy["mask"] for _, yy in recs]) > 0
    rel = np.abs(y[mask] - lab[mask]) / np.maximum(np.abs(lab[mask]), 1e-6)
    pressed = np.array([bool(yy.get("pressed")) for _, yy in recs])
    p = torch.sigmoid(g[:, S.EXPANSION]).numpy()
    return {"decisions": len(recs), "level_rel_err_median": float(np.median(rel)) if rel.size else None,
            "level_rel_err_p99": float(np.quantile(rel, 0.99)) if rel.size else None,
            "pressed": int(pressed.sum()), "press_fired_share": float((p[pressed] > 0.5).mean()) if pressed.any()
            else None}


def run_fit(round_dir: Path, out: Path, *, models: str, steps: int, lr: float, log: Callable[[str], None] = print
            ) -> int:
    from . import rb_dagger_42d as R42
    from . import rb_s7 as S

    rd = json.loads((round_dir / "round.json").read_text())
    if rd["status"] != "valid":
        raise ValueError("the round is not valid")
    train, held, counts = load_round(round_dir)
    with R42.routed_need_heads():
        sp, so = R42.load_level(str(models))
    net = S.widen_s7(sp)
    net.eval()
    so.eval()
    rep0 = representability(net, held["producer"])
    res = S.fit_units(net, so, train, held, steps=steps, lr=lr)
    rep1 = representability(net, held["producer"])
    out.mkdir(parents=True, exist_ok=True)
    sha = S.save_s7(out / "s7.pt", net, so)
    doc = {"format": FIT_FORMAT, "round": {"dir": str(round_dir), "round_json_sha256": LB._sha(round_dir / "round.json")},
           "base_sha256": LB._sha(Path(models)), "counts": counts, "steps": steps, "lr": lr, "fit": res,
           "representability": {"start": rep0, "fitted": rep1}, "s7_sha256": sha,
           "time": datetime.now(timezone.utc).isoformat()}
    B._write(out / "fit.json", doc)
    log(f"[s7] fit: units {res['units']}, held {res['start_held']:.4g} -> {res['best_held']:.4g}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=DRIVER, allow_abbrev=False)
    ap.add_argument("--mode", choices=("round", "recompute", "fit"), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--round-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx33", choices=sorted(B.VCPU))
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dataset", default="rb-s7-round")
    ap.add_argument("--rebuilt-models")
    ap.add_argument("--rebuilt-head")
    ap.add_argument("--line", type=float, default=0.0, help="round: the allowance in vCPU-h (no run above it)")
    ap.add_argument("--fit-s", type=float, default=0.0, help="round: the fit's priced seconds on the same worker")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--families")
    ap.add_argument("--sizes")
    ap.add_argument("--regimes")
    ap.add_argument("--per-cell", type=int)
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    filters: dict[str, Any] = {}
    for k in ("families", "regimes"):
        if getattr(args, k):
            filters[k] = getattr(args, k).split(",")
    if args.sizes:
        filters["sizes"] = [int(x) for x in args.sizes.split(",")]
    if args.per_cell:
        filters["per_cell"] = args.per_cell
    (out / f"{args.mode}.exit").unlink(missing_ok=True)
    try:
        if args.mode == "recompute":
            problems = recompute_round(out)
            print("[s7] recompute " + ("MATCH" if not problems else f"MISMATCH {problems[:5]}"))
            code = 0 if not problems else 2
        elif args.mode == "fit":
            code = run_fit(Path(args.round_dir), out, models=args.rebuilt_models, steps=args.steps, lr=args.lr)
        else:
            if not args.rebuilt_models or not args.rebuilt_head:
                raise ValueError("a round needs --rebuilt-models and --rebuilt-head")
            code = run_round(out, workers=args.workers, type_=args.type, source_commit=args.source_commit,
                             models=args.rebuilt_models, head=args.rebuilt_head, dataset=args.dataset,
                             line=args.line, dry_run=args.dry_run, horizon=args.horizon, filters=filters,
                             fit_s=args.fit_s)
    except ValueError as exc:
        print(f"[s7] refused: {exc}", file=sys.stderr)
        B._exit_marker(out, args.mode, 2, str(exc))
        return 2
    except Exception as exc:  # noqa: BLE001 - the marker names the error, then it re-raises
        B._exit_marker(out, args.mode, 1, repr(exc))
        raise
    B._exit_marker(out, args.mode, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
