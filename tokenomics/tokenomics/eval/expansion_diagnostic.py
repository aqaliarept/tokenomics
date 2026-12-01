"""The inventory-expansion ablation, measured (add-gate-v3, the director's hold on 7.1 after EXP-0151; the local
ablation in experiments/EXP-0151-gate-v3-screen/director/ablation.md, which this driver measures at scale).

Question: how much does the hand-written planner `k5_rf5` gain when it expands its inventory limit every cycle, on the
gate's worlds, and at what price in stock and side effects? Arms, each with both selection routers (`makeable_split`
R 1, `makeable_weighted_whole` R as the draft roster plays it):
- `k5_rf5` as it is;
- `diag_k5_exp`: `k5_rf5` with the inventory-expansion toggle forced on every cycle (raw = +B on the third gate; the
  env's decode still refuses it while an expansion runs or when the producer has none).

`diag_k5_exp` is a **diagnostic producer registered outside the roster** (`DIAGNOSTIC_PRODUCERS`, added to
`baselines.EXTRA_PRODUCING` only inside this driver's processes, as `routing_diagnostics.DIAGNOSTIC_ROUTERS` is kept
outside `ORDERING_BASELINES`): never in `PRODUCING_BASELINES`, a roster or a gate file.

Worlds: every development gate world of the v3 draft (EXP-0150's) at 12 and 42 producers, and 4 guard worlds per size
(the first 2 calm and 2 shocked by id); the first 2 episodes of each; `spend_cutoff` + `by_part`, TTL 2, horizon 100.
Rows are the gate's (`gate_cli.run_job`): units, ordered / fulfilled units, orders placed / in full, deaths,
r_start / r_end (run-down), per-consumer fill (starvation), held units per cycle, investment rejection rate.
`summary.json` per size, family, regime and router: both arms' means and the paired per-world difference of units
(3 SE); per world both arms' means per router, and on gate worlds the keep band of the pre-screen (`prescreen.FLOOR` /
`LINES`) judged with each arm (best fill of its two routers, both alive); the run-down and starvation lines X / Y it
counts against are named (`lines`). A diagnostic, not a reading (add-gate-v3 16.1, R10 ruling 2). Resumable on the same `--out-dir` (`episodes.csv`, `spec.json` pins); `run.exit`.

Usage (from tokenomics/): python -m tokenomics.eval.expansion_diagnostic --workers N --source-commit C --out-dir D
Dry run: --dry-run --horizon 12 --max-worlds 1 --episodes 1 --replicates 1
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import traceback
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

DRIVER = "tokenomics.eval.expansion_diagnostic"
FORMAT = "expansion-diagnostic-v1"
K5 = "entity_planner_buyahead_k5_rf5"
FORCED = "diag_k5_exp"
ROUTERS = ("makeable_split", "makeable_weighted_whole")
REGISTRY = Path(__file__).resolve().parents[3] / "experiments" / "EXP-0150-gate-v3-widening" / "artifacts" / \
    "worlds_v3_draft.json"
REGISTRY_SHA256 = "88a08df0a9503c29dbe85c3c0ce7f8361601f4fafcc267af5895a28ab98868fc"
ROSTER = Path(__file__).resolve().parents[3] / "openspec" / "changes" / "add-gate-v3" / "drafts" / "roster_v3_draft.json"
EPISODES = 2
GUARDS_PER_SIZE = {"calm": 2, "shocked": 2}
HORIZON = 100


def forced_expansion(base: Any) -> Any:
    """`base` with the inventory-expansion toggle (the third of the three gates) forced to +B every cycle."""
    from ..env.spaces import ACTION_LOGIT_BOUND

    def policy(env: Any, agent: str) -> np.ndarray:
        a = np.array(base(env, agent), dtype=np.float32, copy=True)
        a[env.spec_.num_inputs + 2] = ACTION_LOGIT_BOUND
        return a

    return policy


def register() -> None:
    """Add the diagnostic producer to `EXTRA_PRODUCING` in this process only (idempotent)."""
    from . import baselines as bl

    if FORCED not in bl.EXTRA_PRODUCING:
        bl.EXTRA_PRODUCING[FORCED] = forced_expansion(bl.producing_policy(K5))


DIAGNOSTIC_PRODUCERS = (FORCED,)


def run_job(job: dict) -> dict[str, str]:
    """`gate_cli.run_job` with the diagnostic producer registered in the worker."""
    from . import gate_cli as g

    register()
    return g.run_job(job)


def worlds(registry: Any, max_worlds: int | None = None) -> list[Any]:
    from .registry import DEVELOPMENT

    gate = sorted(registry.gate_worlds(DEVELOPMENT), key=lambda e: (e.size, e.id))
    guards = []
    for size in sorted({e.size for e in registry.guard_worlds(DEVELOPMENT)}):
        for regime, n in GUARDS_PER_SIZE.items():
            guards += sorted((e for e in registry.guard_worlds(DEVELOPMENT) if e.size == size and e.regime == regime),
                             key=lambda e: e.id)[:n]
    out = gate + guards
    if max_worlds:
        by: dict[tuple[int, str], int] = {}
        keep = []
        for e in out:
            k = (e.size, e.status)
            if by.get(k, 0) < max_worlds:
                keep.append(e)
                by[k] = by.get(k, 0) + 1
        out = keep
    return out


def roster(replicates: int | None = None) -> Any:
    from .roster import Roster, RosterMember, contract_for, is_stochastic, load_roster

    draft = load_roster(ROSTER)
    members = tuple(RosterMember(p, o, contract_for(K5, o), is_stochastic(K5, o)) for p in (K5, FORCED) for o in ROUTERS)
    return Roster(name="expansion-diagnostic", replicates=replicates or draft.replicates, members=members)


def _f(x: Any) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def summary(rows: Sequence[Any]) -> dict[str, Any]:
    """Per (size, family, regime, router): each arm's means (units, fill, full-order share, deaths, run-down and
    starvation shares, held units per cycle, investment rejection rate) and the paired per-world difference of units,
    forced - as is, with its SE over worlds. Reported only."""
    from ..train.order_es_validate import row_flags
    from .gate import row_to_dict

    cells: dict[tuple, dict[str, dict[str, list[float]]]] = {}
    units: dict[tuple, dict[str, dict[str, list[float]]]] = {}
    for r in rows:
        prod, router = r.subject.split("/")
        reg = registry_entry(r.world)
        key = (r.size, reg.family, r.regime, router)
        d = row_to_dict(r)
        dead, rundown, starved = row_flags(d)
        placed = _f(d.get("orders_placed")) or 0.0
        vals = {"units": float(r.units),
                "fill": (r.fulfilled_units or 0.0) / r.ordered_units if r.ordered_units else 0.0,
                "full_order_share": (_f(d.get("orders_full")) or 0.0) / placed if placed else 0.0,
                "deaths": float(dead), "rundown_share": float(rundown), "starvation_share": float(starved),
                "held_units_per_cycle": _f(d.get("holding_units_per_cycle")) or 0.0,
                "investment_rejection_rate": _f(d.get("investment_rejection_rate")) or 0.0}
        arm = "forced" if prod == FORCED else "as_is"
        for k, v in vals.items():
            cells.setdefault(key, {}).setdefault(arm, {}).setdefault(k, []).append(v)
        units.setdefault(key, {}).setdefault(arm, {}).setdefault(r.world, []).append(float(r.units))
    out: dict[str, Any] = {}
    for key in sorted(cells):
        arms = {arm: {k: fmean(v) for k, v in m.items()} | {"rows": len(m["units"])} for arm, m in cells[key].items()}
        u = units[key]
        diffs = [fmean(u["forced"][w]) - fmean(u["as_is"][w]) for w in sorted(set(u.get("forced", {})) &
                                                                              set(u.get("as_is", {})))]
        se = (float(np.std(diffs, ddof=1)) / math.sqrt(len(diffs))) if len(diffs) > 1 else None
        out["/".join(map(str, key))] = arms | {"units_diff": {"mean": fmean(diffs) if diffs else None, "se": se,
                                                              "worlds": len(diffs)}}
    return {"format": FORMAT, "note": "a diagnostic, not a reading", "cells": out, "worlds": per_world(rows),
            "lines": lines()}


def lines() -> dict[str, Any]:
    """The lines the summary counts against, named: run-down X and starvation Y (`order_es_worlds`, the packaged v2
    side-effect parameters, as `order_es_validate.row_flags` reads them) and the pre-screen's keep band."""
    from ..train import order_es_worlds as ow
    from .prescreen import FLOOR, LINES

    return {"run_down_x": ow.X_RUNDOWN, "starvation_y": ow.Y_STARVATION,
            "side_effect_params": ow.SIDE_EFFECT_PARAMS.name,
            "keep_band": {"fill_floor": FLOOR, "line": dict(LINES)}}


def per_world(rows: Sequence[Any]) -> dict[str, Any]:
    """Per world: each arm x router's means (units, fill, full-order share, deaths, run-down share, held units per
    cycle); the leading arm x router by units; on gate worlds the keep band judged with each arm (best fill of its two
    routers: `inside` [0.50, line), `above`, `below`, or `death` when a router of that arm died in any episode)."""
    from ..train.order_es_validate import row_flags
    from .gate import row_to_dict
    from .prescreen import FLOOR, LINES

    acc: dict[str, dict[str, dict[str, list[float]]]] = {}
    for r in rows:
        d = row_to_dict(r)
        dead, rundown, _ = row_flags(d)
        placed = _f(d.get("orders_placed")) or 0.0
        vals = {"units": float(r.units),
                "fill": (r.fulfilled_units or 0.0) / r.ordered_units if r.ordered_units else 0.0,
                "full_order_share": (_f(d.get("orders_full")) or 0.0) / placed if placed else 0.0,
                "deaths": float(dead), "rundown_share": float(rundown),
                "held_units_per_cycle": _f(d.get("holding_units_per_cycle")) or 0.0}
        for k, v in vals.items():
            acc.setdefault(r.world, {}).setdefault(r.subject, {}).setdefault(k, []).append(v)
    out: dict[str, Any] = {}
    for w in sorted(acc):
        e = registry_entry(w)
        means = {m: {k: fmean(v) for k, v in d.items()} for m, d in sorted(acc[w].items())}
        doc: dict[str, Any] = {"size": e.size, "family": e.family, "regime": e.regime, "status": e.status,
                               "members": means, "leading": max(means, key=lambda m: (means[m]["units"], m))}
        if e.status == "gate":
            band = {}
            for arm, prod in (("as_is", K5), ("forced", FORCED)):
                ms = [means[f"{prod}/{o}"] for o in ROUTERS if f"{prod}/{o}" in means]
                if not ms:
                    continue
                best = max(m["fill"] for m in ms)
                band[arm] = {"best_fill": best, "band": "death" if any(m["deaths"] > 0 for m in ms) else
                             "below" if best < FLOOR else "above" if best >= LINES[e.regime] else "inside"}
            doc["keep_band"] = band
        out[w] = doc
    return out


_REG: dict[str, Any] = {}


def registry_entry(world: str) -> Any:
    return _REG[world]


def run(out: Path, *, workers: int, horizon: int, source_commit: str | None, dry_run: bool,
        max_worlds: int | None, episodes: int, replicates: int | None, log: Any = print) -> int:
    import hashlib

    from . import gate_cli as g
    from .contract import ensure_failures_file, read_failures
    from .provenance import source_fingerprint
    from .registry import load_registry

    raw = REGISTRY.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REGISTRY_SHA256:
        raise ValueError(f"{REGISTRY}: not the v3 draft {REGISTRY_SHA256[:12]}")
    if not dry_run and (horizon != HORIZON or max_worlds or episodes != EPISODES or replicates):
        raise ValueError("a real run plays every world, 2 episodes, the roster's replicates, horizon 100; filters "
                         "need --dry-run")
    if not dry_run and (not source_commit or len(source_commit) != 40):
        raise ValueError("a real run needs a 40-hex --source-commit")
    if not dry_run and platform.machine() not in ("x86_64", "AMD64"):
        raise ValueError(f"a real run needs an x86 host, got {platform.machine()}")
    register()  # the parent builds the roster and the jobs: it must know the diagnostic producer too
    reg = load_registry(REGISTRY)
    ws = worlds(reg, max_worlds)
    _REG.update({e.id: e for e in ws})
    ros = roster(replicates)
    js = [j for j in g.build_jobs(ws, ros, None) if j["episode"] in reg.entry(j["world"]).episode_seeds[:episodes]]
    source = source_fingerprint(source_commit or None)
    pins = json.loads(json.dumps({
        "driver": DRIVER, "format": FORMAT, "horizon": horizon, "dry_run": dry_run, "registry_sha256": REGISTRY_SHA256,
        "worlds": [e.id for e in ws], "episodes": episodes, "replicates": ros.replicates, "routers": list(ROUTERS),
        "arms": [K5, FORCED], "source": {"tree_sha256": source["tree_sha256"], "commit": source["commit"]}}))
    out.mkdir(parents=True, exist_ok=True)
    spec_path = out / "spec.json"
    old = json.loads(spec_path.read_text()) if spec_path.exists() else None
    if old is not None and old.get("pins") != pins:
        raise ValueError(f"{out} holds a run with other pins; refusing to resume")
    spec = g._open_spec(out, old, workers, {"experiment": out.name, "driver": DRIVER, "mode": "run",
                                            "kind": "dry-run" if dry_run else "diagnostic", "pins": pins})
    g._write_spec(out, spec)
    ensure_failures_file(out)
    episodes_csv = out / "episodes.csv"
    done = g.read_rows(episodes_csv) if episodes_csv.exists() and episodes_csv.stat().st_size else []
    keys = {g.job_key(j["world"], j["episode"], j["subject"], j["replicate"]) for j in js}
    log(f"[expansion_diagnostic] {len(ws)} worlds, {len(js)} jobs, {len(done)} done")
    g._execute(out, spec, done, js, keys, workers, (horizon, None, None), run_job, log)
    if read_failures(out):
        spec["status"] = g.INVALID
        g._write_spec(out, spec)
        return 2
    rows = g.read_rows(episodes_csv)
    doc = summary(rows)
    (out / "summary.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    spec["status"] = "complete"
    g._write_spec(out, spec)
    return 0


def _exit(out: Path | None, code: int, error: str = "") -> None:
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "run.exit.tmp"
    tmp.write_text(json.dumps({"format": "expansion-diagnostic-exit-v1", "exit_code": code, "error": error,
                               "host": platform.node(), "time": datetime.now(timezone.utc).isoformat()}) + "\n")
    tmp.replace(out / "run.exit")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--max-worlds", type=int, help="dry run: per size and status")
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("--replicates", type=int, help="dry run: the stochastic router's replicates")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    try:
        code = run(out, workers=a.workers, horizon=a.horizon, source_commit=a.source_commit, dry_run=a.dry_run,
                   max_worlds=a.max_worlds, episodes=a.episodes, replicates=a.replicates)
    except ValueError as exc:
        print(f"[expansion_diagnostic] refused: {exc}", file=sys.stderr)
        _exit(out, 2, str(exc))
        return 2
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        _exit(out, 1, traceback.format_exc()[-2000:])
        raise
    _exit(out, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
