"""The accept-head check (rebuild-learned-stack ruling 38; the director's implicit-limits audit C1).

EXP-0158 attempt 5's students read `not_faithful` at 12 producers, and with the default accept turn they are level with
their teacher: the gap is the learned accept head, whose own input normaliser (`TurnHeads.norm`) was never fitted (the
identity, clip 5; 55% of V's bid rows clipped). This check refits the turn heads only, on attempt 5's records, with each
stack's trunk frozen at its played epoch, in two arms from the same initialisation and seed:
- **A, as run:** the turn heads' normaliser left at the identity (attempt 5's fit). It must reproduce attempt 5's
  accept curve (its held-out accept loss at its chosen epoch within `A_TOLERANCE` of attempt 5's at the played epoch);
  that validates the harness. Separately the played checkpoint evaluated here must give attempt 5's recorded held-out
  losses at the played epoch exactly.
- **B, every normaliser fitted** (C1's fix, `rb_imitation.fit_store` since 9ec7c4f7).
The line, stated before the run (`LINE`): B's held-out accept loss at its chosen epoch (the same played-epoch rule) is
below 0.69 for the split stack, and at most 0.8 x A's for both stacks. When it holds, B plays V at 12, both replicates,
with its default-accept twin arm (`_def`), whose rows must equal attempt 5's (the trunks are frozen), and the stage-1
reading reads `faithful` by its unchanged rule (`rb_imitation.reading`); the output directory has `rb_imitation`'s
layout, so its pinned 42 mode (`--mode size42` / `monitor42`) runs on it unchanged. When it does not hold, nothing is
played and the curves are reported: held-out accept loss by V's families, and training accept loss on T-hard against
the rest of T.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import rb_imitation as ri

DRIVER = "tokenomics.train.rb_accept_check"
FORMAT = "rb-accept-check-v1"
ARMS = ("A", "B")  # A: as run (the turn heads' normaliser at the identity); B: every normaliser fitted
LINE = {"split_below": 0.69, "relative_at_most": 0.80}  # ruling 38, stated before the run
A_TOLERANCE = 0.10  # A's chosen held-out accept loss within 10% of attempt 5's at its played epoch
EXACT_TOL = 1e-6  # the played checkpoint's held-out losses against attempt 5's fit.json, relative
TURN_HEADS = ("accept", "priority")  # the losses the turn heads train on and the played-epoch rule reads
STOP_FACTOR = 1.5
SETUP_S = 145
EVAL_FRACTION = 1.0 / 3  # an evaluation step's price against a training step's (no backward), for the size rule
REPO = Path(__file__).resolve().parents[3]
ATTEMPT5 = "experiments/EXP-0158-rb-imitation/artifacts/attempt-5/run/imit"
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_accept_check_v1.json"
PREREG_SHA256 = "1ac7c559538014263b7303e3dec72482a0dc778d1deef959e7312809843800f7"  # rb_prereg_accept_check_v1.json (ruling 38)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write(path: Path, doc: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


# --- inputs: attempt 5's run, checked by hash ---


def attempt5_jobs(src: Path, valid: Sequence[Any]) -> dict[str, list[dict]]:
    """Attempt 5's record and held-out jobs, rebuilt from its pins (`sizes.json`), in its job order."""
    sz = json.loads((src / "sizes.json").read_text())
    js = ri.jobs(ri.train_list(), valid, ri.HORIZON, train_per_size={42: int(sz["train_worlds_42"])},
                 monitor_reps_42=sz["monitor_reps_42"])
    held = [j for j in js["monitor"] if j["arm"] == "teacher" and j["size"] == ri.HELDOUT_SIZE
            and j["replicate"] == ri.HELDOUT_REPLICATE]
    return {"record": js["record"], "held": held, "monitor": js["monitor"]}


def records_digest(paths: Sequence[Path]) -> str:
    """`rb_imitation.run`'s samples digest (record and index bytes, in job order)."""
    return hashlib.sha256("".join(hashlib.sha256(p.read_bytes() + p.with_suffix(".dec").read_bytes()).hexdigest()
                                  for p in paths).encode()).hexdigest()


def input_problems(src: Path, valid: Sequence[Any], stacks: Sequence[str] = tuple(ri.STACKS)) -> list[str]:
    """Attempt 5's checkpoints against its fit.json, its records against its run.json's samples digest."""
    out = []
    fit = json.loads((src / "fit.json").read_text())
    rj = json.loads((src / "run.json").read_text())
    js = attempt5_jobs(src, valid)
    for s in stacks:
        mp = src / f"models_{s}.pt"
        if not mp.exists() or _sha(mp) != fit[s]["models_sha256"]:
            out.append(f"{mp.name}: not the checkpoint attempt 5's fit.json records")
        paths = [ri._rec_path(src, j) for j in js["record"] if j["stack"] == s]
        missing = [p for p in paths if not p.exists() or not p.with_suffix(".dec").exists()]
        if missing:
            out.append(f"{s}: {len(missing)} of {len(paths)} records missing (re-record)")
        elif records_digest(paths) != rj["samples"][s]:
            out.append(f"{s}: the records are not attempt 5's (samples digest)")
        held = [ri._rec_path(src, j, "heldout") for j in js["held"] if j["stack"] == s]
        if any(not p.exists() for p in held):
            out.append(f"{s}: held-out records missing")
    return out


# --- the fit: turn heads only, trunks frozen ---


def _losses(pm: Any, om: Any, batch: list) -> dict[str, torch.Tensor]:
    return ri.losses_batched(pm, om, {"producer": [], "orderer": [], "accept": batch})


def fit_heads(pm: Any, om: Any, store: Any, *, fit_norm: bool, held: Any, groups: Mapping[str, Any], epochs: int,
              seed: int = ri.FIT["seed"], batch: int = ri.FIT["batch"]) -> tuple[dict[str, Any], dict]:
    """Fresh turn heads on `pm`'s frozen trunk, trained on the accept samples alone (accept and priority losses), the
    fit's schedule (`rb_imitation.FIT`: Adam, lr 1e-3 -> 1e-4 geometric, clip 1.0, batch 64, one permutation per epoch);
    a state per epoch, the played one by `rb_imitation.played_epoch` on the held-out accept and priority losses. `held`
    and every store in `groups` are evaluated after each epoch (`rb_imitation.evaluate`, the fit's own evaluation)."""
    torch.manual_seed(seed)
    pm.add_turn_heads()
    for p in list(pm.parameters()) + list(om.parameters()):
        p.requires_grad_(False)
    params = list(pm.turn.parameters())
    for p in params:
        p.requires_grad_(True)
    n = store.count("accept")
    picked = 0
    if fit_norm:  # C1's fix, as `rb_imitation.fit_store` fits it
        sub = store.get("accept", range(0, n, max(1, n // ri.FIT["norm_decisions"])))
        picked = len(sub)
        blank = {k: np.zeros((0, v), np.float32) for k, v in pm.turn.dims.items()}
        pm.turn.norm.fit([{**blank, **{k: t[k] for k in pm.turn.dims if k in t}} for _, t, _ in sub])
        del sub
    opt = torch.optim.Adam(params, lr=ri.FIT["lr"])
    rng = np.random.default_rng(seed)
    steps = max(1, n // batch)
    curve, held_curve, group_curve, states, lrs = [], [], [], [], []
    for ep in range(epochs):
        lrs.append(ri.epoch_lr(ep, epochs, ri.FIT["lr"], ri.FIT["lr_end"]))
        for g in opt.param_groups:
            g["lr"] = lrs[-1]
        idx = rng.permutation(n)
        tot = {k: 0.0 for k in TURN_HEADS}
        for st in range(steps):
            ls = _losses(pm, om, store.get("accept", idx[st * n // steps:(st + 1) * n // steps]))
            loss = ls["accept"] + ls["priority"]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, ri.FIT["clip"])
            opt.step()
            for k in TURN_HEADS:
                tot[k] += float(ls[k].detach()) / steps
        curve.append(tot)
        h = ri.evaluate(pm, om, held, batch)
        held_curve.append({k: h[k] for k in TURN_HEADS})
        group_curve.append({g: {k: v for k, v in ri.evaluate(pm, om, s, batch).items() if k in TURN_HEADS}
                            for g, s in groups.items()})
        states.append({k: v.detach().clone() for k, v in pm.turn.state_dict().items()})
    pick = ri.played_epoch(held_curve)
    pm.turn.load_state_dict(states[pick])
    info = {"curve": curve, "heldout_curve": held_curve, "group_curve": group_curve, "epoch_lr": lrs,
            "played_epoch": pick + 1, "heldout_accept": held_curve[pick]["accept"], "norm_picked": picked,
            "steps_per_epoch": steps, "accept_decisions": n,
            "played_rule": "lowest equal-weight mean over the turn heads' losses (accept, priority) of held-out / "
                           "epoch-1 held-out, earlier on a tie"}
    return info, {"producer": pm.state_dict(), "orderer": om.state_dict()}


def _stack_task(task: tuple) -> dict[str, Any]:
    """One stack in its own process: the harness check, then arms A and B on the same records and initialisation."""
    stack, src, paths, held_paths, groups, epochs, out = task
    torch.set_num_threads(1)
    src, out = Path(src), Path(out)
    fit5 = json.loads((src / "fit.json").read_text())[stack]
    store = ri.RecStore([Path(p) for p in paths])
    held = ri.RecStore([Path(p) for p in held_paths])
    gs = {g: ri.RecStore([Path(p) for p in ps]) for g, ps in groups.items() if ps}
    try:
        pm, om = ri.load_models(str(src / f"models_{stack}.pt"))
        got = ri.evaluate(pm, om, held)
        want = fit5["heldout_curve"][fit5["played_epoch"] - 1]
        exact = {k: {"here": got[k], "attempt5": want[k],
                     "equal": abs(got[k] - want[k]) <= EXACT_TOL * max(1.0, abs(want[k]))} for k in want}
        res: dict[str, Any] = {"harness": {"played_epoch": fit5["played_epoch"], "heads": exact,
                                           "exact": all(v["equal"] for v in exact.values())}}
        for arm in ARMS:
            pm, om = ri.load_models(str(src / f"models_{stack}.pt"))
            info, state = fit_heads(pm, om, store, fit_norm=arm == "B", held=held, groups=gs, epochs=epochs)
            mp = out / f"models_{stack}_{arm}.pt"
            torch.save(state, mp.with_name(mp.name + ".tmp"))
            mp.with_name(mp.name + ".tmp").replace(mp)
            res[arm] = info | {"models_sha256": _sha(mp)}
        return res
    finally:
        for s in (store, held, *gs.values()):
            s.close()


def line_reading(fits: Mapping[str, Mapping[str, Any]], attempt5: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Ruling 38's line from the arms' held-out accept losses at their chosen epochs: `holds` when the split stack's B
    is below 0.69 and B <= 0.8 x A in both stacks; the harness `valid` when every played checkpoint reproduces attempt
    5's held-out losses exactly and A is within `A_TOLERANCE` of attempt 5's held-out accept loss in both stacks."""
    per, harness = {}, {}
    for s, f in fits.items():
        a, b = f["A"]["heldout_accept"], f["B"]["heldout_accept"]
        a5 = attempt5[s]["heldout_curve"][attempt5[s]["played_epoch"] - 1]["accept"]
        repro = abs(a - a5) <= A_TOLERANCE * a5
        harness[s] = {"exact": f["harness"]["exact"], "a_reproduces": repro, "a": a, "attempt5": a5,
                      "tolerance": A_TOLERANCE}
        per[s] = {"A": a, "B": b, "relative": b / a if a else None, "relative_ok": a > 0 and b <= LINE["relative_at_most"] * a}
        if s == "rb_imit_split":
            per[s]["below_ok"] = b < LINE["split_below"]
    valid = all(h["exact"] and h["a_reproduces"] for h in harness.values())
    holds = valid and all(v["relative_ok"] and v.get("below_ok", True) for v in per.values())
    return {"line": LINE, "per_stack": per, "harness": harness, "harness_valid": valid,
            "reading": "holds" if holds else ("invalid_harness" if not valid else "does_not_hold")}


# --- the monitor (when the line holds) ---


def monitor(out: Path, src: Path, valid: Sequence[Any], fits: Mapping[str, Any], workers: int, horizon: int,
            dry_run: bool) -> dict[str, Any]:
    """B on V at 12, both replicates, with the `_def` arm, in `rb_imitation`'s layout: `models_<stack>.pt` (B),
    `fit.json`, `monitor_rows.jsonl` (attempt 5's teacher rows copied, the learned and default-accept rows played),
    `run.json` (attempt 5's pins), `sizes.json` / `timing.json` (attempt 5's), `reading.json` (`rb_imitation.reading`).
    The `_def` rows must equal attempt 5's (frozen trunks) on every field but the timing, else invalid."""
    fit_doc = {}
    for s, f in fits.items():
        mp = out / f"models_{s}.pt"
        shutil.copyfile(out / f"models_{s}_B.pt", mp)
        fit_doc[s] = f["B"] | {"models_sha256": _sha(mp), "arm": "B", "trunk_epoch": f["harness"]["played_epoch"]}
    _write(out / "fit.json", fit_doc)
    for name in ("sizes.json", "timing.json"):
        shutil.copyfile(src / name, out / name)
    rj = json.loads((src / "run.json").read_text())
    _write(out / "run.json", {"format": ri.FORMAT, "pins": rj["pins"], "samples": rj.get("samples", {}),
                              "accept_check": {"driver": DRIVER, "source": ATTEMPT5}})
    rows5 = ri._read(src / "monitor_rows.jsonl")
    rows_path = out / "monitor_rows.jsonl"
    if not rows_path.exists():
        rows_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows5 if r["arm"] == "teacher"))
    want = [j for j in ri.jobs([], [e for e in valid if e.size == 12], horizon)["monitor"]
            if j["arm"] != "teacher"]
    done = {r["job_id"] for r in ri._read(rows_path)}
    todo = [j | {"models": str(out / f"models_{j['stack']}.pt")} for j in want if j["job_id"] not in done]
    ri._run_pool(ri.play_job, todo, workers, lambda j, r: ri._append_row(rows_path, r | {"job_id": j["job_id"]}))
    rows = sorted(ri._read(rows_path), key=lambda r: r["job_id"])
    old = {r["job_id"]: r for r in rows5}
    skip = ("seconds", "finished_at", "job_id")
    diff = [] if dry_run else sorted(
        r["job_id"] for r in rows if r["arm"].endswith(ri.DEF) and r["size"] == 12
        and {k: v for k, v in r.items() if k not in skip} != {k: v for k, v in old.get(r["job_id"], {}).items()
                                                              if k not in skip})
    tps = {int(k): v for k, v in rj["pins"]["train_per_size"].items()}
    doc = ri.reading(rows, list(ri.SIZES))
    doc["reported"] = ri.reported(fit_doc, tps)
    doc["def_rows_equal_attempt5"] = {"differ": diff[:20], "n_differ": len(diff), "holds": not diff,
                                      "checked": not dry_run}
    if diff:
        doc["status"] = "invalid"
    _write(out / "reading.json", doc)
    return doc


# --- size, pre-registration, CLI ---


def size_plan(src: Path, valid: Sequence[Any], epochs: int, billed: float, allowance: float, workers: int,
              line_holds_assumed: bool = True) -> dict[str, Any]:
    """1.5 x the estimate from attempt 5's measured prices (its timing.json): per stack (one process, the two stacks in
    parallel) two arms x epochs x (the accept decisions at the fit's price per decision-epoch, plus the held-out and
    T-hard / rest decisions at `EVAL_FRACTION` of it); then V at 12 (both replicates, learned and default-accept arms)
    at the monitor's prices, over `workers`; setup `SETUP_S`. Fits `allowance` less `billed` or does not run."""
    t = json.loads((src / "timing.json").read_text())
    fit = json.loads((src / "fit.json").read_text())
    p = float(t["fit_s_per_decision_epoch"])
    per_stack = {}
    for s, f in fit.items():
        acc = int(f["decisions"]["accept"])
        held = sum(f.get("heldout_decisions", {}).values()) if isinstance(f.get("heldout_decisions"), dict) else \
            int(0.25 * sum(f["decisions"].values()))
        groups = int(0.10 * sum(f["decisions"].values()))
        per_stack[s] = len(ARMS) * epochs * (acc * p + (held + groups) * p * EVAL_FRACTION)
    fit_wall = max(per_stack.values())
    mon = [j for j in ri.jobs([], [e for e in valid if e.size == 12], ri.HORIZON)["monitor"] if j["arm"] != "teacher"]
    mon_cpu = sum(t["price_s"][ri.kind_of(j, "monitor")] for j in mon) if line_holds_assumed else 0.0
    wall = fit_wall + mon_cpu / max(1, workers) + SETUP_S
    est = wall * workers / 3600
    plan = {"per_stack_fit_s": per_stack, "fit_wall_s": fit_wall, "monitor_cpu_s": mon_cpu, "monitor_jobs": len(mon),
            "wall_s": wall, "workers": workers, "estimate_vcpu_h": est, "stop_vcpu_h": STOP_FACTOR * est,
            "stop_s": int(STOP_FACTOR * (wall - SETUP_S)), "billed_vcpu_h": billed, "allowance_vcpu_h": allowance,
            "room_vcpu_h": allowance - billed, "prereg_sha256": PREREG_SHA256}
    plan["run"] = plan["stop_vcpu_h"] <= plan["room_vcpu_h"]
    plan["reason"] = None if plan["run"] else (f"stop {plan['stop_vcpu_h']:.3f} vCPU-h > room {plan['room_vcpu_h']:.3f}"
                                               f" = allowance {allowance} - billed {billed}")
    return plan


def code_fingerprints() -> dict[str, str]:
    import inspect

    def src(fs: Sequence[Any]) -> str:
        return hashlib.sha256("\n".join(inspect.getsource(f) for f in fs).encode()).hexdigest()

    return {"inputs": src([attempt5_jobs, records_digest, input_problems]),
            "fit": src([_losses, fit_heads, _stack_task, ri.losses_batched, ri.evaluate, ri.played_epoch,
                        ri.epoch_lr, ri.RecStore, ri.load_models]),
            "line": src([line_reading]), "monitor": src([monitor, ri.play_job, ri.reading, ri.jobs]),
            "size": src([size_plan])}


def document() -> dict[str, Any]:
    return {"format": "rb-prereg-accept-check-v1", "driver": DRIVER, "ruling": "rebuild-learned-stack ruling 38",
            "arms": {"A": "the turn heads' normaliser at the identity (attempt 5's fit)",
                     "B": "every normaliser fitted (C1's fix)"},
            "trunks": "frozen at each stack's played epoch (attempt 5's checkpoints, by fit.json's sha256)",
            "fit": {k: ri.FIT[k] for k in ("epochs", "batch", "lr", "lr_end", "seed", "clip", "norm_decisions")},
            "line": LINE, "a_tolerance": A_TOLERANCE, "exact_tolerance": EXACT_TOL,
            "a_tolerance_reason": "with the trunks frozen at the played epochs, A's freshly trained turn heads cannot be "
                                  "bit-equal to attempt 5's head, trained jointly with a moving trunk; A within 10% of "
                                  "attempt 5's held-out accept loss validates the harness (accepted by the superviser, "
                                  "2026-12-07), beside the exact reproduction of the played checkpoints' losses",
            "line_text": "B's held-out accept loss at its chosen epoch below 0.69 for rb_imit_split, and at most 0.8 x "
                         "A's for both stacks; the harness valid (attempt 5's held-out losses reproduced exactly by the "
                         "played checkpoints, A within 10% of attempt 5's held-out accept loss)",
            "if_holds": "B plays V at 12, both replicates, with the default-accept arm (its rows must equal attempt "
                        "5's); faithful by rb_imitation's unchanged rule; the pinned 42 mode follows for a faithful "
                        "stack (rb_imitation --mode size42 / monitor42 on this directory)",
            "if_not": "no monitor; the curves: held-out accept by V's families, training accept on T-hard against the "
                      "rest of T",
            "source": ATTEMPT5, "stop_factor": STOP_FACTOR, "code_fingerprints": code_fingerprints()}


def prereg_problems() -> list[str]:
    if not PREREG_SHA256:
        return [f"{PREREG.name} is not pinned (PREREG_SHA256 empty)"]
    if not PREREG.exists() or _sha(PREREG) != PREREG_SHA256:
        return [f"{PREREG.name}: not the pinned sha256"]
    doc = json.loads(PREREG.read_text())
    want = document()
    return [f"{PREREG.name}: {k} differs from the code" for k in sorted(set(doc) | set(want)) if doc.get(k) != want.get(k)]


def freeze() -> str:
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def _groups(src: Path, js: Mapping[str, list[dict]], stack: str, dry_n: int | None) -> dict[str, list[str]]:
    """T-hard against an equal-sized sample of the rest of T (12 producers; attempt 5's own groups), and V's held-out
    records by family."""
    mine = [j for j in js["record"] if j["stack"] == stack]
    hard = [str(ri._rec_path(src, j)) for j in mine if j["world"] in ri.T_HARD]
    rest = [str(ri._rec_path(src, j)) for j in mine if j["world"] not in ri.T_HARD and j["size"] == ri.HELDOUT_SIZE]
    rest = rest[::max(1, len(rest) // max(1, len(hard)))][:len(hard)] if hard else []
    out = {"t_hard": hard, "t_rest": rest}
    for j in js["held"]:
        if j["stack"] == stack:
            fam = j.get("family") or (j.get("entry") or {}).get("family") or j["world"].split("-")[2]
            out.setdefault(f"v_{fam}", []).append(str(ri._rec_path(src, j, "heldout")))
    if dry_n:
        out = {k: v[:1] for k, v in out.items()}
    return out


def _exit(out: Path, mode: str, code: int, error: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    _write(out / f"{mode}.exit", {"format": FORMAT + "-exit", "exit_code": code, "error": error,
                                  "host": platform.node(), "time": datetime.now(timezone.utc).isoformat()})


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--src", default=str(REPO / ATTEMPT5), help="attempt 5's run directory (`imit/`)")
    ap.add_argument("--valid", help="V's list (as attempt 5's run)")
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit")
    ap.add_argument("--billed-vcpu-h", type=float, default=0.0)
    ap.add_argument("--allowance-vcpu-h", type=float, help="size: the vCPU-h the stop must fit less what is billed")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--epochs", type=int, default=ri.FIT["epochs"])
    ap.add_argument("--dry-records", type=int, help="dry run: the first n records per stack (no digest check)")
    ap.add_argument("--dry-valid", type=int, help="dry run: the first n V worlds at 12 for the monitor")
    ap.add_argument("--dry-horizon", type=int, help="dry run: the monitor's horizon")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    out = Path(a.out_dir) if a.out_dir else None
    try:
        if out is None:
            raise ValueError("--out-dir is required")
        src = Path(a.src)
        valid = ri.entries_of(Path(a.valid))
        if a.mode == "recompute":
            fits = json.loads((out / "fits.json").read_text())
            fit5 = json.loads((src / "fit.json").read_text())
            new = line_reading(fits, fit5)
            old = json.loads((out / "line.json").read_text())
            same = json.dumps(new, sort_keys=True) == json.dumps(old, sort_keys=True)
            if same and (out / "reading.json").exists():
                rows = sorted(ri._read(out / "monitor_rows.jsonl"), key=lambda r: r["job_id"])
                rd = json.loads((out / "reading.json").read_text())
                again = ri.reading(rows, list(ri.SIZES))
                same = all(json.dumps(again[k], sort_keys=True) == json.dumps(rd[k], sort_keys=True)
                           for k in again if k in rd)
            print("MATCH" if same else "MISMATCH")
            _exit(out, a.mode, 0 if same else 2)
            return 0 if same else 2
        real = not a.dry_run
        if real:
            problems = prereg_problems() + input_problems(src, valid)
            if problems or not a.source_commit or len(a.source_commit) != 40 or \
                    platform.machine() not in ("x86_64", "AMD64") or a.dry_records or a.dry_valid or a.dry_horizon \
                    or a.epochs != ri.FIT["epochs"]:
                raise ValueError(f"a real run needs the pins, attempt 5's inputs, a 40-hex --source-commit, x86 and "
                                 f"no filter: {problems[:5]}")
        out.mkdir(parents=True, exist_ok=True)
        if a.mode == "size":
            if a.allowance_vcpu_h is None:
                raise ValueError("size needs --allowance-vcpu-h (never defaulted)")
            plan = size_plan(src, valid, a.epochs, a.billed_vcpu_h, a.allowance_vcpu_h, a.workers)
            _write(out / "check_sizes.json", plan)
            print(json.dumps(plan))
            code = 0 if plan["run"] else 3
            _exit(out, a.mode, code)
            return code
        # run
        pins = {"prereg_sha256": PREREG_SHA256, "source_commit": a.source_commit, "epochs": a.epochs,
                "dry_run": a.dry_run, "src": str(src), "valid_sha256": _sha(Path(a.valid)),
                "host_arch": platform.machine(),
                "attempt5": {k: _sha(src / k) for k in ("fit.json", "run.json", "sizes.json")}}
        pj = out / "check.json"
        if pj.exists() and json.loads(pj.read_text())["pins"] != pins:
            raise ValueError(f"{out} holds a check with other pins; refusing to resume")
        _write(pj, {"format": FORMAT, "pins": pins})
        js = attempt5_jobs(src, valid)
        fits_path = out / "fits.json"
        fits = json.loads(fits_path.read_text()) if fits_path.exists() else {}
        tasks = []
        for s in ri.STACKS:
            if s in fits:
                continue
            paths = [str(ri._rec_path(src, j)) for j in js["record"] if j["stack"] == s]
            held = [str(ri._rec_path(src, j, "heldout")) for j in js["held"] if j["stack"] == s]
            if a.dry_records:
                paths, held = paths[:a.dry_records], held[:1]
            tasks.append((s, str(src), paths, held, _groups(src, js, s, a.dry_records), a.epochs, str(out)))
        n_proc = min(len(tasks), max(1, a.workers))
        if n_proc <= 1:
            for t in tasks:
                fits[t[0]] = _stack_task(t)
                _write(fits_path, fits)
        else:  # the two stacks in parallel, one process each (spawned: torch single-threaded per process)
            from concurrent.futures import ProcessPoolExecutor, as_completed
            from multiprocessing import get_context

            with ProcessPoolExecutor(n_proc, mp_context=get_context("spawn")) as ex:
                futs = {ex.submit(_stack_task, t): t for t in tasks}
                for f in as_completed(futs):
                    fits[futs[f][0]] = f.result()
                    _write(fits_path, fits)
        fit5 = json.loads((src / "fit.json").read_text())
        line = line_reading(fits, fit5) | ({"note_dry": "dry run: not a reading"} if a.dry_run else {})
        _write(out / "line.json", line)
        print(json.dumps({"reading": line["reading"], "per_stack": line["per_stack"]}))
        if line["reading"] == "invalid_harness" and real:
            _exit(out, a.mode, 2, "the harness did not reproduce attempt 5")
            return 2
        if line["reading"] != "holds" and not a.dry_run:
            _exit(out, a.mode, 4, "the line does not hold: no monitor (the curves go to the superviser)")
            return 4
        vv = [e for e in valid if e.size == 12][: a.dry_valid] if a.dry_valid else valid
        doc = monitor(out, src, vv, fits, a.workers, a.dry_horizon or ri.HORIZON, a.dry_run)
        print(json.dumps({s: v.get("reading_12") for s, v in doc.get("stacks", {}).items()}))
        code = 2 if doc.get("status") == "invalid" else 0
        _exit(out, a.mode, code)
        return code
    except ValueError as exc:
        print(f"[rb_accept_check] refused: {exc}", file=sys.stderr)
        if out is not None:
            _exit(out, a.mode, 2, str(exc))
        return 2
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        if out is not None:
            _exit(out, a.mode, 1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
