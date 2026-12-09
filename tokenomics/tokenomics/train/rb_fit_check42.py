"""The offline check (a) of round B's fit (rebuild ruling 76 as the director chose; EXP-0173's `no_convergence`): does
`s4`'s level head, at its played epoch, reproduce the labels it was fitted on at 42 producers? No play and no refit: the
kept 42-producer record files are read and the head evaluated (`s4` only: the cap holds one model's evaluation).

**Sources** (42-producer labelled records only; the 12-producer rounds 0-2 are not read): round B's (`rB`, `s3`-driven),
round A's split by driver (`rA` `s2` / `reactive`), each on the training worlds; and **held42**: the records of the
world-episodes the fit held out (`rb_dagger.heldout_worlds` on round A's list, as `rb_dagger_42b` held them), rounds A
and B together.

**Per cell** = source x world family (`ws_wide` / `ws_loaded`) x supplier tier (the highest recipe level a producer
declares, from the world's configuration): `dev` / `dev_const` = the level head's deviance (`rb_dagger_level.
level_deviance`, M1's Poisson deviance on y = L / m) over the cell's input rows against the deviance of the cell's
constant predictor (the mean y, the Poisson deviance's best constant; `dev_ratio` < 1 = the head beats the constant);
`pred_level` / `label_level` = the mean predicted level (exp(eta) x m) and the mean label (y x m). Also each source's
share of the 42-producer level deviance, and the **opposite pulls**: per family x tier x position bin (stock + inbound
at the decision: 0, 1-2, 3-5, 6-10, 11+), sources whose mean residual (label - prediction, level units) differs in
sign, each with at least `PULL_MIN_ROWS` rows and |mean| at least `PULL_MIN` units.

**Checks (a miss = `invalid`, exit 2):** `s4.pt` equals `fits/s4.json`'s `models_sha256`; round A's records equal
`rb_dagger_42.RESUME_RECORDS`' digest and round B's `RECORDS_B_PIN`; the label means per arm (the rollout's driver) x
family x tier reproduced from the recorded labels (`label_decision` in EXP-0172's and EXP-0173's datasets, each verified
against its committed manifest; `eval/events/analyses/label_levels_by_tier.sql`) equal the records' within
`LABEL_TOL`. The opposite pulls are a proxy: inside a position bin other state differs.

**The reading (pre-stated, ruling 76):** **`fit_at_42`** when `s4`'s mean predicted level on round B's records is under
`LINE` (0.8) of the mean label in the `ws_wide` intermediate cell or over all of round B's cells; else **`elsewhere`**.
The next fit selects on held 42-producer records and saves every epoch, so selection against dilution is read there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import rb_dagger as dg
from . import rb_dagger_42 as D
from . import rb_dagger_level as L

FORMAT = "rb-fit-check42-v1"
REPO = L.REPO
S3 = "experiments/EXP-0172-rb-dagger42/artifacts/resume/read/models/s3.pt"
S4 = "experiments/EXP-0173-rb-dagger42b/artifacts/run/read/models/s4.pt"
S4_FIT = "experiments/EXP-0173-rb-dagger42b/artifacts/run/read/fits/s4.json"
RECORDS_B_PIN = {"files": 16, "digest": "c72fc9be99d5476175cfef385f8f8af1357b9faa2db172747c293af248f04f1d"}
DATASET_A = "/srv/research/event-data/EXP-0172-rb-dagger42/resume/read/events/dataset"  # outside git
DATASET_B = "/srv/research/event-data/EXP-0173-rb-dagger42b/run/read/events/dataset"  # outside git
MANIFEST_A = "experiments/EXP-0172-rb-dagger42/artifacts/resume/events/manifest.json"
MANIFEST_B = "experiments/EXP-0173-rb-dagger42b/artifacts/run/events/manifest.json"
LABEL_TOL = 1e-4  # relative: the records keep the level / m as float32
RECORDS_A = "/srv/research/event-data/EXP-0172-rb-dagger42/resume/read/records/rA"
RECORDS_B = "/srv/research/event-data/EXP-0173-rb-dagger42b/run/read/records/rB"
LINE = 0.8
POS_BINS = (0, 1, 3, 6, 11, 31)  # 0, 1-2, 3-5, 6-10, 11-30, 31+ (ws_loaded holds large stocks)
PULL_MIN_ROWS = 30
PULL_MIN = 0.5
BATCH = 512
DRY_CPU_S_PER_FILE = 2 * 26.8 / 8  # measured on the VM: 8 files, s4 alone, 26.8 s wall on 2 workers (start-up in)
ALLOWANCE = 0.45  # rebuild ruling 76 (check (a), stage 3)
SETUP_S = 214
STOP_FACTOR = 1.5
TYPES = {"ccx13": 2, "ccx23": 4}


def _cpu() -> str:
    try:
        return next(x.split(":", 1)[1].strip() for x in open("/proc/cpuinfo") if x.lower().startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def _bin(p: float) -> str:
    edges = list(POS_BINS) + [math.inf]
    for lo, hi in zip(edges, edges[1:]):
        if lo <= p < hi:
            return f"{lo}" if hi - lo == 1 else (f"{lo}-{int(hi) - 1}" if hi < math.inf else f"{lo}+")
    return "?"


def tiers(world: str) -> dict[str, str]:
    """Producer -> tier for a training world (its configuration's process sheets and declared products)."""
    from ..eval.fund_trace import recipe_levels
    from . import rb_imitation as ri

    e = {str(x.id): x for x in ri.train_list()}[world]
    cfg = e.config()
    sheets = {ps.product: ps for ps in cfg.process_sheets} if isinstance(cfg.process_sheets, list) else \
        dict(cfg.process_sheets)
    levels = recipe_levels({k: v for k, v in sheets.items()})
    top = max(levels.values(), default=0)
    out = {}
    for pc in cfg.producer_configs:
        d = max((levels.get(x, 0) for x in pc.produces), default=0)
        out[str(pc.id)] = "raw" if d == 0 else "final" if d == top else "intermediate"
    return out


def family(world: str) -> str:
    return "ws_wide" if "ws_wide" in world else "ws_loaded"


def sources(records_a: Path, records_b: Path) -> list[tuple[str, str, Path]]:
    """(source, world, file): round B, round A by driver, and `held42` (both rounds' files of the held-out worlds)."""
    from . import rb_imitation as ri  # noqa: F401  (the world list's module)

    held = dg.heldout_worlds([{"world": str(e.id)} for e in D.worlds()["round"]])
    out: list[tuple[str, str, Path]] = []
    for src, d in (("B", records_b), ("A", records_a)):
        for p in sorted(d.glob("*.pkl.gz")):
            world = "rb-t-" + p.name.split("_rb-t-", 1)[1].rsplit("_", 1)[0]
            name = src if src == "B" else ("A:reactive" if p.name.startswith("roundA_reactive_") else "A:s2")
            out.append(("held42" if world in held else name, world, p))
    return out


def evaluate(models: Mapping[str, str], files: Sequence[tuple[str, str, Path]]) -> dict[str, Any]:
    """Per model, per cell (source|family|tier): rows, dev, sum y, sum pred, sum label level, and the position bins'
    residual sums (for the opposite pulls). Files are read once; every model evaluates each file's records."""
    import torch

    from . import rb_dagger_level_amend2 as A2

    torch.set_num_threads(1)
    with A2.own_state_heads():
        nets = {k: A2.load_level(str(v))[0] for k, v in models.items()}
    for n in nets.values():
        n.eval()
    acc: dict[str, dict[str, dict[str, float]]] = {k: {} for k in nets}
    labels: dict[str, dict[str, float]] = {}
    pulls: dict[str, dict[str, dict[str, float]]] = {k: {} for k in nets}
    tier_cache: dict[str, dict[str, str]] = {}
    for src, world, path in files:
        recs = dg.load_records(path)["producer"]
        if not recs:
            continue
        tmap = tier_cache.setdefault(world, tiers(world))
        fam = family(world)
        arm = ("roundB:s3" if path.name.startswith("roundB_") else
               "roundA:reactive" if path.name.startswith("roundA_reactive_") else "roundA:s2")
        for i in range(0, len(recs), BATCH):
            chunk = recs[i:i + BATCH]
            fs = [f for f, _ in chunk]
            y = np.concatenate([np.asarray(r["level"], np.float64) for _, r in chunk])
            mask = np.concatenate([np.asarray(r["mask"], np.float64) for _, r in chunk])
            pid = np.concatenate([[str(r["pid"])] * len(r["level"]) for _, r in chunk])
            m_rows = np.concatenate([np.full(len(pp), mm) for pp, mm in (L.position_and_m(f) for f in fs)])
            for j in np.flatnonzero(mask > 0):  # the records' labels per arm x family x tier (model-free)
                lab = labels.setdefault(f"{arm}|{fam}|{tmap.get(pid[j], 'unknown')}", {"rows": 0, "label": 0.0})
                lab["rows"] += 1
                lab["label"] += float(y[j] * m_rows[j])
            for name, net in nets.items():
                with torch.no_grad(), A2.own_state_heads():
                    _g, raw, p, m = L.heads_batch(net, fs)  # records hold the base features (as the fit reads them)
                    lev = net.level_over_m(raw).numpy().astype(np.float64) if raw.shape[0] else np.zeros(0)
                    if net.form == "A":
                        lo, hi = math.log1p(math.exp(L.ETA_MIN)), math.log1p(math.exp(L.ETA_MAX))
                        uc = raw.clamp(lo, hi)
                        eta = (torch.log(torch.expm1(uc)) + (raw - uc)).numpy().astype(np.float64)
                    else:
                        eta = raw.clamp(L.ETA_MIN, L.ETA_MAX).numpy().astype(np.float64)
                sat = np.where(y > 0, y - y * np.log(np.clip(y, 1e-30, None)), 0.0)
                dev = (np.exp(eta) - y * eta - sat) * mask
                for j in np.flatnonzero(mask > 0):
                    tier = tmap.get(pid[j], "unknown")
                    c = acc[name].setdefault(f"{src}|{fam}|{tier}", {"rows": 0, "dev": 0.0, "y": 0.0, "pred": 0.0,
                                                                     "label": 0.0, "ylogy": 0.0})
                    c["rows"] += 1
                    c["dev"] += float(dev[j])
                    c["y"] += float(y[j])
                    c["ylogy"] += float(sat[j] - y[j])  # -(y log y) for the constant's deviance
                    c["pred"] += float(lev[j] * m[j])
                    c["label"] += float(y[j] * m[j])
                    b = pulls[name].setdefault(f"{fam}|{tier}|{_bin(float(p[j]))}|{src}", {"rows": 0, "resid": 0.0})
                    b["rows"] += 1
                    b["resid"] += float(y[j] * m[j] - lev[j] * m[j])
    return {"cells": acc, "pulls": pulls, "labels": {"records": labels}}


def _one(args: tuple[dict[str, str], list[tuple[str, str, str]]]) -> dict[str, Any]:
    models, files = args
    return evaluate(models, [(s, w, Path(p)) for s, w, p in files])


def merge(parts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The workers' accumulators summed cell by cell."""
    out: dict[str, Any] = {"cells": {}, "pulls": {}, "labels": {}}
    for part in parts:
        for kind in ("cells", "pulls", "labels"):
            for name, d in part.get(kind, {}).items():
                tgt = out[kind].setdefault(name, {})
                for k, c in d.items():
                    t = tgt.setdefault(k, {kk: 0.0 for kk in c})
                    for kk, v in c.items():
                        t[kk] += v
    return out


def evaluate_pool(models: Mapping[str, str], files: Sequence[tuple[str, str, Path]], workers: int) -> dict[str, Any]:
    """`evaluate` over the files split round-robin across `workers` processes (one model load each), then merged."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    chunks = [[(s, w, str(p)) for s, w, p in files[i::workers]] for i in range(max(1, workers))]
    chunks = [c for c in chunks if c]
    if workers <= 1 or len(chunks) == 1:
        return evaluate(models, files)
    with ProcessPoolExecutor(len(chunks), mp_context=get_context("spawn")) as ex:
        return merge(list(ex.map(_one, [(dict(models), c) for c in chunks])))


def summarise(ev: Mapping[str, Any]) -> dict[str, Any]:
    """Per model and cell: dev_ratio against the constant predictor, the mean predicted and label levels."""
    out: dict[str, Any] = {}
    for name, cells in ev["cells"].items():
        rows = {}
        for k, c in cells.items():
            n = c["rows"]
            mu = c["y"] / n if n else 0.0
            # the constant c* = mean y: sum(c* - y log c* - sat) = n c* - log(c*) sum y - sum(sat)
            sat_sum = c["ylogy"] + c["y"]
            dc = n * mu - (math.log(mu) * c["y"] if mu > 0 else 0.0) - sat_sum
            rows[k] = {"rows": n, "dev": round(c["dev"], 3), "dev_const": round(dc, 3),
                       "dev_ratio": round(c["dev"] / dc, 4) if dc > 0 else None,
                       "pred_level": round(c["pred"] / n, 4) if n else None,
                       "label_level": round(c["label"] / n, 4) if n else None,
                       "pred_over_label": round(c["pred"] / c["label"], 4) if c["label"] else None}
        out[name] = rows
    return out


def shares_42(cells: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """Each training source's share of the 42-producer level deviance (`held42` is not fitted on: left out)."""
    dev: dict[str, float] = {}
    for k, c in cells.items():
        src = k.split("|")[0]
        if src != "held42":
            dev[src] = dev.get(src, 0.0) + c["dev"]
    tot = sum(dev.values())
    return {k: round(v / tot, 4) for k, v in dev.items()} if tot else {}


def opposite_pulls(pulls: Mapping[str, Mapping[str, float]]) -> list[dict[str, Any]]:
    """Per family x tier x position bin, the 42-producer sources whose mean residuals have opposite signs (each with
    `PULL_MIN_ROWS` rows and |mean| >= `PULL_MIN`)."""
    by: dict[str, dict[str, float]] = {}
    for k, b in pulls.items():
        fam, tier, pb, src = k.split("|")
        if src == "held42" or b["rows"] < PULL_MIN_ROWS:
            continue
        mean = b["resid"] / b["rows"]
        if abs(mean) >= PULL_MIN:
            by.setdefault(f"{fam}|{tier}|{pb}", {})[src] = round(mean, 3)
    return [{"cell": k, "mean_residual_by_source": v} for k, v in sorted(by.items())
            if min(v.values()) < 0 < max(v.values())]


def reading(cells: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """`fit_at_42` when `s4`'s mean predicted level on round B's records is under `LINE` of the mean label in the
    `ws_wide` intermediate cell or over all of round B's cells (raw sums: `cells` = evaluate's `s4_played` cells)."""
    b = {k: c for k, c in cells.items() if k.startswith("B|")}
    wi = b.get("B|ws_wide|intermediate")
    ratio_wi = wi["pred"] / wi["label"] if wi and wi["label"] else None
    tot_p, tot_l = sum(c["pred"] for c in b.values()), sum(c["label"] for c in b.values())
    ratio_all = tot_p / tot_l if tot_l else None
    hit = [n for n, r in (("ws_wide_intermediate", ratio_wi), ("all_round_b", ratio_all)) if r is not None and r < LINE]
    return {"reading": "fit_at_42" if hit else "elsewhere", "line": LINE, "under_line": hit,
            "pred_over_label": {"ws_wide_intermediate": None if ratio_wi is None else round(ratio_wi, 4),
                                "all_round_b": None if ratio_all is None else round(ratio_all, 4)}}


def label_check(records: Mapping[str, Mapping[str, float]], datasets: Sequence[tuple[Path, str]]
                ) -> tuple[dict[str, Any], list[str]]:
    """The label means per arm x family x tier from the recorded `label_decision` rows (each dataset verified against
    its committed manifest first) against the records' (`records`: arm|family|tier -> rows, label sum)."""
    from ..eval.events import driver_tables, store

    sql = (Path(store.__file__).parent / "analyses" / "label_levels_by_tier.sql").read_text().rstrip().rstrip(";")
    problems: list[str] = []
    q: dict[str, dict[str, float]] = {}
    for ds, man in datasets:
        if not Path(ds).exists():
            problems.append(f"dataset missing: {ds}")
            continue
        con = store.connect()
        con.execute("SET threads = 1; SET memory_limit = '1GB'")
        bad = store.verify(con, Path(ds), json.loads((REPO / man).read_text()))
        if bad:
            problems += [f"{man}: {x}" for x in bad]
            continue
        store.attach_views(con, str(ds))
        driver_tables.attach_views(con, str(ds))
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description]
        for r in (dict(zip(cols, x)) for x in cur.fetchall()):
            if str(r["arm"]).startswith("round"):
                q[f"{r['arm']}|{r['family']}|{r['tier']}"] = {"rows": int(r["labels"]), "mean": float(r["level_mean"])}
    out = {}
    for k in sorted(set(q) | set(records)):
        rec = records.get(k)
        rm = rec["label"] / rec["rows"] if rec and rec["rows"] else None
        qq = q.get(k)
        ok = rec is not None and qq is not None and rec["rows"] == qq["rows"] and \
            abs(rm - qq["mean"]) <= LABEL_TOL * max(1.0, abs(qq["mean"]))
        out[k] = {"records_rows": rec["rows"] if rec else None, "records_mean": None if rm is None else round(rm, 6),
                  "query_rows": qq["rows"] if qq else None, "query_mean": None if qq is None else round(qq["mean"], 6),
                  "equal": bool(ok)}
        if not ok:
            problems.append(f"label means {k}: records {out[k]['records_rows']} / {out[k]['records_mean']}, "
                            f"query {out[k]['query_rows']} / {out[k]['query_mean']}")
    return out, problems


def pin_problems(records_a: Path, records_b: Path) -> list[str]:
    """`s4.pt` against its fit's `models_sha256`; the record files against their pinned digests."""
    from . import rb_dagger_level_amend as A

    out = []
    want = json.loads((REPO / S4_FIT).read_text()).get("models_sha256")
    if hashlib.sha256((REPO / S4).read_bytes()).hexdigest() != want:
        out.append("s4.pt differs from fits/s4.json's models_sha256")
    for d, pin, name in ((records_a, D.RESUME_RECORDS, "round A"), (records_b, RECORDS_B_PIN, "round B")):
        fs = [(None, p, None) for p in sorted(d.glob("*.pkl.gz"))]
        if len(fs) != pin["files"] or A.records_digest(fs) != pin["digest"]:
            out.append(f"{name}'s records differ from their pinned digest")
    return out


def run(out: Path, records_a: Path, records_b: Path, workers: int, dry: bool, n_files: int | None = None,
        source_commit: str = "0" * 40, datasets: Sequence[tuple[Path, str]] = ()) -> int:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    files = sources(records_a, records_b)
    if n_files:
        by: dict[str, list] = {}
        for x in files:
            by.setdefault(x[0], []).append(x)
        files = [x for v in by.values() for x in v[:n_files]]
    models = {"s4_played": str(REPO / S4)}
    ev = evaluate_pool(models, files, workers)
    doc = {"format": FORMAT, "dry_run": dry, "files": {s_: sum(1 for x in files if x[0] == s_) for s_ in
                                                        ("B", "A:s2", "A:reactive", "held42")},
           "models": {k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in models.items()},
           "played_epoch": json.loads((REPO / S4_FIT).read_text())["played_epoch"],
           "cells": summarise(ev),
           "shares_42_level_deviance": {k: shares_42(ev["cells"][k]) for k in models},
           "opposite_pulls": {k: opposite_pulls(ev["pulls"][k]) for k in models},
           "reading": reading(ev["cells"]["s4_played"]), "source_commit": source_commit,
           "seconds": round(time.time() - t0, 1), "host": platform.node(), "machine": platform.machine(),
           "cpu": _cpu()}
    lc, problems = label_check(ev["labels"].get("records", {}), datasets)
    if dry and n_files:  # a dry run reads a few files only: its label means are partial by construction
        problems = [x for x in problems if not x.startswith("label means")]
    doc |= {"label_check": lc, "status": "invalid" if problems else "valid", "invalid": problems}
    (out / "reading.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    (out / "raw.json").write_text(json.dumps(ev, sort_keys=True) + "\n")
    return 2 if problems else 0


def size_plan(n_files: int, type_: str = "ccx13") -> dict[str, Any]:
    """DIAGNOSTICS 61: every file at the measured one-model CPU-seconds (`DRY_CPU_S_PER_FILE`: 8 files with `s4`
    alone, 26.8 s wall on 2 workers, start-up included) x 1.5, the files spread over the type's vCPU, plus 60 s for the
    two datasets' verification and query (measured 6 s); guard = 1.5 x estimate inside `ALLOWANCE`."""
    w = TYPES[type_]
    cpu = STOP_FACTOR * DRY_CPU_S_PER_FILE * n_files
    work = cpu / w + 60.0
    est = (work + SETUP_S) * w / 3600
    guard = STOP_FACTOR * est
    return {"run": guard <= ALLOWANCE, "type": type_, "workers": w, "files": n_files, "cpu_s": round(cpu, 1),
            "work_s": round(work, 1), "estimate_vcpu_h": round(est, 3), "guard_vcpu_h": round(guard, 3),
            "stop_s": int(STOP_FACTOR * work), "allowance": ALLOWANCE}


def recompute(out: Path) -> int:
    old = json.loads((out / "reading.json").read_text())
    ev = json.loads((out / "raw.json").read_text())
    new = {"cells": summarise(ev), "reading": reading(ev["cells"]["s4_played"])}
    diff = [k for k in new if json.dumps(new[k], sort_keys=True) != json.dumps(old.get(k), sort_keys=True)]
    print("MATCH" if not diff else f"MISMATCH {diff}")
    return 0 if not diff else 2


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("size", "run", "recompute"), default="run")
    ap.add_argument("--type", default="ccx13", choices=tuple(TYPES))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--records-a", default=RECORDS_A)
    ap.add_argument("--records-b", default=RECORDS_B)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dataset-a", default=DATASET_A, help="EXP-0172's dataset (outside git)")
    ap.add_argument("--dataset-b", default=DATASET_B, help="EXP-0173's dataset (outside git)")
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--files", type=int, help="dry run: the first n files per source")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        if a.mode == "recompute":
            rc = recompute(out)
        elif a.mode == "size":
            plan = size_plan(len(sources(Path(a.records_a), Path(a.records_b))), a.type)
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            rc = 0 if plan["run"] else 3
        else:
            if not a.dry_run:
                problems = pin_problems(Path(a.records_a), Path(a.records_b))
                if a.files is not None:
                    problems.append("--files needs --dry-run")
                if len(a.source_commit) != 40:
                    problems.append("a real run needs a 40-hex --source-commit")
                if problems:
                    print("[fit_check42] refused: " + "; ".join(problems), file=sys.stderr)
                    (out / "run.exit").write_text(json.dumps({"exit_code": 2, "error": "; ".join(problems)}) + "\n")
                    return 2
            rc = run(out, Path(a.records_a), Path(a.records_b), a.workers, a.dry_run, a.files, a.source_commit,
                     ((Path(a.dataset_a), MANIFEST_A), (Path(a.dataset_b), MANIFEST_B)))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        (out / f"{a.mode}.exit").write_text(json.dumps({"exit_code": 1,
                                                    "error": traceback.format_exc()[-2000:]}) + "\n")
        raise
    (out / f"{a.mode}.exit").write_text(json.dumps({"exit_code": rc, "error": ""}) + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
