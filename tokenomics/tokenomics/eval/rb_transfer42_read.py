"""EXP-0170: the transfer read at 42 producers (rebuild ruling 70; ruling 25: the students were trained at 12 only).

**Plays:** EXP-0169's candidate stack `s2` (amendment 2's third student, its expansion bit by the accumulator,
`acc:exp`; the accept turn the default rule) and the base stack on EXP-0166's nine 42-producer world-episodes (V calm 4
worlds, V shocked 2, the shocked panel world's 3 episodes: `rb_receipts_v_read42.jobs_for`, the same jobs, bound
`headroom` and `accept_slots` 1,024 / 128 / 96), under the world rules of new world sets (`spend_receipts` +
`fund_use = asked`, checked at reset: `rb_dagger_level.env_for`). Every play recorded (dataset `DATASET`, finished with
its manifest; the shortest play replayed from it and exact); the student's plays also record its pre-decode intent
(`decision_intent`), no labeller's labels (none is played here).

**Compared against** EXP-0166's recorded rows of R (the best member per world-episode, `rb_receipts_v_read._stack_rows`)
and the present teacher, and EXP-0166's 42-producer step's `invest:utilg` rows (the labeller).

**Validity (a miss = `invalid`, exit 2):** one row per planned play; every row's demand and shock digests equal the
present teacher's row of the same world-episode (EXP-0166); the dataset verifies; the replay is exact.

**The reading (pre-stated):** **`transfers`** when no play of `s2` dies (the candidate's plays only, ruling 70 as
settled; a base-stack death is named, `base_stack_deaths`, and goes to the director) and `s2` is not behind R by the
3 SE floor in the V calm cell (paired per world over its 4 worlds, `rb_dagger.paired`: not `short`); else **`does_not_transfer`**
with the failing clause named. The shocked cells (2 worlds; the panel's one world in 3 episodes) are reported only.
Reported beside it per cell: `s2` against R, the labeller, the present teacher and the base stack (units, SE, worlds
ahead, the pooled ratio); the guards per stack (orders delivered in full, the worst-served consumer's fill, working
capacity at the end, held stock a cycle, deaths); the bids past the accept slots; the student's input columns beyond
the normaliser's clip at 42 against its V-12 plays (EXP-0169 amendment 2's `v12_s2`; the students never saw 42).

**Size (DIAGNOSTICS 61, measured prices):** a base-stack play at its EXP-0164 monitor seconds on the same world-episode
(the same compute; that run's rule `spend_cutoff`), the student's at that x `STUDENT_RATIO` (the student's V-12 price
over the base stack's, EXP-0169), each + the recording at 42; work = max(CPU-s / workers, the longest); estimate =
(work + setup) x vCPU; guard = 1.5 x estimate; it runs when the guard is inside `ALLOWANCE`; stop = 1.5 x work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from . import rb_receipts_v_read as rv
from . import rb_receipts_v_read42 as r42
from . import rb_teacher_read as tr

DRIVER = "tokenomics.eval.rb_transfer42_read"
FORMAT = "rb-transfer42-read-v1"
REPO = tr.REPO
DATASET = "EXP-0170-transfer42"
N_PLAYS = 9
S2 = "experiments/EXP-0169-rb-dagger-level/artifacts/amend2/read/models/s2.pt"
S2_V12 = "experiments/EXP-0169-rb-dagger-level/artifacts/amend2/read/plays/v12_s2.jsonl"
EXP0166_ROWS = r42.EXP0166_ROWS
EXP0166_42_ROWS = "experiments/EXP-0166-rb-receipts-v-read/artifacts/run42/read/rows.jsonl"
EXP0164_BASE = "experiments/EXP-0164-rb-dagger/artifacts/run/monitor/base.jsonl"
DECODE = "acc:exp"
STACKS = ("s2", "base")
STUDENT_RATIO = 19.208342541999997 / 13.174836935000002  # EXP-0169's V-12 prices: the student's over the base stack's
RECORD_42_S = r42.RECORD_42_S
ALLOWANCE = 2.5  # rebuild ruling 70: from stage 3's 4.51
SETUP_S = 145
STOP_FACTOR = 1.5
TYPES = {"ccx23": 4, "ccx33": 8}
FLOOR_SE = 3.0
DEATH_STACKS = ("s2",)  # ruling 70 (settled before the freeze): "no play dies" counts the candidate's plays only; a
# base-stack death is named in the reading and goes to the director, the candidate's label unchanged
CLIP_REPORT_LINE = 0.05
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_transfer42_v1.json"
PREREG_SHA256 = "f5feb8ce787f9fb809af25f889e609d0ee35337cc5fa9604e804b27c8f0f9c47"


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jobs(horizon: int = tr.HORIZON) -> list[dict]:
    """EXP-0166's nine 42-producer world-episodes (its 42 step's jobs), one play per stack."""
    out = []
    for j in r42.jobs_for(tr.sample(), horizon, tr.combination()):
        for stack in STACKS:
            out.append(j | {"job_id": f"{stack}|{rv._key(j)}", "stack": stack, "kind": "transfer42", "arm": stack})
    return out


def _env_for(job: Mapping[str, Any]) -> Any:
    from ..train import rb_dagger_level as L

    return L.env_for(job)


def play_job(args: tuple[dict, str]) -> dict[str, Any]:
    """One play, recorded: the base stack (`rb_dagger.play_monitor`) or `s2` (EXP-0169 amendment 2's labelled play with
    the labels off: its intent recorded)."""
    from ..train import rb_dagger as dg
    from ..train import rb_dagger_level_amend2 as A2
    from . import rb_teacher_grid as gr
    from .events import rb_record as rr
    from .events import record as erec

    job, out = args
    if job["stack"] == "s2":
        with A2.own_state_heads():
            import tokenomics.train.rb_dagger_level_amend as A

            saved = A.DATASET
            A.DATASET = DATASET
            try:
                row = A.play_labelled((job, str(REPO / S2), DECODE, out, "transfer42", False))
            finally:
                A.DATASET = saved
        return row | {"job_id": job["job_id"], "stack": "s2"}
    envs: list = []
    saved = gr._env_for
    gr._env_for = _env_for
    try:
        with rr.recorded(envs):
            row = dg.play_monitor(job | {"models": None})
    finally:
        gr._env_for = saved
    eid = erec.episode_id(DATASET, job["job_id"])
    work = Path(out) / "event_work" / str(eid)
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=DATASET, job_key=job["job_id"], arm="base",
                                          world=job["world"], world_seed=int(job["entry"]["world_seed"]),
                                          seed=int(job["episode"]), horizon=int(job["horizon"]),
                                          seconds=float(row.get("seconds") or 0.0)))
    return row | {"job_id": job["job_id"], "stack": "base", "es_episode_id": str(eid), "es_work": str(work)}


# --- references ---


def references(root: Path = REPO) -> dict[str, dict[str, Mapping[str, Any]]]:
    """At 42: R (EXP-0166's members, the best per world-episode), the present teacher (EXP-0166), the labeller
    (`invest:utilg`, EXP-0166's 42 step); the base stack's EXP-0164 monitor rows (prices only)."""
    rows166 = [r for r in tr._read(root / EXP0166_ROWS) if not r["job_id"].startswith(rv.CUTOFF_PREFIX)]
    mem42 = [r for r in rows166 if r["arm"].startswith("ref:") and int(r["size"]) == 42]
    size_of = {rv._key(r): 42 for r in mem42}
    return {"R": rv._stack_rows(mem42, size_of)["R"],
            "present": {rv._key(r): r for r in rows166 if r["arm"] == rv.PRESENT and int(r["size"]) == 42},
            "labeller": {rv._key(r): r for r in tr._read(root / EXP0166_42_ROWS) if r["arm"] == rv.STAGE_B},
            "base_price": {rv._key(r): r for r in tr._read(root / EXP0164_BASE) if int(r["size"]) == 42}}


def plan_problems(js: Sequence[Mapping[str, Any]], dry: bool = False) -> list[str]:
    refs = references()
    keys = {rv._key(j) for j in js}
    out = []
    if not dry:
        if len(keys) != N_PLAYS or len(js) != N_PLAYS * len(STACKS):
            out.append(f"{len(keys)} world-episodes, not {N_PLAYS}")
        for name in ("R", "present", "labeller", "base_price"):
            miss = sorted(keys - set(refs[name]))
            if miss:
                out.append(f"no {name} row for {miss[:3]}")
    return out


# --- the reading ---


def _metric(r: Mapping[str, Any], name: str) -> float | None:
    from ..train import rb_dagger as dg

    if name == "held":
        v = (r.get("gate_row") or {}).get("holding_units_per_cycle")
        return None if v is None else float(v)
    return dg._metric(r, name)


def guards(rows: Mapping[str, Mapping[str, Any]], keys: Sequence[str]) -> dict[str, Any]:
    from ..train import rb_dagger as dg

    out: dict[str, Any] = {}
    for g in (*dg.GUARD_KEYS, "held"):
        vs = [_metric(rows[k], g) for k in keys if k in rows]
        vs = [float(v) for v in vs if v is not None]
        out[g] = fmean(vs) if vs else None
    return out


def compare(a: Mapping[str, Mapping[str, Any]], c: Mapping[str, Mapping[str, Any]], keys: Sequence[str]
            ) -> dict[str, Any]:
    from ..train import rb_dagger as dg

    ks = [k for k in keys if k in a and k in c]
    p = dg.paired(a, c, ks)
    ta, tc = sum(float(a[k]["units"]) for k in ks), sum(float(c[k]["units"]) for k in ks)
    per = {}
    for k in ks:
        per.setdefault(k.split("|")[0], []).append(float(a[k]["units"]) - float(c[k]["units"]))
    return p | {"units_ratio": ta / tc if tc else None, "world_episodes": len(ks),
                "worlds_ahead": sum(fmean(v) > 0 for v in per.values())}


def clip_shares(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Per network column the share of the student's decisions beyond the clip, pooled over plays (row-weighted)."""
    hit: dict[str, float] = {}
    n: dict[str, int] = {}
    for r in rows:
        rep = r.get("clip") or {}
        for block, shares in (rep.get("share") or {}).items():
            m = int((rep.get("rows") or {}).get(block, 0))
            for c, v in enumerate(shares):
                key = f"{block}[{c}]"
                hit[key] = hit.get(key, 0.0) + float(v) * m
                n[key] = n.get(key, 0) + m
    return {k: hit[k] / n[k] for k in hit if n[k]}


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], v12: Sequence[Mapping[str, Any]],
            dry: bool = False) -> dict[str, Any]:
    refs = references()
    by_id = {r["job_id"]: r for r in rows}
    invalid = [f"{j['job_id']}: no row" for j in plan if j["job_id"] not in by_id]
    if not dry:
        for r in rows:
            ref = refs["present"].get(rv._key(r))
            if ref is None or (ref["demand_digest"], ref["shock_digest"]) != (r["demand_digest"], r["shock_digest"]):
                invalid.append(f"{r['job_id']}: digests differ from the present teacher's row (or none)")
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid}
    if invalid:
        return doc
    st = {s: {rv._key(r): r for r in rows if r["stack"] == s} for s in STACKS}
    cells: dict[str, list[str]] = {}
    for j in plan:
        if j["stack"] == "s2":
            cells.setdefault(tr.cell_of(j["part"], j["regime"]), []).append(rv._key(j))
    deaths = sorted(r["job_id"] for r in rows if r["dead"] and r["stack"] in DEATH_STACKS)
    other_deaths = sorted(r["job_id"] for r in rows if r["dead"] and r["stack"] not in DEATH_STACKS)
    calm = compare(st["s2"], refs["R"], cells.get(tr.cell_of("V", "calm"), []))
    failing = ([f"deaths: {deaths}"] if deaths else []) + \
        ([f"s2 behind R in V calm (d {calm['d']:.1f}, SE {calm['se']:.1f})"] if calm["label"] == "short" else []) + \
        (["V calm undefined"] if calm["label"] == "undefined" else [])
    reported = {}
    for c, ks in sorted(cells.items()):
        reported[c] = {"vs_R": compare(st["s2"], refs["R"], ks), "vs_labeller": compare(st["s2"], refs["labeller"], ks),
                       "vs_present": compare(st["s2"], refs["present"], ks), "vs_base": compare(st["s2"], st["base"], ks),
                       "guards": {"s2": guards(st["s2"], ks), "R": guards(refs["R"], ks),
                                  "labeller": guards(refs["labeller"], ks), "base": guards(st["base"], ks)},
                       "bids_past_slots": {s: sum(int((st[s][k].get("probe") or {}).get("bids_past_slots", 0))
                                                  for k in ks if k in st[s]) for s in STACKS}}
    c42, c12 = clip_shares(list(st["s2"].values())), clip_shares(v12)
    clip = {k: {"at_42": round(v, 4), "at_12": round(c12.get(k, 0.0), 4)} for k, v in sorted(c42.items())
            if v > CLIP_REPORT_LINE or c12.get(k, 0.0) > CLIP_REPORT_LINE}
    return doc | {"reading": "transfers" if not failing else "does_not_transfer", "failing": failing,
                  "deciding": {"calm_vs_R": calm, "cell": tr.cell_of("V", "calm"), "deaths": deaths},
                  "base_stack_deaths": other_deaths, "to_director": bool(other_deaths), "reported": reported, "clip_42_vs_12": clip,
                  "expansion": {k: r.get("expansion") for k, r in st["s2"].items()},
                  "note": "42 producers; the students trained at 12 only; V calm decides (4 worlds), the shocked cells "
                          "reported"}


# --- size ---


def price(job: Mapping[str, Any], base_price: Mapping[str, Mapping[str, Any]]) -> float:
    b = base_price.get(rv._key(job))
    s = float(b["seconds"]) if b else max(float(x["seconds"]) for x in base_price.values())
    return s * (STUDENT_RATIO if job["stack"] == "s2" else 1.0) + RECORD_42_S


def size_plan(js: Sequence[Mapping[str, Any]], type_: str = "ccx23") -> dict[str, Any]:
    bp = references()["base_price"]
    w = TYPES[type_]
    cs = [STOP_FACTOR * price(j, bp) for j in js]
    work = max(sum(cs) / w, max(cs)) + 60.0  # + the dataset's finish and the replay of the shortest play
    est = (work + SETUP_S) * w / 3600
    guard = STOP_FACTOR * est
    return {"run": guard <= ALLOWANCE, "type": type_, "workers": w, "plays": len(cs), "cpu_s": round(sum(cs), 1),
            "longest_s": round(max(cs), 1), "work_s": round(work, 1), "estimate_vcpu_h": round(est, 3),
            "guard_vcpu_h": round(guard, 2), "stop_s": int(STOP_FACTOR * work), "allowance": ALLOWANCE,
            "events": True, "rule": "DIAGNOSTICS 61: each play at 1.5 x its measured price (EXP-0164's base-stack "
                                    "seconds, x the student ratio for s2) + the recording; guard = 1.5 x estimate"}


# --- run ---


def run(out: Path, js: Sequence[dict], workers: int, source_commit: str, dry: bool) -> int:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from .events import rb_record as rr
    from .events import replay, store

    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps([j["job_id"] for j in js]) + "\n")
    (out / "plan_horizon.json").write_text(json.dumps(int(js[0]["horizon"])) + "\n")
    rows_path = out / "rows.jsonl"
    done = {r["job_id"] for r in tr._read(rows_path)}
    bp = references()["base_price"]
    todo = sorted([j for j in js if j["job_id"] not in done], key=lambda j: -price(j, bp))
    ev = out / "events"
    ev.mkdir(parents=True, exist_ok=True)
    if workers <= 1:
        for j in todo:
            tr._append_row(rows_path, play_job((j, str(ev))))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            for f in as_completed([ex.submit(play_job, (j, str(ev))) for j in todo]):
                tr._append_row(rows_path, f.result())
    rows = tr._read(rows_path)
    segs = rr.Segments(ev, DATASET)
    pend = [(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows if Path(r["es_work"]).exists()]
    if pend:
        segs.close(pend)
    man = segs.finish(source_commit)
    con = store.connect()
    problems = [f"dataset: {x}" for x in store.verify(con, ev / "dataset", man)]
    store.attach_views(con, str(ev / "dataset"))
    short = min((r for r in rows if r["stack"] == "base"), key=lambda r: float(r.get("seconds") or 0.0))
    eid = int(short["es_episode_id"])
    tables = replay.load_tables(con, eid)
    replayed, row = replay.replay_episode(tables)
    bad = replay.compare_rows({t: store.read_table(con, t, eid) for t in replay.ev.TABLES}, replayed)
    diff = replay.compare_episode_row(tables["episodes"][0]["row"], row)
    if bad or diff:
        problems.append(f"the replay of {short['job_id']} differs")
    v12 = tr._read(REPO / S2_V12)
    doc = reading(rows, js, v12, dry)
    if problems:
        doc |= {"status": "invalid", "invalid": list(doc.get("invalid") or []) + problems}
    doc |= {"dry_run": dry, "source_commit": source_commit, "events": {"manifest_sha256": store.manifest_sha256(man),
                                                                       "verify": "MATCH" if not problems else problems,
                                                                       "replay": {"job_id": short["job_id"],
                                                                                  "exact": not bad and not diff}}}
    (out / "reading.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    return 0 if doc["status"] == "valid" else 2


def recompute(out: Path) -> int:
    """The reading rebuilt from `rows.jsonl` and the saved plan: MATCH 0 / MISMATCH 2."""
    old = json.loads((out / "reading.json").read_text())
    ids = set(json.loads((out / "plan.json").read_text()))
    js = [j for j in jobs(int(json.loads((out / "plan_horizon.json").read_text()))) if j["job_id"] in ids]
    new = reading(tr._read(out / "rows.jsonl"), js, tr._read(REPO / S2_V12), bool(old.get("dry_run")))
    keys_ = ("reading", "failing", "deciding", "reported", "clip_42_vs_12")
    diff = [k for k in keys_ if json.dumps(new.get(k), sort_keys=True, default=str) !=
            json.dumps(old.get(k), sort_keys=True, default=str)]
    print("MATCH" if not diff else f"MISMATCH {diff}")
    return 0 if not diff else 2


# --- pre-registration ---


def document() -> dict[str, Any]:
    from ..train import rb_dagger as dg
    from ..train import rb_dagger_level_amend2 as A2

    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    return {"format": "rb-prereg-transfer42-v1", "driver": DRIVER, "ruling": "rebuild ruling 70 (the director)",
            "method": __doc__, "stacks": list(STACKS), "decode": DECODE, "n_plays": N_PLAYS, "floor_se": FLOOR_SE,
            "dataset": DATASET, "allowance_vcpu_h": ALLOWANCE, "student_ratio": STUDENT_RATIO,
            "record_42_s": RECORD_42_S, "setup_s": SETUP_S, "stop_factor": STOP_FACTOR,
            "clip_report_line": CLIP_REPORT_LINE, "death_stacks": list(DEATH_STACKS),
            "inputs": {p: _sha(REPO / p) for p in (S2, S2_V12, EXP0166_ROWS, EXP0166_42_ROWS, EXP0164_BASE)}
            | {dg.BASE_MODELS: dg.BASE_MODELS_SHA256},
            "pins": {"rb_dagger_level_amend2": A2.PREREG_SHA256, "rb_receipts_v_read42": r42.PREREG_SHA256},
            "module_sha256": {"rb_dagger_level_amend2": _sha(Path(A2.__file__)),
                              "rb_receipts_v_read42": _sha(Path(r42.__file__))},
            "x86": True, "source_sha256": hashlib.sha256(body.encode()).hexdigest()}


def prereg_problems() -> list[str]:
    if not PREREG_SHA256 or not PREREG.exists():
        return [f"{PREREG.name} is not pinned"]
    raw = PREREG.read_bytes()
    out = [] if hashlib.sha256(raw).hexdigest() == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(raw), document()
    return out + [f"{PREREG.name}: {k} differs" for k in sorted(set(doc) | set(want)) if doc.get(k) != want.get(k)]


def freeze() -> str:
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", default="", help="dry run: world names")
    ap.add_argument("--episodes", type=int, default=0, help="dry run: episodes per world")
    ap.add_argument("--horizon", type=int, default=tr.HORIZON)
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        print("[transfer42] refused: --out-dir is required", file=sys.stderr)
        return 2
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stale = out / f"{a.mode}.exit"
    if stale.exists():
        stale.unlink()

    def exit_(code: int, err: str = "") -> int:
        tmp = out / f"{a.mode}.exit.tmp"
        tmp.write_text(json.dumps({"format": FORMAT + "-exit", "exit_code": code, "error": err, "host": platform.node(),
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        tmp.replace(out / f"{a.mode}.exit")
        return code

    try:
        if a.mode == "recompute":
            return exit_(recompute(out))
        from ..train import rb_dagger_level as L
        from ..train import rb_dagger_level_amend as A
        from ..train import rb_dagger_level_amend2 as A2

        if not a.dry_run:
            problems = prereg_problems() + A2.prereg_problems() + A.prereg_problems() + L.prereg_problems() + \
                L.copied_problems() + r42.prereg_problems()
            if a.worlds or a.episodes or a.horizon != tr.HORIZON:
                problems.append("a filter needs --dry-run")
            if a.mode == "run" and len(a.source_commit) != 40:
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                raise ValueError("; ".join(problems))
        js = jobs(a.horizon)
        if a.worlds:
            want = set(a.worlds.split(","))
            js = [j for j in js if j["world"] in want]
        if a.episodes:
            keep: dict[str, list] = {}
            for j in js:
                keep.setdefault(j["world"], [])
                if j["episode"] not in keep[j["world"]] and len(keep[j["world"]]) < a.episodes:
                    keep[j["world"]].append(j["episode"])
            js = [j for j in js if j["episode"] in keep[j["world"]]]
        pp = plan_problems(js, dry=a.dry_run)
        if pp:
            raise ValueError("; ".join(pp))
        if a.mode == "size":
            plan = size_plan(js, a.type) | {"prereg_sha256": PREREG_SHA256}
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            return exit_(0 if plan["run"] else 3)
        return exit_(run(out, js, a.workers, a.source_commit, a.dry_run))
    except ValueError as exc:
        print(f"[transfer42] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
