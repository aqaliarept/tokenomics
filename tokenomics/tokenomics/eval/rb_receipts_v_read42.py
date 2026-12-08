"""EXP-0166's 42-producer step (rebuild ruling 63): the stage-B teacher's (`invest:utilg`, ruling 53's labeller) nine
42-producer plays on V and the shocked panel, cut from EXP-0166 under option (a), under the world rules of new world sets
(`spend_receipts` + `fund_use = asked`, ADR-0076). A separate frozen step: EXP-0166's driver (`rb_receipts_v_read`,
pre-registration 7a96a4d8) is pinned with its data and run by import, unchanged; this step adds exactly these nine
plays, their event record and their reading.

- **Jobs:** EXP-0166's sample (`rb_teacher_read.sample`), the 42-producer `teacher` jobs of `rb_teacher_read.jobs_for`
  as the stage-B teacher (`rb_receipts_v_read.jobs_for`'s form for a `teacher_b` job), under `asked`; checked before
  any play: the nine world-episodes are EXP-0163's stage-B 42 plays and EXP-0166's present-teacher 42 plays.
- **Play:** `rb_receipts_v_read.play` (the signal checked at reset, the fund probe), every play recorded (the
  events-first rule; dataset `DATASET`, finished with its manifest; the shortest play replayed from the dataset and
  exact: the record's check, as EXP-0166's twins are at 12, none played at 42).
- **Validity (a miss = `invalid`, exit 2):** every job has one row; the system ran `asked`; each row's demand and shock
  digests equal EXP-0163's stage-B row and EXP-0166's present-teacher row of the same world-episode; the replay exact.
- **The reading:** ruling 53's **death clause at 42** (`rb_stageb_read.death_clause` over these rows with EXP-0166's
  42-producer member and present-teacher rows): `holds` -> the labeller stands; a stage-B death where R's member or the
  present teacher survived -> **`to_director`** (before any DAgger freeze). Reported, never deciding: per 42 cell the
  stage-B teacher against R and against the present teacher (units per world-episode, by world, SE, worlds ahead, ratio,
  end working capacity) and against its own `spend_cutoff` rows (EXP-0163); the fund tables.
- **Size:** each play at its own measured seconds in EXP-0163 (the same world-episode, `spend_cutoff`; 10,360 CPU-s,
  the longest 3,003 s) + the recording at 42 (`RECORD_42_S`); work = max(CPU-s / workers, the longest);
  estimate = (work + setup) x vCPU; guard = min(1.5 x estimate, `ALLOWANCE` - the billed base); it runs when the guard
  covers the estimate (else to the superviser); stop = the guard's seconds.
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
from statistics import fmean, stdev
from typing import Any

from . import rb_receipts_v_read as rv
from . import rb_stageb_read as sb
from . import rb_teacher_read as tr

DRIVER = "tokenomics.eval.rb_receipts_v_read42"
FORMAT = "rb-receipts-v-read42-v1"
REPO = tr.REPO
SIGNAL = "asked"  # ADR-0076, EXP-0166's pre-registered form
DATASET = "EXP-0166-v-read-42"
EXP0166_ROWS = "experiments/EXP-0166-rb-receipts-v-read/artifacts/run/read/rows.jsonl"
EXP0163_ROWS = rv.EXP0163_ROWS[0]
N_PLAYS = 9
ALLOWANCE = 5.81  # rebuild ruling 63: what is left of EXP-0166's 9 (stage 4) after its run (9 - 1.140 - 2.046)
SETUP_S = 145
STOP_FACTOR = 1.5
TYPES = {"ccx23": 4, "ccx33": 8}
RECORD_42_S = 1.65 * (42 / 12) * 2  # 59.1's measured recording cost per 12-producer episode at horizon 100, x size x 2
FLOOR_SE = 3.0
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_receipts_v_read42_v1.json"
PREREG_SHA256 = "0d0c710fdfb295535625c8d8d2f9f157bf3001f564609ad35cdddc437d04155e"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def jobs_for(s: Sequence[Mapping[str, Any]], horizon: int, combo: str) -> list[dict]:
    out = []
    for j in tr.jobs_for(s, horizon, combo, (rv.PRESENT,)):
        if j["kind"] == "teacher" and int(j["size"]) == 42:
            out.append(rv._with_signal(j | {"job_id": f"{rv.STAGE_B}|{rv._key(j)}", "kind": "teacher_b",
                                            "arm": rv.STAGE_B}, SIGNAL))
    return out


def references(root: Path = REPO) -> tuple[dict[str, Mapping[str, Any]], list[dict]]:
    """EXP-0163's stage-B rows by job id; EXP-0166's rows (members and the present teacher)."""
    b = {r["job_id"]: r for r in tr._read(root / EXP0163_ROWS) if r["arm"] == rv.STAGE_B}
    return b, [r for r in tr._read(root / EXP0166_ROWS) if not r["job_id"].startswith(rv.CUTOFF_PREFIX)]


def plan_problems(js: Sequence[Mapping[str, Any]], root: Path = REPO, dry: bool = False) -> list[str]:
    b, rows166 = references(root)
    out = []
    keys = {rv._key(j) for j in js}
    if not dry:
        if len(js) != N_PLAYS:
            out.append(f"{len(js)} plays, not {N_PLAYS}")
        if {j["job_id"] for j in js} != {k for k, r in b.items() if int(r["size"]) == 42}:
            out.append("the plays are not EXP-0163's stage-B 42 plays")
        if keys != {rv._key(r) for r in rows166 if r["arm"] == rv.PRESENT and int(r["size"]) == 42}:
            out.append("the plays are not EXP-0166's present-teacher 42 world-episodes")
    return out


# --- play ---


def play_job(args: tuple[dict, str | None]) -> dict[str, Any]:
    """`rb_receipts_v_read.play` under the event record (`rb_receipts_v_read.play_job`'s form, every play recorded)."""
    from .events import rb_record as rr
    from .events import record as erec

    job, events = args
    if events is None:
        return rv.play(job)
    envs: list = []
    with rr.recorded(envs):
        row = rv.play(job)
    eid = erec.episode_id(DATASET, job["job_id"])
    work = Path(events) / "event_work" / str(eid)
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=DATASET, job_key=job["job_id"], arm=job["arm"],
                                          world=job["world"], world_seed=int(job["entry"]["world_seed"]),
                                          seed=int(job["episode"]), horizon=int(job["horizon"]),
                                          seconds=float(row.get("seconds") or 0.0)))
    return row | {"es_episode_id": str(eid), "es_work": str(work)}


def price(job: Mapping[str, Any], b: Mapping[str, Mapping[str, Any]]) -> float:
    r = b.get(job["job_id"])
    return (float(r["seconds"]) if r else max(float(x["seconds"]) for x in b.values())) + RECORD_42_S


def pool(js: Sequence[dict], workers: int, rows_path: Path, events: Path, source_commit: str) -> dict[str, Any]:
    """Rows as plays complete, longest first (resumable); the dataset finished; the shortest play replayed exactly."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from .events import rb_record as rr
    from .events import replay, store

    b, _ = references()
    done = {r["job_id"] for r in tr._read(rows_path)}
    todo = sorted([j for j in js if j["job_id"] not in done], key=lambda j: -price(j, b))
    events.mkdir(parents=True, exist_ok=True)
    segs = rr.Segments(events, DATASET)
    ev = str(events)
    if workers <= 1:
        for j in todo:
            tr._append_row(rows_path, play_job((j, ev)))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            for f in as_completed([ex.submit(play_job, (j, ev)) for j in todo]):
                tr._append_row(rows_path, f.result())
    rows = tr._read(rows_path)
    pend = [(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows if Path(r["es_work"]).exists()]
    if pend:
        segs.close(pend)
    man = segs.finish(source_commit) if pend or not (events / "manifest.json").exists() else \
        json.loads((events / "manifest.json").read_text())
    con = store.connect()
    data = events / "dataset"
    problems = [f"dataset: {x}" for x in store.verify(con, data, man)]
    store.attach_views(con, str(data))
    short = min(rows, key=lambda r: float(r.get("seconds") or 0.0))
    eid = int(short["es_episode_id"])
    tables = replay.load_tables(con, eid)
    replayed, row = replay.replay_episode(tables)
    bad = replay.compare_rows({t: store.read_table(con, t, eid) for t in replay.ev.TABLES}, replayed)
    diff = replay.compare_episode_row(tables["episodes"][0]["row"], row)
    if bad or diff:
        problems.append(f"the replay of {short['job_id']} differs")
    return {"manifest_sha256": store.manifest_sha256(man), "episodes": len(rows), "problems": problems,
            "replay": {"job_id": short["job_id"], "exact": not bad and not diff}}


# --- the reading ---


def _paired(a: Mapping[str, Mapping[str, Any]], c: Mapping[str, Mapping[str, Any]], keys: Sequence[str]
            ) -> dict[str, Any]:
    by: dict[str, list[float]] = {}
    for k in keys:
        if k in a and k in c:
            by.setdefault(k.split("|")[0], []).append(float(a[k]["units"]) - float(c[k]["units"]))
    d = [fmean(v) for v in by.values()]
    n = len(d)
    if not n:
        return {"worlds": 0}
    m = fmean(d)
    se = stdev(d) / n ** 0.5 if n >= 2 else None
    ks = [k for k in keys if k in a and k in c]
    ta, tc = sum(float(a[k]["units"]) for k in ks), sum(float(c[k]["units"]) for k in ks)
    caps = [sb._ratio(sb._cap(a[k]), sb._cap(c[k])) for k in ks]
    caps = [x for x in caps if x is not None]
    return {"d": m, "se": se, "floor": None if se is None else FLOOR_SE * se, "worlds": n,
            "worlds_ahead": sum(x > 0 for x in d), "world_episodes": len(ks), "units_ratio": ta / tc if tc else None,
            "cap_end_ratio_mean": fmean(caps) if caps else None,
            "label": "undefined" if se is None else "ahead" if m > FLOOR_SE * se else "behind" if m < -FLOOR_SE * se
            else "level"}


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], dry: bool = False) -> dict[str, Any]:
    """Validity, ruling 53's death clause at 42 (deciding: `holds` or `to_director`), the reported comparisons."""
    from . import rb_fund_signal_read as fsr

    b, rows166 = references()
    by_id = {r["job_id"]: r for r in rows}
    invalid = [f"{j['job_id']}: no row" for j in plan if j["job_id"] not in by_id]
    invalid += [f"{r['job_id']}: ran {r.get('mechanism_in_force')!r}" for r in rows
                if r.get("mechanism_in_force") != SIGNAL]
    present = {rv._key(r): r for r in rows166 if r["arm"] == rv.PRESENT and int(r["size"]) == 42}
    if not dry:
        for r in rows:
            for ref in (b.get(r["job_id"]), present.get(rv._key(r))):
                if ref is None or (ref["demand_digest"], ref["shock_digest"]) != (r["demand_digest"],
                                                                                   r["shock_digest"]):
                    invalid.append(f"{r['job_id']}: digests differ from a reference row (or none)")
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid}
    if invalid:
        return doc
    mem42 = [r for r in rows166 if r["arm"].startswith("ref:") and int(r["size"]) == 42]
    death = sb.death_clause(list(rows) + mem42 + list(present.values()), present, plan)
    stage_b = {rv._key(r): r for r in rows}
    size_of = {rv._key(r): 42 for r in list(rows) + mem42}
    r_rows = rv._stack_rows(mem42, size_of)["R"]
    cut = {rv._key(r): r for r in b.values() if int(r["size"]) == 42}
    cells: dict[str, Any] = {}
    for j in plan:
        cells.setdefault(tr.cell_of(j["part"], j["regime"]), []).append(rv._key(j))
    reported = {c: {"vs_R": _paired(stage_b, r_rows, ks), "vs_present": _paired(stage_b, present, ks),
                    "vs_own_spend_cutoff": _paired(stage_b, cut, ks)} for c, ks in sorted(cells.items())}
    sel = [r for r in rows if "fund" in r]
    return doc | {"death_clause": death, "decision": "labeller_stands" if death["holds"] else "to_director",
                  "deaths": sorted(rv._key(r) for r in rows if r["dead"]), "reported": reported,
                  "fund_table": fsr.fund_table(sel) if sel else None,
                  "note": "42 producers, the stage-B teacher under asked; the death clause decides (a death goes to the "
                          "director before any DAgger freeze); the comparisons are reported"}


# --- size, pre-registration, run ---


def size_plan(js: Sequence[Mapping[str, Any]], billed: float, type_: str = "ccx23") -> dict[str, Any]:
    b, _ = references()
    w = TYPES[type_]
    cs = [price(j, b) for j in js]
    work = max(sum(cs) / w, max(cs))
    est = (work + SETUP_S) * w / 3600
    guard = min(STOP_FACTOR * est, ALLOWANCE - billed)
    ok = guard >= est
    return {"run": ok, "reason": None if ok else f"guard {guard:.2f} below the estimate {est:.2f}", "type": type_,
            "workers": w, "plays": len(cs), "cpu_s": round(sum(cs), 1), "longest_s": round(max(cs), 1),
            "work_s": round(work, 1), "estimate_vcpu_h": round(est, 3), "guard_vcpu_h": round(guard, 2),
            "stop_s": int(guard * 3600 / w - SETUP_S), "allowance": ALLOWANCE, "billed_before": billed,
            "rule": "each play at its EXP-0163 seconds + the recording; guard = min(1.5 x estimate, allowance - billed)"}


def document() -> dict[str, Any]:
    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    return {"format": "rb-prereg-receipts-v-read42-v1", "driver": DRIVER,
            "ruling": "rebuild ruling 63 (the director): EXP-0166's next step, the stage-B teacher at 42",
            "method": __doc__, "signal": SIGNAL, "dataset": DATASET, "plays": N_PLAYS, "allowance_vcpu_h": ALLOWANCE,
            "record_42_s": RECORD_42_S, "setup_s": SETUP_S, "stop_factor": STOP_FACTOR, "floor_se": FLOOR_SE,
            "exp0166_prereg": rv.PREREG_SHA256, "stageb_prereg": sb.PREREG_SHA256,
            "adds": "exactly the nine 42-producer stage-B plays EXP-0166 cut (option (a)), their event record and "
                    "their reading; nothing of EXP-0166's run is played again or edited",
            "inputs": {EXP0163_ROWS: _sha(REPO / EXP0163_ROWS), EXP0166_ROWS: _sha(REPO / EXP0166_ROWS)},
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


def run(out: Path, js: Sequence[dict], workers: int, events: Path, source_commit: str, dry: bool) -> int:
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    plan = rv.plan_doc(js)
    rj = out / "run.json"
    pins = {"prereg_sha256": PREREG_SHA256, "source_commit": source_commit, "dry_run": dry,
            "host_arch": platform.machine(), "dataset": DATASET}
    if rj.exists() and json.loads(rj.read_text()) != {"format": FORMAT, "pins": pins, "plan": plan}:
        raise ValueError(f"{out} holds a run with other pins; refusing to resume")
    rj.write_text(json.dumps({"format": FORMAT, "pins": pins, "plan": plan}, indent=1, sort_keys=True) + "\n")
    data = pool(js, workers, rows_path, events, source_commit)
    rd = reading(tr._read(rows_path), plan, dry) | {"events": data}
    if data["problems"]:
        rd = rd | {"status": "invalid", "invalid": rd.get("invalid", []) + data["problems"]}
    if dry:
        rd["note_dry"] = "dry run: not a reading"
    (out / "reading.json").write_text(json.dumps(rd, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({k: rd.get(k) for k in ("status", "invalid", "decision", "deaths")}, default=str)[:2000])
    return 0 if rd["status"] == "valid" else 2


def recompute(out: Path) -> int:
    rj = json.loads((out / "run.json").read_text())
    old = json.loads((out / "reading.json").read_text())
    new = reading(tr._read(out / "rows.jsonl"), rj["plan"], rj["pins"]["dry_run"]) | {"events": old.get("events")}
    for k in ("note_dry",):
        if k in old:
            new[k] = old[k]
    if old.get("events", {}).get("problems"):
        new = new | {"status": "invalid", "invalid": new.get("invalid", []) + old["events"]["problems"]}
    same = json.dumps(new, sort_keys=True, default=str) == json.dumps(old, sort_keys=True, default=str)
    print("MATCH" if same else "MISMATCH")
    return 0 if same else 2


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--events", help="the event dataset's directory (default: <out-dir>/../events)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--billed-vcpu-h", type=float, default=0.0)
    ap.add_argument("--sizes", help="run: the sizes.json of --mode size (a real run)")
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", help="dry run: first n worlds per size or part, e.g. 42:1")
    ap.add_argument("--episodes", type=int, help="dry run: the first n episodes of each world")
    ap.add_argument("--horizon", type=int, default=tr.HORIZON)
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        print("[rb_receipts_v_read42] refused: --out-dir is required", file=sys.stderr)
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
        if not a.dry_run:
            problems = prereg_problems() + rv.prereg_problems() + sb.prereg_problems() + tr.prereg_problems()
            if a.worlds or a.episodes or a.horizon != tr.HORIZON:
                problems.append("a filter needs --dry-run")
            if a.mode == "run" and len(a.source_commit) != 40:
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                raise ValueError("; ".join(problems))
        s = tr.select(tr.sample(), tr._parse_worlds(a.worlds), a.episodes)
        js = jobs_for(s, a.horizon, tr.combination())
        if not js:
            raise ValueError("the filters leave no 42-producer play")
        pp = plan_problems(js, dry=a.dry_run)
        if pp:
            raise ValueError("; ".join(pp))
        if a.mode == "size":
            plan = size_plan(js, a.billed_vcpu_h, a.type) | {"prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run}
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            return exit_(0 if plan["run"] else 3, plan["reason"] or "")
        if not a.dry_run:
            if not a.sizes:
                raise ValueError("a real run needs --sizes")
            sz = json.loads(Path(a.sizes).read_text())
            again = size_plan(js, sz["billed_before"], sz["type"]) | {"prereg_sha256": PREREG_SHA256, "dry_run": False}
            if sz != again or not sz["run"]:
                raise ValueError("sizes.json is not this size rule's on these plays, or says no run")
        events = Path(a.events) if a.events else out.parent / "events42"
        return exit_(run(out, js, a.workers, events, a.source_commit, a.dry_run))
    except ValueError as exc:
        print(f"[rb_receipts_v_read42] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
