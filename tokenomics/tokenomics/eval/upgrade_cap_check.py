"""The upgrade refusal check (rebuild-learned-stack ruling 43), before the teacher read (3.2) launches.

`k5_rf5x` drops every upgrade its plan chooses once the producer would pass the restoration-sustainable max
(`upgrade_cap="exact"`, rf5). The refusal kept r = current / max up, the old run-down statistic; the user's guard now
reads working capacity (ruling 35). This check plays `k5_rf3x_nocap` (`k5_rf5x_nocap` with the refusal off: rf3's
rule at k = 5, nothing else changed) x makeable_split and x MWWk on EXP-0159 attempt 4's 16 T-hard world-episodes
under `headroom`, beside the four present members replayed (capped and uncapped, x both orderers), whose rows must
equal attempt 4's (units, dead, r_end, held; else `invalid`, exit 2). Per present member the chosen upgrades the
refusal dropped are counted (`policy.upgrades_blocked`, read-only).

**The decision rule (pinned before the run, ruling 43).** Per world-episode V = the larger units of the variant's two
members (the member that sets V = the smaller name among ties) and R = the largest of the four present members'
units (attempt 4's R); d = V - R per world, the mean over the 16 and its SE over worlds.
- `ahead`: d > 3 SE, **and** working capacity not lower (the mean over worlds of V's member's capacity at the end over
  R's member's, each ratio min(1, .) not applied: the plain mean of ratios, >= 1.0), **and** deaths not worse (V's
  member deaths <= R's member deaths). Then the variant joins R under its own name, the teacher plays its gates, the
  grid is replayed on T-hard and 3.2 is frozen again; the rows go to the director first and nothing proceeds on that
  branch until the director rules.
- `not_ahead`: otherwise. R and 3.2 stand as frozen (`rb_prereg_teacher_v1` 274187a6); 3.2 launches.
Reported, never deciding: per world V, R, the teacher's units (`forecast|mean|5|0.5`, attempt 4), working capacity
at the end, upgrades and restorations applied, deaths, the dropped upgrades of the present members.

Modes `run` (resumable on the same `--out-dir`) and `recompute` (the reading rebuilt from `rows.jsonl`: MATCH 0 /
MISMATCH 2); each writes `<mode>.exit` as its last act.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
import traceback
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

DRIVER = "tokenomics.eval.upgrade_cap_check"
FORMAT = "rb-upgrade-cap-check-v1"
REPO = Path(__file__).resolve().parents[3]
ATT4 = REPO / "experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-4/teacher"
CHOICE_SHA256 = "1845a64d97bb975f530f40207248ff6c3aa9c60901122f4fdd8798aeb42952b0"
PRESENT = ("ref:makeable_split", "ref:mww_keyed", "ref:nocap:makeable_split", "ref:nocap:mww_keyed")
VARIANT = ("ref:rf3nocap:makeable_split", "ref:rf3nocap:mww_keyed")
TEACHER = "forecast|mean|5|0.5"
NEUTRAL = ("units", "dead", "r_end", "held")
FLOOR_SE = 3.0
HORIZON = 100
AHEAD, NOT_AHEAD = "ahead", "not_ahead"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def att4_rows() -> dict[str, dict]:
    return {r["job_id"]: r for r in _read(ATT4 / "grid" / "rows.jsonl")}


def jobs(horizon: int = HORIZON, n: int | None = None) -> list[dict]:
    from . import rb_teacher_grid as gr

    keep = json.loads((ATT4 / "grid" / "choice.json").read_text())["kept_worlds"]
    es = {e.id: e for e in gr.t_worlds(12, None) + gr.extension_worlds(ATT4)}
    picked = [es[w] for w in keep][:n] if n else [es[w] for w in keep]
    return [gr._job(e, horizon, arm, None, gr.HEADROOM) | {"size": 12, "regime": e.regime}
            for e in picked for arm in VARIANT + PRESENT]


def play(job: dict) -> dict[str, Any]:
    from . import baselines as bl
    from . import rb_teacher_grid as gr
    from .gate_cli import pin_blas

    pin_blas()
    captured: dict[str, Any] = {}
    orig = gr._env_for

    def env_for(j: dict) -> Any:
        captured["env"] = orig(j)
        return captured["env"]

    gr._env_for = env_for
    try:
        row = gr.play(job)
    except Exception:
        return {"job_id": job["job_id"], "error": traceback.format_exc()[-1500:]}
    finally:
        gr._env_for = orig
    base = bl.EXTRA_PRODUCING["entity_planner_buyahead_k5_rf5"]  # rf5's refusal, shared by both present producers
    dropped = int(base.upgrades_blocked.get(captured["env"].system, 0)) if job["arm"] in PRESENT else 0
    rep = row.get("reported") or {}
    return {"job_id": job["job_id"], "arm": job["arm"], "world": job["world"], "episode": job["episode"],
            **{k: row[k] for k in NEUTRAL}, "cap_end": rep.get("cap_end"), "applied": rep.get("applied"),
            "upgrades_dropped": dropped, "seconds": row["seconds"]}


def _key(r: dict) -> str:
    return f"{r['world']}|{r['episode']}"


def reading(rows: Sequence[dict], plan: Sequence[dict], ref: dict[str, dict], check_neutral: bool = True) -> dict:
    """The pinned decision rule over the rows (module docstring)."""
    errors = [r["job_id"] for r in rows if "error" in r]
    got = {r["job_id"]: r for r in rows if "error" not in r}
    missing = [j["job_id"] for j in plan if j["job_id"] not in got]
    invalid = [f"{j}: failed" for j in errors] + [f"{j}: missing" for j in missing]
    diffs = []
    if check_neutral:
        for jid, r in got.items():
            if r["arm"] in PRESENT:
                e = ref.get(jid)
                bad = [k for k in NEUTRAL if e is None or r[k] != e[k]]
                if bad:
                    diffs.append(f"{jid}: {bad}")
    invalid += diffs
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid,
                           "neutrality": {"rows": sum(r["arm"] in PRESENT for r in got.values()), "differences": diffs}}
    if invalid:
        return doc
    by: dict[str, dict[str, dict]] = {}
    for r in got.values():
        by.setdefault(_key(r), {})[r["arm"]] = r
    per = {}
    for k, arms in sorted(by.items()):
        v_arm = min(VARIANT, key=lambda a: (-arms[a]["units"], a))
        r_arm = min(PRESENT, key=lambda a: (-arms[a]["units"], a))
        w, ep = k.split("|")
        t = ref.get(f"{TEACHER}|{w}|{ep}")
        v, r = arms[v_arm], arms[r_arm]
        per[k] = {"V": v["units"], "V_member": v_arm, "R": r["units"], "R_member": r_arm, "d": v["units"] - r["units"],
                  "teacher": t["units"] if t else None, "cap_end_V": v["cap_end"], "cap_end_R": r["cap_end"],
                  "cap_ratio": (v["cap_end"] / r["cap_end"]) if r["cap_end"] else 1.0,
                  "dead_V": v["dead"], "dead_R": r["dead"],
                  "applied": {a: arms[a]["applied"] for a in VARIANT + PRESENT},
                  "upgrades_dropped": {a: arms[a]["upgrades_dropped"] for a in PRESENT}}
    ds = [x["d"] for x in per.values()]
    n = len(ds)
    se = stdev(ds) / n ** 0.5 if n >= 2 else None
    d = fmean(ds) if ds else None
    cap = fmean(x["cap_ratio"] for x in per.values()) if per else None
    deaths_v, deaths_r = sum(x["dead_V"] for x in per.values()), sum(x["dead_R"] for x in per.values())
    ahead = se is not None and d > FLOOR_SE * se and cap >= 1.0 and deaths_v <= deaths_r
    failing = [] if ahead else [c for c, ok in (("d > 3 SE", se is not None and d > FLOOR_SE * se),
                                               ("working capacity not lower", cap is not None and cap >= 1.0),
                                               ("deaths not worse", deaths_v <= deaths_r)) if not ok]
    doc |= {"reading": AHEAD if ahead else NOT_AHEAD, "failing": failing, "world_episodes": n, "d": d, "se": se,
            "floor": FLOOR_SE * se if se is not None else None, "d_over_R": (d / fmean(x["R"] for x in per.values()))
            if per else None, "cap_ratio_mean": cap, "deaths": {"V": deaths_v, "R": deaths_r},
            "worlds_ahead": sum(x["d"] > 0 for x in per.values()),
            "teacher_minus_V_mean": fmean(x["teacher"] - x["V"] for x in per.values()) if per and all(
                x["teacher"] is not None for x in per.values()) else None,
            "upgrades_dropped_total": {a: sum(x["upgrades_dropped"][a] for x in per.values()) for a in PRESENT},
            "applied_total": {a: {k: sum((x["applied"][a] or {}).get(k, 0) for x in per.values())
                                  for k in ("restoration", "upgrade", "inventory_expansion")} for a in VARIANT + PRESENT},
            "per_world": per,
            "leads_to": ("rows to the director first: the variant would join R, the teacher play its gates, the grid "
                         "replay on T-hard, 3.2 freeze again (ruling 43)") if ahead else
                        "R and 3.2 stand as frozen (274187a6): launch 3.2 (ruling 43)"}
    return doc


def _exit(out: Path, mode: str, code: int, error: str = "") -> None:
    t = out / f"{mode}.exit.tmp"
    t.write_text(json.dumps({"format": "rb-upgrade-cap-check-exit-v1", "exit_code": code, "error": error,
                             "host": platform.node(), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    os.replace(t, out / f"{mode}.exit")


def run(out: Path, workers: int, source_commit: str | None, dry_run: bool, horizon: int, n: int | None) -> int:
    if not dry_run:
        if platform.machine() not in ("x86_64", "AMD64"):
            raise ValueError("a real run needs an x86 host")
        if not source_commit or len(source_commit) != 40:
            raise ValueError("a real run needs a 40-hex --source-commit")
        if horizon != HORIZON or n is not None:
            raise ValueError("a filter needs --dry-run")
    if _sha(ATT4 / "grid" / "choice.json") != CHOICE_SHA256:
        raise ValueError("EXP-0159 attempt 4's choice.json is not the pinned sha256 (git lfs pull)")
    plan = jobs(horizon, n)
    pins = {"format": FORMAT, "driver": DRIVER, "dry_run": dry_run, "source_commit": source_commit,
            "horizon": horizon, "worlds": n, "att4_rows_sha256": _sha(ATT4 / "grid" / "rows.jsonl"),
            "jobs": [j["job_id"] for j in plan]}
    rj = out / "run.json"
    if rj.exists() and json.loads(rj.read_text()) != pins:
        raise ValueError("run.json's pins differ: a resume needs the same pins")
    rj.write_text(json.dumps(pins, indent=1) + "\n")
    rp = out / "rows.jsonl"
    rows = _read(rp)
    done = {r["job_id"] for r in rows if "error" not in r}
    todo = [j for j in plan if j["job_id"] not in done]
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=get_context("spawn")) as ex:
        for r in ex.map(play, todo):
            rows.append(r)
            with rp.open("a") as fh:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
    doc = reading(rows, plan, att4_rows(), check_neutral=not dry_run or horizon == HORIZON)
    if dry_run:
        doc["note_dry"] = "dry run: not a reading"
    (out / "reading.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: doc.get(k) for k in ("status", "reading", "failing", "d", "se", "cap_ratio_mean", "deaths")}))
    return 0 if doc["status"] == "valid" else 2


def recompute(out: Path) -> int:
    pins = json.loads((out / "run.json").read_text())
    plan = [{"job_id": j} for j in pins["jobs"]]
    doc = reading(_read(out / "rows.jsonl"), plan, att4_rows(),
                  check_neutral=not pins["dry_run"] or pins["horizon"] == HORIZON)
    if pins["dry_run"]:
        doc["note_dry"] = "dry run: not a reading"
    same = doc == json.loads((out / "reading.json").read_text())
    print("MATCH" if same else "MISMATCH")
    return 0 if same else 2


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "recompute"), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--worlds", type=int, help="dry run: the first n T-hard world-episodes")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.mode}.exit").unlink(missing_ok=True)
    try:
        code = recompute(out) if a.mode == "recompute" else run(out, a.workers, a.source_commit, a.dry_run,
                                                                 a.horizon, a.worlds)
        _exit(out, a.mode, code)
        return code
    except ValueError as e:
        _exit(out, a.mode, 2, str(e))
        print(f"[upgrade_cap_check] refused: {e}")
        return 2
    except Exception:
        _exit(out, a.mode, 1, traceback.format_exc()[-1500:])
        raise


if __name__ == "__main__":
    raise SystemExit(main())
