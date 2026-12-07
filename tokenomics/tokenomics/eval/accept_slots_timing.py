"""The accept turn's slot counts, measured (rebuild-learned-stack ruling 41 item 2; add-sized-investments D12 as the
form and its notes/1.2.md as the play).

A timing play of the reference and the teacher under `headroom`, read-only: per job the largest bid list, carried
reservation list and pending-claim list any producer held at its accept turn (`rb_teacher_grid.LimitProbe`) and the
count past today's slots (`turn_beyond_k`). Worlds: the 16 T-hard world-episodes at 12 producers (EXP-0159 attempt 4's
`kept_worlds`) and, at 42, the first calm T world of each family (first episode). Arms: `k5_rf5x_nocap` x
makeable_split and x MWWk, and the teacher `forecast|mean|5|0.5`. The 42-producer teacher plays first and alone; above
`LONG_42_S` it plays on that one world only. The counts (`slots.json`): per kind twice the largest list seen,
rounded up to a power of two, never below 128 / 96 / 96. They are pinned in an ADR note, not here; the setting is
`accept_slots` (`domain/config.py`). Never a reading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
import traceback
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

DRIVER = "tokenomics.eval.accept_slots_timing"
FORMAT = "rb-accept-slots-v1"
REPO = Path(__file__).resolve().parents[3]
ATT4 = REPO / "experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-4/teacher"
CHOICE_SHA256 = "1845a64d97bb975f530f40207248ff6c3aa9c60901122f4fdd8798aeb42952b0"
ARMS = ("ref:nocap:makeable_split", "ref:nocap:mww_keyed", "forecast|mean|5|0.5")
TEACHER = "forecast|mean|5|0.5"
FLOOR = {"bids": 128, "reservations": 96, "pending": 96}  # the director, 2026-12-07 (add-sized-investments D12)
KINDS = {"bids": "max_bid_list", "reservations": "max_reservation_list", "pending": "max_pending_list"}
LONG_42_S = 600
HORIZON = 100


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def jobs(horizon: int = HORIZON, worlds: dict[int, int] | None = None) -> list[dict]:
    """The plan: 12-producer T-hard world-episodes x the three arms, then the 42-producer worlds x the three arms."""
    from . import rb_teacher_grid as gr

    keep = json.loads((ATT4 / "grid" / "choice.json").read_text())["kept_worlds"]
    es12 = {e.id: e for e in gr.t_worlds(12, None) + gr.extension_worlds(ATT4)}
    picked12 = [es12[w] for w in keep]
    seen: dict[str, Any] = {}
    for e in gr.t_worlds(42, None):
        if e.regime == "calm":
            seen.setdefault(e.family, e)
    picked42 = list(seen.values())
    if worlds is not None:
        picked12, picked42 = picked12[:worlds.get(12, 0)], picked42[:worlds.get(42, 0)]
    out = []
    for size, es in ((12, picked12), (42, picked42)):
        for e in es:
            for arm in ARMS:
                j = gr._job(e, horizon, arm, TEACHER if arm == TEACHER else None, gr.HEADROOM)
                out.append(j | {"size": size, "regime": e.regime})
    return out


def play(job: dict) -> dict[str, Any]:
    from . import rb_teacher_grid as gr
    from .gate_cli import pin_blas

    pin_blas()
    t0 = time.perf_counter()
    try:
        r = gr.play(job)
    except Exception:  # a failed job is a row with its error; the summary refuses on any
        return {"job_id": job["job_id"], "error": traceback.format_exc()[-1500:]}
    lim = r.get("limits") or {}
    return {"job_id": job["job_id"], "world": job["world"], "episode": job["episode"], "arm": job["arm"],
            "size": job["size"], "family": job.get("family"), "units": r["units"], "dead": r["dead"],
            "seconds": round(time.perf_counter() - t0, 3),
            **{k: int(lim.get(v, 0)) for k, v in KINDS.items()},
            "turn_beyond_k": int(lim.get("turn_beyond_k", 0))}


def count(largest: int, floor: int) -> int:
    """Twice the largest list, rounded up to a power of two, never below the floor."""
    return max(floor, 2 ** math.ceil(math.log2(max(1, 2 * largest))))


def summary(rows: Sequence[dict], plan: Sequence[dict]) -> dict[str, Any]:
    errors = [r for r in rows if "error" in r]
    done = {r["job_id"] for r in rows if "error" not in r}
    missing = [j["job_id"] for j in plan if j["job_id"] not in done]
    ok = [r for r in rows if "error" not in r]
    by_size = {str(s): {k: max((r[k] for r in ok if r["size"] == s), default=0) for k in KINDS} for s in (12, 42)}
    largest = {k: max((r[k] for r in ok), default=0) for k in KINDS}
    return {"format": FORMAT, "status": "invalid" if errors or missing else "valid",
            "errors": [e["job_id"] for e in errors], "missing": missing,
            "largest": largest, "largest_by_size": by_size,
            "largest_by_arm": {a: {k: max((r[k] for r in ok if r["arm"] == a), default=0) for k in KINDS}
                               for a in ARMS},
            "past_todays_slots": sum(r["turn_beyond_k"] for r in ok),
            "counts": {k: count(largest[k], FLOOR[k]) for k in KINDS}, "floor": FLOOR,
            "rule": "per kind 2 x the largest list seen, rounded up to a power of two, never below the floor"}


def _exit(out: Path, code: int, error: str = "") -> None:
    t = out / "run.exit.tmp"
    t.write_text(json.dumps({"format": "rb-accept-slots-exit-v1", "exit_code": code, "error": error,
                             "host": platform.node(), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    os.replace(t, out / "run.exit")


def run(out: Path, workers: int, source_commit: str | None, dry_run: bool, horizon: int,
        worlds: dict[int, int] | None) -> int:
    out.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        if platform.machine() not in ("x86_64", "AMD64"):
            raise ValueError("a real run needs an x86 host")
        if not source_commit or len(source_commit) != 40:
            raise ValueError("a real run needs a 40-hex --source-commit")
        if horizon != HORIZON or worlds is not None:
            raise ValueError("a filter needs --dry-run")
    if _sha(ATT4 / "grid" / "choice.json") != CHOICE_SHA256:
        raise ValueError("EXP-0159 attempt 4's choice.json is not the pinned sha256 (git lfs pull)")
    plan = jobs(horizon, worlds)
    (out / "plan.json").write_text(json.dumps({"format": FORMAT, "driver": DRIVER, "dry_run": dry_run,
                                               "source_commit": source_commit, "horizon": horizon,
                                               "jobs": [j["job_id"] for j in plan]}, indent=1) + "\n")
    rp = out / "rows.jsonl"
    rows = [json.loads(x) for x in rp.read_text().splitlines() if x.strip()] if rp.exists() else []
    done = {r["job_id"] for r in rows if "error" not in r}

    def append(r: dict) -> None:
        rows.append(r)
        with rp.open("a") as fh:
            fh.write(json.dumps(r, sort_keys=True) + "\n")

    todo = [j for j in plan if j["job_id"] not in done]
    first42 = next((j for j in todo if j["size"] == 42 and j["arm"] == TEACHER), None)
    if first42 is not None:  # the 42-producer teacher alone first; above LONG_42_S only that world keeps it
        r = play(first42)
        append(r)
        todo = [j for j in todo if j is not first42]
        if "error" not in r and r["seconds"] > LONG_42_S:
            drop = [j for j in todo if j["size"] == 42 and j["arm"] == TEACHER]
            todo = [j for j in todo if j not in drop]
            plan = [j for j in plan if j not in drop]
            (out / "cut.json").write_text(json.dumps({"cut": "42 teacher on one world", "seconds": r["seconds"],
                                                      "dropped": [j["job_id"] for j in drop]}, indent=1) + "\n")
    todo.sort(key=lambda j: (-j["size"], j["arm"] != TEACHER))  # longest first
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=get_context("spawn")) as ex:
        for r in ex.map(play, todo):
            append(r)
    s = summary(rows, plan) | {"host": {"arch": platform.machine(), "node": platform.node(),
                                        "server_type": os.environ.get("SERVER_TYPE")},
                               "dry_run": dry_run, "source_commit": source_commit}
    if dry_run:
        s["note_dry"] = "dry run: not the counts"
    (out / "slots.json").write_text(json.dumps(s, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: s[k] for k in ("status", "largest", "counts", "past_todays_slots")}))
    return 0 if s["status"] == "valid" else 2


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--worlds", help="dry run: first n worlds per size, e.g. 12:1,42:0")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.exit").unlink(missing_ok=True)
    try:
        worlds = ({int(k): int(v) for k, v in (x.split(":") for x in a.worlds.split(","))} if a.worlds else None)
        code = run(out, a.workers, a.source_commit, a.dry_run, a.horizon, worlds)
        _exit(out, code)
        return code
    except ValueError as e:
        _exit(out, 2, str(e))
        print(f"[accept_slots] refused: {e}")
        return 2
    except Exception:
        _exit(out, 1, traceback.format_exc()[-1500:])
        raise


if __name__ == "__main__":
    raise SystemExit(main())
