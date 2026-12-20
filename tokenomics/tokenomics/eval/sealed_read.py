"""add-sealed-read-v4 task 1.1: the sealed read of `s7` on set v4.1 (design D1–D6; one full play, never a read by
reuse).

**D2, one full play.** The roster's 46 members and `s7` (EXP-0194's `s7.pt`, pinned) with its shock-free twins on the
shocked worlds play every sealed gate and guard world-episode of set v4.1 through the gate's job runner
(`eval/buffer_check.play`), in one run. The verdict is `gate.compute_report` on these rows under the set's
parameter file. The candidate's plays and its twins are recorded (events with `decision_intent`) at both sizes; the
members' are not (D5 as amended, 0a7d405b).

**Before any sealed job** the worker replays a seeded development sample and requires it equal to the recorded rows:
- member world-episodes, the baseline setters among them, against EXP-0190;
- `s6` against EXP-0190;
- `s7` against EXP-0195.

A difference stops the run with no sealed world played.

**D4, the rules that keep the split a test.**
- **The ledger** (`experiments/sealed_ledger_v4.json`): a read needs exactly one pending entry naming its candidate's
  and its pre-registration's sha256, and at most `MAX_READS` entries in all, so a fourth read is refused. The entry
  is closed with the verdict after the read, by the director's record, never by the worker.
- **No sealed world under `--dry-run`:** a smoke plays development worlds through the same code.
- **No labeller on sealed worlds.**
- **The gate's sealed access check** (`registry.check_sealed_access`, a pre-registration manifest pinning the
  checkpoints and the registry, roster and parameter versions) runs before any sealed job and logs the access.

**D3, the reading:** the verdict under set v4.1: `accept` (no failing clause) or `reject` (the failing clauses named
with their cell values). Verdict-level numbers only.

    python -m tokenomics.eval.sealed_read --mode run|recompute --out-dir D [...]"""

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

from . import buffer_check as B
from . import gate_v4_labeller as LB

DRIVER = "tokenomics.eval.sealed_read"
FORMAT = "rb-sealed-read-v1"
KIND = "sealed read"
REPO = B.REPO
LEDGER = REPO / "experiments/sealed_ledger_v4.json"
LEDGER_FORMAT = "sealed-ledger-v1"
MAX_READS = 3  # D4: at most three sealed reads on set v4.1
S7_PT = REPO / "experiments/EXP-0194-rb-s7-round/artifacts/fit/s7.pt"
S7_SHA256 = "2dce3ee07d342e859ef84ae5e9abf06c231b57660d0cc025b0d2398ec2cb52d3"
EXP0195_ROWS = REPO / "experiments/EXP-0195-rb-s7-read/artifacts/rows.jsonl"
EXP0195_ROWS_SHA256 = "24547cef36bfdb4752e1fb7c962d1713af9f3b5f21af0d4a79ae26539a12b46a"
PARAMS_V4_1 = REPO / "tokenomics/tokenomics/eval/registry/side_effect_params_v4_1.json"  # packaged at the freeze
S7_CHECKS = {12: 4, 42: 2}  # `s7` development world-episodes replayed first, half per family
LINE = 115.0  # D5: an estimate above it after timing goes back to the director (exit 3)
SIZES = (12, 42)
ACCESS_LOG = "sealed_access.log"


# --- the ledger (D4) ---


def _rel(p: str | Path) -> str:
    """A path pinned relative to the repository (the worker's checkout and the VM's differ)."""
    q = Path(p).resolve()
    try:
        return str(q.relative_to(REPO.resolve()))
    except ValueError:
        return str(q)


def ledger_problems(ledger: Path, candidate_sha256: str, prereg_sha256: str) -> list[str]:
    """Why a sealed read may not start (empty: it may). Exactly one pending entry naming this candidate and this
    pre-registration; at most `MAX_READS` entries in all."""
    if not Path(ledger).is_file():
        return [f"no sealed ledger at {ledger}"]
    d = json.loads(Path(ledger).read_text())
    if d.get("format") != LEDGER_FORMAT:
        return [f"{ledger}: format {d.get('format')!r}, not {LEDGER_FORMAT!r}"]
    entries = list(d.get("entries") or [])
    bad = []
    if len(entries) > MAX_READS:
        bad.append(f"{len(entries)} entries: at most {MAX_READS} sealed reads on this set (a fourth needs a new split)")
    pending = [e for e in entries if e.get("status") == "pending"]
    if len(pending) != 1:
        bad.append(f"{len(pending)} pending entries; a sealed read needs exactly one")
    elif pending[0].get("candidate_sha256") != candidate_sha256 or \
            pending[0].get("preregistration_sha256") != prereg_sha256:
        bad.append("the pending entry names another candidate or pre-registration")
    return bad


# --- the plan (D2) ---


def worlds(reg: Any, split: str, filters: Mapping[str, Any] | None = None) -> list[Any]:
    from .registry import GATE, GUARD

    f = filters or {}
    out, per = [], defaultdict(int)
    for e in sorted(reg.entries, key=lambda e: e.id):
        if e.split != split or e.status not in (GATE, GUARD) or e.size not in (f.get("sizes") or SIZES):
            continue
        if f.get("families") and e.family not in f["families"] or f.get("regimes") and e.regime not in f["regimes"]:
            continue
        if f.get("max_worlds") and per[e.size] >= f["max_worlds"]:
            continue
        per[e.size] += 1
        out.append(e)
    return out


def plan(reg: Any, split: str, s7: str, filters: Mapping[str, Any] | None = None) -> list[dict]:
    """Every member, the candidate `s7` and its twins on every world-episode of `split` (`gate_cli.build_jobs`):
    the candidate and twins recorded (kind `arm`), the members not (kind `member`)."""
    from dataclasses import replace

    from . import gate_cli as g
    from . import gate_rebuilt as grb
    from .events.world import config_digest as world_digest
    from .gate import CANDIDATE, TWIN
    from .gate_events import job_key_text
    from .resilience import shock_free_twin
    from .roster import ROSTER_V4, load_roster
    from .routing_audit import config_digest

    f = filters or {}
    roster = load_roster(ROSTER_V4)
    if f.get("max_members"):
        roster = replace(roster, members=roster.members[: f["max_members"]])
    jobs = []
    for e in worlds(reg, split, f):
        cfg = e.config()
        twin_cfg = shock_free_twin(cfg) if e.regime == "shocked" else None
        eps = e.episode_seeds[: f["episodes_per_world"]] if f.get("episodes_per_world") else e.episode_seeds
        for ep in eps:
            ee = replace(e, episode_seeds=(int(ep),))
            for j in g.build_jobs([ee], roster, grb.SUBJECT, twin_worlds={e.id} if twin_cfg is not None else ()):
                if j["subject"] in (CANDIDATE, TWIN):
                    twin = j["subject"] == TWIN
                    job = dict(j) | {"arm": B.S7_ARM, "kind": "arm", "family": e.family, "twin": twin,
                                     "s7_models": str(s7),
                                     "config_digest": config_digest(twin_cfg if twin else cfg),
                                     "world_digest": world_digest(twin_cfg if twin else cfg)}
                    jobs.append(job | {"key": B.key_of(job)})
                else:
                    jobs.append(dict(j) | {"kind": B.MEMBER_KIND, "family": e.family,
                                           "key": job_key_text(j)})
    return jobs


def dev_checks(reg: Any, s7: str, filters: Mapping[str, Any] | None = None) -> list[dict]:
    """The development sample replayed before any sealed job (D2): `buffer_check.check_jobs` (members with their
    baseline setters against EXP-0190, `s6` against EXP-0190) on the development plan, plus `S7_CHECKS` `s7`
    world-episodes against EXP-0195 (kind `check_s7`), half per family, seeded."""
    from .gate_events import job_key_text

    f = filters or {}
    dev = B.read_plan(reg, 100, {k: v for k, v in f.items() if k in ("sizes", "families", "regimes")})
    out = B.check_jobs(reg, dev, [], {k: v for k, v in f.items() if k in ("member_checks", "s6_checks")}
                       | {"reuse_checks": 0})
    cand = {(j["world"], int(j["episode"])): j for j in dev if not j["twin"]}
    for size in sorted({int(j["size"]) for j in cand.values()}):
        n = f.get("s7_checks", S7_CHECKS.get(size, 0))
        fams = sorted({j["family"] for j in cand.values() if int(j["size"]) == size})
        per = {fam: sorted([k for k, j in cand.items() if int(j["size"]) == size and j["family"] == fam],
                           key=lambda k: B._rank("s7", *k)) for fam in fams}
        picks: list[tuple[str, int]] = []
        while len(picks) < n and any(per.values()):
            for fam in fams:
                if per[fam] and len(picks) < n:
                    picks.append(per[fam].pop(0))
        for k in picks:
            j = dict(cand[k]) | {"arm": B.S7_ARM, "kind": "check_s7", "s7_models": str(s7)}
            out.append(j | {"key": job_key_text(j | {"subject": "check:s7"})})
    return out


def _class(j: Mapping[str, Any]) -> str:
    if j["kind"] == B.MEMBER_KIND:
        return str(j["subject"])
    return "twin" if j.get("twin") else ("candidate" if j["kind"] == "arm" else str(j["kind"]))


def _key(j: Mapping[str, Any]) -> tuple[int, str, str, str]:
    return (int(j["size"]), j.get("family") or ("ws_heavy" if "ws_heavy" in j["world"] else "sparse_wide"),
            j["regime"], _class(j))


def timing_jobs(jobs: Sequence[dict]) -> list[dict]:
    """Every job of the first world-episode of each size x family x regime (members, candidate, twin)."""
    seen: dict[tuple[int, str, str], tuple[str, int]] = {}
    for j in jobs:
        seen.setdefault((int(j["size"]), j["family"], j["regime"]), (j["world"], int(j["episode"])))
    picks = set(seen.values())
    return [j for j in jobs if (j["world"], int(j["episode"])) in picks]


def price(jobs: Sequence[dict], secs: Mapping[tuple[int, str, str, str], float], type_: str, done_cpu: float,
          done_keys: set[str], close_s: float) -> dict[str, Any]:
    """Every job still to play at its size x family x regime x subject's timing seconds (a check at its cell's
    candidate seconds), the serial merge of the recorded ones, setup and tail; the line `LINE`."""
    w = B.VCPU[type_]
    cpu, longest, missing, todo = done_cpu, 0.0, set(), 0
    for j in jobs:
        k = _key(j)
        s = secs.get(k)
        if s is None:
            missing.add("|".join(map(str, k)))
            continue
        longest = max(longest, s * B.LONGEST)
        if j["key"] not in done_keys:
            cpu += s
            todo += int(j["kind"] == "arm")
    merge = close_s * todo * B.MARGIN
    wall = max(cpu / w, longest) * B.MARGIN + merge + B.SETUP_S + B.TAIL_S
    est = wall * w / 3600
    return {"type": type_, "workers": w, "cpu_s": round(cpu, 1), "longest_s": round(longest, 1),
            "close_s_per_episode": round(close_s, 4), "merge_s": round(merge, 1), "wall_s": round(wall, 1),
            "estimate_vcpu_h": round(est, 3), "stop_vcpu_h": round(B.STOP_FACTOR * est, 3), "tail_s": B.TAIL_S,
            "line": LINE, "run": est <= LINE and not missing, "missing": sorted(missing)}


# --- the run ---


def run(out: Path, *, workers: int, type_: str, source_commit: str, s7: str, head: str, s6: str, params: str,
        prereg: str | None, manifest: str | None, ledger: Path = LEDGER, dataset: str | None = None,
        dry_run: bool = False, horizon: int = 100, filters: Mapping[str, Any] | None = None,
        log: Callable[[str], None] = print) -> int:
    """The development checks, then (on equality) the sealed plays (or, in a dry run, the development worlds' full
    play), the verdict and the reading."""
    import shutil

    from .events import store
    from .gate import load_side_effect_params
    from .gate_rebuilt import checkpoint_problems
    from .registry import SEALED, check_sealed_access, load_preregistration
    from .roster import ROSTER_V4, load_roster

    filters = dict(filters or {})
    if not dry_run and "split" in filters:
        raise ValueError("--split needs --dry-run: a real read plays the sealed split, no other")
    split = filters.pop("split", None) or ("development" if dry_run else SEALED)
    if dry_run and split == SEALED:
        raise ValueError("a dry run never plays a sealed world (add-sealed-read-v4 D4)")
    if not dry_run and (filters or horizon != 100):
        raise ValueError("filters or another horizon need --dry-run")
    if not dry_run and (len(source_commit) != 40 or any(c not in "0123456789abcdef" for c in source_commit)):
        raise ValueError("a real sealed read needs a full 40-hex --source-commit")
    if LB._sha(Path(s7)) != S7_SHA256:
        raise ValueError(f"{s7} is not EXP-0194's s7.pt ({S7_SHA256[:12]})")
    pair = (str(s6), str(head))
    bad = checkpoint_problems({"rebuilt_models": pair[0], "rebuilt_head": pair[1]},
                              {"rebuilt_models": LB._sha(Path(s6)), "rebuilt_head": LB._sha(Path(head))})
    if bad:
        raise ValueError(f"the s6 pair (for the development checks) is not s6's: {bad}")
    for p, want in ((B.EXP0190_EPISODES, B.EXP0190_EPISODES_SHA256), (EXP0195_ROWS, EXP0195_ROWS_SHA256)):
        if LB._sha(p) != want:
            raise ValueError(f"{p} does not hash to its pin {want[:12]}")
    if not dry_run:
        if Path(params).resolve() != PARAMS_V4_1.resolve() or not PARAMS_V4_1.is_file():
            raise ValueError("a sealed read reads the packaged v4.1 parameter file (after its freeze), no other")
        if not prereg or not manifest:
            raise ValueError("a sealed read needs --prereg (the note) and --manifest (the pre-registration manifest)")
        lp = ledger_problems(ledger, S7_SHA256, LB._sha(Path(prereg)))
        if lp:
            raise ValueError(f"the sealed ledger refuses the read: {lp}")
    reg = B.registry()
    roster = load_roster(ROSTER_V4)
    prm = load_side_effect_params(params)
    jobs = plan(reg, split, s7, filters)
    checks = dev_checks(reg, s7, filters)
    dataset = dataset or out.name
    out.mkdir(parents=True, exist_ok=True)
    pins = {"format": FORMAT, "kind": KIND, "driver": DRIVER, "dataset": dataset, "split": split, "horizon": horizon,
            "dry_run": dry_run, "filters": filters, "registry_version": reg.version, "roster_version": roster.version,
            "params_version": prm.version, "params_name": prm.name, "params_path": _rel(params),
            "params_sha256": LB._sha(Path(params)),
            "s7_sha256": S7_SHA256,
            "prereg_sha256": LB._sha(Path(prereg)) if prereg else None,
            "manifest_sha256": LB._sha(Path(manifest)) if manifest else None, "line": LINE,
            "source_commit": source_commit, "sizes": sorted({int(j["size"]) for j in jobs}),
            "jobs": [j["key"] for j in jobs], "checks": [c["key"] for c in checks],
            "exp0190_sha256": B.EXP0190_EPISODES_SHA256, "exp0195_sha256": EXP0195_ROWS_SHA256}
    plan_p = out / "plan.json"
    if plan_p.exists() and json.loads(plan_p.read_text())["pins"] != pins:
        raise ValueError(f"{out} holds a sealed read with other pins; refusing to resume")
    if not plan_p.exists():
        B._write(plan_p, {"pins": pins, "host": {"machine": platform.machine(), "node": platform.node()}})
    con = store.connect(memory="2GB")
    done = LB._rows(out)
    LB._close(out, con, [r["es_episode_id"] for r in done], log)
    B.convert_driver(out, con)
    staged = out / "events" / LB.STAGING
    if staged.is_dir():
        shutil.rmtree(staged)
    # 1. the gate's sealed access check, logged, before any play (the review of e9680348)
    if split == SEALED:
        check_sealed_access(reg, sorted({j["world"] for j in jobs}), preregistration=load_preregistration(manifest),
                            checkpoints={"s7": s7, "accept_head": head}, roster_version=roster.version,
                            params_version=prm.version, log_path=out / ACCESS_LOG)
    # 2. the development sample (D2): a difference stops the run before any sealed world. A failed check play is
    # appended to the failures for good, so it blocks every resume on this directory too.
    have_c = {c["key"] for c in B._lines(out / B.CHECKS)}
    todo_c = [c for c in checks if c["key"] not in have_c]
    if todo_c:
        log(f"[sealed] development checks: {len(todo_c)} plays")
        B._play_all(out, todo_c, dataset, workers, horizon, pair, con, log)
    cbad, csum = B.check_problems(B._lines(out / B.CHECKS), pins["checks"], horizon == 100)
    fails = [f for f in B._lines(out / B.FAILURES) if f["key"] in set(pins["checks"])]
    if cbad or fails:
        B._write(out / "reading.json", {"format": FORMAT, "kind": KIND, "status": "invalid", "stage": "checks",
                                        "problems": (cbad + [f"check failed: {f['key']}" for f in fails])[:50],
                                        "checks": csum, "time": datetime.now(timezone.utc).isoformat()})
        log(f"[sealed] the development checks differ: {(cbad or fails)[:3]}; no sealed world played")
        return 2
    B._write(out / "checks_passed.json", {"checks": csum, "time": datetime.now(timezone.utc).isoformat()})
    # 3. timing, the price, the plays
    done_keys = {r["key"] for r in LB._rows(out)} | {m["key"] for m in B._lines(out / B.MEMBERS)}
    tj = timing_jobs(jobs)
    t_todo = [j for j in tj if j["key"] not in done_keys]
    timing_p = out / "timing_close.json"
    if t_todo:
        log(f"[sealed] timing: {len(t_todo)} plays")
        failed, close_s, closed = B._play_all(out, t_todo, dataset, workers, horizon, pair, con, log)
        B._write(timing_p, {"close_s": round(close_s, 4), "episodes": closed})
        if failed:
            return finalise(out, dataset, source_commit, con, log)
    sizes_p = out / "sizes.json"
    if not sizes_p.exists():
        tkeys = {j["key"] for j in tj}
        played = [r for r in LB._rows(out) if r["key"] in tkeys] + \
            [m for m in B._lines(out / B.MEMBERS) if m["key"] in tkeys]
        per: dict[tuple[int, str, str, str], list[float]] = defaultdict(list)
        for r in played:
            per[_key(r)].append(float(r["seconds"]))
        secs = {k: statistics.fmean(v) for k, v in per.items()}
        tc = json.loads(timing_p.read_text()) if timing_p.exists() else {}
        close = tc["close_s"] / tc["episodes"] if tc.get("episodes") else None
        sp = price(jobs, secs, type_, sum(float(r["seconds"]) for r in played), tkeys, close or 0.0)
        if close is None and not dry_run:
            sp["run"], sp["missing"] = False, sorted(set(sp["missing"]) | {"close_s"})
        if dry_run:
            sp["run"] = True
        B._write(sizes_p, sp | {"seconds": {"|".join(map(str, k)): round(v, 3) for k, v in secs.items()}})
    sp = json.loads(sizes_p.read_text())
    if not sp["run"]:
        log(f"[sealed] no read: estimate {sp['estimate_vcpu_h']} over {LINE} ({sp.get('missing', [])[:3]})")
        return 3
    log(f"[sealed] estimate {sp['estimate_vcpu_h']} vCPU-h, stop {sp['stop_vcpu_h']}")
    done_keys = {r["key"] for r in LB._rows(out)} | {m["key"] for m in B._lines(out / B.MEMBERS)}
    rest = [j for j in jobs if j["key"] not in done_keys]
    B._play_all(out, rest, dataset, workers, horizon, pair, con, log)
    return finalise(out, dataset, source_commit, con, log)


def _state(out: Path, con: Any) -> tuple[dict, list[dict], list[dict], list[str]]:
    from . import gate_events as ge

    pins = json.loads((out / "plan.json").read_text())["pins"]
    rows, members = LB._rows(out), B._lines(out / B.MEMBERS)
    bad = ge.verify(out, con)
    have = ge.episode_ids(out, con)
    want = {int(r["es_episode_id"]) for r in rows}
    bad += [f"row without an episode: {e}" for e in sorted(want - have)[:20]]
    bad += [f"episode without a row: {e}" for e in sorted(have - want)[:20]]
    played = {r["key"] for r in rows} | {m["key"] for m in members}
    bad += [f"unplayed: {k}" for k in sorted(set(pins["jobs"]) - played)[:20]]
    ok = played | {c["key"] for c in B._lines(out / B.CHECKS)}
    bad += [f"contract failure: {f['key']} {f.get('check')}" for f in B._lines(out / B.FAILURES)
            if f["key"] not in ok][:20]
    bad += B.unit_problems(out, con, rows)
    bad += [f"no decision_intent rows: {r['key']}" for r in rows if not r.get("intent_rows")][:20]
    if not (out / "checks_passed.json").is_file():
        bad.append("the development checks did not pass")
    return pins, rows, members, bad


def report(pins: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], members: Sequence[Mapping[str, Any]]) -> Any:
    """`gate.compute_report` on this run's member, candidate and twin rows under the pinned parameter file."""
    from . import gate as G
    from .roster import ROSTER_V4, load_roster

    reg = B.registry()
    pp = Path(pins["params_path"]) if pins.get("params_path") else None
    params = G.load_side_effect_params(pp if pp.is_absolute() else REPO / pp) if pp else None
    if params is None:
        raise ValueError("no parameter file pinned")
    allrows = [G.row_from_dict(r["row"]) for r in list(rows) + list(members)]
    ws = {x.world for x in allrows}
    fam = {e.id: e.family for e in reg.entries}
    return G.compute_report(allrows, load_roster(ROSTER_V4), params, reg.version, gate_sizes=tuple(pins["sizes"]),
                            world_family={w: fam[w] for w in ws},
                            guard_worlds={e.id for e in reg.entries if e.status == "guard"})


def finalise(out: Path, dataset: str, source_commit: str, con: Any, log: Callable[[str], None] = print) -> int:
    B.finish_events(out, con, source_commit, dataset)
    pins, rows, members, bad = _state(out, con)
    doc: dict[str, Any] = {"format": FORMAT, "kind": KIND, "status": "valid" if not bad else "invalid",
                           "problems": bad[:50], "split": pins["split"], "candidate_rows": len(rows),
                           "member_rows": len(members), "time": datetime.now(timezone.utc).isoformat()}
    if pins["horizon"] == 100 and not bad:
        rep = report(pins, rows, members)
        (out / B.VERDICT_FILE).write_text(json.dumps(rep.to_dict() | {"kind": KIND}, indent=2, sort_keys=True) + "\n")
        doc |= {"cells": read_cells(rep)} | read_failing(rep)
        (out / B.RESILIENCE_FILE).write_text(B.resilience_text(rows))
    B._write(out / "reading.json", doc)
    log(f"[sealed] {doc['status']}: {doc.get('overall')} {doc.get('failing')}")
    return 0 if not bad else 2


def _cell_of(world: str | None, size: int | None, regime: str | None, detail: str, ent: Mapping[str, Any]) -> str:
    """A failure's or a world's cell (`gate_<size>_<regime>` / `guard_<size>_<regime>`), as `buffer_check`."""
    if world is not None and world in ent:
        e = ent[world]
        return f"{'guard' if e.status == 'guard' else 'gate'}_{e.size}_{e.regime}"
    return f"{'guard' if str(detail).startswith('guard worlds') else 'gate'}_{size}_{regime}"


def read_cells(rep: Any) -> dict[str, Any]:
    """D4: per gate and guard cell its units ratio, worst fill and the count of its worlds below 1.0. No world is
    named: the per-world rows (`verdict.json`, `resilience.csv`, in the gate's format) are for validity only."""
    ent = {e.id: e for e in B.registry().entries}
    out = {k: v for k, v in B.read_cells(rep).items() if k != "losing_worlds"}
    for v in out.values():
        v["worlds_below_1"] = 0
    for w in rep.worlds:
        if w.gating and w.ratio is not None and w.ratio < 1.0:
            out.setdefault(_cell_of(w.world, None, None, "", ent), {"worlds_below_1": 0})["worlds_below_1"] += 1
    return out


def read_failing(rep: Any) -> dict[str, Any]:
    """D3 / D4: the verdict, and per failing clause and cell the cell value (a cell-scoped failure's), the line and
    the count of failing worlds (world- or episode-scoped failures). No world id and no detail."""
    ent = {e.id: e for e in B.registry().entries}
    failing: dict[str, dict[str, dict[str, Any]]] = {}
    for c in rep.clauses:
        if c.passed:
            continue
        per: dict[str, dict[str, Any]] = {}
        worlds: dict[str, set[str]] = defaultdict(set)
        for f in c.failures:
            cell = _cell_of(f.world, f.size, f.regime, f.detail, ent)
            d = per.setdefault(cell, {"value": None, "line": f.threshold, "failing_worlds": 0})
            if f.world is None:
                d["value"] = f.value
            else:
                worlds[cell].add(f.world)
        for cell, ws in worlds.items():
            per[cell]["failing_worlds"] = len(ws)
        failing[c.clause] = dict(sorted(per.items()))
    return {"overall": rep.overall, "failing": failing}


def set_problems(pins: Mapping[str, Any]) -> list[str]:
    """The set the run pinned, read again: the registry, roster and parameter versions and the parameter file's
    hash (the review of e9680348)."""
    from .gate import load_side_effect_params
    from .roster import ROSTER_V4, load_roster

    bad = []
    if B.registry().version != pins["registry_version"]:
        bad.append(f"registry version differs from the pinned {pins['registry_version'][:12]}")
    if load_roster(ROSTER_V4).version != pins["roster_version"]:
        bad.append(f"roster version differs from the pinned {pins['roster_version'][:12]}")
    pp = Path(pins["params_path"])
    pp = pp if pp.is_absolute() else REPO / pp
    if not pp.is_file():
        return bad + [f"no parameter file at {pp}"]
    prm = load_side_effect_params(pp)
    if prm.version != pins["params_version"] or prm.name != pins["params_name"]:
        bad.append(f"parameter file {pp.name} is not the pinned {pins['params_name']} {pins['params_version'][:12]}")
    if LB._sha(pp) != pins.get("params_sha256"):
        bad.append(f"parameter file {pp.name} does not hash to the pinned {str(pins.get('params_sha256'))[:12]}")
    return bad


def recompute(out: Path) -> list[str]:
    """The checks again, the verdict and reading rebuilt equal (but for its time), three candidate episodes
    replayed exactly. Empty: MATCH."""
    from . import gate_events as ge
    from .events import store

    con = store.connect(memory="2GB")
    pins, rows, members, problems = _state(out, con)
    problems += set_problems(pins)
    old = json.loads((out / "reading.json").read_text())
    if pins["horizon"] == 100 and not problems:
        rep = report(pins, rows, members)
        if json.loads(json.dumps(rep.to_dict() | {"kind": KIND})) != json.loads((out / B.VERDICT_FILE).read_text()):
            problems.append("verdict.json differs")
        for k, v in ({"cells": read_cells(rep)} | read_failing(rep)).items():
            if json.loads(json.dumps(v)) != old.get(k):
                problems.append(f"reading.json differs in {k}")
        if B.resilience_text(rows) != (out / B.RESILIENCE_FILE).read_text():
            problems.append("resilience.csv differs")
    picks = {f"candidate at {z}": next((r for r in rows if int(r["size"]) == z and not r.get("twin")), None)
             for z in pins["sizes"]}
    picks["twin"] = next((r for r in rows if r.get("twin")), None)
    problems += [f"no episode to replay: {name}" for name, r in picks.items() if r is None]
    for r in picks.values():
        if r is not None and not problems:
            problems += [f"replay {r['key']}: {p}" for p in ge.replay_problems(out, con, int(r["es_episode_id"]))]
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=DRIVER, allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "recompute"), default="run")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx53", choices=sorted(B.VCPU))
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dataset")
    ap.add_argument("--s7-models", default=str(S7_PT))
    ap.add_argument("--rebuilt-models", help="s6.pt (the development checks' s6)")
    ap.add_argument("--rebuilt-head", help="s5_accept.pt")
    ap.add_argument("--params", default=str(PARAMS_V4_1))
    ap.add_argument("--prereg", help="the frozen pre-registration note")
    ap.add_argument("--manifest", help="the pre-registration manifest (checkpoints and versions)")
    ap.add_argument("--ledger", default=str(LEDGER))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--split", help="dry runs: development only")
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--sizes")
    ap.add_argument("--families")
    ap.add_argument("--regimes")
    ap.add_argument("--max-worlds", type=int)
    ap.add_argument("--episodes-per-world", type=int)
    ap.add_argument("--max-members", type=int)
    ap.add_argument("--member-checks", type=int)
    ap.add_argument("--s6-checks", type=int)
    ap.add_argument("--s7-checks", type=int)
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    (out / f"{args.mode}.exit").unlink(missing_ok=True)
    f: dict[str, Any] = {}
    for k in ("families", "regimes"):
        if getattr(args, k):
            f[k] = getattr(args, k).split(",")
    if args.sizes:
        f["sizes"] = [int(x) for x in args.sizes.split(",")]
    for k in ("max_worlds", "episodes_per_world", "max_members", "member_checks", "s6_checks", "s7_checks"):
        if getattr(args, k) is not None:
            f[k] = getattr(args, k)
    if args.split:
        f["split"] = args.split
    try:
        if args.mode == "recompute":
            problems = recompute(out)
            print("[sealed] recompute " + ("MATCH" if not problems else f"MISMATCH {problems[:5]}"))
            code = 0 if not problems else 2
        else:
            if not args.rebuilt_models or not args.rebuilt_head:
                raise ValueError("a sealed read needs --rebuilt-models (s6) and --rebuilt-head")
            code = run(out, workers=args.workers, type_=args.type, source_commit=args.source_commit,
                       s7=args.s7_models, head=args.rebuilt_head, s6=args.rebuilt_models, params=args.params,
                       prereg=args.prereg, manifest=args.manifest, ledger=Path(args.ledger), dataset=args.dataset,
                       dry_run=args.dry_run, horizon=args.horizon, filters=f)
    except ValueError as exc:
        print(f"[sealed] refused: {exc}", file=sys.stderr)
        B._exit_marker(out, args.mode, 2, str(exc))
        return 2
    except Exception as exc:  # noqa: BLE001 - the marker names the error, then it re-raises
        B._exit_marker(out, args.mode, 1, repr(exc))
        raise
    B._exit_marker(out, args.mode, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
