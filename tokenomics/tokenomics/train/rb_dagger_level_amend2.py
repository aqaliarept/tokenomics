"""EXP-0169's amendment 2 (rebuild ruling 69): an amendment of the pre-registration `rb_prereg_dagger_level_v1` (and of
amendment 1, `rb_prereg_dagger_level_amend_v1`), named as such, frozen before play. The rounds proceed and the gate
moves behind the second student.

**Round 1 on T** (ruling 54's plan C, beta 0.5) with the first student in the pair with the largest sum of units at
amendment 1's gate: form A with `acc:exp` (`rb_dagger_level_amend.ToggleDecode`); labels and the student's intent
recorded (`label_decision`, `decision_intent`).

**The second student (s1)** is fitted warm from it on rounds 0 and 1: the copies chosen again by amendment 1's two
triggers (scale; a producer column beyond the clip on more than 0.10 of round 1's student-acted records), then **the
toggles' head gets two own-state inputs** at zero weight (a `Linear(2, 3)` without bias, zero, summed onto the logits
of its unchanged `Linear(4h, 3)`: the start equal bit for bit), computed in the
forward pass from recorded columns and the student's own level head (detached): the signed margin (headroom - sum of
wanted asks) / `max_replenish` and the fill after its asks (held + inbound + sum of wanted asks) / limit. Headroom,
limit, held and inbound units are the producer's global columns 3, 2, 1, 4 (`log1p` of the domain's values; the
headroom equals `max(0, view.headroom)` that decode fits asks into); a wanted ask is min(64 x m, max(0, L-hat - p)),
the decode's ask before the headroom fit and after the cap, continuous; a producer with limit 0 (no input rows) reads 0
for both; the margin clipped to +-`MARGIN_CLIP` and the fill to [0, `FILL_CLIP`], each divided by its clip (the
superviser's review: inputs within [-1, 1]). "Cut last cycle" is not added (round
0's records do not hold it). The start is checked as an equality with the first student (gates and level on records).

**The gate behind the second student asks whether the procedure converges:** s1 plays the four gate worlds under
`acc:exp`; round 2 (beta 0) follows when its sum of units over the four exceeds the first student's `GATE_SUM` (18,275,
amendment 1's `A:acc:exp`), else stop (exit 3) and to the director. The 0.97 line is reported, not deciding.

**Round 2 and the third student (s2)**, warm from s1 on rounds 0, 1 and 2. **The reading** is the students' read on V
at 12 (s1 and s2; the base stack, R and the labeller as recorded in EXP-0169's phase 0), reported with and without the
three V worlds the gate has used; closure against the labeller by ruling 54's definition (`rb_dagger.closure`). The V
read's plays record intent without the labeller's labels (amendment 1's `V_LABELS`). No third round in this run.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from . import rb_dagger as dg
from . import rb_dagger_level as L
from . import rb_dagger_level_amend as A

DRIVER = "tokenomics.train.rb_dagger_level_amend2"
FORMAT = "rb-dagger-level-amend2-v1"
DATASET = "EXP-0169-amend2"
REPO = L.REPO
FIRST = ("A", "acc:exp")  # amendment 1's pair with the largest sum of units (ruling 69)
DECODE = FIRST[1]
AMEND1_GATE = "experiments/EXP-0169-rb-dagger-level/artifacts/amend/read/plays/gate_A_acc_exp.jsonl"


def gate_sum(root: Path = L.REPO) -> float:
    """The first student's sum of units over the four gate worlds, from amendment 1's pinned `A:acc:exp` gate rows."""
    rows = dg._read(root / AMEND1_GATE)
    if len(rows) != 4:
        raise ValueError(f"{AMEND1_GATE}: {len(rows)} rows, not the four gate worlds")
    return float(sum(float(r["units"]) for r in rows))


GATE_SUM = gate_sum()  # 18,275 (ruling 69)
COL_HELD, COL_LIMIT, COL_HEADROOM, COL_INBOUND = 1, 2, 3, 4  # producer global columns (log1p of the domain's units)
MARGIN_CLIP, FILL_CLIP = 64.0, 8.0
OWN_STATE = ("margin", "fill")
# measured prices (ccx23): a gate play with labels (amendment 1's heaviest), a V-12 play without them, a T rollout
PRICE = {"gate_labelled": 31.0, "v12_plain": L.PRICE["student_v12"], "rollout_t": L.PRICE["rollout_t"]}
OWN_STATE_FIT_RATIO = 1.07  # the own-state path's cost per fit step against the plain one: `level_losses` forward and
# backward, producer and orderer, 18 batches of 512 on 8 round-0 record files, twice each (the VM, 2026-12-08: 3.48 s
# against 3.26 s); the fits priced at amendment 1's ratio x this
STAGE3_VCPU_H = A.STAGE3_VCPU_H
RESERVE_COVER = 2.0  # ruling 69: up to this much of the reserve may cover the guard
STOP_FACTOR = L.STOP_FACTOR
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_dagger_level_amend2_v1.json"
PREREG_SHA256 = "8d0e7336765e4df99d005f4373bf46e74aa846ccae5d68e8f5b94e2960564364"


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# --- the own-state inputs ---


def own_state(fs: Sequence[Mapping[str, Any]], ask: Any, seg_input: Any, n: int) -> Any:
    """(n, 2) float32: per decision the signed margin and the fill after its asks (module docstring), each clipped and
    divided by its clip (margin / `MARGIN_CLIP`, fill / `FILL_CLIP`: inputs within [-1, 1] like the others' scale; the
    superviser's review); `ask` per input row (detached), `seg_input` each input row's decision index. Vectorised over
    the decisions' global rows."""
    import torch

    tot = torch.zeros(n, dtype=torch.float64)
    if ask.shape[0]:
        tot.index_add_(0, seg_input.long(), ask.double())
    g = np.stack([np.asarray(f["global"], np.float64)[0] for f in fs]) if n else np.zeros((0, 16))
    held, lim, head, inb, mr = (np.round(np.expm1(g[:, c])) for c in (COL_HELD, COL_LIMIT, COL_HEADROOM, COL_INBOUND,
                                                                      L.COL_MAXR))
    s = tot.numpy()
    on = lim > 0
    margin = np.where(on, np.clip((head - s) / np.maximum(1.0, mr), -MARGIN_CLIP, MARGIN_CLIP) / MARGIN_CLIP, 0.0)
    fill = np.where(on, np.clip((held + inb + s) / np.where(on, lim, 1.0), 0.0, FILL_CLIP) / FILL_CLIP, 0.0)
    return torch.from_numpy(np.stack([margin, fill], 1).astype(np.float32))


def _os_class() -> Any:
    from torch import nn

    base = L._level_class()

    class OwnStateLevelProducer(base):  # type: ignore[misc, valid-type]
        """The level student whose toggles' head also reads the two own-state inputs (ruling 69)."""

        own_state = True

        def __init__(self, *a: Any, **k: Any) -> None:
            super().__init__(*a, **k)
            self.gates_own = nn.Linear(len(OWN_STATE), 3, bias=False)  # summed onto the toggles' logits
            with __import__("torch").no_grad():
                self.gates_own.weight.zero_()

    return OwnStateLevelProducer


def widen_gates(sp: Any) -> Any:
    """The first student's net with the own-state inputs on its toggles' head: the original `Linear(4h, 3)` kept as it
    is and a `Linear(2, 3)` without bias at zero summed onto its logits (x + 0.0 = x: the logits unchanged bit for
    bit)."""
    net = _os_class()(copies=sp.copies, form=sp.form, b0=float(sp.b0))
    if sp.turn is not None:
        net.add_turn_heads(**sp.turn.config())
    state = {k: v.clone() for k, v in sp.state_dict().items()}
    state["gates_own.weight"] = net.gates_own.weight.detach().clone()
    net.load_state_dict(state)
    return net


_ORIG = {"heads_batch": L.heads_batch, "load_level": L.load_level, "save_level": L.save_level}


def heads_batch(net: Any, fs: Sequence[Mapping[str, Any]]) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    """`rb_dagger_level.heads_batch` with the own-state inputs on an own-state net (the original's otherwise)."""
    import torch

    from . import rb_student_v2 as v2

    if not getattr(net, "own_state", False):
        return _ORIG["heads_batch"](net, fs)
    h, pooled, seg, _ = v2.student_trunk_batch(net, list(fs))
    pm = [L.position_and_m(f) for f in fs]
    p = np.concatenate([a for a, _ in pm]) if pm else np.zeros(0)
    m = np.concatenate([np.full(len(a), b) for a, b in pm]) if pm else np.zeros(0)
    if h["input"].shape[0]:
        x = torch.cat([h["input"], pooled[seg["input"]]], 1)
        raw = net.level_raw(x, torch.from_numpy((p / m).astype(np.float32)))
        with torch.no_grad():
            lev = net.level_over_m(raw.detach()).double() * torch.from_numpy(m)
            ask = torch.clamp(lev - torch.from_numpy(p), min=0.0)
            ask = torch.minimum(ask, L.ACT_TOP * torch.from_numpy(m))
        own = own_state(fs, ask, seg["input"], len(fs))
    else:
        raw = torch.zeros(0)
        own = own_state(fs, torch.zeros(0), torch.zeros(0, dtype=torch.long), len(fs))
    gates = net.gates(pooled) + net.gates_own(own)
    return gates, raw, p, m


def load_level(path: str) -> tuple[Any, Any]:
    """`rb_dagger_level.load_level`, building the own-state net when the file says so."""
    import torch

    from . import rb_student_v2 as v2

    d = torch.load(path, weights_only=True)
    if not d.get("own_state"):
        return _ORIG["load_level"](path)
    sp = _os_class()(copies=d["producer_copies"], form=d["form"], b0=d["b0"])
    if d.get("turn"):
        sp.add_turn_heads(**d["turn"])
    sp.load_state_dict(d["producer"])
    so = v2.StudentV2Orderer(copies=d["orderer_copies"])
    so.load_state_dict(d["orderer"])
    return sp, so


def save_level(path: Path, sp: Any, so: Any) -> str:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"producer": sp.state_dict(), "orderer": so.state_dict(), "producer_copies": sp.copies,
                "orderer_copies": so.copies, "form": sp.form, "b0": float(sp.b0),
                "turn": sp.turn.config() if sp.turn is not None else None,
                "own_state": bool(getattr(sp, "own_state", False))}, path)
    return _sha(path)


@contextlib.contextmanager
def own_state_heads() -> Iterator[None]:
    """`rb_dagger_level`'s heads, loader and saver swapped for the own-state ones (module attributes, restored), and
    amendment 1's dataset name for this one's: every fit, rollout and play of this run goes through it."""
    saved = (L.heads_batch, L.load_level, L.save_level, A.DATASET)
    L.heads_batch, L.load_level, L.save_level = heads_batch, load_level, save_level  # type: ignore[assignment]
    A.DATASET = DATASET
    try:
        yield
    finally:
        L.heads_batch, L.load_level, L.save_level, A.DATASET = saved  # type: ignore[assignment]


def record_and_save(args: tuple[dict, str, str]) -> dict[str, Any]:
    with own_state_heads():
        return A.record_and_save(args)


def play_labelled(args: tuple) -> dict[str, Any]:
    with own_state_heads():
        return A.play_labelled(args)


def start_check(first: Any, second: Any, hold: Mapping[str, list], batch: int = 512) -> dict[str, Any]:
    """The second student before its fit against the first (the widened copies' net): gates' logits and level on
    held-out records, equal (the decisions under any decode then equal)."""
    import torch

    gd = rd = 0.0
    fs = [f for f, _ in hold["producer"]]
    with torch.no_grad(), own_state_heads():
        for i in range(0, len(fs), batch):
            ch = fs[i:i + batch]
            g1, r1, _p, _m = heads_batch(first, ch)
            g2, r2, _p, _m = heads_batch(second, ch)
            gd = max(gd, float((g1 - g2).abs().max()) if g1.numel() else 0.0)
            rd = max(rd, float((r1 - r2).abs().max()) if r1.numel() else 0.0)
    return {"equal": gd == 0.0 and rd == 0.0, "gates_max_diff": gd, "level_max_diff": rd, "records": len(fs),
            "tolerance": "exact"}


# --- readings ---


def gate_reading(rows: Mapping[str, Mapping[str, Any]], base: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Ruling 69: continue when the second student's sum of units over the four gate worlds exceeds `GATE_SUM`; the
    0.97 line reported."""
    per = {k: rows[k]["units"] / base[k]["units"] if base.get(k) and base[k]["units"] else None for k in rows}
    total = sum(float(r["units"]) for r in rows.values())
    return {"units": total, "first_student_units": GATE_SUM, "continue": total > GATE_SUM and len(rows) == 4,
            "ratio": per, "line_0_97_reported": bool(per) and all(v is not None and v >= L.GATE_LINE
                                                                   for v in per.values()),
            "deaths": sum(bool(r["dead"]) for r in rows.values())}


def v_reading(plays: Mapping[str, Mapping[str, Mapping[str, Any]]], base: Mapping[str, Mapping[str, Any]],
              lab: Mapping[str, Mapping[str, Any]], gate_keys: Sequence[str]) -> dict[str, Any]:
    """The students' read on V at 12 (`rb_dagger.round_reading`, `final_reading` with s2 last), with and without the
    gate's V world-episodes."""
    out: dict[str, Any] = {}
    for name, drop in (("all", ()), ("without_gate_worlds", tuple(gate_keys))):
        b = {k: v for k, v in base.items() if k not in drop}
        lb = {k: v for k, v in lab.items() if k in b}
        reads = {s: dg.round_reading({k: v for k, v in rows.items() if k in b}, b, lb) for s, rows in plays.items()}
        r3 = dg.round3_due(reads["s1"]["closure"], reads["s2"]["closure"]) if {"s1", "s2"} <= set(reads) else {}
        out[name] = dg.final_reading(reads, "s2", r3) | {"world_episodes": len(b), "round3_not_in_this_run": True}
    return out


# --- size ---


def size_plan(type_: str = "ccx23", n_train: int = 83, n_v12: int = 28, billed: float = 43.758,
              cover: float = RESERVE_COVER) -> dict[str, Any]:
    """DIAGNOSTICS 61 (each class at its largest x 1.5): rounds 1 and 2's rollouts, s1's copy choice and the two
    aggregates' record loads, two fits, the gate's four plays, the V read (2 students, unlabelled); the guard inside
    stage 3's room, up to `cover` of the reserve beside it."""
    w = L.TYPES[type_]
    f = STOP_FACTOR
    roll = 2 * n_train * (f * PRICE["rollout_t"] + L.RECORD_S)
    loads = (A.COPY_LOADS * 3 * n_train + 2 * (3 * n_train) + 2 * (4 * n_train)) * L.LOAD_S
    fits = (L.FIT_S["s1"] + L.FIT_S["s2"]) * L.FIT_RATIO * OWN_STATE_FIT_RATIO
    gate = 4 * (f * PRICE["gate_labelled"] + L.RECORD_S)
    read = 2 * n_v12 * (f * PRICE["v12_plain"] + L.RECORD_S)
    work = roll / w + loads + fits + gate / w + read / w
    est = (work + L.SETUP_S) * w / 3600
    guard = f * est
    room = round(STAGE3_VCPU_H - billed, 3)
    return {"type": type_, "workers": w, "work_s": round(work), "estimate_vcpu_h": round(est, 3),
            "guard_vcpu_h": round(guard, 2), "stop_s": int(f * work), "billed_before": billed, "room_vcpu_h": room,
            "reserve_cover_vcpu_h": round(max(0.0, guard - room), 3), "run": guard <= room + cover,
            "round3": "not in this run (ruling 69)"}


# --- run ---


def run(out: Path, records_dir: Path, workers: int, sizes: Mapping[str, Any], dry: bool, source_commit: str,
        n: int | None = None, n_v12: int | None = None, horizon: int = L.HORIZON) -> int:
    import gc

    from ..eval import rb_teacher_read as tr
    from ..eval.events import rb_record as rr

    out.mkdir(parents=True, exist_ok=True)
    stamps = {"start": time.time()}
    combo = tr.combination()
    segs = rr.Segments(out / "events", DATASET)
    doc: dict[str, Any] = {"format": FORMAT, "dry_run": dry, "source_commit": source_commit, "sizes": dict(sizes),
                           "amends": {"v1": L.PREREG_SHA256, "amend1": A.PREREG_SHA256}, "first": list(FIRST)}
    files0 = A.record_files(records_dir)
    if n is not None:
        keep = sorted({w for w, _p, _d in files0})[:n]
        files0 = [x for x in files0 if x[0] in keep]
    doc["round0_records_digest"] = A.records_digest(files0)
    if not dry and doc["round0_records_digest"] != A.pinned_records_digest():
        raise ValueError(f"round 0's records differ from the pinned digest ({doc['round0_records_digest'][:12]})")

    def write(d: Mapping[str, Any]) -> None:
        from ..eval.events import store

        man = segs.finish(source_commit)
        ver = store.verify(store.connect(), out / "events" / "dataset", man)
        d = dict(d) | {"events": {"manifest_sha256": store.manifest_sha256(man), "verify": ver or "MATCH"}}
        if ver:
            d |= {"status": "invalid", "invalid": list(d.get("invalid") or []) + [f"dataset: {x}" for x in ver]}
        (out / "reading.json").write_text(json.dumps(d | {"seconds": {k: round(v - stamps["start"], 1)
                                                                       for k, v in stamps.items()}},
                                                     indent=1, sort_keys=True, default=str) + "\n")

    def plays(name: str, jobs: Sequence[dict], models: str, labels: bool) -> dict[str, Mapping[str, Any]]:
        path = out / "plays" / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        done = {r["play_key"] for r in dg._read(path)}
        form = Path(models).stem
        todo = [(j, models, DECODE, str(out), name, labels) for j in jobs
                if f"{name}:{form}:{DECODE}|{L._key(j)}" not in done]
        rows = dg._pool(play_labelled, todo, workers)
        dg._append(path, rows)
        if rows:
            segs.close([(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows])
        return {L._key(r): r for r in dg._read(path)}

    def rollouts(round_: int, beta: float, models: str) -> list[tuple[str, Path, str]]:
        js = L.train_jobs(round_, beta, models, combo, n, horizon)
        todo = [(j, str(out), DECODE) for j in js if not L._rec_path(out, j).exists()]
        rows = dg._pool(record_and_save, todo, workers)
        dg._append(out / "rollout_rows.jsonl", rows)
        if rows:
            segs.close([(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows])
        return [(j["world"], L._rec_path(out, j), f"r{round_}") for j in js]

    def fit(r: int, warm: str, files: Sequence[tuple[str, Path, str]], widen: bool) -> str | None:
        mp = out / "models" / f"s{r}.pt"
        if mp.exists():
            return str(mp)
        (out / "fits").mkdir(parents=True, exist_ok=True)
        held = dg.heldout_worlds([{"world": w} for w, _p, _d in files])
        with own_state_heads():
            sp, so = load_level(warm)
            train, hold, counts = dg.aggregate([(w, p) for w, p, _d in files], held)
            if widen:
                net = widen_gates(sp)
                chk = start_check(sp, net, hold)
                doc["start_check_s1"] = chk
                (out / "fits" / "start_check_s1.json").write_text(json.dumps(chk, indent=1, sort_keys=True) + "\n")
                if not chk["equal"] and not dry:
                    return None
                sp = net
            fr = L.fit_level(sp, so, train, hold) | {"counts": counts, "warm": warm}
            fr["models_sha256"] = save_level(mp, sp, so)
        (out / "fits" / f"s{r}.json").write_text(json.dumps(fr, indent=1, sort_keys=True, default=str) + "\n")
        del train, hold
        gc.collect()
        if fr["diverged"]:
            doc["diverged"] = f"s{r}"
            return None
        return str(mp)

    first = str(REPO / A.KEPT / "models" / f"s0{FIRST[0]}.pt")
    # round 1 and the second student
    files = list(files0) + rollouts(1, dg.BETAS[1], first)
    stamps["round1"] = time.time()
    held = dg.heldout_worlds([{"world": w} for w, _p, _d in files])
    wid = out / "models" / "s0_widened.pt"
    if not wid.exists():
        r1_jobs = {L._rec_path(out, j).name: j for j in L.train_jobs(1, dg.BETAS[1], first, combo, n, horizon)}
        doc["copies_s1"] = A.rechoose_copies(first, [x for x in files if x[0] not in held], wid, r1_jobs)
        (out / "fits").mkdir(parents=True, exist_ok=True)
        (out / "fits" / "copies_s1.json").write_text(json.dumps(doc["copies_s1"], indent=1, sort_keys=True,
                                                                default=str) + "\n")
    elif (out / "fits" / "copies_s1.json").exists():
        doc["copies_s1"] = json.loads((out / "fits" / "copies_s1.json").read_text())
    s1 = fit(1, str(wid), files, widen=True)
    if (out / "fits" / "start_check_s1.json").exists():
        doc["start_check_s1"] = json.loads((out / "fits" / "start_check_s1.json").read_text())
    if s1 is None:
        stop = "s1 diverged" if doc.get("diverged") else "start check: the widened head differs"
        write(doc | {"status": "stopped", "stop": stop})
        return 3
    stamps["s1"] = time.time()
    # the gate behind the second student
    gj = L.gate_jobs(combo, horizon)
    base_new = A.kept_rows("base_v12")
    base_gate = {k: v for k, v in (base_new | A.kept_rows("base_gate")).items() if k in {L._key(j) for j in gj}}
    g = gate_reading(plays("gate_s1", gj, s1, True), base_gate)
    doc["gate"] = g
    stamps["gate"] = time.time()
    if not g["continue"] and not dry:
        write(doc | {"status": "stopped", "stop": "no_convergence"})
        return 3
    # round 2 and the third student
    files += rollouts(2, dg.BETAS[2], s1)
    s2 = fit(2, s1, files, widen=False)
    if s2 is None:
        write(doc | {"status": "stopped", "stop": "s2 diverged"})
        return 3
    stamps["s2"] = time.time()
    # the reading
    v12 = L.v12_jobs(n_v12, horizon)
    lab = A.kept_rows("labeller_v12")
    if n_v12 is not None:
        base_new = {k: v for k, v in base_new.items() if k in {L._key(j) for j in v12}}
    reads = {s: plays(f"v12_{s}", v12, m, A.V_LABELS) for s, m in (("s1", s1), ("s2", s2))}
    gate_v = [L._key(j) for j in gj if j.get("part") != "T"]
    final = v_reading(reads, base_new, lab, gate_v)
    R = L.r_rows(L.references()["members"])
    doc |= {"status": "valid" if not final["all"]["invalid"] else "invalid", "reading": final,
            "s2_vs_R": dg.paired(reads["s2"], R, sorted(k for k in R if k in reads["s2"])),
            "labeller_vs_R": dg.paired(lab, R, sorted(k for k in R if k in lab))}
    stamps["end"] = time.time()
    write(doc)
    return 0 if doc["status"] == "valid" else 2


def recompute(out: Path) -> int:
    """The gate and the reading rebuilt from `plays/*.jsonl`: MATCH 0 / MISMATCH 2."""
    from ..eval import rb_teacher_read as tr

    old = json.loads((out / "reading.json").read_text())

    def rows(name: str) -> dict[str, Mapping[str, Any]]:
        return {L._key(r): r for r in dg._read(out / "plays" / f"{name}.jsonl")}

    gate_rows = rows("gate_s1")
    base_gate = {k: v for k, v in (A.kept_rows("base_v12") | A.kept_rows("base_gate")).items() if k in gate_rows}
    new: dict[str, Any] = {}
    if "gate" in old:
        new["gate"] = gate_reading(gate_rows, base_gate)
    if "reading" in old:
        reads = {s: rows(f"v12_{s}") for s in ("s1", "s2")}
        base_new = {k: v for k, v in A.kept_rows("base_v12").items() if k in reads["s2"]}
        gate_v = [L._key(j) for j in L.gate_jobs(tr.combination()) if j.get("part") != "T"]
        new["reading"] = v_reading(reads, base_new, A.kept_rows("labeller_v12"), gate_v)
    diff = [k for k in new if json.dumps(new[k], sort_keys=True, default=str) !=
            json.dumps(old.get(k), sort_keys=True, default=str)]
    print("MATCH" if not diff else f"MISMATCH {diff}")
    return 0 if not diff else 2


# --- the amendment ---


def document() -> dict[str, Any]:
    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    return {"format": "rb-prereg-dagger-level-amend2-v1", "driver": DRIVER,
            "amends": {"v1": {"prereg": L.PREREG.name, "sha256": L.PREREG_SHA256},
                       "amend1": {"prereg": A.PREREG.name, "sha256": A.PREREG_SHA256}},
            "ruling": "rebuild ruling 69 (the director): amendment 2 of rb_prereg_dagger_level_v1, named as such, frozen "
                      "before play; the rounds proceed and the gate moves behind the second student",
            "method": __doc__, "first": list(FIRST), "gate_sum": GATE_SUM,
            "amend1_gate": {AMEND1_GATE: _sha(REPO / AMEND1_GATE)},
            "own_state": {"inputs": list(OWN_STATE), "columns": {"held": COL_HELD, "limit": COL_LIMIT,
                                                                 "headroom": COL_HEADROOM, "inbound": COL_INBOUND,
                                                                 "max_replenish": L.COL_MAXR},
                          "margin_clip": MARGIN_CLIP, "fill_clip": FILL_CLIP, "ask_cap": L.ACT_TOP},
            "dataset": DATASET, "price": PRICE, "own_state_fit_ratio": OWN_STATE_FIT_RATIO, "stage3_vcpu_h": STAGE3_VCPU_H, "reserve_cover_vcpu_h": RESERVE_COVER,
            "stop_factor": STOP_FACTOR, "betas": {str(k): v for k, v in dg.BETAS.items()}, "v_labels": A.V_LABELS,
            "module_sha256": {"rb_dagger_level": _sha(Path(L.__file__)), "rb_dagger": _sha(Path(dg.__file__)),
                              "rb_dagger_level_amend": _sha(Path(A.__file__))},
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
    ap.add_argument("--records-dir", help="round 0's kept record files (outside git)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx23", choices=tuple(L.TYPES))
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--billed-vcpu-h", type=float, help="size: stage 3's billed base at launch (the ledger booked)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", type=int, help="dry run: the first n training worlds")
    ap.add_argument("--v12", type=int, help="dry run: the first n V-12 world-episodes")
    ap.add_argument("--horizon", type=int, default=L.HORIZON)
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        print("[rb_dagger_level_amend2] refused: --out-dir is required", file=sys.stderr)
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
            problems = prereg_problems() + A.prereg_problems() + L.prereg_problems() + L.copied_problems()
            if a.worlds is not None or a.v12 is not None or a.horizon != L.HORIZON:
                problems.append("a filter needs --dry-run")
            if a.mode == "run" and len(a.source_commit) != 40:
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                raise ValueError("; ".join(problems))
        if a.mode == "size":
            if a.billed_vcpu_h is None:
                raise ValueError("size needs --billed-vcpu-h")
            plan = size_plan(a.type, billed=a.billed_vcpu_h) | {"prereg_sha256": PREREG_SHA256}
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            return exit_(0 if plan["run"] else 3)
        if not a.records_dir:
            raise ValueError("--records-dir is required")
        if not (out / "sizes.json").exists() and not a.dry_run:
            raise ValueError("a real run needs the size step's sizes.json")
        sizes = json.loads((out / "sizes.json").read_text()) if (out / "sizes.json").exists() else size_plan(a.type)
        return exit_(run(out, Path(a.records_dir), a.workers, sizes, a.dry_run, a.source_commit, a.worlds, a.v12,
                         a.horizon))
    except ValueError as exc:
        print(f"[rb_dagger_level_amend2] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
