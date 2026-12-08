"""EXP-0169's amendment (rebuild ruling 68): an amendment of the pre-registration `rb_prereg_dagger_level_v1`, named as
such. The gate's line (0.97 of the base stack) and worlds (the swap's three V-12 calm world-episodes and `calm-082`)
are unchanged; the decode of the producer's toggles and its order of preference are added before they are played.

**The toggle decodes** (the director's three, ruling 68), played with the kept first students (s0A, s0B), no fit:
`t50` = every toggle at the threshold 0.5 (the logit > 0, as run); `acc:exp` = the inventory-expansion bit by an
accumulator, the other two at 0.5; `acc:all` = all three bits by the accumulator. The accumulator: per producer and
bit A starts at 0.5; each decision A <- A + p (the head's probability); when A >= 1 the bit fires and A <- A - 1. It
is deterministic, keeps the expected count of the head's own probabilities, holds no knowledge of the domain, resets
at each episode (a decode object per play; a cycle below the last one seen also resets it) and survives a deepcopy.

**Phase 1's gate, read again** on these plays (the four gate worlds, both forms, events recorded): a (form, decode)
passes at >= 0.97 of the base stack on all four; the rounds take the passing pair with the largest sum of units, a
pair within 1% of that sum with a simpler decode taking its place (`t50`, then `acc:exp`, then `acc:all`). The base
stack's rows are EXP-0169's (`plays/base_v12.jsonl`, `plays/base_gate.jsonl`, by hash). Validity: the `t50` plays equal
EXP-0169's recorded gate rows (units, death). None passes -> stop (exit 3): the expansion head is to be refitted with
own-state features (the director's).

**Every student play records** the student's pre-decode intent (`decision_intent`:
per producing decision the wanted asks before decode fits them into the inventory headroom, L-hat per input, p per
toggle, the bits fired and the accumulator after); the gate's plays and every rollout also the labeller's labels on
the student's states (`label_decision`, `acted_by` = `student` on the gate's plays: its toggles and level L, as
`record_job` labels); the V read's plays only when `V_LABELS` (off: with them the read does not fit stage 3).

**Phase 2 resumes on the kept round-0 records and models** with the chosen pair (ruling 54's plan C, `rb_dagger.BETAS`
rounds 1 and 2): round 1's rollouts with the chosen decode; at s1's fit the copies are chosen again on round 0 plus
round 1's records (`rb_student_v2.choose_copies` on the base normaliser, the scale trigger) and, for the producer, a
column beyond the clip on more than 0.10 of round 1's student-acted records (the second trigger, ruling 68; centre and
robust scale from all the fit's records); the new columns are added to the warm model at zero weight (its function
unchanged; the copies it has kept); s2 warm from s1. The accumulator advances only on student-acted decisions in the
beta-mixed rollouts; a fire the domain gates off (an expansion already running) still uses its unit. Then the students' read on V
at 12 (`rb_dagger.round_reading` / `final_reading`) against the base stack, R and the labeller (EXP-0169's phase-0
rows). The third round is sized apart (ruling 66). If the size's guard passes stage 3's room, the V read is cut to the
first and the last student (s1 not read; the round-3 closure then undetermined).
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
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import rb_dagger as dg
from . import rb_dagger_level as L

DRIVER = "tokenomics.train.rb_dagger_level_amend"
FORMAT = "rb-dagger-level-amend-v1"
DATASET = "EXP-0169-amend"
REPO = L.REPO
DECODES = ("t50", "acc:exp", "acc:all")  # the order of preference (simplest first)
ACC_BITS = {"t50": (), "acc:exp": (2,), "acc:all": (0, 1, 2)}  # toggle index: restoration, upgrade, expansion
ACC_START = 0.5
TIE = 0.01
KEPT = "experiments/EXP-0169-rb-dagger-level/artifacts/run/read"
KEPT_FILES = ("models/s0A.pt", "models/s0B.pt", "plays/base_v12.jsonl", "plays/base_gate.jsonl",
              "plays/labeller_v12.jsonl", "plays/gate_s0A.jsonl", "plays/gate_s0B.jsonl", "rollout_rows.jsonl")
# measured prices (ccx23 4 vCPU, EXP-0169 and its level probe): a student play with the labeller's labels (the probe's
# swap arm, its heaviest gate world 31.0 s), a V-12 play with labels (the student's V price + the labeller's), a T
# rollout with labels (EXP-0169's); DIAGNOSTICS 61: each class at its largest x 1.5
PRICE = {"gate_labelled": 31.0, "v12_labelled": L.PRICE["student_v12"] + L.PRICE["labeller_v12"],
         "v12_plain": L.PRICE["student_v12"], "rollout_t": L.PRICE["rollout_t"]}
V_LABELS = False  # the V read's plays without the labeller's solve (their intent recorded; labels on every gate play
# and every rollout): the read with labels does not fit stage 3 once the ledger worker is booked (the superviser's)
COPY_LOADS = 3  # round0_blocks' two passes over the record files at s1's copy choice, and the clip trigger's pass
CLIP_LINE = 0.10  # ruling 68's second trigger: a column beyond the clip on more than this share of round 1's
# student-acted producer records gets a copy (centre and robust scale from all the fit's records)
STAGE3_VCPU_H = 51.549  # stage 3's share (billed 42.869 and room 8.68 when ruling 68 was given); room = this - billed
STOP_FACTOR = L.STOP_FACTOR
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_dagger_level_amend_v1.json"
PREREG_SHA256 = "76d6e08ac0c74910e04229c39b5bee16ff09d381ab770aa941a828a9b7ebcfc3"
RECORDS_DIR = Path("/srv/research/dagger-records/EXP-0169/run/read/records/r0")  # where freeze reads round 0's records


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# --- the decode ---


class ToggleDecode:
    """The three toggle bits of a producing decision from the gate head's logits (module docstring)."""

    def __init__(self, decode: str) -> None:
        if decode not in ACC_BITS:
            raise ValueError(f"unknown decode {decode!r}")
        self.decode = decode
        self.acc: dict[tuple[str, int], float] = {}
        self.last_cycle: int | None = None

    def reset(self) -> None:
        self.acc = {}
        self.last_cycle = None

    def bits(self, pid: str, cycle: int, logits: np.ndarray) -> tuple[list[bool], list[float]]:
        if self.last_cycle is not None and cycle < self.last_cycle:
            self.reset()  # a new episode
        self.last_cycle = cycle
        logits = np.asarray(logits, np.float64)
        p = 1.0 / (1.0 + np.exp(-logits))
        out = [bool(x > 0) for x in logits]  # t50: the logit > 0, as run
        for k in ACC_BITS[self.decode]:
            a = self.acc.get((pid, k), ACC_START) + float(p[k])
            fire = a >= 1.0
            self.acc[(pid, k)] = a - 1.0 if fire else a
            out[k] = bool(fire)
        return out, [float(x) for x in p]


def decode_policies(decode: ToggleDecode, sink: list | None = None) -> Any:
    """`rb_dagger_level.policies` with the toggle decode in place of the threshold (the level decode unchanged); when
    `sink` is a list each producing decision appends its pre-decode intent there."""

    def policies(sp: Any, so: Any, edge: Any = None, clip: Any = None) -> tuple[Any, Any, Any]:
        import torch

        from ..env.producer_turns import default_accept_policy
        from ..env.spaces import ACTION_LOGIT_BOUND as B
        from . import rb_student_v2 as v2

        _p, order, _a = v2.policies(sp, so, None, clip)
        sp.eval()

        def prod(env: Any, agent: str) -> np.ndarray:
            pid = env._role[agent][1]
            f = v2.producer_features(env, pid, env.system.producer_entity_view(pid), sp)
            if clip is not None:
                clip.add("producer", sp.norm, f)
            with torch.no_grad():
                gates, raw, p, m = L.heads_batch(sp, [L._strip_copies(f, sp.copies)])
                lev = sp.level_over_m(raw).numpy().astype(np.float64) * m if raw.shape[0] else np.zeros(0)
            s = env.spec_
            top = L.ACT_TOP if s.replenish_bound == "headroom" else 1.0
            mr = float(max(1, s.max_replenish[pid]))
            act = np.zeros(s.producing_action_dim, dtype=np.float32)
            wanted, levels = {}, {}
            for gp, lv, pos in zip(f["inputs"], lev, p):
                if gp in s.input_index:
                    ask = max(0.0, float(lv) - float(pos))
                    frac = ask / mr
                    if edge is not None:
                        edge.n += 1
                        edge.edge += int(frac >= top)
                    act[s.input_index[gp]] = min(top, frac) * B if ask > 0 else -B
                    wanted[str(int(gp))] = int(round(min(top, frac) * mr)) if ask > 0 else 0
                    levels[str(int(gp))] = round(float(lv), 4)
            c = int(env.system.cycle_counter)
            fired, prob = decode.bits(pid, c, gates.numpy()[0])
            g_n = s.num_inputs
            act[g_n:g_n + 3] = np.where(np.asarray(fired), B, -B)
            if sink is not None:
                sink.append({"cycle": c, "agent": pid, "role": "producer", "intent": json.dumps(
                    {"wanted": wanted, "level_hat": levels, "p": [round(x, 6) for x in prob], "fired": fired,
                     "acc": {str(k): round(decode.acc.get((pid, k), ACC_START), 6) for k in ACC_BITS[decode.decode]}},
                    sort_keys=True)})
            return act

        return prod, order, default_accept_policy

    return policies


# --- labelled plays (gate and V read) ---


def play_labelled(args: tuple[dict, str, str, str, str] | tuple[dict, str, str, str, str, bool]) -> dict[str, Any]:
    """One student play with the decode, recorded, with its intent and (unless `labels` is False) the labeller's labels
    on its states."""
    import torch

    from ..env.producer_turns import default_fund_policy
    from ..eval import rb_teacher_grid as gr
    from ..eval import rb_teacher_read as tr
    from ..eval.events import rb_record as rr
    from ..eval.events import record as erec
    from ..eval.runner import run_episode
    from . import rb_student as st

    job, models, decode, out, group = args[:5]
    with_labels = bool(args[5]) if len(args) > 5 else True
    torch.set_num_threads(1)
    form = Path(models).stem
    key = f"{group}:{form}:{decode}|{L._key(job)}"
    envs: list[Any] = []
    labels: list[dict[str, Any]] = []
    intent: list[dict[str, Any]] = []
    with rr.recorded(envs), L._Patched():
        env = L.env_for(job)
        teacher = L.make_labeller(tr.combination()) if with_labels else None
        sp, so = L.load_level(models)
        edge, clip = st.EdgeCount(), st.ClipCount()
        dec = ToggleDecode(decode)
        prod, order, accept = decode_policies(dec, intent)(sp, so, edge, clip)
        seq = [0]

        def p(e: Any, agent: str) -> Any:
            if teacher is None:
                a_ = prod(e, agent)
                intent[-1]["seq"] = seq[0]
                seq[0] += 1
                return a_
            pid = e._role[agent][1]
            t_act = np.asarray(teacher.producing(e, agent))
            sp_ = e.spec_
            g_n = sp_.num_inputs
            levels: dict[str, float] = {}
            for gp in sp_.producer_inputs[pid]:
                lv = L.level_of(teacher, e, pid, gp)
                levels[str(int(gp))] = float(math.ceil(lv - L.CEIL_TOL)) if lv > L.CEIL_TOL else 0.0
            a_ = prod(e, agent)
            labels.append({"cycle": int(e.system.cycle_counter), "seq": seq[0], "agent": pid, "role": "producer",
                           "acted_by": "student",
                           "driver_action": json.dumps({"toggles": [bool(x > 0) for x in a_[g_n:g_n + 3]],
                                                        "asks": json.loads(intent[-1]["intent"])["wanted"]},
                                                       sort_keys=True),
                           "label_action": json.dumps({"toggles": [bool(x > 0) for x in t_act[g_n:g_n + 3]],
                                                       "level": levels}, sort_keys=True)})
            intent[-1]["seq"] = seq[0]
            seq[0] += 1
            return a_

        probe, capacity = tr.Probe(), gr.CapacityProbe()
        capacity.attach(env)
        t0 = time.perf_counter()
        run_episode(env, probe.producing(p), probe.ordering(order), seed=int(job["episode"]), action_seed=None,
                    fund_policy=default_fund_policy, accept_policy=accept)
        st_ = env.episode_stats
        u = st_["consumer_fulfilled_units"]
        row = tr._row(job | {"job_id": key, "kind": job.get("kind", "monitor"), "arm": f"{form}:{decode}",
                             "family": job.get("family", "ws_loaded")},
                      st_, float(sum(u.values()) if isinstance(u, dict) else u), time.perf_counter() - t0, probe,
                      capacity)
    eid = erec.episode_id(DATASET, key)
    work = Path(out) / "event_work" / str(eid)
    seed = (job.get("entry") or {}).get("world_seed", 0)
    tables = {"decision_intent": intent} | ({"label_decision": labels} if labels else {})
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=DATASET, job_key=key, arm=f"{form}:{decode}",
                                          world=job["world"], world_seed=int(seed), seed=int(job["episode"]),
                                          horizon=int(job["horizon"]), seconds=float(row.get("seconds") or 0.0)),
                 tables)
    fired = sum(json.loads(i["intent"])["fired"][2] for i in intent)
    lab_exp = sum(json.loads(x["label_action"])["toggles"][2] for x in labels)
    return dict(row) | {"play_key": key, "form": form, "decode": decode, "es_episode_id": str(eid),
                        "es_work": str(work), "clip": clip.report(), "edge": {"n": edge.n, "at_edge": edge.edge},
                        "expansion": {"student_fired": int(fired), "labeller_expand": int(lab_exp) if labels else None,
                                      "decisions": len(intent)},
                        "size": int(job.get("size", 12)), "part": job.get("part"), "regime": job.get("regime")}


# --- phase 2's rollouts with the decode ---


def record_and_save(args: tuple[dict, str, str]) -> dict[str, Any]:
    """`rb_dagger_level.record_and_save` with the chosen decode: `record_job` played with `policies` swapped for
    `decode_policies` (module attribute, restored), the student's intent written beside the labels."""
    from ..eval.events import rb_record as rr
    from ..eval.events import record as erec

    job, out, decode = args
    envs: list = []
    intent: list[dict[str, Any]] = []
    saved = L.policies
    L.policies = decode_policies(ToggleDecode(decode), intent)  # type: ignore[assignment]
    try:
        with rr.recorded(envs):
            rec = L.record_job(job)
    finally:
        L.policies = saved  # type: ignore[assignment]
    dg.save_records(L._rec_path(Path(out), job), rec)
    for i, x in enumerate(intent):
        x["seq"] = i
    eid = erec.episode_id(DATASET, job["job_id"])
    work = Path(out) / "event_work" / str(eid)
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=DATASET, job_key=job["job_id"],
                                          arm=f"level:r{job['round']}:b{job['beta']}:{decode}", world=job["world"],
                                          world_seed=int(job["entry"]["world_seed"]), seed=int(job["episode"]),
                                          horizon=int(job["horizon"]), seconds=float(rec["row"]["seconds"])),
                 {"label_decision": rec["labels"], "decision_intent": intent})
    return rec["row"] | {"records": {"producer": len(rec["producer"]), "orderer": len(rec["orderer"])},
                         "job_id": job["job_id"], "es_episode_id": str(eid), "es_work": str(work)}


# --- the copies chosen again at s1 ---


def clip_shares(norm: Any, files: Sequence[tuple[str, Path, str]], jobs: Mapping[str, Mapping[str, Any]]
                ) -> tuple[dict[str, np.ndarray], int]:
    """Per block and column the share of round 1's student-acted producer records beyond the normaliser's clip
    (`rb_student.ClipCount`'s test), streamed file by file; and their number. A record is student-acted when the
    mixture's draw is at or above its round's beta (`rb_dagger.mix_draw`: deterministic per job, agent and cycle; a
    producer record carries its producer and cycle)."""
    import torch

    hit: dict[str, np.ndarray] = {}
    rows: dict[str, int] = {}
    n = 0
    for _w, p, _d in files:
        job = jobs.get(Path(p).name)
        if job is None:
            continue
        for f, y in dg.load_records(p)["producer"]:
            if dg.mix_draw(job, f"prod_{y['pid']}", int(y["cycle"])) < float(job["beta"]):
                continue
            n += 1
            for k in norm.blocks:
                x = f.get(k)
                if not isinstance(x, np.ndarray) or x.ndim != 2 or not x.shape[0]:
                    continue
                z = ((torch.from_numpy(norm.transform(k, x)) - getattr(norm, f"c_{k}")) /
                     getattr(norm, f"s_{k}")).numpy()
                hit[k] = hit.get(k, 0) + (np.abs(z) > norm.clip).sum(0)
                rows[k] = rows.get(k, 0) + int(x.shape[0])
    return {k: hit[k] / max(1, rows[k]) for k in hit}, n


def rechoose_copies(model: str, files: Sequence[tuple[str, Path, str]], dest: Path,
                    round1_jobs: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """The warm model with the copies chosen again on `files` (round 0's and round 1's training records): the base
    normaliser's `choose_copies` per block (the scale trigger), and for the producer the clip trigger (ruling 68: a
    column beyond the clip on more than `CLIP_LINE` of round 1's student-acted records, `round1_jobs` keyed by record
    file name; its centre and robust scale from all of `files`). Orderer records carry no agent or cycle, so the clip
    trigger reads the producer only. Columns not yet copied are appended at zero weight (the model's function
    unchanged), the copies it has kept. Saves the widened model at `dest`."""
    from . import rb_dagger_offline2 as o2
    from . import rb_imitation as ri
    from . import rb_student as st
    from . import rb_student_v2 as v2

    pm, om = ri.load_models(str(dg.base_models_path()))
    sp1, so1 = st.from_base(pm, om)
    sp, so = L.load_level(model)
    shares, n_acted = clip_shares(sp1.norm, files, round1_jobs or {})
    clip_cols = {k: [int(c) for c in np.flatnonzero(v > CLIP_LINE)] for k, v in shares.items()}
    clip_cols = {k: v for k, v in clip_cols.items() if v}
    tagged = [(w, p, "teacher") for w, p, _d in files]  # round0_blocks reads every file it is given this way
    pb, ob = o2.round0_blocks(tagged, list(sp1.norm.blocks), list(so1.norm.blocks))
    clip_stats: dict[str, dict[str, list[float]]] = {}
    for k, cols in clip_cols.items():
        c, sc = st.robust_scale(sp1.norm.transform(k, pb[k].astype(np.float64))[:, cols])
        clip_stats[k] = {"centre": [float(x) for x in c], "scale": [float(x) for x in sc]}
    pc, pstats = o2.copies_by_block(sp1.norm, pb)
    oc, ostats = o2.copies_by_block(so1.norm, ob)
    scale_chosen = {k: list(v) for k, v in pc.items()}
    for k, cols in clip_cols.items():  # the clip trigger's columns beside the scale trigger's
        have = pc.get(k, [])
        new = [c for c in cols if c not in have]
        if new:
            pc[k] = list(have) + new
            pstats[k] = {"centre": list(pstats.get(k, {}).get("centre", [])) +
                         [clip_stats[k]["centre"][cols.index(c)] for c in new],
                         "scale": list(pstats.get(k, {}).get("scale", [])) +
                         [clip_stats[k]["scale"][cols.index(c)] for c in new]}
    rec: dict[str, Any] = {"scale_trigger": {"producer": scale_chosen, "orderer": {k: list(v) for k, v in oc.items()}},
                           "clip_trigger": {"line": CLIP_LINE, "student_acted_records": n_acted,
                                            "columns": clip_cols,
                                            "shares": {k: [round(float(x), 4) for x in v] for k, v in shares.items()}}}

    def widen(net: Any, chosen: Mapping[str, list[int]], stats: Mapping[str, Any], kind: str) -> tuple[dict, dict]:
        add = {k: [c for c in cols if c not in (net.copies.get(k) or [])] for k, cols in chosen.items()}
        add = {k: v for k, v in add.items() if v}
        st_ = {k: {n: [stats[k][n][chosen[k].index(c)] for c in add[k]] for n in ("centre", "scale")} for k in add}
        state = v2._state_with_copies(net, add, st_)
        union = {k: list(net.copies.get(k) or []) + add.get(k, []) for k in set(net.copies) | set(add)}
        rec[kind] = {"kept": {k: list(v) for k, v in net.copies.items()}, "added": add, "chosen": dict(chosen)}
        return state, union

    ps, pu = widen(sp, pc, pstats, "producer")
    os_, ou = widen(so, oc, ostats, "orderer")
    nsp = L._level_class()(copies=pu, form=sp.form, b0=float(sp.b0))
    if sp.turn is not None:
        nsp.add_turn_heads(**sp.turn.config())
    nsp.load_state_dict(ps)
    nso = v2.StudentV2Orderer(copies=ou)
    nso.load_state_dict(os_)
    rec["models_sha256"] = L.save_level(dest, nsp, nso)
    del pb, ob
    return rec


# --- readings ---


def pair_reading(plays: Mapping[str, Mapping[str, Mapping[str, Any]]], base: Mapping[str, Mapping[str, Any]]
                 ) -> dict[str, Any]:
    """Each (form, decode) through `rb_dagger_level.gate_reading` (0.97 on all four); the chosen pair: the largest sum
    of units among the passing, replaced by a pair with a simpler decode within `TIE` of that sum (the simplest such;
    among one decode the larger sum)."""
    g = L.gate_reading(plays, base)
    passing = [k for k, v in g["forms"].items() if v["passes"]]
    chosen = None
    if passing:
        top = max(g["forms"][k]["units"] for k in passing)
        near = [k for k in passing if g["forms"][k]["units"] >= (1.0 - TIE) * top]
        chosen = min(near, key=lambda k: (DECODES.index(k.split(":", 1)[1]), -g["forms"][k]["units"]))
    return {"pairs": g["forms"], "passing": passing, "chosen": chosen, "stop": None if chosen else "gate_fails"}


def t50_neutrality(plays: Mapping[str, Mapping[str, Mapping[str, Any]]], kept: Mapping[str, Mapping[str, Any]]
                   ) -> list[str]:
    """The `t50` plays equal EXP-0169's recorded gate rows (units, death) per form and world-episode."""
    out = []
    for pair, rows in plays.items():
        form, decode = pair.split(":", 1)
        if decode != "t50":
            continue
        for k, r in rows.items():
            ref = kept.get(f"{form}|{k}")
            if ref is None or (float(r["units"]), bool(r["dead"])) != (float(ref["units"]), bool(ref["dead"])):
                out.append(f"{pair} {k}: {r['units']} / {ref and ref['units']}")
    return out


# --- size ---


def size_plan(type_: str = "ccx23", n_train: int = 83, n_v12: int = 28, billed: float = 42.869,
              cut: bool | None = None, room: float | None = None) -> dict[str, Any]:
    """DIAGNOSTICS 61 (each class at its largest x 1.5): the gate (2 forms x 3 decodes x 4 worlds), rounds 1 and 2's
    rollouts, the record loads (s1's copy choice, the two aggregates), the two fits, the V read (3 students, or 2 when
    the guard would pass the room, stage 3's share less `billed`); the third round sized apart."""
    room = round(STAGE3_VCPU_H - billed, 3) if room is None else room
    w = L.TYPES[type_]
    f = STOP_FACTOR
    gate = 2 * len(DECODES) * 4 * (f * PRICE["gate_labelled"] + L.RECORD_S)
    roll = 2 * n_train * (f * PRICE["rollout_t"] + L.RECORD_S)
    loads = (COPY_LOADS * 3 * n_train + 2 * (3 * n_train) + 2 * (4 * n_train)) * L.LOAD_S
    fits = (L.FIT_S["s1"] + L.FIT_S["s2"]) * L.FIT_RATIO

    def plan(n_students: int) -> dict[str, Any]:
        read = n_students * n_v12 * (f * PRICE["v12_labelled" if V_LABELS else "v12_plain"] + L.RECORD_S)
        work = gate / w + roll / w + loads + fits + read / w
        est = (work + L.SETUP_S) * w / 3600
        return {"students_read": n_students, "work_s": round(work), "estimate_vcpu_h": round(est, 3),
                "guard_vcpu_h": round(f * est, 2), "stop_s": int(f * work)}

    full = plan(3)
    p = plan(2) if (cut if cut is not None else full["guard_vcpu_h"] > room) else full
    return p | {"run": p["guard_vcpu_h"] <= room, "type": type_, "workers": w, "billed_before": billed,
                "room_vcpu_h": room,
                "full_read": full, "cut": p["students_read"] == 2,
                "round3": "sized apart when the closure rule holds (ruling 66)"}


# --- run ---


def kept_rows(name: str, root: Path = REPO) -> dict[str, Mapping[str, Any]]:
    return {L._key(r): r for r in dg._read(root / KEPT / "plays" / f"{name}.jsonl")}


def record_files(records_dir: Path) -> list[tuple[str, Path, str]]:
    """Round 0's kept record files in job order (`rb_dagger_level.train_jobs` rounds 0 at beta 0 then 1)."""
    from ..eval import rb_teacher_read as tr

    out = []
    for beta in (0.0, 1.0):
        for j in L.train_jobs(0, beta, None, tr.combination()):
            p = L._rec_path(records_dir.parent.parent, j)
            out.append((j["world"], records_dir / p.name, "base" if beta == 0.0 else "teacher"))
    return out


def records_digest(files: Sequence[tuple[str, Path, str]]) -> str:
    h = hashlib.sha256()
    for _w, p, _d in files:
        h.update(f"{p.name}:{_sha(p)}\n".encode())
    return h.hexdigest()


def run(out: Path, records_dir: Path, workers: int, sizes: Mapping[str, Any], dry: bool, source_commit: str,
        n: int | None = None, n_v12: int | None = None, horizon: int = L.HORIZON,
        decodes: Sequence[str] = DECODES) -> int:
    """The gate on the decodes, then phase 2 with the chosen pair; resumable on the same `out`."""
    import gc

    from ..eval import rb_teacher_read as tr
    from ..eval.events import rb_record as rr

    out.mkdir(parents=True, exist_ok=True)
    stamps = {"start": time.time()}
    combo = tr.combination()
    segs = rr.Segments(out / "events", DATASET)
    doc: dict[str, Any] = {"format": FORMAT, "dry_run": dry, "source_commit": source_commit, "sizes": dict(sizes),
                           "amends": {"prereg": L.PREREG.name, "sha256": L.PREREG_SHA256}}
    files0 = record_files(records_dir)
    if n is not None:
        keep = sorted({w for w, _p, _d in files0})[:n]
        files0 = [x for x in files0 if x[0] in keep]
    doc["round0_records_digest"] = records_digest(files0)
    if not dry and doc["round0_records_digest"] != pinned_records_digest():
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

    def plays(name: str, jobs: Sequence[dict], models: str, decode: str, labels: bool = True
              ) -> dict[str, Mapping[str, Any]]:
        path = out / "plays" / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        done = {r["play_key"] for r in dg._read(path)}
        form = Path(models).stem
        todo = [(j, models, decode, str(out), name, labels) for j in jobs
                if f"{name}:{form}:{decode}|{L._key(j)}" not in done]
        rows = dg._pool(play_labelled, todo, workers)
        dg._append(path, rows)
        if rows:
            segs.close([(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows])
        return {L._key(r): r for r in dg._read(path)}

    # the gate on the decodes
    models0 = {f: str(REPO / KEPT / "models" / f"s0{f}.pt") for f in L.FORMS}
    gj = L.gate_jobs(combo, horizon)
    base_new = kept_rows("base_v12")
    base_gate = {k: v for k, v in base_new.items() if k in {L._key(j) for j in gj}} | kept_rows("base_gate")
    base_gate = {k: v for k, v in base_gate.items() if k in {L._key(j) for j in gj}}
    pair_plays = {f"{f}:{d}": plays(f"gate_{f}_{d.replace(':', '_')}", gj, models0[f], d)
                  for d in decodes for f in L.FORMS}
    kept_gate = {f"{f}|{k}": r for f in L.FORMS for k, r in kept_rows(f"gate_s0{f}").items()}
    neutral = [] if dry and horizon != L.HORIZON else t50_neutrality(pair_plays, kept_gate)
    g = pair_reading(pair_plays, base_gate)
    doc |= {"gate": g, "t50_neutrality": neutral or "equal",
            "expansion": {k: {w: r["expansion"] for w, r in rows.items()} for k, rows in pair_plays.items()}}
    stamps["gate"] = time.time()
    if neutral and not dry:
        write(doc | {"status": "invalid", "invalid": [f"t50 differs from EXP-0169's gate row: {x}" for x in neutral]})
        return 2
    if g["stop"] and not dry:
        write(doc | {"status": "stopped", "stop": g["stop"]})
        return 3
    chosen = g["chosen"] or f"A:{decodes[-1]}"
    form, decode = chosen.split(":", 1)
    doc["chosen"] = {"form": form, "decode": decode}
    # phase 2
    lab = kept_rows("labeller_v12")
    v12 = L.v12_jobs(n_v12, horizon)
    if n_v12 is not None:
        base_new = {k: v for k, v in base_new.items() if k in {L._key(j) for j in v12}}
        lab = {k: v for k, v in lab.items() if k in base_new}
    def rollouts(round_: int, beta: float, models: str) -> list[tuple[str, Path, str]]:
        js = L.train_jobs(round_, beta, models, combo, n, horizon)
        todo = [(j, str(out), decode) for j in js if not L._rec_path(out, j).exists()]
        rows = dg._pool(record_and_save, todo, workers)
        dg._append(out / "rollout_rows.jsonl", rows)
        if rows:
            segs.close([(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows])
        return [(j["world"], L._rec_path(out, j), f"r{round_}") for j in js]

    m = models0[form]
    reads: dict[str, Any] = {}
    read_students = ("s0", "s1", "s2") if not sizes.get("cut") else ("s0", "s2")
    if "s0" in read_students:
        reads["s0"] = dg.round_reading(plays("v12_s0", v12, m, decode, V_LABELS), base_new, lab)
    files = list(files0)
    for r in (1, 2):
        files += rollouts(r, dg.BETAS[r], m)
        mp = out / "models" / f"s{r}.pt"
        if not mp.exists():
            warm = m
            if r == 1:
                wid = out / "models" / "s0_widened.pt"
                train_files = [x for x in files if x[0] not in dg.heldout_worlds([{"world": w} for w, _p, _d in files])]
                r1_jobs = {L._rec_path(out, j).name: j for j in L.train_jobs(1, dg.BETAS[1], models0[form], combo, n,
                                                                            horizon)}
                doc["copies_s1"] = rechoose_copies(m, train_files, wid, r1_jobs)
                (out / "fits").mkdir(parents=True, exist_ok=True)
                (out / "fits" / "copies_s1.json").write_text(json.dumps(doc["copies_s1"], indent=1, sort_keys=True,
                                                                        default=str) + "\n")
                warm = str(wid)
            sp, so = L.load_level(warm)
            held = dg.heldout_worlds([{"world": w} for w, _p, _d in files])
            train, hold, counts = dg.aggregate([(w, p) for w, p, _d in files], held)
            fr = L.fit_level(sp, so, train, hold) | {"counts": counts, "warm": warm}
            fr["models_sha256"] = L.save_level(mp, sp, so)
            (out / "fits").mkdir(parents=True, exist_ok=True)
            (out / "fits" / f"s{r}.json").write_text(json.dumps(fr, indent=1, sort_keys=True, default=str) + "\n")
            del train, hold
            gc.collect()
            if fr["diverged"]:
                write(doc | {"status": "stopped", "stop": f"s{r} diverged", "rounds": reads})
                return 3
        elif r == 1 and (out / "fits" / "copies_s1.json").exists():
            doc["copies_s1"] = json.loads((out / "fits" / "copies_s1.json").read_text())
        m = str(mp)
        if f"s{r}" in read_students:
            reads[f"s{r}"] = dg.round_reading(plays(f"v12_s{r}", v12, m, decode, V_LABELS), base_new, lab)
        stamps[f"round{r}"] = time.time()
    if "s1" in reads:
        r3 = dg.round3_due(reads["s1"]["closure"], reads["s2"]["closure"])
    else:
        r3 = {"play": False, "undetermined": "s1 not read (the V read cut to the first and the last student)"}
    final = dg.final_reading(reads, "s2", r3)
    R = L.r_rows(L.references()["members"])
    s2_rows = {L._key(r): r for r in dg._read(out / "plays" / "v12_s2.jsonl")}
    doc |= {"status": "valid" if not final["invalid"] else "invalid", "reading": final, "round3_due": r3.get("play"),
            "s2_vs_R": dg.paired(s2_rows, R, sorted(k for k in R if k in s2_rows)),
            "labeller_vs_R": dg.paired(lab, R, sorted(k for k in R if k in lab))}
    stamps["end"] = time.time()
    write(doc)
    return 0 if doc["status"] == "valid" else 2


def recompute(out: Path) -> int:
    """The gate on the decodes and the students' reading rebuilt from `plays/*.jsonl`: MATCH 0 / MISMATCH 2."""
    old = json.loads((out / "reading.json").read_text())

    def rows(name: str) -> dict[str, Mapping[str, Any]]:
        return {L._key(r): r for r in dg._read(out / "plays" / f"{name}.jsonl")}

    pairs = {k: rows(f"gate_{k.split(':')[0]}_{k.split(':', 1)[1].replace(':', '_')}") for k in old["gate"]["pairs"]}
    worlds = next(iter(old["gate"]["pairs"].values()))["ratio"]
    base_gate = {k: v for k, v in (kept_rows("base_v12") | kept_rows("base_gate")).items() if k in worlds}
    new: dict[str, Any] = {"gate": pair_reading(pairs, base_gate)}
    if "reading" in old:
        base_new, lab = kept_rows("base_v12"), kept_rows("labeller_v12")
        names = [k for k in ("s0", "s1", "s2") if (out / "plays" / f"v12_{k}.jsonl").exists()]
        base_new = {k: v for k, v in base_new.items() if k in rows("v12_s2")}
        lab = {k: v for k, v in lab.items() if k in base_new}
        reads = {k: dg.round_reading(rows(f"v12_{k}"), base_new, lab) for k in names}
        r3 = dg.round3_due(reads["s1"]["closure"], reads["s2"]["closure"]) if "s1" in reads else \
            {"play": False, "undetermined": "s1 not read (the V read cut to the first and the last student)"}
        new["reading"] = dg.final_reading(reads, "s2", r3)
    diff = [k for k in new if json.dumps(new[k], sort_keys=True, default=str) !=
            json.dumps(old.get(k), sort_keys=True, default=str)]
    print("MATCH" if not diff else f"MISMATCH {diff}")
    return 0 if not diff else 2


# --- the amendment ---


def document() -> dict[str, Any]:
    from ..eval.events import driver_tables as dt

    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    return {"format": "rb-prereg-dagger-level-amend-v1", "driver": DRIVER,
            "amends": {"prereg": L.PREREG.name, "sha256": L.PREREG_SHA256},
            "ruling": "rebuild ruling 68 (the director): an amendment of rb_prereg_dagger_level_v1, named as such; the "
                      "gate's line and worlds unchanged; the decode arms and their order of preference added before "
                      "they are played",
            "method": __doc__, "decodes": list(DECODES), "acc_bits": {k: list(v) for k, v in ACC_BITS.items()},
            "acc_start": ACC_START, "tie": TIE, "gate_line": L.GATE_LINE, "gate_extra": L.GATE_EXTRA,
            "dataset": DATASET, "kept": {f: _sha(REPO / KEPT / f) for f in KEPT_FILES},
            "price": PRICE, "v_labels": V_LABELS, "copy_loads": COPY_LOADS, "clip_line": CLIP_LINE, "stage3_vcpu_h": STAGE3_VCPU_H, "stop_factor": STOP_FACTOR,
            "betas": {str(k): v for k, v in dg.BETAS.items()},
            "module_sha256": {"rb_dagger_level": _sha(Path(L.__file__)), "rb_dagger": _sha(Path(dg.__file__)),
                              "driver_schema": _sha(dt.SCHEMA_PATH)},
            "x86": True, "source_sha256": hashlib.sha256(body.encode()).hexdigest()}


def prereg_problems() -> list[str]:
    """The pin and the code (`round0_records_digest`, written at freeze from the records, is checked by the run)."""
    if not PREREG_SHA256 or not PREREG.exists():
        return [f"{PREREG.name} is not pinned"]
    raw = PREREG.read_bytes()
    out = [] if hashlib.sha256(raw).hexdigest() == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(raw), document()
    doc.pop("round0_records_digest", None)
    return out + [f"{PREREG.name}: {k} differs" for k in sorted(set(doc) | set(want)) if doc.get(k) != want.get(k)]


def pinned_records_digest() -> str | None:
    return json.loads(PREREG.read_text()).get("round0_records_digest") if PREREG.exists() else None


def freeze(records_dir: Path = RECORDS_DIR) -> str:
    text = json.dumps(document() | {"round0_records_digest": records_digest(record_files(records_dir))}, indent=1,
                      sort_keys=True) + "\n"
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
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", type=int, help="dry run: the first n training worlds")
    ap.add_argument("--v12", type=int, help="dry run: the first n V-12 world-episodes")
    ap.add_argument("--horizon", type=int, default=L.HORIZON)
    ap.add_argument("--decodes", default=",".join(DECODES), help="dry run: a subset")
    ap.add_argument("--billed-vcpu-h", type=float, help="size: stage 3's billed base at launch (the ledger worker booked)")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze(Path(a.records_dir) if a.records_dir else RECORDS_DIR))
        return 0
    if not a.out_dir:
        print("[rb_dagger_level_amend] refused: --out-dir is required", file=sys.stderr)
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
        decodes = tuple(x for x in a.decodes.split(",") if x)
        if not a.dry_run:
            problems = prereg_problems() + L.prereg_problems() + L.copied_problems()
            if a.worlds is not None or a.v12 is not None or a.horizon != L.HORIZON or decodes != DECODES:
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
                         a.horizon, decodes))
    except ValueError as exc:
        print(f"[rb_dagger_level_amend] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
