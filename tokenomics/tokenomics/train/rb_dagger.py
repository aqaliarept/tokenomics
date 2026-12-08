"""Stage 3b, DAgger (rebuild design.md D8.4, rulings 46, 51): the stage-1 stack drives, the teacher labels the states it
reaches, the heads it labels are retrained. This module grows with task 3.3; so far its base stack (ruling 51 (b)).

The base stack: D8.4's "stage-1 stack with the better units" under ruling 46's default accept turn: EXP-0158 attempt
5's `rb_imit_split` producer and orderer heads with the domain's default accept policy (`rb_imit_split_def`: 4,575
units on V at 12 against `rb_imit_whole_def`'s 4,260, both level with their teachers). The learned accept head stays out
of stage 3b (ruling 46: its input lacks the capacity the higher-priced bids leave)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
BASE_DECODE = "split"  # D8.4: the default-accept stack with the better units on V at 12 (EXP-0158 attempt 5)
BASE_MODELS = "experiments/EXP-0158-rb-imitation/artifacts/attempt-5/run/imit/models_rb_imit_split.pt"
BASE_MODELS_SHA256 = "1bf1d7d45c0498f87a282d2a9b554c363cdfaeb3eae49435def93524f12758f7"


def base_models_path(root: Path = REPO) -> Path:
    """The base stack's checkpoint, checked against its pin (refused when it differs or is an LFS pointer)."""
    p = root / BASE_MODELS
    data = p.read_bytes()
    if data[:40].startswith(b"version https://git-lfs"):
        raise ValueError(f"{p} is an LFS pointer (git lfs pull)")
    got = hashlib.sha256(data).hexdigest()
    if got != BASE_MODELS_SHA256:
        raise ValueError(f"{p}: sha256 {got} is not the pinned base stack's {BASE_MODELS_SHA256}")
    return p


def base_stack(root: Path = REPO) -> tuple[Any, Any, Any]:
    """(producing, ordering, accept) policies of the base stack: the learned producer and orderer heads, the domain's
    default accept turn (ruling 46)."""
    from . import rb_imitation as ri

    pm, om = ri.load_models(str(base_models_path(root)))
    return ri.policies(pm, om, BASE_DECODE, default_accept=True)


# --- the teacher (ruling 51: chosen after EXP-0162 attempt 2; the code takes either) ---

TEACHERS = ("present", "invest")  # `present`: rb_teacher (EXP-0160); `invest`: stage B's `invest:utilg` (EXP-0162)


def make_teacher(kind: str, combo: str) -> Any:
    """The labelling teacher with the off-plan accept step (ruling 51 (a)): `present` = `rb_teacher` at the chosen
    combination; `invest` = stage B's floored `util` arm (ruling 50). `combo` = `forecast|<rule>|<H>|<w>`."""
    from ..eval.rb_teacher_grid import GAMMA
    from ..eval.rb_teacher_offplan import OffPlanTeacher, with_off_plan

    _, rule, h, w = combo.split("|")
    if kind == "present":
        return OffPlanTeacher(mode="forecast", rule=rule, horizon=int(h), w_forecast=float(w), gamma=GAMMA)
    if kind == "invest":
        from ..eval.rb_teacher_invest import InvestTeacher

        return with_off_plan(InvestTeacher)(invest="util", rule=rule, horizon=int(h), w_forecast=float(w),
                                             gamma=GAMMA, floor=True)
    raise ValueError(f"unknown teacher {kind!r}; {TEACHERS}")


def student(models: str | None, root: Path = REPO) -> tuple[Any, Any, Any]:
    """The driving stack: the base stack (round 0, its old head) or a round's fitted student (`rb_student`'s nets and
    policies), always on the default accept turn (ruling 46)."""
    if models is None:
        return base_stack(root)
    from . import rb_student as st

    sp, so = load_student(models)
    return st.policies(sp, so)


def mix_draw(job: dict, agent: str, cycle: int) -> float:
    """U[0, 1) per (world, episode, replicate, round, agent, cycle): the teacher acts on a decision when the draw is
    below the round's beta (DAgger's mixture); process-independent."""
    import hashlib

    parts = ("rb-dagger-mix-v1", job["world"], job["episode"], job["replicate"], job["round"], agent, cycle)
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return (int.from_bytes(digest[:8], "big") >> 11) / float(1 << 53)


def record_job(job: dict) -> dict[str, Any]:
    """One DAgger episode: the student drives, the teacher labels every producer and orderer decision at the states
    the mixture reaches; on a decision whose draw is below `beta` the teacher's action is played instead (and the
    producer's accept turn is then the teacher's, with the off-plan step; else the default turn, ruling 46). The
    teacher's plan and routing are computed on every decision either way. Returns the records in the student's format
    (ruling 52: producer (`rb_student.producer_features`, `rb_student.replenish_label`: gates + u on the log scale),
    orderer (`rb_student.orderer_features`, split shares)) and the episode row. beta = 0 and beta = 1 are round 0's two
    drivers (the base stack, the teacher), whose records fit the normaliser (C2)."""
    import torch

    from ..env.producer_turns import default_accept_policy, default_fund_policy
    from ..eval.rb_teacher_grid import _env_for
    from ..eval.runner import run_episode
    from . import rb_imitation as ri
    from . import rb_nets as rn
    from . import rb_student as st

    torch.set_num_threads(1)
    env = _env_for(job)
    teacher = make_teacher(job["teacher"], job["combo"])
    sp_, so_, _sa = student(job.get("models"))
    beta = float(job["beta"])
    prod, orde = [], []
    acted = {"producer": [0, 0], "orderer": [0, 0]}  # [teacher, student] decisions played
    by_teacher: set[tuple[int, str]] = set()  # (cycle, producer id): the teacher played the producer's decision

    def p(e: Any, agent: str) -> Any:
        pid = e._role[agent][1]
        t_act = teacher.producing(e, agent)
        f = st.producer_features(e, pid, e.system.producer_entity_view(pid))
        prod.append((rn.index_arrays(f, rn.PRODUCER_EDGES), st.replenish_label(e, pid, t_act, f["inputs"])))
        if mix_draw(job, agent, e.system.cycle_counter) < beta:
            acted["producer"][0] += 1
            by_teacher.add((e.system.cycle_counter, pid))
            return t_act
        acted["producer"][1] += 1
        return sp_(e, agent)

    def o(e: Any, agent: str) -> Any:
        t_act = teacher.ordering(e, agent)  # also records the teacher's routing (the off-plan step reads it)
        slots, f = st.orderer_features(e, agent)
        if f is not None:
            ys = ri._split_labels(e, slots, f, t_act)
            if any(len(y) > 1 for y in ys):
                orde.append((rn.orderer_arrays(f), ys))
        if mix_draw(job, agent, e.system.cycle_counter) < beta:
            acted["orderer"][0] += 1
            return t_act
        acted["orderer"][1] += 1
        return so_(e, agent)

    def a(e: Any, agent: str) -> Any:
        pid = e._role[agent][1]
        if (e.system.cycle_counter, pid) in by_teacher:
            return teacher.accept(e, agent)
        return default_accept_policy(e, agent)

    run_episode(env, p, o, seed=int(job["episode"]), action_seed=None, fund_policy=default_fund_policy,
                accept_policy=a)
    row = ri._row(env, job | {"stack": "rb_dagger"}, f"dagger:r{job['round']}") | {
        "acted": acted, "offplan": dict(getattr(teacher, "offplan", {})), "declines": dict(teacher.declines)}
    return {"job": job["job_id"], "producer": prod, "orderer": orde, "row": row}


# --- ruling 54: plan C (rounds 0-2, a pinned round-3 rule), the lean fit, the monitors, the reading ---

FORMAT = "rb-dagger-v1"
HORIZON = 100
BETAS = {1: 0.5, 2: 0.0, 3: 0.0}  # round 0 = two drivers (beta 0 and 1); round 3 only by ROUND3 (ruling 54)
ROUND3 = {"closure_below": 0.9, "closure_gain_at_least": 0.1, "reserve_vcpu_h": 5.0}
SAMPLE = {"producer": 300_000, "orderer": 300_000}  # per record kind; producer records never thinned below this
HELDOUT_EVERY = 10  # every 10th training world (sorted by id) is held out, the same every round
EPOCHS = {"first": 4, "more": 2, "max": 8, "fall": 0.01}  # 4, then +2 while held-out fell > 1% over the last epoch
TRUNK_STOP = 10.0  # the fit stops when the trunk's max |h| on the probe passes 10 x its value at the fit's start
TRUNK_PROBE = 256  # the probe: the first producer records of the held-out set (else of the training set)
FLOOR_SE = 3.0
GUARD_KEYS = ("dead", "cap_end", "full_share", "worst_fill")


def _key(job: Mapping[str, Any]) -> str:
    return f"{job['world']}|{job['episode']}"


def train_jobs(round_: int, beta: float, teacher: str, combo: str, models: str | None, n: int | None = None,
               horizon: int = HORIZON) -> list[dict]:
    """One rollout per stage-1 training world at 12 (ruling 25), episode 0, replicate 0, under `headroom`."""
    from ..eval import rb_teacher_grid as gr
    from . import rb_imitation as ri

    es = [e for e in ri.train_list() if "-12-" in str(e.id)]
    es = es[:n] if n else es
    out = []
    for e in es:
        j = gr._job(e, horizon, "dagger", combo, gr.HEADROOM)
        out.append(j | {"round": round_, "beta": beta, "teacher": teacher, "combo": combo, "models": models,
                        "job_id": f"dagger:r{round_}:b{beta}|{e.id}|{j['episode']}"})
    return out


def heldout_worlds(jobs: Sequence[Mapping[str, Any]]) -> set[str]:
    ws = sorted({j["world"] for j in jobs})
    return set(ws[::HELDOUT_EVERY])


def stride(n: int, k: int) -> list[int]:
    """k of range(n) by a fixed stride (all when n <= k): deterministic, no draw."""
    return list(range(n)) if n <= k else [int(i * n // k) for i in range(k)]


def save_records(path: Path, rec: Mapping[str, Any]) -> None:
    import gzip
    import pickle

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wb") as fh:
        pickle.dump({"producer": rec["producer"], "orderer": rec["orderer"]}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def load_records(path: Path) -> dict[str, list]:
    import gzip
    import pickle

    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


def aggregate(rec_files: Sequence[tuple[str, Path]], held: set[str]) -> tuple[dict[str, list], dict[str, list], dict]:
    """(train, held-out, counts): every record of `rec_files` ((world, path) in job order); training records per kind
    thinned to `SAMPLE` by a fixed stride over their job-order index (producer records never thinned below 300 k)."""
    counts = {"train": {"producer": 0, "orderer": 0}, "held": {"producer": 0, "orderer": 0}}
    for w, p in rec_files:  # first pass: counts only
        r = load_records(p)
        for k in counts["train"]:
            counts["held" if w in held else "train"][k] += len(r[k])
    pick = {k: set(stride(counts["train"][k], SAMPLE[k])) for k in SAMPLE}
    train: dict[str, list] = {"producer": [], "orderer": []}
    hold: dict[str, list] = {"producer": [], "orderer": []}
    at = {"producer": 0, "orderer": 0}
    for w, p in rec_files:
        r = load_records(p)
        for k in train:
            if w in held:
                hold[k] += r[k]
                continue
            for x in r[k]:
                if at[k] in pick[k]:
                    train[k].append(x)
                at[k] += 1
    counts["sampled"] = {k: len(v) for k, v in train.items()}
    return train, hold, counts


def fit_student(sp: Any, so: Any, train: Mapping[str, list], held: Mapping[str, list], seed: int = 0) -> dict:
    """The lean fit (ruling 54): stage 1's method (Adam, gradient-norm clip, geometric learning rate over at most 8
    epochs, the divergence stop, the played epoch by held-out) on records in memory; 4 epochs, then 2 more at a time
    while the held-out score fell by more than 1% over the last epoch, at most 8. Returns the fit record."""
    import time

    import numpy as np
    import torch

    from . import rb_imitation as ri
    from . import rb_student as st

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = list(sp.parameters()) + list(so.parameters())
    opt = torch.optim.Adam(params, lr=ri.FIT["lr"])
    batch = ri.FIT["batch"]
    kinds = ("producer", "orderer")
    n = max(len(train[k]) for k in kinds)
    steps = max(1, n // batch)

    def evaluate() -> dict[str, float]:
        tot: dict[str, float] = {}
        m = max(len(held[k]) for k in kinds)
        hs = max(1, m // batch)
        with torch.no_grad():
            for s_ in range(hs):
                b = {k: held[k][s_ * len(held[k]) // hs:(s_ + 1) * len(held[k]) // hs] for k in kinds}
                for k, v in st.student_losses(sp, so, b).items():
                    tot[k] = tot.get(k, 0.0) + float(v) / hs
        return tot

    def score(h: Sequence[Mapping[str, float]], e: int) -> float:
        return sum(h[e][k] / h[0][k] if h[0][k] > 0 else 1.0 for k in h[0]) / len(h[0])

    curve, heldc, offsets, states, lrs = [], [], [], [], []
    stop, ep, planned = None, 0, EPOCHS["first"]
    probe_fs = [f for f, _ in (held["producer"] or train["producer"])[:TRUNK_PROBE]]
    h0 = st.trunk_max(sp, probe_fs)
    trunk = [h0]
    t0 = time.perf_counter()
    while ep < planned:
        lrs.append(ri.epoch_lr(ep, EPOCHS["max"]))
        for grp in opt.param_groups:
            grp["lr"] = lrs[-1]
        idx = {k: rng.permutation(len(train[k])) for k in kinds}
        tot: dict[str, float] = {}
        probe: list = []
        for s_ in range(steps):
            b = {k: [train[k][int(i)] for i in idx[k][s_ * len(idx[k]) // steps:(s_ + 1) * len(idx[k]) // steps]]
                 for k in kinds}
            ri._SLOT_PROBE = probe
            try:
                ls = st.student_losses(sp, so, b)
            finally:
                ri._SLOT_PROBE = None
            loss = sum(ls.values())
            if not getattr(loss, "requires_grad", False):  # an empty minibatch (no records of either kind)
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, ri.FIT["clip"])
            opt.step()
            for k, v in ls.items():
                tot[k] = tot.get(k, 0.0) + float(v.detach()) / steps
        curve.append(tot)
        offsets.append(ri.slot_stats(probe)[0])
        states.append({"producer": {k: v.detach().clone() for k, v in sp.state_dict().items()},
                       "orderer": {k: v.detach().clone() for k, v in so.state_dict().items()}})
        stop = ri.diverged(curve, offsets)
        trunk.append(st.trunk_max(sp, probe_fs))
        if stop is None and h0 > 0 and trunk[-1] > TRUNK_STOP * h0:  # the director's addition to ruling 54
            stop = {"epoch": len(curve), "trunk": True, "max_h": trunk[-1], "max_h_start": h0}
        if stop is not None:
            break
        heldc.append(evaluate())
        ep += 1
        if ep == planned and planned < EPOCHS["max"] and len(heldc) >= 2 and \
                score(heldc, -2) - score(heldc, -1) > EPOCHS["fall"] * score(heldc, -2):
            planned = min(EPOCHS["max"], planned + EPOCHS["more"])
    pick = ri.played_epoch(heldc) if heldc and stop is None else len(states) - 1
    sp.load_state_dict(states[pick]["producer"])
    so.load_state_dict(states[pick]["orderer"])
    still = (stop is None and len(heldc) >= 2 and len(heldc) == EPOCHS["max"]
             and score(heldc, -2) - score(heldc, -1) > EPOCHS["fall"] * score(heldc, -2))
    return {"epochs": len(curve), "played_epoch": pick + 1, "curve": curve, "heldout_curve": heldc, "epoch_lr": lrs,
            "slot_offset_median": offsets, "diverged": stop, "still_falling_at_max": still, "trunk_max_h": trunk,
            "steps_per_epoch": steps, "decisions": {k: len(train[k]) for k in kinds},
            "heldout_decisions": {k: len(held[k]) for k in kinds}, "seconds": round(time.perf_counter() - t0, 1)}


def new_student(records_r0: Mapping[str, Mapping[str, list]]) -> tuple[Any, Any, dict]:
    """The round-1 student: the base stack carried over (`rb_student.from_base`), its normalisers fitted once on round
    0's two drivers at equal weight and its first layers folded (C2); frozen for every round after."""
    from . import rb_imitation as ri
    from . import rb_student as st

    pm, om = ri.load_models(str(base_models_path()))
    sp, so = st.from_base(pm, om)
    rec = {}
    for tag, net, kind in (("producer", sp, "producer"), ("orderer", so, "orderer")):
        feats = st.equal_weight([f for f, _ in records_r0["base"][kind]], [f for f, _ in records_r0["teacher"][kind]])
        rec[tag] = {"rows": len(feats), "fit": st.refit(net, feats), "clip": st.clip_report(net.norm, feats)}
    rec["head_bias"] = st.init_head(sp, [y for d in ("base", "teacher") for _, y in records_r0[d]["producer"]])
    return sp, so, rec


# --- monitors (V at 12 decides c_r and `better`; the panel at 12 and the 42 cells reported) ---


def monitor_jobs(n_worlds: str | None = None, episodes: int | None = None, horizon: int = HORIZON) -> list[dict]:
    """3.2's world-episodes (V and the panel at 12 and 42), one job each, the teacher read's env (`jobs_for`)."""
    from ..eval import rb_teacher_read as tr

    s = tr.select(tr.sample(), tr._parse_worlds(n_worlds), episodes)
    return [j | {"kind": "monitor"} for j in tr.jobs_for(s, horizon, tr.combination(), (tr.DECIDING,))
            if j["kind"] == "teacher"]


def play_monitor(job: dict) -> dict[str, Any]:
    """The base stack (`models` None) or a round's student on one monitor job; 3.2's row (`rb_teacher_read._row`) plus
    the clip report and the replenish head's upper-edge count."""
    import time

    import torch

    from ..env.producer_turns import default_fund_policy
    from ..eval import rb_teacher_read as tr
    from ..eval.rb_teacher_grid import CapacityProbe, _env_for
    from ..eval.runner import run_episode
    from . import rb_student as st

    torch.set_num_threads(1)
    env = _env_for(job)
    clip, edge = st.ClipCount(), st.EdgeCount()
    if job.get("models"):
        sp, so = load_student(job["models"])
        p, o, a = st.policies(sp, so, edge, clip)
    else:
        p, o, a = base_stack()
    probe, capacity = tr.Probe(), CapacityProbe()
    capacity.attach(env)
    t0 = time.perf_counter()
    run_episode(env, probe.producing(p), probe.ordering(o), seed=int(job["episode"]), action_seed=None,
                fund_policy=default_fund_policy, accept_policy=a)
    st_ = env.episode_stats
    u = st_["consumer_fulfilled_units"]
    row = tr._row(job, st_, float(sum(u.values()) if isinstance(u, dict) else u), time.perf_counter() - t0, probe,
                  capacity)
    return row | {"stack": job.get("stack", "base"), "clip": clip.report() if job.get("models") else None,
                  "edge": {"n": edge.n, "at_edge": edge.edge}}


def save_student(path: Path, sp: Any, so: Any) -> str:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"producer": sp.state_dict(), "orderer": so.state_dict()}, tmp)
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_student(path: str) -> tuple[Any, Any]:
    import torch

    from . import rb_student as st

    d = torch.load(path, weights_only=True)
    sp, so = st.RbStudentProducer(), st.RbStudentOrderer()
    sp.add_turn_heads()
    sp.load_state_dict(d["producer"])
    so.load_state_dict(d["orderer"])
    return sp, so


def _worst_fill(r: Mapping[str, Any]) -> float | None:
    import json

    v = r["gate_row"].get("consumer_fill_rate")
    d = json.loads(v) if isinstance(v, str) and v else (v or {})
    xs = [float(x) for x in d.values() if x is not None]
    return min(xs) if xs else None


def _metric(r: Mapping[str, Any], k: str) -> float | None:
    from ..eval import rb_teacher_read as tr

    if k == "dead":
        return float(bool(r["dead"]))
    if k == "cap_end":
        v = (r.get("capacity") or {}).get("cap_end")
        return None if v is None else float(v)
    if k == "full_share":
        return tr._full_share(r)
    return _worst_fill(r)


def paired(stud: Mapping[str, Mapping[str, Any]], base: Mapping[str, Mapping[str, Any]],
           keys: Sequence[str]) -> dict[str, Any]:
    """Per world (a world = the mean of its episodes), the student minus the base stack: units `better` / `parity` /
    `short` by 3 SE over worlds (`undefined` below 2 worlds); a guard is `worse` when its paired mean is below -3 SE
    (working capacity at the end, full-order share, worst fill) or, for deaths, above +3 SE or with more deaths in
    total than the base stack."""
    from statistics import fmean, stdev

    per: dict[str, dict[str, list[float]]] = {}
    deaths = {"student": 0, "base": 0}
    for k in keys:
        s_, b_ = stud.get(k), base.get(k)
        if s_ is None or b_ is None:
            continue
        deaths["student"] += bool(s_["dead"])
        deaths["base"] += bool(b_["dead"])
        w = per.setdefault(k.split("|")[0], {})
        w.setdefault("units", []).append(float(s_["units"]) - float(b_["units"]))
        for g_ in GUARD_KEYS:
            a, b = _metric(s_, g_), _metric(b_, g_)
            if a is not None and b is not None:
                w.setdefault(g_, []).append(a - b)

    def stat(name: str) -> tuple[float | None, float | None]:
        d = [fmean(v[name]) for v in per.values() if v.get(name)]
        if len(d) < 2:
            return (fmean(d) if d else None), None
        return fmean(d), stdev(d) / len(d) ** 0.5

    m, se = stat("units")
    lab = "undefined" if se is None else "better" if m > FLOOR_SE * se else "short" if m < -FLOOR_SE * se else "parity"
    guards = {}
    for g_ in GUARD_KEYS:
        gm, gse = stat(g_)
        if g_ == "dead":
            worse = deaths["student"] > deaths["base"] or (gse is not None and gm > FLOOR_SE * gse)
        else:
            worse = gse is not None and gm < -FLOOR_SE * gse
        guards[g_] = {"d": gm, "se": gse, "worse": bool(worse)}
    return {"worlds": len([v for v in per.values() if v.get("units")]), "d": m, "se": se, "label": lab,
            "guards": guards, "deaths": deaths, "any_guard_worse": any(v["worse"] for v in guards.values())}


def closure(stud: Mapping[str, Mapping[str, Any]], base: Mapping[str, Mapping[str, Any]],
            teacher: Mapping[str, Mapping[str, Any]], keys: Sequence[str]) -> dict[str, Any]:
    """c = (student - base) / (teacher - base) in pooled units on `keys`; undefined unless the teacher is ahead of the
    base stack by 3 SE (paired per world)."""
    ks = [k for k in keys if k in stud and k in base and k in teacher]
    if not ks:
        return {"c": None, "defined": False}
    tb = paired(teacher, base, ks)
    su = sum(float(stud[k]["units"]) for k in ks)
    bu = sum(float(base[k]["units"]) for k in ks)
    tu = sum(float(teacher[k]["units"]) for k in ks)
    ok = tb["label"] == "better"
    return {"c": (su - bu) / (tu - bu) if ok and tu != bu else None, "defined": bool(ok),
            "teacher_minus_base": {"d": tb["d"], "se": tb["se"], "label": tb["label"]}}


def round3_due(c1: Mapping[str, Any], c2: Mapping[str, Any]) -> dict[str, Any]:
    """Ruling 54: round 3 (beta 0) when c_2 < 0.9 and c_2 - c_1 >= 0.1; no round 3 when either closure is undefined."""
    if not (c1.get("defined") and c2.get("defined")) or c1["c"] is None or c2["c"] is None:
        return {"play": False, "why": "closure undefined"}
    play = c2["c"] < ROUND3["closure_below"] and c2["c"] - c1["c"] >= ROUND3["closure_gain_at_least"]
    return {"play": bool(play), "c1": c1["c"], "c2": c2["c"],
            "why": "c_2 < 0.9 and c_2 - c_1 >= 0.1" if play else "the rule does not hold"}


# --- the teacher's V rows (closure), the prices, the run, the reading, the pre-registration ---

DRIVER = "tokenomics.train.rb_dagger"
# the labeller's rows on V (by hash; no replay): `present` = EXP-0160's `rb_teacher`, `invest` = EXP-0163's `invest:utilg`
TEACHER_ROWS = {
    "present": ("experiments/EXP-0160-rb-teacher-read/artifacts/read/rows.jsonl", "rb_teacher",
                "4b9ad40ecdbead7bf622f6b819c59b84ada194d11b7899aabfd0b7fa01016c49"),
    "invest": ("experiments/EXP-0163-rb-stageb-v-read/artifacts/read/rows.jsonl", "invest:utilg", ""),
}
TEACHER = "present"  # EXP-0163's labeller rule (5747e2d6): read 1 gave no licence, so the present teacher labels
FIT_S_PER_DECISION_EPOCH = 2.7e-4  # the lean fit, measured (held-out pass included; b772b1a1's smoke: 2.57e-4)
# measured seconds per horizon-100 episode (the research VM), priced x 1.5 (DIAGNOSTICS 61: classes timed on fewer than
# three world-episodes are priced in the size step from these with the rule's factor, named in sizes.json)
RECORD_S = {"present": {"student": 24.8, "teacher": 12.8}, "invest": {"student": 39.8, "teacher": 25.5}}
MONITOR_S = {12: 14.7, 42: 58.4}  # the base stack on one V world-episode at horizon 100 (the research VM)
# DIAGNOSTICS 61: a class timed on fewer than three world-episodes is priced at its largest timing x a factor (x 5 for
# an LP-planner arm at 12: the teacher labels every rollout; x 4 otherwise, as a hand-written member's); x 1.5 from three
TIMED = {"record": 1, "monitor": 1}  # world-episodes timed per class so far


def price_factor(kind: str) -> float:
    if TIMED[kind] >= 3:
        return STOP_FACTOR
    return 5.0 if kind == "record" else 4.0
SETUP_S = 145
STOP_FACTOR = 1.5
WORKERS = {"ccx23": 4, "ccx33": 8}
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_dagger_v1.json"
PREREG_SHA256 = "eba4e3111590bba5a53ec001a6331739283e4afd9559cf1d926fb6811ac66a3b"  # frozen for rebuild ruling 54 (plan C; the present teacher labels)


def teacher_rows(teacher: str, root: Path = REPO) -> dict[str, Mapping[str, Any]]:
    import json

    path, arm, sha = TEACHER_ROWS[teacher]
    p = root / path
    if sha and hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        raise ValueError(f"{p}: not the pinned teacher rows")
    out = {}
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r["arm"] == arm:
            out[f"{r['world']}|{r['episode']}"] = r
    return out


RECORDS: dict[str, Path | None] = {"dir": None}  # the records' directory (`--records-dir`; default <out>/records)


def _rec_path(out: Path, job: Mapping[str, Any]) -> Path:
    """A rollout's record file: under `--records-dir` when set (outside the directory the watchdog pulls: the records
    are rebuilt by replaying, never committed), else <out>/records."""
    safe = job["job_id"].replace("|", "_").replace(":", "_")
    base = RECORDS["dir"] or (out / "records")
    return Path(base) / f"r{job['round']}" / f"{safe}.pkl.gz"


def record_and_save(args: tuple[dict, str, str | None]) -> dict[str, Any]:
    """A worker's rollout: `record_job`, the records saved by the worker itself (only the row travels back)."""
    job, out, rec_dir = args
    RECORDS["dir"] = Path(rec_dir) if rec_dir else None
    rec = record_job(job)
    save_records(_rec_path(Path(out), job), rec)
    return rec["row"] | {"records": {"producer": len(rec["producer"]), "orderer": len(rec["orderer"])}}


def _pool(fn: Any, items: Sequence[Any], workers: int) -> list:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    if workers <= 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        return [f.result() for f in as_completed([ex.submit(fn, x) for x in items])]


def _append(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")


def _read(path: Path) -> list[dict]:
    import json

    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def rollouts(out: Path, round_: int, beta: float, teacher: str, combo: str, models: str | None, workers: int,
             n: int | None, horizon: int) -> list[tuple[str, Path]]:
    """One round's rollouts (resumable: a job whose record file exists is not played again)."""
    js = train_jobs(round_, beta, teacher, combo, models, n, horizon)
    todo = [j for j in js if not _rec_path(out, j).exists()]
    rows = _pool(record_and_save, [(j, str(out), str(RECORDS["dir"]) if RECORDS["dir"] else None) for j in todo],
                 workers)
    _append(out / "rollout_rows.jsonl", rows)
    return [(j["world"], _rec_path(out, j)) for j in js]


def monitor(out: Path, tag: str, models: str | None, workers: int, spec: str | None, episodes: int | None,
            horizon: int) -> dict[str, Mapping[str, Any]]:
    """A stack on the monitor jobs (resumable per job); rows by world-episode."""
    path = out / "monitor" / f"{tag}.jsonl"
    done = {r["job_id"] for r in _read(path)}
    js = [j | {"models": models, "stack": tag, "job_id": f"{tag}|{_key(j)}"} for j in monitor_jobs(spec, episodes, horizon)]
    _append(path, _pool(play_monitor, [j for j in js if j["job_id"] not in done], workers))
    return {f"{r['world']}|{r['episode']}": r for r in _read(path)}


def _v12(rows: Mapping[str, Mapping[str, Any]]) -> list[str]:
    return sorted(k for k, r in rows.items() if int(r["size"]) == 12 and r["part"] == "V")


def round_reading(stud: Mapping[str, Mapping[str, Any]], base: Mapping[str, Mapping[str, Any]],
                  teacher: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """One student's monitor read: V at 12 against the base stack (paired, deciding for `better`), its closure to the
    teacher, the panel at 12 and each 42 cell reported."""
    from ..eval import rb_teacher_read as tr

    v12 = _v12(base)
    cells: dict[str, Any] = {}
    for size in (12, 42):
        for cell in tr.CELLS:
            ks = sorted(k for k, r in base.items() if int(r["size"]) == size and tr.cell_of(r["part"], r["regime"]) == cell)
            if ks:
                cells[f"{size}/{cell}"] = paired(stud, base, ks)
    edge = {"n": sum(r["edge"]["n"] for r in stud.values()), "at_edge": sum(r["edge"]["at_edge"] for r in stud.values())}
    # the teacher's rows must be the same world-episodes and draws as the monitor plays (validity)
    digest = sorted(k for k in v12 if k in teacher and (teacher[k].get("demand_digest"), teacher[k].get("shock_digest"))
                    != (base[k].get("demand_digest"), base[k].get("shock_digest")))
    return {"v12": paired(stud, base, v12), "closure": closure(stud, base, teacher, v12), "cells": cells,
            "edge": edge, "deaths": sum(bool(r["dead"]) for r in stud.values()),
            "teacher_digest_differs": digest, "teacher_missing": sorted(k for k in v12 if k not in teacher)}


DECIDING_CELLS = ("12/calm", "12/shocked")  # 3.2's two 12-producer cells: V calm and the shocked panel


def final_reading(rounds: Mapping[str, Mapping[str, Any]], last: str, r3: Mapping[str, Any]) -> dict[str, Any]:
    """D8.4 ("above 3 SE at 12 with no guard worse"; it names no cell, so 3.2's two 12-producer cells decide, each read
    as 3.2 reads it: paired per world, a panel world = the mean of its episodes): `better` when both cells are `better`
    and no guard is worse in either; `short` when either is `short`; else `parity`; `undefined` when a cell is. The
    closure (V at 12, pooled), the 42 cells and every round reported. `invalid` when the teacher's rows miss a V-12
    world-episode or differ from the monitor plays in their demand or shock digest."""
    cells = {c: rounds[last]["cells"].get(c) for c in DECIDING_CELLS}
    labs = [c["label"] if c else "undefined" for c in cells.values()]
    worse = sorted({f"{name}:{g}" for name, c in cells.items() if c for g, x in c["guards"].items() if x["worse"]})
    if "undefined" in labs:
        label = "undefined"
    elif "short" in labs:
        label = "short"
    elif all(x == "better" for x in labs) and not worse:
        label = "better"
    else:
        label = "parity"
    invalid = [f"{k}: {v}" for k, r in rounds.items() for v in (r.get("teacher_digest_differs") or [])] + \
        [f"{k}: teacher row missing {v}" for k, r in rounds.items() for v in (r.get("teacher_missing") or [])]
    return {"reading": "invalid" if invalid else label, "invalid": invalid, "last_round": last,
            "deciding": {c: cells[c] for c in DECIDING_CELLS}, "closure": rounds[last]["closure"],
            "guard_worse": worse, "round3": dict(r3), "rounds": dict(rounds)}


def size_plan(teacher: str, n_train: int, n_monitor: dict[int, int], workers: int, billed: float,
              fit_decisions: int = sum(SAMPLE.values())) -> dict[str, Any]:
    """Plan C's cost, sized for the 8-epoch case (ruling 54): rollouts (round 0: both drivers; rounds 1, 2: the
    student's price) / workers, three serial fits of `fit_decisions` x 8 epochs, five monitor passes (the base stack
    and three students; 12 and 42) / workers, setup; billed = wall x vCPU; stop = 1.5 x the wall. Round 3 is sized
    apart (the reserve, at most `ROUND3["reserve_vcpu_h"]`)."""
    rs = RECORD_S[teacher]
    fr, fm = price_factor("record"), price_factor("monitor")
    roll = n_train * (rs["student"] + rs["teacher"]) * fr + 2 * n_train * rs["student"] * fr
    mon = 4 * sum(n_monitor[z] * MONITOR_S[z] * fm for z in n_monitor)  # base + students 0, 1, 2
    fit = 3 * fit_decisions * EPOCHS["max"] * FIT_S_PER_DECISION_EPOCH
    wall = roll / workers + fit + mon / workers + SETUP_S
    est = wall * workers / 3600
    r3_wall = n_train * rs["student"] * fr / workers + fit_decisions * EPOCHS["max"] * FIT_S_PER_DECISION_EPOCH \
        + sum(n_monitor[z] * MONITOR_S[z] * fm for z in n_monitor) / workers
    return {"teacher": teacher, "workers": workers, "factors": {"record": fr, "monitor": fm, "timed": dict(TIMED)},
            "rollout_cpu_s": round(roll), "monitor_cpu_s": round(mon),
            "fit_s": round(fit), "wall_s": round(wall), "estimate_vcpu_h": round(est, 3),
            "stop_s": int(STOP_FACTOR * (wall - SETUP_S)), "billed_before": billed,
            "round3_estimate_vcpu_h": round(r3_wall * workers / 3600, 3), "round3_stop_s": int(STOP_FACTOR * r3_wall),
            "round3_fits_reserve": r3_wall * workers / 3600 <= ROUND3["reserve_vcpu_h"],
            "room_vcpu_h": round(45.0 - billed, 3), "fits_stage3": est <= 45.0 - billed}


def _fit_round(out: Path, r: int, warm: str | None, files: Sequence[tuple[str, Path]], r0: Sequence[tuple[str, Path]]
               ) -> str:
    """Student s<r>: from the round-0 normaliser fit (r = 0) or warm from s<r-1>; fitted on the aggregate (resumable:
    an existing model and fit record are kept)."""
    import json

    mp, fp = out / "models" / f"s{r}.pt", out / "fits" / f"s{r}.json"
    if mp.exists() and fp.exists():
        return str(mp)
    held = heldout_worlds([{"world": w} for w, _ in files])
    if warm is None:
        r0d = {"base": {"producer": [], "orderer": []}, "teacher": {"producer": [], "orderer": []}}
        for w, p in r0:
            d = "teacher" if "b1.0" in p.name else "base"
            rec = load_records(p)
            for k in ("producer", "orderer"):
                r0d[d][k] += rec[k]
        sp, so, norm = new_student(r0d)
        del r0d
    else:
        sp, so = load_student(warm)
        norm = None
    train, hold, counts = aggregate(files, held)
    fr = fit_student(sp, so, train, hold) | {"counts": counts, "normaliser": norm, "warm": warm}
    from . import rb_student as st

    fr["clip_train"] = st.clip_report(sp.norm, [f for f, _ in train["producer"]])
    fr["clip_heldout"] = st.clip_report(sp.norm, [f for f, _ in hold["producer"]])
    fr["clip_orderer_heldout"] = st.clip_report(so.norm, [f for f, _ in hold["orderer"]])
    fr["models_sha256"] = save_student(mp, sp, so)
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(fr, indent=1, sort_keys=True, default=str) + "\n")
    return str(mp)


def _diverged(out: Path, r: int) -> dict[str, Any] | None:
    import json

    return json.loads((out / "fits" / f"s{r}.json").read_text()).get("diverged")


def _stop_doc(out: Path, teacher: str, r: int, stop: Mapping[str, Any], reads: Mapping[str, Any]) -> dict[str, Any]:
    """A fit that hit a divergence stop (stage 1's, or the trunk's): the run reports and plays no further round."""
    import json

    doc = {"format": FORMAT, "teacher": teacher, "reading": "diverged", "invalid": [], "diverged_round": r,
           "stop": dict(stop), "rounds": dict(reads)}
    (out / "reading.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    return doc


def run(out: Path, teacher: str, workers: int, n: int | None = None, spec: str | None = None,
        episodes: int | None = None, horizon: int = HORIZON, root: Path = REPO, round3: bool = False) -> dict[str, Any]:
    """Plan C (ruling 54), resumable phase by phase on the same `out`: the base stack's monitor; round 0 (both
    drivers); s0; round 1 (beta 0.5, s0 drives); s1; round 2 (beta 0, s1); s2; the round-3 rule (beta 0, s2 -> s3 when
    it holds); the reading."""
    import json

    from ..eval import rb_teacher_read as tr

    combo = tr.combination(root)
    tea = teacher_rows(teacher, root) if horizon == HORIZON else {}
    base = monitor(out, "base", None, workers, spec, episodes, horizon)
    r0 = rollouts(out, 0, 0.0, teacher, combo, None, workers, n, horizon) + \
        rollouts(out, 0, 1.0, teacher, combo, None, workers, n, horizon)
    files = list(r0)
    m = _fit_round(out, 0, None, files, r0)
    if _diverged(out, 0):
        return _stop_doc(out, teacher, 0, _diverged(out, 0), {})
    reads = {"s0": round_reading(monitor(out, "s0", m, workers, spec, episodes, horizon), base, tea)}
    for r in (1, 2):
        files += rollouts(out, r, BETAS[r], teacher, combo, m, workers, n, horizon)
        m = _fit_round(out, r, m, files, r0)
        if _diverged(out, r):
            return _stop_doc(out, teacher, r, _diverged(out, r), reads)
        reads[f"s{r}"] = round_reading(monitor(out, f"s{r}", m, workers, spec, episodes, horizon), base, tea)
    r3 = round3_due(reads["s1"]["closure"], reads["s2"]["closure"])
    last = "s2"
    if r3["play"] and not round3:  # round 3 is the job's second step, under its own stop, booked to the reserve
        r3 = dict(r3) | {"pending": True}
    elif r3["play"]:  # charged to the reserve (ruling 54)
        files += rollouts(out, 3, BETAS[3], teacher, combo, m, workers, n, horizon)
        m = _fit_round(out, 3, m, files, r0)
        if _diverged(out, 3):
            return _stop_doc(out, teacher, 3, _diverged(out, 3), reads)
        reads["s3"] = round_reading(monitor(out, "s3", m, workers, spec, episodes, horizon), base, tea)
        last = "s3"
    doc = {"format": FORMAT, "teacher": teacher, **final_reading(reads, last, r3)}
    (out / "reading.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    return doc


TIMING_N = 3  # world-episodes timed per class (DIAGNOSTICS 61: x 1.5 from three)


def timing(out: Path, teacher: str, workers: int, horizon: int = HORIZON) -> dict[str, Any]:
    """The classes' prices from three world-episodes each, on the run's own worker before the size step (3.2's
    pattern): rollouts with the base stack driving and with the teacher driving (the first three training worlds), and
    the base stack's monitor play at 12 and at 42 (the first three V world-episodes of each size). Price = the class's
    largest wall. The timed rows are not reading rows."""
    import json
    import time

    from ..eval import rb_teacher_read as tr

    combo = tr.combination()

    def timed(fn: Any, x: Any) -> float:
        t0 = time.perf_counter()
        fn(x)
        return time.perf_counter() - t0

    jobs: list[tuple[str, Any, Any]] = []
    for drv, beta in (("student", 0.0), ("teacher", 1.0)):
        for j in train_jobs(0, beta, teacher, combo, None, TIMING_N, horizon):
            jobs.append((f"record/{drv}", record_job, j))
    mj = monitor_jobs(None, None, horizon)
    for z in (12, 42):
        for j in [x for x in mj if int(x["size"]) == z and x["part"] == "V"][:TIMING_N]:
            jobs.append((f"monitor/{z}", play_monitor, j | {"stack": "base"}))
    secs = _pool(_timed_one, [(c, fn.__name__, j) for c, fn, j in jobs], workers)
    by: dict[str, list[float]] = {}
    for c, s_ in secs:
        by.setdefault(c, []).append(s_)
    doc = {"format": FORMAT + "-timing", "teacher": teacher, "timed": {c: len(v) for c, v in by.items()},
           "seconds": by, "price_s": {c: max(v) for c, v in by.items()}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "timing.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return doc


def _timed_one(args: tuple[str, str, dict]) -> tuple[str, float]:
    import time

    c, name, j = args
    fn = {"record_job": record_job, "play_monitor": play_monitor}[name]
    t0 = time.perf_counter()
    fn(j)
    return c, time.perf_counter() - t0


def apply_timing(doc: Mapping[str, Any]) -> None:
    """The size step's prices from a timing (`timing`): the measured class maxima and how many were timed."""
    p = doc["price_s"]
    RECORD_S[doc["teacher"]] = {"student": p["record/student"], "teacher": p["record/teacher"]}
    MONITOR_S.update({12: p["monitor/12"], 42: p["monitor/42"]})
    TIMED.update(record=min(doc["timed"]["record/student"], doc["timed"]["record/teacher"]),
                 monitor=min(doc["timed"]["monitor/12"], doc["timed"]["monitor/42"]))


def recompute(out: Path, root: Path = REPO) -> int:
    """The reading rebuilt from the monitor rows (the fits' records are their own): MATCH 0 / MISMATCH 2."""
    import json

    old = json.loads((out / "reading.json").read_text())
    rj = json.loads((out / "run.json").read_text())
    if old.get("reading") == "diverged":  # the fit records are the evidence; nothing to rebuild from monitor rows
        same = _diverged(out, old["diverged_round"]) == old["stop"]
        print("MATCH" if same else "MISMATCH")
        return 0 if same else 2
    tea = teacher_rows(old["teacher"], root) if rj["pins"]["horizon"] == HORIZON else {}
    rows = {p.stem: {f"{r['world']}|{r['episode']}": r for r in _read(p)} for p in sorted((out / "monitor").glob("*.jsonl"))}
    base = rows.pop("base")
    reads = {k: round_reading(v, base, tea) for k, v in sorted(rows.items())}
    r3 = round3_due(reads["s1"]["closure"], reads["s2"]["closure"])
    last = "s3" if "s3" in reads else "s2"
    if r3["play"] and last == "s2":
        r3 = dict(r3) | {"pending": True}
    new = {"format": FORMAT, "teacher": old["teacher"], **final_reading(reads, last, r3)}
    same = json.dumps(new, sort_keys=True, default=str) == json.dumps(old, sort_keys=True, default=str)
    print("MATCH" if same else "MISMATCH")
    return 0 if same else 2


def code_fingerprints() -> dict[str, str]:
    import inspect

    from . import rb_student as st

    def src(fns: Sequence[Any]) -> str:
        return hashlib.sha256("".join(inspect.getsource(f) for f in fns).encode()).hexdigest()

    from ..eval import rb_teacher_offplan as op

    return {"student": hashlib.sha256(Path(st.__file__).read_bytes()).hexdigest(),
            "offplan": hashlib.sha256(Path(op.__file__).read_bytes()).hexdigest(),
            "driver": src([base_models_path, base_stack, make_teacher, student, mix_draw, record_job, train_jobs,
                           heldout_worlds, stride, aggregate, fit_student, new_student, monitor_jobs, play_monitor,
                           load_student, _worst_fill, _metric, paired, closure, round3_due, round_reading,
                           final_reading, size_plan, _fit_round, run, recompute])}


def document(root: Path = REPO) -> dict[str, Any]:
    from . import rb_student as st

    path, arm, sha = TEACHER_ROWS.get(TEACHER, ("", "", ""))
    return {"format": "rb-prereg-dagger-v1", "driver": DRIVER, "ruling": "rebuild ruling 54 (plan C), rulings 51-53",
            "teacher": TEACHER, "teacher_rows": {"path": path, "arm": arm, "sha256": sha},
            "base_stack": {"path": BASE_MODELS, "sha256": BASE_MODELS_SHA256, "decode": BASE_DECODE,
                           "accept": "the domain's default accept turn (ruling 46)"},
            "rounds": {"0": "107 stage-1 training worlds at 12, episode 0, two drivers (beta 0: the base stack with "
                            "its old head; beta 1: the teacher); both drivers' records are training data",
                       "betas": {str(k): v for k, v in BETAS.items()}, "round3": ROUND3},
            "sample": SAMPLE, "heldout_every": HELDOUT_EVERY, "epochs": EPOCHS, "huber_delta": st.HUBER_DELTA,
            "huber_delta_reason": "stage 1's 0.1: below one max_replenish u = log1p(f) ~ f, the same delta where stage "
                                  "1's labels lay; near-L1 above it, so the heavy tail of large asks does not dominate",
            "deciding_cells": list(DECIDING_CELLS),
            "fold_max_ratio": st.FOLD_MAX_RATIO,
            "fold": {"rule": "a first-layer column folds exactly when s_new / s_old <= 2; above, it restarts at zero "
                             "weight, its mean clamped old contribution over round 0's records moved into the bias; the "
                             "restarted columns are derived by the rule and named with their ratios in the fit report",
                     "exactness": "outputs equal the base stack's on rows where no restarted column departs from its "
                                  "clamped old mean and the old clip binds nowhere else",
                     "trunk_stop": f"a fit stops (named) when the trunk's max |h| on its probe passes {TRUNK_STOP} x its "
                                   "value at the fit's start (the director, 2026-12-08)",
                     "cause": "stage 1's normaliser (IQR = 0 -> std) left scales down to 5e-10 (input block); the uncapped "
                              "fold fed a value the old normaliser clamped at +-5 to the layer unclamped, 1e3 to 1e8 "
                              "times its training range (DIAGNOSTICS 63)",
                     "why_2": "a fold above 2x still feeds the layer values beyond what it was trained on; 2 keeps every "
                              "folded column within twice its old range",
                     "smoke_trunk_h_input": {"base_stack_on_v5": {"mean": 0.99, "max": 16},
                                             "carried_before_refit": {"mean": 0.69, "max": 10},
                                             "uncapped_fold": {"mean": 2.8e6, "max": 2.7e8},
                                             "capped_fold_k2": {"mean": 0.68, "max": 11}},
                     "smoke_restarted": {"producer": {"product": 17, "input": 6, "slot": 5, "global": 3, "capacity": 2,
                                                      "supplier": 1}, "orderer": {"producer": 9}},
                     "run_record": "the run's restarted columns per block: fits/s0.json, normaliser.<net>.fit.restarted",
                     "deviation": "from ruling 52 item 3 (every column folded); the superviser 2026-12-08, taken to the "
                                  "director, defaulting to proceed"},
            "head_init": "zero weights, bias = the mean round-0 label u (a random layer on the trunk put 85% of its "
                         "first predictions at the upper edge, u up to 4.6e7)",
            "normaliser": "fitted once on round 0's two drivers at equal weight (deterministic stride), frozen",
            "reading": {"floor_se": FLOOR_SE, "deciding": "3.2's two 12-producer cells (V calm, the shocked panel), "
                                                          "each paired per world against the base stack",
                        "better": "both cells d > 3 SE and no guard worse; short if either is short; else parity",
                        "guards": list(GUARD_KEYS),
                        "closure": "(student - base) / (teacher - base), pooled units on V at 12; undefined unless the "
                                   "teacher is ahead of the base stack by 3 SE"},
            "fit_s_per_decision_epoch": FIT_S_PER_DECISION_EPOCH, "record_s": RECORD_S,
            "monitor_s": {str(k): v for k, v in MONITOR_S.items()},
            "x86": True, "code_fingerprints": code_fingerprints()}


def prereg_problems(root: Path = REPO) -> list[str]:
    import json

    if not PREREG_SHA256:
        return [f"{PREREG.name} is not pinned"]
    raw = PREREG.read_bytes()
    out = [] if hashlib.sha256(raw).hexdigest() == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(raw), document(root)
    return out + [f"{PREREG.name}: {k} differs from the code" for k in sorted(set(doc) | set(want))
                  if doc.get(k) != want.get(k)]


def freeze() -> str:
    import json

    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import json
    import os
    import platform
    import sys
    import traceback

    ap = argparse.ArgumentParser(description="DAgger stage 3b (rebuild ruling 54)", allow_abbrev=False)
    ap.add_argument("--mode", choices=("timing", "size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--teacher", choices=TEACHERS, help="dry run only; a real run uses the pinned TEACHER")
    ap.add_argument("--train-worlds", type=int, help="dry run: the first n training worlds")
    ap.add_argument("--monitor-worlds", help="dry run: monitor filter, e.g. V-12:1")
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--billed-vcpu-h", type=float, default=0.0)
    ap.add_argument("--records-dir", help="run: where the rollouts' records go (outside the pulled directory)")
    ap.add_argument("--round3", action="store_true", help="run: play round 3 when the rule fired (the job's second "
                    "step, its own stop, booked to the reserve); without it a due round 3 is recorded as pending")
    a = ap.parse_args(argv)
    if a.records_dir:
        RECORDS["dir"] = Path(a.records_dir)
    if a.mode == "freeze":
        print(freeze())
        return 0
    out = Path(a.out_dir) if a.out_dir else None

    def exit_(code: int, err: str = "") -> int:
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{a.mode}.exit").write_text(json.dumps({"exit_code": code, "error": err,
                                                            "host": platform.node()}) + "\n")
        return code

    try:
        if out is None:
            raise ValueError("--out-dir is required")
        if a.mode == "recompute":
            return exit_(recompute(out))
        teacher = a.teacher if a.dry_run and a.teacher else TEACHER
        if not a.dry_run:
            problems = prereg_problems()
            if a.train_worlds or a.monitor_worlds or a.episodes or a.horizon != HORIZON or a.teacher:
                problems.append("a filter needs --dry-run")
            if a.mode == "run" and (not a.source_commit or len(a.source_commit) != 40):
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append("a real run needs an x86 host")
            if problems:
                raise ValueError("; ".join(problems))
        if not teacher:
            raise ValueError("no teacher: pin TEACHER from EXP-0163's labeller (or --teacher on a dry run)")
        n_train = len(train_jobs(0, 0.0, teacher, "forecast|mean|5|0.5", None, a.train_worlds, a.horizon))
        mj = monitor_jobs(a.monitor_worlds, a.episodes, a.horizon)
        n_mon = {12: sum(int(j["size"]) == 12 for j in mj), 42: sum(int(j["size"]) == 42 for j in mj)}
        if a.mode == "timing":
            doc = timing(out, teacher, a.workers or (os.cpu_count() or 1), a.horizon)
            print(json.dumps({"price_s": doc["price_s"], "timed": doc["timed"]}))
            return exit_(0)
        if a.mode == "size":
            tp = out / "timing.json"
            if tp.exists():
                apply_timing(json.loads(tp.read_text()))
            elif not a.dry_run:
                raise ValueError("a real size needs the run worker's timing.json (--mode timing first)")
            plan = size_plan(teacher, n_train, n_mon, a.workers or 4, a.billed_vcpu_h) | {
                "prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run}
            out.mkdir(parents=True, exist_ok=True)
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            return exit_(0 if plan["fits_stage3"] else 3)
        workers = a.workers or (os.cpu_count() or 1)
        pins = {"prereg_sha256": PREREG_SHA256, "source_commit": a.source_commit, "dry_run": a.dry_run,
                "horizon": a.horizon, "teacher": teacher, "filters": {"train_worlds": a.train_worlds,
                "monitor_worlds": a.monitor_worlds, "episodes": a.episodes}}
        out.mkdir(parents=True, exist_ok=True)
        rj = out / "run.json"
        if rj.exists() and json.loads(rj.read_text())["pins"] != pins:
            raise ValueError(f"{out} holds a run with other pins; refusing to resume")
        rj.write_text(json.dumps({"format": FORMAT, "pins": pins}, indent=1, sort_keys=True) + "\n")
        doc = run(out, teacher, workers, a.train_worlds, a.monitor_worlds, a.episodes, a.horizon, round3=a.round3)
        print(json.dumps({k: doc.get(k) for k in ("reading", "last_round", "guard_worse", "round3", "stop")},
                         default=str))
        return exit_(0)
    except ValueError as exc:
        print(f"[rb_dagger] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    raise SystemExit(main())
