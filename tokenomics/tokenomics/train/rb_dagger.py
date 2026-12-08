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
    """The driving stack: the base stack (round 0) or a round's fitted models, always on the default accept turn
    (ruling 46)."""
    if models is None:
        return base_stack(root)
    from . import rb_imitation as ri

    pm, om = ri.load_models(models)
    return ri.policies(pm, om, BASE_DECODE, default_accept=True)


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
            "slot_offset_median": offsets, "diverged": stop, "still_falling_at_max": still,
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
