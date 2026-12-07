"""Stage 3b, DAgger (rebuild design.md D8.4, rulings 46, 51): the stage-1 stack drives, the teacher labels the states it
reaches, the heads it labels are retrained. This module grows with task 3.3; so far its base stack (ruling 51 (b)).

The base stack: D8.4's "stage-1 stack with the better units" under ruling 46's default accept turn: EXP-0158 attempt
5's `rb_imit_split` producer and orderer heads with the domain's default accept policy (`rb_imit_split_def`: 4,575
units on V at 12 against `rb_imit_whole_def`'s 4,260, both level with their teachers). The learned accept head stays out
of stage 3b (ruling 46: its input lacks the capacity the higher-priced bids leave)."""

from __future__ import annotations

import hashlib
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


def replenish_label(env: Any, pid: str, action: Any, inputs: Any) -> dict[str, Any]:
    """The producer's label from the teacher's action (the gates and the input fractions). Today stage 1's form
    (`m6_imitation.producer_label`, fractions clipped to [0, 1]); the audit's C3 changes it once ruled (ruling 51 (c))."""
    from .m6_imitation import producer_label

    return producer_label(env, pid, action, inputs)


def record_job(job: dict) -> dict[str, Any]:
    """One DAgger episode: the student drives, the teacher labels every producer and orderer decision at the states
    the mixture reaches; on a decision whose draw is below `beta` the teacher's action is played instead (and the
    producer's accept turn is then the teacher's, with the off-plan step; else the default turn, ruling 46). The
    teacher's plan and routing are computed on every decision either way. Returns the records (stage 1's format:
    producer (features, label), orderer (features, split shares)) and the episode row."""
    import torch

    from ..env.producer_turns import default_accept_policy, default_fund_policy
    from ..eval.rb_teacher_grid import _env_for
    from ..eval.runner import run_episode
    from . import rb_imitation as ri
    from . import rb_nets as rn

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
        f = ri._features(e, pid, e.system.producer_entity_view(pid))
        prod.append((rn.index_arrays(f, rn.PRODUCER_EDGES), replenish_label(e, pid, t_act, f["inputs"])))
        if mix_draw(job, agent, e.system.cycle_counter) < beta:
            acted["producer"][0] += 1
            by_teacher.add((e.system.cycle_counter, pid))
            return t_act
        acted["producer"][1] += 1
        return sp_(e, agent)

    def o(e: Any, agent: str) -> Any:
        t_act = teacher.ordering(e, agent)  # also records the teacher's routing (the off-plan step reads it)
        slots, f = ri._orderer_features(e, agent)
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
