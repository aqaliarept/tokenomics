"""The gate subject `rebuilt` (add-gate-v4 D6, task 1.5): the rebuilt learned stack `s6` (rebuild ruling 82; EXP-0179)
played by the gate's job runner exactly as the rebuild played it.

The env is `rb_imitation.make_env`'s: `joint_stack_env(cfg, horizon, producer_turns=True)` with the market view and the
draw key (world id, episode, replicate). The configuration is the gate job's own (`with_world_rules`), equal to
`rb_dagger_level.env_for`'s under the world rules of new world sets.

The policies are `rb_dagger_level_amend.decode_policies` with the toggle decode `acc:exp`, the level heads loaded under
`rb_dagger_42d.routed_need_heads()` (the final tier's routed-need input), and the learned accept head (`s5`'s,
`rb_accept_head.StudentAccept`) put in place by `rb_accept12_probe._accept_replaced`. The funding turn is the domain's
default (`default_fund_policy`), as in every rebuild play.

The checkpoint is the pair (level / orderer models, accept head), both pinned by SHA-256: a pair that does not hash to
the pins is a run-level contract failure and nothing plays with it. The rebuild's modules are used by import only (they
are pinned whole by their pre-registrations); `gate_cli._worker_init` is not edited (pinned by `rb_prereg_ceiling_v1`):
`gate_cli._init_worker` calls it and then stores the pair."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

SUBJECT = "rebuilt"
DECODE = "acc:exp"
# the candidate `s6` (EXP-0179 `models/s6.pt`) and the accept head it plays with (EXP-0176 `models/s5_accept.pt`)
MODELS_SHA256 = "577afd0a2d10754c2f34642c8d676988c5ff2aeeb04526b7d1c03342c3980d37"
HEAD_SHA256 = "148593487673329d528a792f6f8eb8ca56999bd64ef00391113f2582f32fba83"
CHECKPOINT_KEYS = ("rebuilt_models", "rebuilt_head")
PINS = {"rebuilt_models": MODELS_SHA256, "rebuilt_head": HEAD_SHA256}
# add-gate-v4 D7: the development gate worlds that sat in the rebuild's validation set (three of their ten episodes
# each; played in validation, monitoring and probes, never in a training rollout or record). A development report of
# this subject names them and reports each cell with and without them.
OVERLAP_WORLDS = ("dev-ws_loaded-12-shocked-00", "dev-ws_loaded-12-shocked-01", "dev-ws_loaded-12-shocked-02",
                  "dev-ws_loaded-12-shocked-03", "dev-ws_loaded-42-shocked-00")


def checkpoint_problems(paths: Mapping[str, str | None], hashes: Mapping[str, str]) -> list[str]:
    """The pair against its pins, then a trial load (in the parent, before any job)."""
    problems = [f"{k}: sha256 {hashes.get(k, '')[:12]} is not the pinned {PINS[k][:12]}" for k in CHECKPOINT_KEYS
                if hashes.get(k) != PINS[k]]
    if problems:
        return problems
    from ..train import rb_accept_head as H
    from ..train import rb_dagger_42d as R42
    from ..train import rb_dagger_level as L

    with R42.routed_need_heads():
        L.load_level(str(paths["rebuilt_models"]))
    H.load_head(str(paths["rebuilt_head"]))
    return []


def make_env(job: Mapping[str, Any], cfg: Any, horizon: int) -> Any:
    """`rb_imitation.make_env` on the gate job's configuration (producer turns, market view, the draw key)."""
    from .joint_stack import joint_stack_env
    from .market_env import enable_market_view
    from .routing_diagnostics import DrawKey, set_draw_key

    env = enable_market_view(joint_stack_env(cfg, horizon, producer_turns=True))
    set_draw_key(env, DrawKey(str(job["world"]), int(job["episode"]), int(job["replicate"])))
    return env


def play(job: Mapping[str, Any], env: Any, monitor: Any, pair: tuple[str, str]) -> None:
    """One episode of `s6` on `env` (`rb_dagger_level_amend.play_labelled`'s policies and run, no labels)."""
    import torch

    from ..env.producer_turns import default_fund_policy
    from ..train import rb_accept_head as H
    from ..train import rb_dagger_42d as R42
    from ..train import rb_dagger_level as L
    from ..train import rb_dagger_level_amend as A
    from ..train import rb_student as st
    from .rb_accept12_probe import _accept_replaced
    from .runner import run_episode

    models, head = pair
    torch.set_num_threads(1)
    pol = H.StudentAccept(H.load_head(str(head)))
    with R42.routed_need_heads(), _accept_replaced(pol), L._Patched():
        sp, so = L.load_level(str(models))
        intent: list[dict[str, Any]] = []  # the decode's sink (as in play_labelled); not recorded by the gate
        prod, order, accept = A.decode_policies(A.ToggleDecode(DECODE), intent)(sp, so, st.EdgeCount(),
                                                                                st.ClipCount())
        run_episode(env, prod, order, seed=int(job["episode"]), action_seed=None, monitor=monitor,
                    fund_policy=default_fund_policy, accept_policy=accept)


def pair_paths(models: str | Path | None, head: str | Path | None) -> dict[str, str]:
    """The pair as the report's checkpoint inputs (keys `rebuilt_models`, `rebuilt_head`)."""
    if not models or not head:
        raise ValueError("the rebuilt subject needs --rebuilt-models and --rebuilt-head")
    return {"rebuilt_models": str(models), "rebuilt_head": str(head)}
