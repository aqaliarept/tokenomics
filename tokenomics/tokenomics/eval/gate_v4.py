"""add-gate-v4 D3 (task 1.3): the gate's route to a roster member whose router is keyed.

`mww_keyed` (M4 D3's MWWk) is a `routing_diagnostics.DIAGNOSTIC_ROUTERS` entry, never an ordering baseline. It draws
from a uniform keyed by the episode (`DrawKey(world, episode seed, replicate)`) instead of the action-space RNG, so its
env needs the key before the episode (`set_draw_key`), as `decoder_check` (EXP-0057), `m6_imitation` and the rebuild
set it. `gate_cli._policies` is pinned (`rb_prereg_ceiling_v1`), so it is not edited: `policies` serves keyed members
and falls back to it for every other job."""

from __future__ import annotations

from typing import Any, Callable, Mapping

from .baselines import Policy, producing_policy
from .roster import KEYED_ORDERING, ordering_policy


def draw_key(job: Mapping[str, Any]) -> Any:
    """The job's draw key: world id, episode seed, replicate (the derivation the screen's spec pins)."""
    from .routing_diagnostics import DrawKey

    return DrawKey(str(job["world"]), int(job["episode"]), int(job["replicate"]))


def policies(job: Mapping[str, Any], env: Any,
             fallback: Callable[[Mapping[str, Any]], tuple[Policy, Policy]]) -> tuple[Policy, Policy]:
    """(producing, ordering) of a job: a keyed router keys `env` with the job's draw key first; any other job goes to
    `fallback` (`gate_cli._policies`) unchanged."""
    if job["ordering"] not in KEYED_ORDERING:
        return fallback(job)
    from .routing_diagnostics import set_draw_key

    set_draw_key(env, draw_key(job))
    return producing_policy(job["producing"]), ordering_policy(job["ordering"])
