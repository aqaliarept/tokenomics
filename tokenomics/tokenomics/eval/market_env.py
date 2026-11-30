"""The env's way to the market view (ADR-0067 ruling 1, add-producer-market-observations task 1.2): a wrapped env, as a
recording reaches `record_events`, with no env code edited.

`TokenomicsAECEnv.reset` builds its system through the module attribute `env.aec_env.build_system`. A market env's
`reset` is wrapped per instance to swap that attribute for `domain.market_system.build_market_system` for the call
only (restored in a `finally`), so the env builds the market composition of whatever it would have built (budget-first,
record on, shocks, product streams: the same arguments). Nothing else of the env changes; no observation or space reads
the market view.

Not thread-safe: the swap is of a module global for the duration of `reset`, so two threads resetting envs at once
could each build the other's kind of system. Process pools (one env per worker process) are fine. `MarketReset.inner`
is the env's earlier instance `reset` when one was installed; if that is a closure, a deep copy of the env shares it
with the original (DIAGNOSTICS 22), so wrap such an env only after any closure-based `reset` wrapper is replaced by a
callable object, or deep-copy before wrapping."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..env import TokenomicsAECEnv

EnvBuilder = Callable[..., "TokenomicsAECEnv"]


class MarketReset:
    """`reset` of a market env: the env's own `reset` (an instance wrapper installed earlier, else the class's) with
    `aec_env.build_system` swapped for the call. A callable object, not a closure, so a deep copy of the env maps it
    to the copy (DIAGNOSTICS 22)."""

    def __init__(self, env: "TokenomicsAECEnv", inner: Callable[..., None] | None) -> None:
        self.env = env
        self.inner = inner

    def __call__(self, seed: int | None = None, options: dict | None = None) -> None:
        from ..domain.market_system import build_market_system
        from ..env import aec_env

        saved = aec_env.build_system
        aec_env.build_system = build_market_system  # type: ignore[assignment]
        try:
            if self.inner is not None:
                self.inner(seed=seed, options=options)
            else:
                type(self.env).reset(self.env, seed=seed, options=options)
        finally:
            aec_env.build_system = saved  # type: ignore[assignment]


def enable_market_view(env: "TokenomicsAECEnv") -> "TokenomicsAECEnv":
    """Make every later `reset` of `env` build a market-view system (idempotent)."""
    if isinstance(env.__dict__.get("reset"), MarketReset):
        return env
    env.reset = MarketReset(env, env.__dict__.get("reset"))  # type: ignore[method-assign]
    return env


def with_market_view(builder: EnvBuilder) -> EnvBuilder:
    """An env builder whose envs build market-view systems (e.g. `m6_onpolicy.turn_env`, `m6_imitation._episode_env`),
    for a driver's env-builder seam."""

    def build(*args: Any, **kwargs: Any) -> "TokenomicsAECEnv":
        return enable_market_view(builder(*args, **kwargs))

    return build
