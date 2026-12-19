"""The worlds and reserved seeds of add-gate-v4's world-space runs, in a leaf module (DIAGNOSTICS 69; ruling 12).

`order_es_worlds.post_v29_reserved_seeds` reserves these seeds. It imports this module, never a driver, so an edit of
a driver (`gate_v4_probe`, `gate_v4_heavy`) leaves the seed tier's ~157 test files unaffected. This module imports only
`world_space`.

- **The probe (D10, ruling 11; EXP-0186):** atlas `gate-v4-probe`, 12 producers, 256 worlds, one episode a world.
  Moved here unchanged from `gate_v4_probe`: the same points, episode seeds and reserved set.
- **`ws_heavy` (D11, ruling 13):** the corner of heavy load on thin capacity. Two streams per size, one per regime:
  - `gate-v4-heavy-calm`: no shocks, the demand pattern from the hypercube, every kind with its parameters, as the
    probe drew it (ruling 15);
  - `gate-v4-heavy-shocked`: `shocks-i`, i.e. shocks at the neutral shock levers with the pattern `drift`, as in every
    gate set.

  Each stream is a Latin hypercube of `POOL[size]` rows over the atlas's
  lever distribution, with three changes:
  - k_c and m_q are log-uniform on [9.1 / 8, 8];
  - capacity scale is log-uniform on [0.25, 0.5];
  - a draw is kept only when its load k_c x m_q is above 9.1 (`LOAD_MIN`).

  With these ranges the kept draws follow the atlas distribution conditioned on the corner, and the expected pass
  share is 0.50. Every other lever keeps its atlas range: the heterogeneity spreads, and the choice from the cube.
  The first `TARGET[size]` kept draws, in draw order, are the sample. Every draw of the pool is reserved, kept or not,
  with its world seed and its episode seed (stage `gate-v4-heavy`)."""

from __future__ import annotations

import functools
import math
from dataclasses import replace
from typing import Any

from .world_space import (CHOICES, DRIFT, LEVERS, LOG, PATTERNS, SHOCK_LEVERS, SHOCKS_I_WINDOW, LeverRange, Levers,
                          WorldPoint, check_levers, episode_seeds, lhs_columns, pattern_params, sample_worlds,
                          world_seed)

# --- the probe (D10; EXP-0186) ---

PROBE_ATLAS = "gate-v4-probe"
PROBE_SIZE = 12
PROBE_N = 256
PROBE_SOURCE = "gate_v4_probe"


@functools.lru_cache(maxsize=4)
def _probe(n: int) -> tuple[WorldPoint, ...]:
    return tuple(sample_worlds(PROBE_ATLAS, PROBE_SIZE, n))


def probe_points(n: int = PROBE_N) -> list[WorldPoint]:
    return list(_probe(n))


def probe_episode(point: Any) -> int:
    return int(episode_seeds(point.world_id, 1, PROBE_ATLAS)[0])


def probe_seeds(n: int = PROBE_N) -> set[int]:
    """Every world seed and episode seed of the probe (reserved as `PROBE_SOURCE`)."""
    pts = probe_points(n)
    return {int(p.seed) for p in pts} | {probe_episode(p) for p in pts}


# --- ws_heavy (D11) ---

HEAVY_FAMILY = "ws_heavy"
HEAVY_SOURCE = "gate_v4_heavy"
HEAVY_STAGE = "gate-v4-heavy"
HEAVY_SIZES = (12, 42)
REGIMES = ("calm", "shocked")
LOAD_MIN = 9.1
POOL = {12: 192, 42: 64}  # per size and regime: 4 x the target, every draw reserved
TARGET = {12: 48, 42: 16}  # per size and regime: 96 worlds at 12 and 32 at 42, half calm and half shocked
HEAVY_RANGES: dict[str, LeverRange] = {
    "k_c": LeverRange(LOAD_MIN / 8.0, 8.0, LOG, 1.0),
    "m_q": LeverRange(LOAD_MIN / 8.0, 8.0, LOG, 1.0),
    "capacity_scale": LeverRange(0.25, 0.5, LOG, 0.5),
}
PATTERN_OF: dict[str, str | None] = {"calm": None, "shocked": DRIFT}  # None: from the hypercube (ruling 15)


def heavy_stream(regime: str) -> str:
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")
    return f"gate-v4-heavy-{regime}"


def load_of(point: Any) -> float:
    return float(point.levers.k_c) * float(point.levers.m_q)


@functools.lru_cache(maxsize=8)
def _pool(size: int, regime: str, n: int) -> tuple[WorldPoint, ...]:
    stream = heavy_stream(regime)
    cols = lhs_columns(stream, size, n)
    neutral = Levers()
    out = []
    for i in range(n):
        seed = world_seed(stream, size, i)
        pattern = PATTERN_OF[regime] or PATTERNS[int(cols["pattern"][i])]
        values = {name: (HEAVY_RANGES.get(name) or rng).value(float(cols[name][i]))
                  for name, rng in LEVERS.items() if name not in SHOCK_LEVERS}
        lv = Levers(choice=CHOICES[size][int(cols["choice"][i])], shocks=regime == "shocked", pattern=pattern,
                    shock_rate=neutral.shock_rate, hit_magnitude=neutral.hit_magnitude,
                    outage_duration=neutral.outage_duration, **values)
        lv = check_levers(size, replace(lv, pattern_params=pattern_params(pattern, seed)))
        out.append(WorldPoint(stream, size, i, seed, lv, tuple(SHOCKS_I_WINDOW)))
    return tuple(out)


def heavy_pool(size: int, regime: str) -> list[WorldPoint]:
    """Every draw of the stream, kept or not (all reserved)."""
    return list(_pool(size, regime, POOL[size]))


def heavy_kept(size: int, regime: str, target: int | None = None) -> list[WorldPoint]:
    """The first `target` draws whose load is above `LOAD_MIN`, in draw order."""
    t = TARGET[size] if target is None else target
    return [p for p in heavy_pool(size, regime) if load_of(p) > LOAD_MIN][:t]


def heavy_points(size: int, targets: dict[int, int] | None = None) -> list[WorldPoint]:
    """The sample at `size`: calm then shocked, each in draw order."""
    t = None if targets is None else targets.get(size, 0)
    return [p for r in REGIMES for p in heavy_kept(size, r, t)]


def heavy_episode(point: Any) -> int:
    return int(episode_seeds(point.world_id, 1, HEAVY_STAGE)[0])


def heavy_seeds() -> set[int]:
    """Every world seed and episode seed of every draw of the pools (reserved as `HEAVY_SOURCE`)."""
    pts = [p for s in HEAVY_SIZES for r in REGIMES for p in heavy_pool(s, r)]
    return {int(p.seed) for p in pts} | {heavy_episode(p) for p in pts}


def pass_share(size: int, regime: str) -> float:
    """The pool's share of draws above `LOAD_MIN` (expected 0.50; reported)."""
    pool = heavy_pool(size, regime)
    return sum(load_of(p) > LOAD_MIN for p in pool) / len(pool) if pool else math.nan
