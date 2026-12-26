"""add-champion-iteration-2 D2: the worlds and reserved seeds of the champion's headroom map, in a leaf module
(DIAGNOSTICS 69: `order_es_worlds.post_v29_reserved_seeds` imports it, never the driver; it imports only
`gate_v4_worlds` and `world_space`).

- **The world space at 12** (as EXP-0186): `world_space.sample_worlds` under atlas `champion2-map`, ADR-0057's lever
  ranges, 256 worlds, one episode a world (stage `champion2-map`).
- **The `ws_heavy` region** (as EXP-0187): two streams per size, `champion2-map-heavy-calm` and
  `champion2-map-heavy-shocked`, drawn by `gate_v4_worlds._draw` with the region's ranges (`HEAVY_RANGES`: k_c and m_q
  log-uniform on [9.1 / 8, 8], capacity scale on [0.25, 0.5]) and kept when the load k_c x m_q is above 9.1; the first
  48 kept draws per regime at 12 and 16 at 42 (96 and 32 worlds), one episode a world (stage `champion2-map-heavy`).
- **The reservation:** every world seed and episode seed of the space sample and of every draw of the region's pools,
  kept or not, is source `champion2_map` of the newest tier, but for the draws of `EXTERNAL_CLASH`: a draw holding a
  seed another reserved source holds (a 31-bit hash collision, found when the pools were drawn; a test re-derives it)
  is never a candidate and reserves nothing. Any other seed another source holds refuses the run (`clashes`)."""

from __future__ import annotations

import functools
from typing import Any

from . import gate_v4_worlds as V
from .world_space import WorldPoint, episode_seeds, sample_worlds

SOURCE = "champion2_map"
ATLAS = "champion2-map"
SPACE_SIZE = 12
SPACE_N = 256
HEAVY_STAGE = "champion2-map-heavy"
HEAVY_SIZES = (12, 42)
REGIMES = V.REGIMES
HEAVY_POOL = V.POOL  # per size and regime: 4 x the target, every draw reserved
HEAVY_TARGET = V.TARGET  # per size and regime: 48 at 12, 16 at 42
# (size, regime, index) of a region draw whose episode seed 2114753371 `rb_validation` holds; not a kept draw
EXTERNAL_CLASH = ((12, "shocked", 106),)


@functools.lru_cache(maxsize=4)
def _space(n: int) -> tuple[WorldPoint, ...]:
    return tuple(sample_worlds(ATLAS, SPACE_SIZE, n))


def space_points(n: int = SPACE_N) -> list[WorldPoint]:
    return list(_space(n))


def heavy_stream(regime: str) -> str:
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")
    return f"{ATLAS}-heavy-{regime}"


def heavy_pool(size: int, regime: str) -> list[WorldPoint]:
    """Every draw of the stream, kept or not (all reserved), but the `EXTERNAL_CLASH` draws."""
    draws = V._draw(heavy_stream(regime), size, regime, HEAVY_POOL[size], tuple(sorted(V.HEAVY_RANGES.items())))
    return [p for p in draws if (size, regime, p.index) not in EXTERNAL_CLASH]


def heavy_points(size: int, target: int | None = None) -> list[WorldPoint]:
    """The region's sample at `size`: calm then shocked, each the first `target` draws above the load floor."""
    t = HEAVY_TARGET[size] if target is None else target
    return [p for r in REGIMES for p in [q for q in heavy_pool(size, r) if V.load_of(q) > V.LOAD_MIN][:t]]


def sample_of(point: Any) -> str:
    """`space` or `heavy`, by the point's atlas."""
    return "space" if point.atlas == ATLAS else "heavy"


def episode_of(point: Any) -> int:
    stage = ATLAS if sample_of(point) == "space" else HEAVY_STAGE
    return int(episode_seeds(point.world_id, 1, stage)[0])


def reserved_seeds() -> set[int]:
    """Every world seed and episode seed of the map (reserved as `SOURCE`)."""
    pts = [*space_points(), *(p for s in HEAVY_SIZES for r in REGIMES for p in heavy_pool(s, r))]
    return {int(p.seed) for p in pts} | {episode_of(p) for p in pts}


def clashes() -> list[str]:
    """A map seed another reserved source holds (the run refuses)."""
    from ..train.order_es_worlds import every_reserved_seeds

    mine = reserved_seeds()
    return [f"{len(mine & seeds)} map seeds held by {src}" for src, seeds in sorted(every_reserved_seeds().items())
            if src != SOURCE and mine & seeds]
