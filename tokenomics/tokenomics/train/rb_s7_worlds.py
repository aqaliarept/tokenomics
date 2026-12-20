"""rebuild-learned-stack task 5.6 (rebuild ruling 88, 3c208570 question 5): the fresh training draws of `s7`'s round,
in a leaf module (DIAGNOSTICS 69: `order_es_worlds.post_v29_reserved_seeds` imports it, never a driver; it imports only
`eval.gate_v4_worlds` and `eval.world_space`).

- **The streams:** `rb-s7-train-v1-<family>-<regime>`, one per family (`ws_heavy`, `sparse_wide`) and regime, at 12 and
  42 producers, unscreened.
  - `ws_heavy`: as set v4 draws the family (`gate_v4_worlds._draw` with `SELECT_RANGES`; a draw kept by the family's
    load floor `SELECT_LOAD_MIN` only, never by a keep rule of a stack).
  - `sparse_wide`: registry v4's guard generator at a world seed of the stream.
- **The counts:** `COUNTS` per (size, family, regime): 24 at 12, 8 at 42 (128 rollouts); the pool is `POOL_FACTOR`
  times that, fixed, so the draws never move.
- **One episode** per world (stage `rb-s7-train`).
- **The reservation (3c208570):** every pool draw's world seed and episode seed, kept or not, is source `rb_s7_train`
  of the newest tier, so later reads and gate draws exclude it. The round's own draws are checked against every
  reserved source but this one (`clashes`), so the registration never excludes the stream from its own training; a
  kept draw that meets another source is left out, in draw order, and named."""

from __future__ import annotations

import functools
from dataclasses import dataclass

from ..eval import gate_v4_worlds as V
from ..eval.world_space import episode_seeds, world_seed

ATLAS = "rb-s7-train-v1"
SOURCE = "rb_s7_train"
STAGE = "rb-s7-train"
FAMILIES = ("ws_heavy", "sparse_wide")
SIZES = (12, 42)
REGIMES = ("calm", "shocked")
COUNTS = {12: 24, 42: 8}  # per (size, family, regime)
POOL_FACTOR = 4


@dataclass(frozen=True)
class Draw:
    family: str
    size: int
    regime: str
    index: int
    seed: int
    world_id: str
    episode: int
    point: object | None = None  # the `ws_heavy` world point; None for `sparse_wide`


def stream(family: str, regime: str) -> str:
    if family not in FAMILIES or regime not in REGIMES:
        raise ValueError(f"family / regime must be one of {FAMILIES} / {REGIMES}, got {family!r} / {regime!r}")
    return f"{ATLAS}-{family}-{regime}"


def world_id(family: str, size: int, regime: str, index: int) -> str:
    return f"rb-s7-{family}-{size}-{regime}-{index:04d}"


@functools.lru_cache(maxsize=16)
def pool(family: str, size: int, regime: str) -> tuple[Draw, ...]:
    """Every draw of the cell's stream, in draw order (all reserved)."""
    n = POOL_FACTOR * COUNTS[size]
    out = []
    if family == "ws_heavy":
        for p in V._draw(stream(family, regime), size, regime, n, tuple(sorted(V.SELECT_RANGES.items()))):
            wid = world_id(family, size, regime, p.index)
            out.append(Draw(family, size, regime, p.index, int(p.seed), wid,
                            int(episode_seeds(wid, 1, STAGE)[0]), p))
    else:
        for i in range(n):
            wid = world_id(family, size, regime, i)
            out.append(Draw(family, size, regime, i, int(world_seed(stream(family, regime), size, i)), wid,
                            int(episode_seeds(wid, 1, STAGE)[0])))
    return tuple(out)


def eligible(d: Draw) -> bool:
    """The family's own definition: a `ws_heavy` draw above the load floor (no stack's keep rule); every other draw."""
    return d.family != "ws_heavy" or V.load_of(d.point) > V.SELECT_LOAD_MIN


def reserved_seeds() -> set[int]:
    """Source `rb_s7_train`: every pool draw's world seed and episode seed, kept or not."""
    return {s for f in FAMILIES for z in SIZES for r in REGIMES for d in pool(f, z, r) for s in (d.seed, d.episode)}


def kept(family: str, size: int, regime: str, others: set[int] | frozenset[int] = frozenset()) -> list[Draw]:
    """The first `COUNTS[size]` eligible draws whose seeds meet no other reserved source (`others`), in draw order."""
    return [d for d in pool(family, size, regime) if eligible(d) and d.seed not in others
            and d.episode not in others][:COUNTS[size]]


def clashes(family: str, size: int, regime: str, others: set[int] | frozenset[int]) -> list[str]:
    """The eligible draws before the cell's last kept one that another source holds (left out, named)."""
    ks = kept(family, size, regime, others)
    last = ks[-1].index if ks else -1
    return [d.world_id for d in pool(family, size, regime)
            if eligible(d) and d.index <= last and (d.seed in others or d.episode in others)]
