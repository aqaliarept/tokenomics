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
