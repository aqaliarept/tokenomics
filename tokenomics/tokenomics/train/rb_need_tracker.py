"""rebuild-learned-stack task 5.6 (ruling 88; `s7`): the own-state need tracker and the record columns of the refit.

A producing agent's own routed sub-orders, read at its accept turn: per cycle t, need_i(t) = the input units of every
bid routed to it in t (`bid.inputs`, accepted or declined). At a producing decision of cycle t the tracker gives
peak_i = the largest need_i over the window t - `WINDOW` .. t - 1 (only cycles before t: need_i of t is read at its
accept turn, after the decision; a cycle with no routed bid counts 0; no window yet, 0). EXP-0192's floor is
F_i = `PEAK` x peak_i (`eval/buffer_check.Floors` with no shelf; a test holds the two equal). It reads only the
producer's own routed bids, so a deployed student keeps it as own state.

The record columns (proposed to the director, 5.6 question 1-2; not yet frozen):
- `peak14`: per input row of a producer record, peak_i in units (the level head's new input is log1p(F_i / m));
- `binds` / `load` (the expansion toggle's new inputs): whether some F_i exceeds L-hat_i, and sum_i max(L-hat_i, F_i)
  over the inventory limit (0 without a limit), computed in the forward pass from the head's own L-hat."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

WINDOW = 14
PEAK = 2.0


class NeedTracker:
    """Per producer and cycle, the routed input need; the window's peak per input."""

    def __init__(self, window: int = WINDOW) -> None:
        self.window = int(window)
        self.need: dict[str, dict[int, dict[int, int]]] = defaultdict(dict)

    def record(self, pid: str, cycle: int, bids: Sequence[Any]) -> None:
        """The bids routed to `pid` in `cycle` (its accept turn): their input units summed per input."""
        need: dict[int, int] = defaultdict(int)
        for b in bids:
            for i, u in b.inputs.items():
                need[int(i)] += int(u)
        self.need[str(pid)][int(cycle)] = dict(need)

    def cycles(self, cycle: int) -> range:
        return range(max(1, int(cycle) - self.window), int(cycle))

    def peak(self, pid: str, cycle: int, i: int) -> float:
        """The largest need_i over the cycles before `cycle` in the window (0 when none)."""
        own = self.need.get(str(pid), {})
        return float(max((own.get(t, {}).get(int(i), 0) for t in self.cycles(cycle)), default=0))

    def peaks(self, pid: str, cycle: int, inputs: Sequence[int]) -> np.ndarray:
        """`peak` per input row (a record's `inputs` order)."""
        return np.asarray([self.peak(pid, cycle, int(i)) for i in inputs], np.float64)


def floors(peaks: np.ndarray, peak: float = PEAK) -> np.ndarray:
    """EXP-0192's F_i from the peaks."""
    return float(peak) * np.asarray(peaks, np.float64)


def toggle_inputs(level_hat: np.ndarray, peaks: np.ndarray, inventory_limit: float,
                  peak: float = PEAK) -> tuple[float, float]:
    """(`binds`, `load`): whether some F_i exceeds L-hat_i, and sum_i max(L-hat_i, F_i) over the inventory limit (0
    without a limit): the 0.8 rule's two arguments (`eval/buffer_check.presses`)."""
    lh, f = np.asarray(level_hat, np.float64), floors(peaks, peak)
    binds = float(bool(np.any(f > lh)))
    load = float(np.maximum(lh, f).sum() / inventory_limit) if inventory_limit > 0 else 0.0
    return binds, load


def record_columns(tracker: NeedTracker, pid: str, cycle: int, f: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """The columns a producer record carries beside its features: `peak14` per input row."""
    return {"peak14": tracker.peaks(pid, cycle, [int(i) for i in f["inputs"]]).astype(np.float32)}
