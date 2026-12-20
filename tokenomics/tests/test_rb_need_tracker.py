"""rebuild-learned-stack task 5.6 (ruling 88): the need tracker equals EXP-0192's floor arithmetic, reads only the
cycles before the decision, and gives the 0.8 rule's two arguments."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from tokenomics.eval import buffer_check as B
from tokenomics.train import rb_need_tracker as T


@dataclass
class _Bid:
    inputs: dict = field(default_factory=dict)
    quantity: int = 1


def test_the_tracker_equals_the_buffer_checks_floor() -> None:
    reg = B.registry()
    e = next(x for x in reg.entries if x.family == "ws_heavy" and x.size == 12)
    fl = B.Floors(e.config(), ("final", "mid"), False)
    tr = T.NeedTracker()
    rng = random.Random(7)
    pids = sorted(fl.tier)[:3]
    for c in range(1, 41):
        for pid in pids:
            bids = [_Bid({rng.randrange(4): rng.randrange(1, 9)}) for _ in range(rng.randrange(0, 3))]
            fl.record(pid, c, bids)
            tr.record(pid, c, bids)
    for c in range(1, 42):
        for pid in pids:
            for i in range(4):
                assert fl.floor(pid, c, i) == T.PEAK * tr.peak(pid, c, i)
    assert T.WINDOW == B.WINDOW and T.PEAK == B.PEAK


def test_no_same_cycle_need_and_the_toggle_inputs() -> None:
    tr = T.NeedTracker()
    tr.record("p", 5, [_Bid({3: 4})])
    assert tr.peak("p", 5, 3) == 0.0 and tr.peak("p", 6, 3) == 4.0
    assert list(tr.peaks("p", 6, [3, 9])) == [4.0, 0.0]
    binds, load = T.toggle_inputs(np.array([5.0, 1.0]), np.array([4.0, 0.0]), 20.0)
    assert binds == 1.0 and load == (8.0 + 1.0) / 20.0
    assert T.toggle_inputs(np.array([9.0]), np.array([4.0]), 0.0) == (0.0, 0.0)
    assert B.presses(bool(binds), load * 20.0, 20) == (load > B.EXPAND_AT)
