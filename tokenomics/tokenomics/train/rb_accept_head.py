"""The students' accept head (rebuild ruling 77, with the superviser's settlement of its composition question): a
correction on the default accept decision (ruling 46's form). It acts only on the composite bids the default decision
accepts, and may turn such an accept into a decline; everything else (raw bids, bids the default declines, every
priority) stays the default's by construction. Before any fit it declines nothing, so a student with an unfitted head
plays exactly the default accept turn.

**Inputs per bid** (own state, all known before the head acts; `bid_inputs`):
- **capacity:** the capacity left after the higher-priced bids the default accepts (today's auction budget,
  `ProducingAgent._new_work_budget`), minus the bid's need, over its need, at the binding type; it is >= 0 for every
  bid the head sees by construction (the default accepted it, so it fit; ruling 46's form: the head corrects the
  default, it never accepts what the default rejects);
- **stock:** the supplier's stock net of the inputs promised to its held claims (carried reservations and pending
  claims, each at its full need) and to the higher-priced composite bids the default accepts, minus the bid's input
  need, over that need, at the binding input (`eval/stock_net_parallel.py`'s netting; the superviser's (1a));
- two descriptors of the bid: log1p of its quantity and its remaining lifetime.

**Teacher:** EXP-0174's stock-net rule (`eval/stock_net_accept.py`): the label of a default-accepted composite bid is
1 when the rule declines it. The rule nets the bids it accepted itself; the head's stock input nets the default's
accepts, so the two differ on a few bids (EXP-0175: 0.39-0.40% of default-accepted composites at 12). The rule never
enters a student; only its labels do.

**The head:** a two-layer MLP on the standardised inputs (mean and spread from the training rows, kept in the head)
to one decline logit; the last layer starts at zero weight and bias `START_BIAS`, so before any fit every logit is
below 0 (no decline). Fitted alone (the level model is untouched by it), binary cross-entropy, every epoch saved, the
epoch chosen on held 42-producer rows (`fit_accept`).
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

N_IN = 4
HIDDEN = 16
START_BIAS = -2.0  # any negative bias with zero weights declines nothing (a decline needs a logit above 0)
CLIP = 4.0
# lr 1e-2 with START_BIAS -2: 0.999 held agreement on a 400 k-row threshold task (lr 1e-3 with -12: 0.93)
FIT = {"epochs": 8, "lr": 1e-2, "batch": 4096, "seed": 0}


def bid_inputs(pa: Any) -> tuple[list[int], np.ndarray]:
    """(the slots of the default-accepted composite bids, their inputs [n, N_IN]) at this accept turn."""
    d = pa.default_turn_decision()
    lists = pa.turn_lists()
    rem = dict(pa._new_work_budget(lists))
    net = dict(pa.inventory)
    for r in (*lists.reservations, *lists.pending):
        for p, q in r.bid.inputs.items():
            net[p] = net.get(p, 0) - q
    slots: list[int] = []
    rows: list[list[float]] = []
    for j, b in enumerate(lists.bids):  # price-descending, the default's order
        accepted = bool(d.accept[j])
        if accepted and b.is_composite():
            cap = min(((rem.get(t, 0) - c) / max(c, 1) for t, c in b.capacities.items()), default=0.0)
            stock = min(((net.get(p, 0) - q) / max(q, 1) for p, q in b.inputs.items()), default=0.0)
            ttl = -1.0 if b.remaining_ttl is None else float(b.remaining_ttl)
            rows.append([float(np.clip(cap, -CLIP, CLIP)), float(np.clip(stock, -CLIP, CLIP)),
                         math.log1p(float(b.quantity)), ttl])
            slots.append(j)
        if accepted:
            if pa._fits(rem, b.capacities):
                pa._subtract(rem, b.capacities)
            if b.is_composite():
                for p, q in b.inputs.items():
                    net[p] = net.get(p, 0) - q
    return slots, np.asarray(rows, np.float32).reshape(-1, N_IN)


def rule_labels(pa: Any, slots: Sequence[int]) -> np.ndarray:
    """The stock-net rule's decline (1) per slot of `slots` (default-accepted composites)."""
    from ..eval.stock_net_accept import stock_net_decision

    _d, declined = stock_net_decision(pa)
    dec = set(declined)
    return np.asarray([1.0 if j in dec else 0.0 for j in slots], np.float32)


def make_head() -> Any:
    import torch
    from torch import nn

    class AcceptHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mu", torch.zeros(N_IN))
            self.register_buffer("sd", torch.ones(N_IN))
            self.l1 = nn.Linear(N_IN, HIDDEN)
            self.l2 = nn.Linear(HIDDEN, 1)
            nn.init.zeros_(self.l2.weight)
            nn.init.constant_(self.l2.bias, START_BIAS)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            z = (x - self.mu) / self.sd
            return self.l2(torch.relu(self.l1(z))).squeeze(-1)

    return AcceptHead()


def save_head(path: Path, head: Any) -> str:
    import hashlib

    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "rb-accept-head-v1", "state": head.state_dict()}, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_head(path: Path | str) -> Any:
    import torch

    d = torch.load(path, weights_only=True)
    if d.get("format") != "rb-accept-head-v1":
        raise ValueError(f"{path}: not an accept head")
    h = make_head()
    h.load_state_dict(d["state"])
    h.eval()
    return h


def head_declines(head: Any, x: np.ndarray) -> np.ndarray:
    import torch

    if not len(x):
        return np.zeros(0, bool)
    with torch.no_grad():
        return (head(torch.from_numpy(x)).numpy() > 0.0)


class StudentAccept:
    """The deployed accept turn: the default decision with the head's declines on default-accepted composites;
    priorities the default's. `rows` keeps per accept turn the default-accepted composites and the head's declines."""

    def __init__(self, head: Any) -> None:
        self.head = head
        self.rows: list[dict[str, Any]] = []

    def __call__(self, env: Any, agent: str) -> np.ndarray:
        from ..domain.producing_agent import TurnDecision
        from ..env.producer_turns import accept_slots, encode_accept_action

        pid = env._role[agent][1]
        pa = env.system.producing_agents[pid]
        d = pa.default_turn_decision()
        slots, x = bid_inputs(pa)
        dec = head_declines(self.head, x)
        accept = list(d.accept)
        for j, no in zip(slots, dec):
            if no:
                accept[j] = False
        self.rows.append({"cycle": int(env.system.cycle_counter), "producer": pid, "composites": len(slots),
                          "declined": int(dec.sum())})
        return encode_accept_action(TurnDecision(tuple(accept), d.bid_priority, d.reservation_priority,
                                                 d.pending_priority), accept_slots(env.spec_))


def fit_accept(head: Any, train: tuple[np.ndarray, np.ndarray], held: tuple[np.ndarray, np.ndarray],
               save_dir: Path) -> dict[str, Any]:
    """BCE on the rule's labels; the inputs standardised on the training rows; every epoch's head saved under
    `save_dir` (`epoch_<n>.pt`); the played epoch = the lowest held 42-producer loss (the first on a tie). Reported per
    epoch: the held loss, the held agreement with the rule's decisions, the held decline rates (rule, head)."""
    import torch

    torch.manual_seed(FIT["seed"])
    rng = np.random.default_rng(FIT["seed"])
    x, y = train
    hx, hy = held
    if not len(x):
        raise ValueError("no training accept rows")
    head.mu.copy_(torch.from_numpy(x.mean(0)))
    head.sd.copy_(torch.from_numpy(np.maximum(x.std(0), 1e-3)))
    opt = torch.optim.Adam(head.parameters(), lr=FIT["lr"])
    lossf = torch.nn.BCEWithLogitsLoss()
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    hxt, hyt = torch.from_numpy(hx), torch.from_numpy(hy)

    def held_stats() -> dict[str, float]:
        with torch.no_grad():
            lo = head(hxt) if len(hx) else torch.zeros(0)
            loss = float(lossf(lo, hyt)) if len(hx) else float("nan")
            pred = (lo > 0).float()
            return {"loss": loss, "agree": float((pred == hyt).float().mean()) if len(hx) else float("nan"),
                    "rule_decline": float(hyt.mean()) if len(hx) else float("nan"),
                    "head_decline": float(pred.mean()) if len(hx) else float("nan")}

    curve, heldc, files = [], [held_stats()], []
    t0 = time.perf_counter()
    for ep in range(FIT["epochs"]):
        idx = rng.permutation(len(x))
        tot, nb = 0.0, 0
        for s in range(0, len(x), FIT["batch"]):
            b = torch.from_numpy(idx[s:s + FIT["batch"]])
            loss = lossf(head(xt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        curve.append(tot / max(1, nb))
        heldc.append(held_stats())
        files.append(save_head(save_dir / f"epoch_{ep + 1}.pt", head))
    losses = [h["loss"] for h in heldc[1:]]
    pick = int(np.argmin(losses)) if len(hx) else len(losses) - 1
    best = load_head(save_dir / f"epoch_{pick + 1}.pt")
    head.load_state_dict(best.state_dict())
    return {"epochs": FIT["epochs"], "played_epoch": pick + 1, "train_loss": curve, "held": heldc,
            "epoch_sha256": files, "rows": {"train": int(len(x)), "held": int(len(hx))},
            "train_decline_rate": float(y.mean()), "seconds": round(time.perf_counter() - t0, 1)}


def stack_rows(parts: Sequence[Mapping[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    xs = [p["x"] for p in parts if len(p["x"])]
    ys = [p["y"] for p in parts if len(p["y"])]
    if not xs:
        return np.zeros((0, N_IN), np.float32), np.zeros(0, np.float32)
    return np.concatenate(xs, 0).astype(np.float32), np.concatenate(ys, 0).astype(np.float32)
