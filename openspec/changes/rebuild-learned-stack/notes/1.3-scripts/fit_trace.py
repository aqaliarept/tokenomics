"""Ruling 32's discriminating check (EXP-0158 attempt 4): replay one stack's fit exactly (`rb_imitation.fit_store`'s
loop, seeds, store order and normaliser) on attempt 4's records, with a per-step record:
- the loss per head;
- the gradient norm before the clip, in total, per network and per parameter group (producer trunk, gates, inputs,
  turn heads; orderer trunk, orderer head): one backward, so the groups split the clipped norm;
- the largest |orderer logit| of the step's batch (a forward hook on the orderer's output layer);
- the first non-finite loss or gradient, and every step where a head's loss jumps above 10x its previous step's, with
  the batch's sample ids per kind.
Epoch means are written too, to check the replay against attempt 4's `fit.json` curve. Two ablations (the director's
ruling 32 addition, evidence for the cause only, never the next attempt's design): `--clip per_network` clips the
orderer's parameters under their own norm (the producer's as run, by its own), `--lr` replaces the learning rate. Reads, never writes, the run
directory; writes `--trace-out`. Usage (on a worker, from tokenomics/):
  python ../openspec/changes/rebuild-learned-stack/notes/1.3-scripts/fit_trace.py --out-dir RUN --valid V \
      --stack rb_imit_split --epochs 2 --trace-out T.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tokenomics.train import rb_imitation as ri
from tokenomics.train import rb_nets as rn
from tokenomics.train import rb_worlds as rw

GROUPS = {"producer": {"p_trunk": ("enc.", "upd."), "gates": ("gates.",), "inputs": ("replenish.",),
                       "turn": ("turn.",)},
          "orderer": {"o_trunk": ("enc.", "upd.", "edge."), "o_head": ("score.", "out.")}}


def paths_for(out: Path, valid: Path, stack: str) -> list[Path]:
    """The record paths in the order attempt 4's `run` gave its fit (record jobs in job order)."""
    sz = json.loads((out / "sizes.json").read_text())
    js = ri.jobs(rw.train_list(), ri.entries_of(valid), ri.HORIZON, train_per_size={42: int(sz["train_worlds_42"])},
                 monitor_reps_42=sz["monitor_reps_42"])
    return [ri._rec_path(out, j) for j in js["record"] if j["stack"] == stack]


def main() -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--stack", required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--trace-out", required=True)
    ap.add_argument("--dry-records", type=int, default=0, help="smoke: the first n records only, no digest check")
    ap.add_argument("--clip", choices=("joint", "per_network"), default="joint", help="joint = as run")
    ap.add_argument("--lr", type=float, default=None, help="default: as run (FIT lr)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = Path(a.out_dir)
    paths = paths_for(out, Path(a.valid), a.stack)
    digest = hashlib.sha256("".join(hashlib.sha256(p.read_bytes() + p.with_suffix(".dec").read_bytes()).hexdigest()
                                    for p in paths).encode()).hexdigest()
    want = json.loads((out / "run.json").read_text()).get("samples", {}).get(a.stack)
    if a.dry_records:
        paths = paths[:a.dry_records]
    elif digest != want:
        raise SystemExit(f"records differ from attempt 4's ({digest[:12]} != {str(want)[:12]})")
    store = ri.RecStore(paths)
    # fit_store's set-up, unchanged
    torch.manual_seed(ri.FIT["seed"])
    pm, om = rn.RbProducerNet(), rn.RbOrdererNet()
    pm.add_turn_heads()
    for k, net in (("producer", pm), ("orderer", om)):
        n_k = store.count(k)
        sub = store.get(k, range(0, n_k, max(1, n_k // ri.FIT["norm_decisions"])))
        net.norm.fit([f for f, _ in sub])
        del sub
    params = list(pm.parameters()) + list(om.parameters())
    lr = ri.FIT["lr"] if a.lr is None else a.lr
    opt = torch.optim.Adam(params, lr=lr)
    p_params, o_params = list(pm.parameters()), list(om.parameters())
    rng = np.random.default_rng(ri.FIT["seed"])
    n = max(store.count(k) for k in ri.KINDS)
    steps = max(1, n // ri.FIT["batch"])
    groups = {g: [p for name, p in net.named_parameters() if name.startswith(pre)]
              for role, net in (("producer", pm), ("orderer", om)) for g, pre in GROUPS[role].items()}
    seen: dict[str, float] = {}
    hook = om.out.register_forward_hook(lambda m, i, o: seen.__setitem__("max_logit", float(o.detach().abs().max()))
                                        if o.numel() else None)
    first_bad: dict[str, Any] | None = None
    prev: dict[str, float] = {}
    t0 = time.perf_counter()
    with gzip.open(a.trace_out, "wt") as fh:
        fh.write(json.dumps({"stack": a.stack, "clip": a.clip, "lr": lr, "records": len(paths), "samples_sha256": digest,
                             "steps": steps,
                             "counts": {k: store.count(k) for k in ri.KINDS}}) + "\n")
        for ep in range(a.epochs):
            idx = {k: rng.permutation(store.count(k)) for k in ri.KINDS}
            tot: dict[str, float] = {}
            for st in range(steps):
                ids = {k: idx[k][st * len(idx[k]) // steps:(st + 1) * len(idx[k]) // steps] for k in ri.KINDS}
                b = {k: store.get(k, ids[k]) for k in ri.KINDS}
                seen.pop("max_logit", None)
                ls = ri.losses_batched(pm, om, b)
                loss = sum(ls.values())
                opt.zero_grad()
                loss.backward()
                gn = {g: float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in ps if p.grad is not None)))
                      for g, ps in groups.items()}
                if a.clip == "joint":
                    total = float(torch.nn.utils.clip_grad_norm_(params, ri.FIT["clip"]))
                else:  # ablation (a): each network under its own clip
                    total = float(math.hypot(float(torch.nn.utils.clip_grad_norm_(p_params, ri.FIT["clip"])),
                                             float(torch.nn.utils.clip_grad_norm_(o_params, ri.FIT["clip"]))))
                opt.step()
                lv = {k: float(v.detach()) for k, v in ls.items()}
                for k, v in lv.items():
                    tot[k] = tot.get(k, 0.0) + v / steps
                rec = {"ep": ep + 1, "step": st, "loss": lv, "grad_total": total, "grad": gn,
                       "max_logit": seen.get("max_logit")}
                bad = [k for k, v in lv.items() if not math.isfinite(v)] + \
                      [g for g, v in gn.items() if not math.isfinite(v)]
                jump = [k for k, v in lv.items() if prev.get(k, 0) > 0 and v > 10 * prev[k]]
                if bad or jump:
                    rec["ids"] = {k: [int(x) for x in v] for k, v in ids.items()}
                    rec["flag"] = {"nonfinite": bad, "jump": jump}
                if bad and first_bad is None:
                    first_bad = rec
                prev = lv
                fh.write(json.dumps(rec) + "\n")
            fh.write(json.dumps({"epoch_mean": ep + 1, "loss": tot, "seconds": round(time.perf_counter() - t0, 1)})
                     + "\n")
            fh.flush()
            print(json.dumps({"epoch": ep + 1, "loss": tot}), flush=True)
        fh.write(json.dumps({"first_nonfinite": first_bad}) + "\n")
    hook.remove()
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
