"""Ruling 38's follow-up (the superviser, 2026-12-07): the accept head's loss per bid, not per decision.

Offline, no training: arm A's models of the accept check (`attempt-5-accept/check/models_<stack>_A.pt`) on attempt 5's
records, the check's own groups (`rb_accept_check._groups`: T-hard and an equal sample of the rest of T on their
training samples, each V family held out). Per group: per-bid BCE and accuracy, beside the base rate's entropy and the
majority-class accuracy (a constant's); the label rate (share of bids the teacher declines); the same split by whether
the decision's bid list passed K_BID (64) or its claims passed K_RES (48), with the counts.

Reading (stated before the run): underfit = training ~ held-out per bid, both near the constant on the loaded groups,
with full lists; slots = the loss concentrates on decisions past the slots; overfit = training per bid well below
held-out.
Usage (from tokenomics/): python accept_perbid.py --src S --check C --valid V --out OUT.json [--max-files N]"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from tokenomics.domain.producing_agent import K_BID, K_RES
from tokenomics.train import rb_accept_check as ac
from tokenomics.train import rb_imitation as ri
from tokenomics.train import rb_nets as rn


def _h(p: float) -> float:
    return 0.0 if p <= 0 or p >= 1 else -(p * math.log(p) + (1 - p) * math.log(1 - p))


NEED, FITS, BUDGET = 2, 6, 7  # bid row columns (`m6_gnn.accept_features`): log1p(total capacity), fits alone, log1p(budget)


def rule_stats(samples: list) -> dict:
    """Ruling 46 (a): the default accept turn's rule replayed from each decision's bid rows (one capacity type per
    producer: the row's total capacity is its need, the budget's total the new-work budget): price order, each bid
    accepted while it fits what the earlier accepted ones leave. Against the label, and the head's own `fits alone`."""
    c = {"bids": 0, "rule_match": 0, "fits_alone_match": 0, "cumulative_declines": 0}
    for _, t, lab in samples:
        rows = t["bid"]
        if not len(lab["acc"]):
            continue
        left = round(math.expm1(float(rows[0, BUDGET])))
        for row, y in zip(rows, lab["acc"]):
            need = round(math.expm1(float(row[NEED])))
            ok = need <= left
            if ok:
                left -= need
            c["bids"] += 1
            c["rule_match"] += int(ok == bool(y))
            c["fits_alone_match"] += int(bool(row[FITS] > 0.5) == bool(y))
            c["cumulative_declines"] += int(row[FITS] > 0.5 and not y)  # fits alone, declined: the prefix decides
    return c


def group_stats(pm: rn.RbProducerNet, store: ri.RecStore, batch: int = 256) -> dict:
    acc = {"all": [0, 0.0, 0, 0], "past": [0, 0.0, 0, 0], "within": [0, 0.0, 0, 0]}  # bids, bce, correct, declined
    dec = {"all": 0, "past": 0, "within": 0}
    rule = {"bids": 0, "rule_match": 0, "fits_alone_match": 0, "cumulative_declines": 0}
    head_err = {"cumulative_decline": [0, 0], "other": [0, 0]}  # [bids, head wrong]
    RANKS = ((0, 4), (5, 14), (15, 63), (64, 10 ** 9))  # price rank (0 = the highest-priced bid of the decision)
    wrong = {"false_accept": [0] * len(RANKS), "false_decline": [0] * len(RANKS), "bids": [0] * len(RANKS)}
    n = store.count("accept")
    with torch.no_grad():
        for i0 in range(0, n, batch):
            samples = store.get("accept", range(i0, min(n, i0 + batch)))
            samples = [s for s in samples if len(s[2]["acc"])]
            if not samples:
                continue
            for k, v in rule_stats(samples).items():
                rule[k] += v
            a, _, _, _, _ = rn.accept_batch(pm, [f for f, _, _ in samples], [t for _, t, _ in samples])
            y = torch.from_numpy(np.concatenate([s[2]["acc"] for s in samples]))
            bce = torch.nn.functional.binary_cross_entropy_with_logits(a, y, reduction="none").numpy()
            ok = ((a > 0).float() == y).numpy()
            yy = y.numpy()
            fits = np.concatenate([s[1]["bid"][:, FITS] for s in samples]) > 0.5
            cum = fits & (yy == 0)
            for key, m in (("cumulative_decline", cum), ("other", ~cum)):
                head_err[key][0] += int(m.sum())
                head_err[key][1] += int((m & (ok == 0)).sum())
            pred = (a > 0).numpy()
            rank = np.concatenate([np.arange(len(s_[2]["acc"])) for s_ in samples])
            for ri_, (lo, hi) in enumerate(RANKS):
                m = (rank >= lo) & (rank <= hi)
                wrong["bids"][ri_] += int(m.sum())
                wrong["false_accept"][ri_] += int((m & pred & (yy == 0)).sum())
                wrong["false_decline"][ri_] += int((m & ~pred & (yy == 1)).sum())
            off = 0
            for _, _, lab in samples:
                k = len(lab["acc"])
                past = k > K_BID or len(lab["y_claim"]) > K_RES
                for key in ("all", "past" if past else "within"):
                    s = acc[key]
                    s[0] += k
                    s[1] += float(bce[off:off + k].sum())
                    s[2] += int(ok[off:off + k].sum())
                    s[3] += int((yy[off:off + k] == 0).sum())
                    dec[key] += 1
                off += k
    out = {}
    for key, (bids, b, c, d) in acc.items():
        if not bids:
            out[key] = {"decisions": dec[key], "bids": 0}
            continue
        rate = d / bids
        out[key] = {"decisions": dec[key], "bids": bids, "bids_per_decision": bids / max(1, dec[key]),
                    "per_bid_bce": b / bids, "accuracy": c / bids, "declined_label_rate": rate,
                    "constant_bce": _h(rate), "majority_accuracy": max(rate, 1 - rate)}
    b = max(1, rule["bids"])
    out["rule"] = {"bids": rule["bids"], "rule_reproduces_label": rule["rule_match"] / b,
                   "fits_alone_reproduces_label": rule["fits_alone_match"] / b,
                   "cumulative_decline_share": rule["cumulative_declines"] / b}
    out["head_errors"] = {k: {"bids": n, "head_wrong": w, "error_rate": w / n if n else None}
                          for k, (n, w) in head_err.items()}
    out["wrong_by_rank"] = {f"{lo}-{hi if hi < 10 ** 9 else 'end'}": {
        "bids": wrong["bids"][i], "false_accept": wrong["false_accept"][i], "false_decline": wrong["false_decline"][i]}
        for i, (lo, hi) in enumerate(RANKS)}
    fa, fd = sum(wrong["false_accept"]), sum(wrong["false_decline"])
    out["wrong_split"] = {"false_accept": fa, "false_decline": fd,
                          "false_accept_share": fa / (fa + fd) if fa + fd else None}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--check", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stacks", default=",".join(ri.STACKS))
    ap.add_argument("--max-files", type=int, help="dry: the first n record files per group")
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    src, chk = Path(a.src), Path(a.check)
    js = ac.attempt5_jobs(src, ri.entries_of(Path(a.valid)))
    doc: dict = {"format": "rb-accept-perbid-v1", "max_files": a.max_files, "k_bid": K_BID, "k_res": K_RES,
                 "train_groups": ["t_hard", "t_rest"], "held_groups": "v_*", "stacks": {}}
    for stack in a.stacks.split(","):
        t0 = time.time()
        pm, _ = ri.load_models(str(chk / f"models_{stack}_A.pt"))
        groups = ac._groups(src, js, stack, None)
        doc["stacks"][stack] = {}
        for g, paths in groups.items():
            paths = paths[:a.max_files] if a.max_files else paths
            st = ri.RecStore([Path(p) for p in paths])
            doc["stacks"][stack][g] = group_stats(pm, st) | {"files": len(paths)}
            st.close()
            print(stack, g, json.dumps(doc["stacks"][stack][g]["all"]), round(time.time() - t0, 1), flush=True)
    Path(a.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
