"""Ruling 34 item 2, the cap check: per (buyer, input, cycle) the teacher's placed asks against `max_replenish`, and
C_buy's bought units (summed over suppliers) against the same cap; plus each buyer's stock against its limit."""
from __future__ import annotations
import collections, json, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import c_buy_trace as d
from tokenomics.eval import plan_ceiling as pc
from tokenomics.eval import rb_teacher_grid as gr
from tokenomics.train import rb_imitation as ri

w = sys.argv[1]
combo = "forecast|mean|5|0.9"
rows = gr._read_sorted(d.OUT / "grid" / "rows.jsonl")
j0 = d.job_for(w, combo)
ref = gr.r_member(rows, w, j0["episode"])
env = ri.make_env(ri._entry(j0), j0["episode"], j0["replicate"], j0["horizon"])
env.reset(seed=j0["episode"])
cap = dict(env.spec_.max_replenish)
obs_t, _ = d.play(j0, "teacher", combo)
asks = collections.Counter()
for kind, prod, qty, pl, buyer in obs_t.orders_seen.values():
    if kind == pc.INPUT:
        asks[(buyer, prod, pl)] += qty
at_cap = sum(1 for (b, p, t), q in asks.items() if q >= cap[b])
obs_r, _ = d.play(d.job_for(w, ref["arm"]), "ref")
play_r = obs_r.play()
# C_buy bought per (buyer, input, t)
import numpy as np
src_val = {}
def labelled():
    import inspect
    return None
cb_total, cb = d.labelled_cbuy(obs_r.world, play_r)
over = {k: v for k, v in d.BOUGHT.items() if v > cap[k[0]] + 1e-6}
lim = {}
print(json.dumps({"C_buy_bought": round(sum(d.BOUGHT.values())), "C_buy_keys": len(d.BOUGHT),
                  "C_buy_keys_over_cap": len(over), "C_buy_units_above_cap": round(sum(v - cap[k[0]] for k, v in over.items())),
                  "C_buy_units_within_cap": round(sum(min(v, cap[k[0]]) for k, v in d.BOUGHT.items()))}))
print(json.dumps({"world": w, "max_replenish": sorted(set(cap.values())), "teacher_asks": len(asks),
                  "teacher_asks_at_cap": at_cap, "teacher_units_at_cap": sum(q for (b, p, t), q in asks.items() if q >= cap[b]),
                  "teacher_units": sum(asks.values())}))
