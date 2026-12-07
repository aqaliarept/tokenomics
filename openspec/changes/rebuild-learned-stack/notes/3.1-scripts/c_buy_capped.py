"""Ruling 34 item 2, the discriminating check (DIAGNOSTICS 54): C_buy solved as defined and again with the env's per-ask
replenishment cap (`max_replenish`, units of one input bought for one buyer in one cycle, summed over suppliers; cut per
cycle made, an approximation of the domain's per cycle asked). Local, one episode, ~40 s. Usage (from tokenomics/):
  python ../openspec/changes/rebuild-learned-stack/notes/3.1-scripts/c_buy_capped.py rb-t-ws_loaded-12-calm-010"""
from __future__ import annotations
import json, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import c_buy_trace as d
from tokenomics.eval import rb_teacher_grid as gr
from tokenomics.train import rb_imitation as ri
w = sys.argv[1]
rows = gr._read_sorted(d.OUT / "grid" / "rows.jsonl")
j0 = d.job_for(w, "forecast|mean|5|0.9")
ref = gr.r_member(rows, w, j0["episode"])
env = ri.make_env(ri._entry(j0), j0["episode"], j0["replicate"], j0["horizon"])
env.reset(seed=j0["episode"])
cap = dict(env.spec_.max_replenish)
obs_r, row_r = d.play(d.job_for(w, ref["arm"]), "ref")
play_r = obs_r.play()
free, _ = d.labelled_cbuy(obs_r.world, play_r)
capped, cc = d.labelled_cbuy(obs_r.world, play_r, cap)
t_units = next(r["units"] for r in rows if r["job_id"] == j0["job_id"])
print(json.dumps({"world": w, "R": row_r["units"], "teacher": t_units, "C_buy": round(free, 1), "C_buy_capped": round(capped, 1),
                  "capped_stock_mean": round(sum(c["stock"] for c in cc.values()) / len(cc), 1)}))
