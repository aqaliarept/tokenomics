"""Ruling 34 item 2 (local, read-only): on one T-hard world-episode, what C_buy's solution does that the planner's play
does not. Plays R's member with the plan observer (the ceiling's own input, as `rb_teacher_grid.play` does for
`ceiling:` arms), solves C_buy with every column labelled (frame read at `_Lp.col`), and plays the chosen planner
setting with the same observer. Writes per-cycle rows (JSON) and prints totals.
Usage (from tokenomics/): python ../openspec/changes/rebuild-learned-stack/notes/3.1-scripts/c_buy_trace.py WORLD OUT.json [combo]"""

from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np

from tokenomics.env.producer_turns import default_accept_policy, default_fund_policy
from tokenomics.eval import plan_ceiling as pc
from tokenomics.eval import rb_teacher_grid as gr
from tokenomics.eval.baselines import producing_policy
from tokenomics.eval.rb_teacher import Teacher
from tokenomics.eval.routing_audit import ordering_policy
from tokenomics.eval.runner import run_episode
from tokenomics.train import rb_imitation as ri

BOUGHT: dict = {}
OUT = Path("../experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-3/teacher")


def job_for(world: str, arm: str) -> dict:
    js = [j for j in gr.jobs_for("grid", OUT, None, 100, 0, "all") if j["world"] == world and j["arm"] == arm]
    return js[0]


def play(job: dict, kind: str, combo: str | None = None) -> tuple[pc.PlanObserver, dict]:
    env = ri.make_env(ri._entry(job), job["episode"], job["replicate"], job["horizon"])
    if kind == "ref":
        p, o, a = producing_policy(ri.TEACHER_PRODUCER), ordering_policy(job["arm"][4:]), default_accept_policy
    else:
        _, rule, h, w = combo.split("|")
        t = Teacher(mode="forecast", rule=rule, horizon=int(h), w_forecast=float(w), gamma=gr.GAMMA)
        p, o, a = t.producing, t.ordering, t.accept
    obs = pc.PlanObserver()
    obs.attach(env)
    run_episode(env, p, o, seed=job["episode"], action_seed=None, fund_policy=default_fund_policy, accept_policy=a)
    st = env.episode_stats
    u = st["consumer_fulfilled_units"]
    return obs, {"units": float(sum(u.values()) if isinstance(u, dict) else u), "dead": bool(st["dead"])}


def per_cycle_play(obs: pc.PlanObserver) -> dict[int, dict]:
    tr = obs.trace()
    c = {k: i for i, k in enumerate(tr["capacity_columns"])}
    out: dict[int, dict] = {}
    for r in tr["capacity"]:
        t = int(r[c["cycle"]])
        d = out.setdefault(t, {"cap": 0, "assembly": 0, "input_making": 0, "investment": 0, "held": 0, "free": 0,
                                "stock": 0, "limit": 0, "asked": 0, "consumer_units": 0})
        d["cap"] += int(r[c["cap"]])
        d["assembly"] += int(r[c["worked_consumer"]])
        d["input_making"] += int(r[c["worked_input"]])
        d["investment"] += int(r[c["worked_investment"]])
        d["held"] += int(r[c["held"]])
        d["free"] += int(r[c["free"]])
    s = {k: i for i, k in enumerate(tr["stock_columns"])}
    for r in tr["stock"]:
        out.setdefault(int(r[s["cycle"]]), {}).setdefault("stock", 0)
        out[int(r[s["cycle"]])]["stock"] += int(r[s["units"]])
    p = {k: i for i, k in enumerate(tr["producer_cycle_columns"])}
    for r in tr["producer_cycles"]:
        out[int(r[p["cycle"]])]["limit"] += int(r[p["inventory_limit"]])
    for t, units in tr["delivered"]:
        out.setdefault(int(t), {})["consumer_units"] = int(units)
    for kind, _prod, qty, placement, _buyer in obs.orders_seen.values():
        if kind == pc.INPUT and placement in out:
            out[placement]["asked"] += int(qty)
    return out


def labelled_cbuy(world: pc.World, play_: pc.Play, ask_cap: dict | None = None) -> tuple[float, dict[int, dict]]:
    src, start = inspect.getsourcelines(pc.build)
    kinds: dict[int, str] = {}
    seen_zero = 0
    for k, line in enumerate(src):
        s = line.strip()
        if s == "j = lp.col(-1.0)":
            kinds[start + k] = "consumer"
        elif s == "j = lp.col(0.0)":
            kinds[start + k] = "input" if seen_zero == 0 else "inv_made"
            seen_zero += 1
        elif s == "cur = lp.col(0.0, 0.0, None)":
            kinds[start + k] = "stock"
    labels: dict[int, tuple] = {}
    orig = pc._Lp.col

    def col(self: pc._Lp, cost: float = 0.0, lo: float | None = 0.0, hi: float | None = None) -> int:
        j = orig(self, cost, lo, hi)
        f = sys._getframe(1)
        kind = kinds.get(f.f_lineno)
        if kind:
            L = f.f_locals
            if kind == "consumer":
                labels[j] = (kind, L["m"], L["o"].product, L["t"])
            elif kind == "input":
                labels[j] = (kind, L["sup"], L["k"], L["i"], L["t"])
            elif kind == "stock":
                labels[j] = (kind, L["m"], L["i"], L["t"])
        return j

    pc._Lp.col = col
    try:
        lp, cons = pc.build(world, play_, pc.C_BUY)
    finally:
        pc._Lp.col = orig
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    if ask_cap is not None:  # the env's per-ask cap: units of one input bought for one buyer in one cycle
        keys: dict = {}
        for j, lab in labels.items():
            if lab[0] == "input":
                keys.setdefault((lab[2], lab[3], lab[4]), []).append(j)
        for (buyer, i, t), js in keys.items():
            lp.row_ub([(j, 1.0) for j in js], float(ask_cap.get(buyer, 0)))
    n = len(lp.cost)

    def mat(trip: list, rows: int):  # noqa: ANN202
        if not rows:
            return None
        r, c, v = zip(*trip)
        return coo_matrix((v, (r, c)), shape=(rows, n)).tocsr()

    res = linprog(np.asarray(lp.cost), A_ub=mat(lp.ub, len(lp.ub_rhs)), b_ub=np.asarray(lp.ub_rhs),
                  A_eq=mat(lp.eq, len(lp.eq_rhs)) if lp.eq_rhs else None,
                  b_eq=np.asarray(lp.eq_rhs) if lp.eq_rhs else None, bounds=lp.bounds, method=pc.SOLVER)
    assert res.status == 0, res.message
    x = res.x
    out: dict[int, dict] = {}
    for t in range(1, play_.cycles + 1):
        out[t] = {"cap": 0.0, "assembly": 0.0, "input_making": 0.0, "investment": 0.0, "stock": 0.0, "limit": 0.0,
                  "asked": 0.0, "consumer_units": 0.0}
    for (m, ty, t), v in play_.cap.items():
        if t in out:
            out[t]["cap"] += v
            out[t]["investment"] += play_.invest_work.get((m, ty, t), 0)
    for (m, t), lim in play_.limit.items():
        if t in out:
            out[t]["limit"] += lim
    for j, lab in labels.items():
        v = float(x[j])
        if v <= 1e-9:
            continue
        if lab[0] == "consumer":
            _, m, prod, t = lab
            out[t]["consumer_units"] += v
            out[t]["assembly"] += v * sum(world.sheets[prod].need.values())
        elif lab[0] == "input":
            _, sup, buyer, i, t = lab
            out[t]["asked"] += v
            BOUGHT[(buyer, i, t)] = BOUGHT.get((buyer, i, t), 0.0) + v
            out[t]["input_making"] += v * sum(world.sheets[i].need.values())
        elif lab[0] == "stock":
            out[lab[3]]["stock"] += v
    return float(-res.fun), out


def main() -> int:
    world_id, path = sys.argv[1], Path(sys.argv[2])
    combo = sys.argv[3] if len(sys.argv) > 3 else "forecast|mean|5|0.9"
    rows = gr._read_sorted(OUT / "grid" / "rows.jsonl")
    j0 = job_for(world_id, combo)
    ref = gr.r_member(rows, world_id, j0["episode"])
    t0 = time.perf_counter()
    obs_r, row_r = play(job_for(world_id, ref["arm"]), "ref")
    assert row_r["units"] == ref["units"], (row_r, ref["units"])
    obs_t, row_t = play(j0, "teacher", combo)
    grid_t = next(r for r in rows if r["job_id"] == j0["job_id"])
    assert row_t["units"] == grid_t["units"], (row_t, grid_t["units"])
    play_r = obs_r.play()
    cbuy, cb = labelled_cbuy(obs_r.world, play_r)
    doc = {"world": world_id, "episode": j0["episode"], "R_member": ref["arm"], "R_units": row_r["units"],
           "teacher": combo, "teacher_units": row_t["units"], "C_buy": cbuy,
           "seconds": round(time.perf_counter() - t0, 1),
           "R": per_cycle_play(obs_r), "T": per_cycle_play(obs_t), "C_buy_cycles": cb}
    path.write_text(json.dumps(doc))
    tot = {k: {f: round(sum(c.get(f, 0) for c in doc[k].values()), 1) for f in
               ("consumer_units", "cap", "assembly", "input_making", "investment", "stock", "limit", "asked")}
           for k in ("R", "T", "C_buy_cycles")}
    print(json.dumps({k: doc[k] for k in ("world", "R_member", "R_units", "teacher_units", "C_buy", "seconds")}))
    print(json.dumps(tot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
