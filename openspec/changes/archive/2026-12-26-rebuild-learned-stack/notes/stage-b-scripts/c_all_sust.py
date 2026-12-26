"""Rebuild ruling 48 (stage B's worker): Ruling 42's local check (read-only): C_all on R's capped play plus one terminal row per producer, its working
capacity at the episode's end >= 0.95 x R's (R's from the observer's capacity at the same cycle), solved (i) with one
unit per investment kind and cycle and (ii) with that bound lifted; C_buy on the same play; R's completed investments
logged. On infeasibility, each producer's row is tried alone to name the ones that cannot hold.
Usage (from tokenomics/): python stageb_check.py WORLD"""
from __future__ import annotations

import inspect
import json
import sys

sys.path.insert(0, "/srv/research/tokenomics/openspec/changes/rebuild-learned-stack/notes/3.1-scripts")
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

import c_buy_trace as d
from tokenomics.domain.producing_agent import ProducingAgent
from tokenomics.eval import plan_ceiling as pc
from tokenomics.eval import rb_teacher_grid as gr
from tokenomics.train import rb_imitation as ri

LINE = 0.95
w = sys.argv[1]  # usage: stageb_check.py WORLD [--sust]
d.OUT = d.Path("../experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-3/teacher")
rows = gr._read_sorted(d.OUT / "grid" / "rows.jsonl")
j0 = d.job_for(w, "forecast|mean|5|0.9")
ref = gr.r_member(rows, w, j0["episode"])
LOG: list = []
ENV: dict = {}
oic, oenv = ProducingAgent.investment_completed, ri.make_env


def ic(self, request):  # type: ignore[no-untyped-def]
    LOG.append((str(self.id), request.type.name.lower(), int(ENV["env"].system.cycle_counter)))
    return oic(self, request)


def mk(*a, **k):  # type: ignore[no-untyped-def]
    ENV["env"] = oenv(*a, **k)
    return ENV["env"]


ProducingAgent.investment_completed, ri.make_env = ic, mk
obs, res = d.play(d.job_for(w, ref["arm"]), "ref")
ProducingAgent.investment_completed, ri.make_env = oic, oenv
world, play = obs.world, obs.play()
T = play.cycles
ordered = sum(o.quantity for o in pc._all_consumer_orders(world, play))
r_end = {m: sum(play.cap.get((m, ty, T), 0) for ty in s.caps0) for m, s in world.producers.items()}
r_max = {m: sum(v for v in s.max0.values()) for m, s in world.producers.items()}
sys_ = ENV["env"].system
r_max_end = sum(float(sum(p.max_capacities.values())) for p in sys_.producing_agents.values())

src, start = inspect.getsourcelines(pc.build)
lines = {start + k: s.strip() for k, s in enumerate(src)}
YLINE = next(n for n, s in lines.items() if s.startswith("y[(m, kind, t)] = lp.col("))
KLINE = next(n for n, s in lines.items() if s.startswith("kc = lp.col("))
MLINES = [n for n, s in lines.items() if s.startswith("mc = lp.col(")]


BOUND_SUST = "--sust" in sys.argv


def sust_max(m: str, ty: str) -> float:
    """Ruling 48: the restoration-sustainable max, the largest max with ceil(d x max) <= `restores` (d x max <=
    `restores`), never below the max at reset (a producer that starts above it keeps its max)."""
    s = world.producers[m]
    rs = s.invest.get("restoration")
    r = float(rs[1]) if rs is not None and rs[2] == ty else 0.0
    d = s.degradation
    return max(float(s.max0[ty]), 100.0 * r / d if d else float("inf"))


def solve(lift: bool, only: str | None = None, terminal: bool = True) -> dict:
    lab = {}
    orig = pc._Lp.col

    def col(self, cost=0.0, lo=0.0, hi=None):  # type: ignore[no-untyped-def]
        f = sys._getframe(1)
        if f.f_code is pc.build.__code__ and f.f_lineno == YLINE and lift:
            hi = None
        j = orig(self, cost, lo, hi)
        if f.f_code is pc.build.__code__:
            L = f.f_locals
            if f.f_lineno == YLINE: lab[j] = ("y", L["m"], L["kind"], L["t"])
            elif f.f_lineno == KLINE: lab[j] = ("K", L["m"], L["ty"], L["t"])
            elif f.f_lineno in MLINES: lab[j] = ("M", L["m"], L["ty"], L["t"])
        return j

    pc._Lp.col = col
    try:
        lp, cons = pc.build(world, play, pc.C_ALL)
    finally:
        pc._Lp.col = orig
    if BOUND_SUST:  # ruling 48: max capacity bounded by the sustainable max, every producer and cycle
        for j, k in lab.items():
            if k[0] == "M":
                lo, hi = lp.bounds[j]
                cap = sust_max(k[1], k[2])
                lp.bounds[j] = (lo, cap if hi is None else min(hi, cap))
    if terminal:
        for m in world.producers:
            if only is not None and m != only:
                continue
            ks = [j for j, k in lab.items() if k[0] == "K" and k[1] == m and k[3] == T]
            lp.row_ub([(j, -1.0) for j in ks], -LINE * r_end[m])
    n = len(lp.cost)
    mat = lambda t, r: coo_matrix((list(zip(*t))[2], (list(zip(*t))[0], list(zip(*t))[1])), shape=(r, n)).tocsr()
    s = linprog(np.asarray(lp.cost), A_ub=mat(lp.ub, len(lp.ub_rhs)), b_ub=np.asarray(lp.ub_rhs),
                A_eq=mat(lp.eq, len(lp.eq_rhs)), b_eq=np.asarray(lp.eq_rhs), bounds=lp.bounds, method=pc.SOLVER)
    if s.status != 0:
        return {"status": s.status, "message": str(s.message)[:120]}
    v = {k: float(s.x[j]) for j, k in lab.items()}
    yk = {}
    for (kk, m, kind, t), x in v.items():
        if kk == "y":
            yk[kind] = yk.get(kind, 0.0) + x
    m_end = sum(x for (kk, m, ty, t), x in v.items() if kk == "M" and t == T)
    k_end = sum(x for (kk, m, ty, t), x in v.items() if kk == "K" and t == T)
    return {"status": 0, "units": float(-s.fun), "share": float(-s.fun) / ordered,
            "invest": {k: round(x, 1) for k, x in yk.items()}, "max_end_over_R": m_end / r_max_end,
            "K_end": k_end}


out = {"bound": "sustainable max" if BOUND_SUST else None, "world": w, "R_member": ref["arm"], "R_capped_units": res["units"], "ordered": ordered, "T": T,
       "R_K_end": sum(r_end.values()), "R_max_end": r_max_end,
       "R_invest": {k: sum(1 for x in LOG if x[1] == k) for k in ("restoration", "upgrade", "inventory_expansion")},
       "C_buy": pc.solve(world, play, pc.C_BUY).value}
for name, lift in ((("i", False),) if BOUND_SUST else (("i", False), ("ii", True))):
    r = solve(lift)
    if r["status"] != 0:
        r["infeasible_alone"] = [m for m in world.producers if solve(lift, only=m)["status"] != 0]
        r["detail"] = {m: {"R_end": r_end[m], "max0": r_max[m], "degradation": world.producers[m].degradation,
                           "restores": world.producers[m].invest["restoration"][1]} for m in r["infeasible_alone"]}
    out[name] = r
print(json.dumps(out))
