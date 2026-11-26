"""One-shot local probe (7.22 proposal): who loses 'input arrived late' units under buy-ahead k4,
and why: the assembler's live headroom at the failing cycle, and the late input order's timing."""
import json, sys
from collections import defaultdict
from statistics import mean, median
from tokenomics.eval import supply_trace as st
from tokenomics.eval.teacher_audit import load_atlas
from tokenomics.eval.decoder_check import select_views, world_entry, decoder_arm, MWWK, job_draw_key, decoder_policies
from tokenomics.eval.roster import load_roster, DEFAULT_ROSTER, member_id
from tokenomics.eval.routing_audit import build_jobs, job_config
from tokenomics.eval.routing_diagnostics import set_draw_key
from tokenomics.eval.joint_stack import joint_stack_env
from tokenomics.eval.runner import run_episode

class Probe(st.SupplyObserver):
    def before(self, system):
        super().before(system)
        for pid, p in system.producing_agents.items():
            s = self.hist[self.cycle][pid]
            s["headroom"] = p.headroom(); s["limit"] = p.inventory_limit
            s["inbound"] = dict(p.outstanding_inbound)
    def _input_class(self, pid, at, start, need, snap, lost):
        cls = super()._input_class(pid, at, start, need, snap, lost)
        if cls in ("b2_late", None):
            missing = sorted((g for g, n in need.items() if snap["inv"].get(g, 0) < n), key=str)
            g = missing[0]
            live = [o for o in self.repl.get((pid, g), ()) if self.orders[o]["created"] <= at
                    and (self.orders[o]["resolved"] is None or self.orders[o]["resolved"] >= start)]
            o = max(live, key=lambda o: (self.orders[o]["created"], str(o)))
            self.late.append({"pid": pid, "at": at, "start": start, "lost": lost, "repl": o,
                              "need": need[g], "have": snap["inv"].get(g, 0),
                              "headroom": snap["headroom"], "limit": snap["limit"],
                              "inbound_g": snap["inbound"].get(g, 0),
                              "downstream": pid in {j for x, js in self.decl.items() for j in js if any(x in self.system.producing_agents[k].sheets[y].inputs for k in self.system.producing_agents for y in self.system.producing_agents[k].sheets)}})
        return cls

def run(world, ep_index=0):
    atlas = load_atlas('../experiments/EXP-0052-headroom-atlas-confirm/reclassified/atlas_v2.json')
    v = next(v for v in select_views(atlas, [world]))
    e = world_entry(v)
    arm = decoder_arm(MWWK, load_roster(DEFAULT_ROSTER))
    arm = {**arm, "producing": "entity_planner_buyahead_k4", "subject": member_id("entity_planner_buyahead_k4", arm["ordering"])}
    job = [j for j in build_jobs([e], [arm], 1, 100, None, {}) if j["replicate"] == 0][ep_index]
    env = joint_stack_env(job_config(job), 100); set_draw_key(env, job_draw_key(job))
    ob = Probe(); ob.late = []; ob.attach(env)
    prod, order, _ = decoder_policies(job)
    run_episode(env, prod, order, seed=job["episode"], action_seed=job["action_seed"])
    late = ob.late; tot = sum(x["lost"] for x in late)
    for x in late:
        r = ob.orders[x["repl"]]
        x["lead"] = (r["resolved"] - r["created"]) if r["resolved"] is not None else None
        x["after_fail"] = (r["resolved"] - x["at"]) if r["resolved"] is not None else None
        x["ordered_after_accept"] = r["created"] - x["start"]
    w = lambda f: sum(x["lost"] for x in late if f(x)) / tot
    by_pid = defaultdict(int)
    for x in late: by_pid[x["pid"]] += x["lost"]
    print(world, job["episode"], "late units", tot, "cells st_b2_late", ob.cells()["st_b2_late"])
    print("  share at headroom 0:", round(w(lambda x: x["headroom"] <= 0), 3),
          " headroom <= need:", round(w(lambda x: x["headroom"] < x["need"] - x["have"]), 3))
    print("  share whose late input order was placed AFTER the reservation was accepted:", round(w(lambda x: x["ordered_after_accept"] >= 0), 3))
    print("  share whose inbound already covered the need at failure:", round(w(lambda x: x["have"] + x["inbound_g"] >= x["need"]), 3))
    leads = [x["lead"] for x in late if x["lead"] is not None]
    print("  input-order lead time (cycles) median / mean:", median(leads), round(mean(leads), 2), " delivered how long after the failure, median:", median([x["after_fail"] for x in late if x["after_fail"] is not None]))
    print("  late units by producer (top 4):", sorted(by_pid.items(), key=lambda kv: -kv[1])[:4])

for w in sys.argv[1:]:
    run(w)
