import sys, time, collections
import numpy as np
from tokenomics.eval import joint_stack, baselines
from tokenomics.eval.gate_cli import run_job, build_jobs, _worker_init
from tokenomics.eval.registry import load_registry
from tokenomics.eval.roster import Roster, RosterMember, contract_for
world, H = sys.argv[1], int(sys.argv[2]); arms = sys.argv[3:]
K5='entity_planner_buyahead_k5_rf5'
base=baselines.producing_policy(K5)
def forced(up, ex):
    def pol(env, agent):
        a=np.array(base(env, agent), dtype=np.float32, copy=True)
        hi=env.action_space(agent).high
        if up: a[-2]=hi[-2]
        if ex: a[-1]=hi[-1]
        return a
    return pol
baselines.EXTRA_PRODUCING.update(diag_k5_up=forced(True,False), diag_k5_exp=forced(False,True), diag_k5_up_exp=forced(True,True))
reg=load_registry('../experiments/EXP-0150-gate-v3-widening/artifacts/worlds_v3_draft.json'); e=reg.entry(world)
cap={}; orig=joint_stack.joint_stack_env
def wrapped(cfg,h,*a,**k):
    env=orig(cfg,h,*a,**k); cap['env']=env; return env
joint_stack.joint_stack_env=wrapped
con=contract_for(K5,'makeable_split')
for prod in arms:
    stoch = prod=='random'
    roster=Roster(name='probe',replicates=5,members=(RosterMember(prod,'makeable_split',con,stoch),))
    job=next(j for j in build_jobs([e],roster,None) if j['episode']==e.episode_seeds[0] and j['replicate']==0)
    _worker_init(H,None,None)
    t=time.time(); d=run_job(job); dt=time.time()-t
    if 'error_type' in d: print('==',prod,'ERROR',d['message'][-500:]); continue
    env=cap['env']; st=env.episode_stats; Sy=env.system
    agg=collections.defaultdict(collections.Counter)
    for p in Sy.producing_agents.values():
        a=agg[str(p.id).split('_')[0]]; a['max']+=sum(p.max_capacities.values()); a['cap']+=sum(p.capacities.values()); a['stock']+=sum(p.inventory.values()); a['limit']+=p.inventory_limit
    lv=' '.join(f"{L}: max {agg[L]['max']} cap {agg[L]['cap']} stock {agg[L]['stock']}/{agg[L]['limit']}" for L in sorted(agg))
    print(f"== {prod:32} {dt:3.0f}s units {float(d['units']):6.0f} fill {float(d['fulfilled_units'])/float(d['ordered_units']):.3f} full {int(d['orders_full'])/int(d['orders_placed']):.3f} r_end {float(d['r_end']):.2f} hold/cyc {float(d['holding_units_per_cycle']):6.0f} inv_done {st['investment_completed']} dead {d['dead']} | {lv}")
