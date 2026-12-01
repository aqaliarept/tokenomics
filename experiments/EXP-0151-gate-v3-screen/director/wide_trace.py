import sys, time, collections
from tokenomics.eval import joint_stack
from tokenomics.eval.gate_cli import run_job, build_jobs, _worker_init
from tokenomics.eval.registry import load_registry
from tokenomics.eval.roster import Roster, RosterMember, contract_for, is_stochastic
world, H = sys.argv[1], int(sys.argv[2]); pairs = sys.argv[3:]
reg=load_registry('../experiments/EXP-0150-gate-v3-widening/artifacts/worlds_v3_draft.json')
e=reg.entry(world)
cap={}
orig=joint_stack.joint_stack_env
def wrapped(cfg,h,*a,**k):
    env=orig(cfg,h,*a,**k); cap['env']=env; return env
joint_stack.joint_stack_env=wrapped
def level(pid): return str(pid).split('_')[0]
KEYS=('units','ordered_units','fulfilled_units','fill','r_start','r_end','min_capacity_ratio','min_spare_fraction','investment_rejection_rate','consumer_rejection_rate','holding_units_per_cycle','orders_placed','orders_full','orders_partial','dead','cycles')
for pair in pairs:
    prod,order=pair.split('/')
    roster=Roster(name='probe',replicates=5,members=(RosterMember(prod,order,contract_for(prod,order),is_stochastic(prod,order)),))
    job=next(j for j in build_jobs([e],roster,None) if j['episode']==e.episode_seeds[0] and j['replicate']==0)
    _worker_init(H,None,None)
    t=time.time(); row=run_job(job); dt=time.time()-t
    d=row if isinstance(row,dict) else row.__dict__
    print('==',pair,f'{dt:.0f}s')
    if 'error_type' in d: print(d['message'][-800:]); continue
    print('  row', {k:(round(v,3) if isinstance(v,float) else v) for k,v in d.items() if k in KEYS})
    env=cap['env']; st=env.episode_stats; S=env.system
    print('  stats', {k:(round(v,3) if isinstance(v,float) else v) for k,v in st.items() if k in ('investment_completed','replenishment_completed','investment_rejected','replenishment_rejected','holding_units_per_cycle','consumer_partial_units')})
    agg=collections.defaultdict(collections.Counter)
    producers=S.producing_agents.values()
    for p in producers:
        a=agg[level(p.id)]
        a['n']+=1; a['cap']+=sum(p.capacities.values()); a['max']+=sum(p.max_capacities.values())
        a['stock']+=sum(p.inventory.values()); a['limit']+=p.inventory_limit; a['inbound']+=sum(p.outstanding_inbound.values())
    for L in sorted(agg): print('   ',L,dict(agg[L]))
