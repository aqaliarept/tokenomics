import json, math, collections, statistics as st
rows=[json.loads(l) for l in open('episode_rows.jsonl')]
F=lambda r,k: float(r[k]) if r[k] not in ('',None,'None') else 0.0
G=collections.defaultdict(list)
for r in rows: G[(r['size'],r['arm'],int(r['order_ttl']))].append(r)
cls=['ttl','displaced','no_fit','declined','dropped','never_bid','outage','ttl_outage']
print('--- consumer loss classes, mean units per episode')
for size in ('12','42'):
    for arm in ('f40_v15','k5_rf5'):
        for T in (2,3,4):
            rs=G[(size,arm,T)]
            m=lambda k: st.mean(F(r,k) for r in rs)
            o=m('ordered_units'); f=m('fulfilled_units')
            parts={c:m('trace_lost_units_consumer_'+c) for c in cls}
            pl={c:m('trace_lost_units_producer_'+c) for c in ('ttl','displaced','no_fit')}
            print(f"{size} {arm:8s} T{T} ord {o:8.0f} ful {f:8.0f} fill {f/o:.3f} | lost: "+' '.join(f"{c} {v:.0f}" for c,v in parts.items() if v>0.5)+f" | sum {sum(parts.values()):.0f} (ord-ful {o-f:.0f}) | PROD-order lost: "+' '.join(f"{c} {v:.0f}" for c,v in pl.items())+f" | invrej {m('investment_rejection_rate'):.3f} r_end {m('r_end'):.3f} mincap {m('min_capacity_ratio'):.3f} hold {m('holding_units_per_cycle'):.0f} rundown {st.mean(1.0 if r['flag_rundown']=='true' else 0.0 for r in rs):.3f}")
# outlier worlds at 42
W=collections.defaultdict(list)
for r in rows: W[(r['size'],r['arm'],int(r['order_ttl']),r['world'])].append(r)
def wv(size,arm,T,k='units'): return {w:st.mean(F(r,k) for r in rs) for (s,a,t,w),rs in W.items() if (s,a,t)==(size,arm,T)}
sel=json.load(open('selection.json'))
print('selection keys', list(sel.keys())[:10] if isinstance(sel,dict) else type(sel))
for size in ('42','12'):
    print('--- worst / best worlds by learned p(4), size',size)
    b=wv(size,'f40_v15',2); c=wv(size,'f40_v15',4); bb=wv(size,'k5_rf5',2); bc=wv(size,'k5_rf5',4)
    d=sorted(((c[w]-b[w],w) for w in b))
    for x,w in d[:3]+d[-3:]:
        rs2=W[(size,'f40_v15',2,w)]; rs4=W[(size,'f40_v15',4,w)]
        print(f"  {w} learned {b[w]:.0f}->{c[w]:.0f} ({x:+.0f}) bar {bb[w]:.0f}->{bc[w]:.0f} ({bc[w]-bb[w]:+.0f}) regime {rs2[0]['regime']} r_end {st.mean(F(r,'r_end') for r in rs2):.2f}->{st.mean(F(r,'r_end') for r in rs4):.2f} per-ep units T4 {[round(F(r,'units')) for r in rs4]} T2 {[round(F(r,'units')) for r in rs2]}")
# trimmed / sign statistics
from math import comb
def signp(k,n): 
    return sum(comb(n,i) for i in range(max(k,n-k),n+1))*2/2**n if k!=n/2 else 1.0
for size in ('12','42'):
    for arm in ('f40_v15','k5_rf5'):
        for T in (3,4):
            b=wv(size,arm,2); c=wv(size,arm,T); d=[c[w]-b[w] for w in b]; k=sum(1 for x in d if x>0)
            print(f"sign {size} {arm} T{T}: {k}/{len(d)} two-sided p {min(1,signp(k,len(d))):.5f}")
# by regime
for size in ('12','42'):
    regs=collections.defaultdict(list)
    b=wv(size,'f40_v15',2); c3=wv(size,'f40_v15',3); c4=wv(size,'f40_v15',4)
    for w in b:
        reg=W[(size,'f40_v15',2,w)][0]['regime']; regs[reg].append((c3[w]-b[w],c4[w]-b[w],b[w]))
    for reg,v in regs.items():
        print(f"regime {size} {reg}: n {len(v)} p3 {st.mean(x[0] for x in v):+.1f} p4 {st.mean(x[1] for x in v):+.1f} base {st.mean(x[2] for x in v):.0f}")
