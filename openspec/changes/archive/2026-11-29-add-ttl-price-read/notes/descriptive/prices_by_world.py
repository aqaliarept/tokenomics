import json, sys, math, collections, statistics as st
rows=[json.loads(l) for l in open('episode_rows.jsonl')]
print('rows',len(rows))
W=collections.defaultdict(list)   # (size,arm,ttl,world)->units list
R={}
for r in rows:
    k=(str(r['size']),r['arm'],int(r['order_ttl']),r['world'])
    W[k].append(r)
def wv(size,arm,ttl,f=lambda r:float(r['units'])):
    return {w:st.mean(f(r) for r in rs) for (s,a,t,w),rs in W.items() if s==size and a==arm and t==ttl}
def stats(d):
    v=list(d.values()); n=len(v); m=st.mean(v); se=st.stdev(v)/math.sqrt(n)
    return m,3*se,n
for size in ('12','42'):
    print('=== size',size)
    base={a:wv(size,a,2) for a in ('f40_v15','k5_rf5')}
    for a in base: print(a,'TTL2 mean units',round(st.mean(base[a].values()),1),'worlds',len(base[a]))
    for a in ('f40_v15','k5_rf5'):
        for T in (3,4):
            cur=wv(size,a,T)
            d={w:cur[w]-base[a][w] for w in cur}
            m,fl,n=stats(d)
            v=sorted(d.values())
            pos=sum(1 for x in v if x>0)
            rel=m/st.mean(base[a].values())
            # per-world relative
            relw=sorted((cur[w]-base[a][w])/base[a][w] for w in cur if base[a][w]>0)
            # concentration: share of total gain from top 3 worlds
            top3=sum(sorted(v,reverse=True)[:3]); tot=sum(v)
            print(f'  {a} p({T}) {m:+.1f} floor {fl:.1f} rel {rel*100:+.2f}% | worlds>0 {pos}/{n} | median {st.median(v):+.1f} | median rel {st.median(relw)*100:+.2f}% | min {v[0]:+.0f} max {v[-1]:+.0f} | top3 share of sum {top3/tot*100:.0f}%')
    for T in (2,3,4):
        a=wv(size,'f40_v15',T); b=wv(size,'k5_rf5',T)
        d={w:a[w]-b[w] for w in a}; m,fl,n=stats(d)
        print(f'  edge g({T}) {m:+.1f} floor {fl:.1f} worlds>0 {sum(1 for x in d.values() if x>0)}/{n} rel {m/st.mean(b.values())*100:+.1f}%')
    # difference in price between stacks (paired): bar gain - learned gain
    for T in (3,4):
        dl={w:wv(size,'f40_v15',T)[w]-base['f40_v15'][w] for w in base['f40_v15']}
        db={w:wv(size,'k5_rf5',T)[w]-base['k5_rf5'][w] for w in base['k5_rf5']}
        d={w:db[w]-dl[w] for w in dl}; m,fl,n=stats(d)
        print(f'  bar gain - learned gain at TTL {T}: {m:+.1f} floor {fl:.1f}')
    # TTL3->4 step
    for a in ('f40_v15','k5_rf5'):
        d={w:wv(size,a,4)[w]-wv(size,a,3)[w] for w in base[a]}; m,fl,n=stats(d)
        print(f'  {a} step TTL3->4: {m:+.1f} floor {fl:.1f}')
