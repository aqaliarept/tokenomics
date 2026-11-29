import json, collections, statistics as st, math
rows=[json.loads(l) for l in open('episode_rows.jsonl')]
B=[r for r in rows if r.get('slack_bounds') in (True,'true')]
print('rows',len(rows),'with bounds',len(B))
F=lambda r,k: float(r[k])
cls=['A','B','C','D','E']
G=collections.defaultdict(list)
for r in B: G[(str(r['size']),r['arm'])].append(r)
def world_tab(rs):
    W=collections.defaultdict(list)
    for r in rs: W[r['world']].append(r)
    out={}
    for w,v in W.items():
        lost=sum(F(r,'slack_lost') for r in v); d=sum(F(r,'units') for r in v)
        c={k:sum(F(r,'slack_class_'+k) for r in v) for k in cls}
        fb=sum(F(r,'slack_F_B') for r in v); fa=sum(F(r,'slack_F_A') for r in v); fc=sum(F(r,'slack_F_C') for r in v)
        out[w]=dict(lost=lost,deliv=d,n=len(v),fa=fa,fb=fb,fc=fc,**c)
    return out
for key in sorted(G):
    rs=G[key]; T=world_tab(rs)
    lost=sum(t['lost'] for t in T.values()); deliv=sum(t['deliv'] for t in T.values())
    sh={k:sum(t[k] for t in T.values())/lost for k in cls}
    print('==',key,'episodes',len(rs),'worlds',len(T),'lost/ep',round(lost/len(rs),1),'deliv/ep',round(deliv/len(rs),1))
    print('  pooled shares',{k:round(v,3) for k,v in sh.items()},'coord',round(sh['A']+sh['B']+sh['C'],3))
    print('  prize pooled F_A,F_B,F_C / delivered',[round(sum(t[x] for t in T.values())/deliv,3) for x in ('fa','fb','fc')])
    # per-world
    pw=sorted(((t['fb']-t['fa'])/t['deliv'] if t['deliv'] else 0) for t in T.values())
    pwb=sorted((t['fb']/t['deliv'] if t['deliv'] else 0) for t in T.values())
    cs=sorted(((t['A']+t['B']+t['C'])/t['lost'] if t['lost'] else float('nan')) for t in T.values())
    q=lambda a,p: a[min(len(a)-1,int(p*len(a)))]
    print('  per-world (F_B-F_A)/delivered: q25 %.3f median %.3f q75 %.3f max %.3f | F_B/deliv median %.3f'%(q(pw,.25),q(pw,.5),q(pw,.75),pw[-1],q(pwb,.5)))
    print('  per-world coordination share: q10 %.2f q25 %.2f median %.2f | worlds>=0.6: %d/%d'%(q(cs,.1),q(cs,.25),q(cs,.5),sum(1 for x in cs if x>=0.6),len(cs)))
    # equal-weight mean of per-world class shares
    eq={k:st.mean(t[k]/t['lost'] for t in T.values() if t['lost']>0) for k in cls}
    print('  equal-world-weight shares',{k:round(v,3) for k,v in eq.items()})
    # top loss worlds
    top=sorted(T.items(), key=lambda kv:-kv[1]['lost'])[:3]
    for w,t in top:
        print('   heavy',w,'loss share %.2f'%(t['lost']/lost),'coord %.2f'%((t['A']+t['B']+t['C'])/t['lost']),'E %.2f'%(t['E']/t['lost']),'fill %.2f'%(t['deliv']/(t['deliv']+t['lost'])))
    # drop top-3
    rest=[t for w,t in T.items() if w not in dict(top)]
    l2=sum(t['lost'] for t in rest)
    print('  without the 3 heaviest: coord %.3f B %.3f E %.3f'%(sum(t['A']+t['B']+t['C'] for t in rest)/l2, sum(t['B'] for t in rest)/l2, sum(t['E'] for t in rest)/l2))
    # capacity shares
    cap=collections.Counter()
    for r in rs:
        c=json.loads(r['slack_capacity']) if isinstance(r['slack_capacity'],str) else r['slack_capacity']
        a=c['capacity']['all']['all']
        for k,v in a.items(): cap[k]+=v
    mx=cap['max']
    print('  capacity/max:',{k:round(v/mx,3) for k,v in cap.items() if k!='max'})
r=B[0]; c=json.loads(r['slack_capacity']) if isinstance(r['slack_capacity'],str) else r['slack_capacity']
print('capacity keys',list(c.keys()), list(c['capacity'].keys()), list(c['capacity']['all'].keys()))
