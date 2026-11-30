import json
from collections import Counter
s=json.load(open("sizes.json")); total=sum(s["estimate"]["cpu_seconds"].values())
t=json.load(open("artifacts/timing/timing.json"))["seconds"]
rows=[json.loads(l) for l in open("artifacts/run/rows.live.jsonl")]
est=meas=0; c=Counter()
for r in rows:
    size=str(r["size"]); arm=r["arm"]; ttl=str(r["order_ttl"])
    tt=t[size][arm].get(ttl) or {k:(t[size][arm]["2"][k]+t[size][arm]["4"][k])/2 for k in ("observed","plain")}
    twin=r.get("sc_reference")=="twin"
    est+=tt["observed"]+(tt["plain"] if twin else 0); meas+=float(r["sc_play_seconds"])+float(r.get("sc_twin_seconds") or 0); c[(size,arm)]+=1
print(len(rows), dict(c)); print("est done",round(est),"of",round(total),"meas",round(meas),"ratio",round(meas/est,3), "remaining est CPU-s", round(total-est))
