import duckdb, json, sys, collections
D = "/srv/research/event-data/EXP-0146-m6-ttl-budget-first"
con = duckdb.connect(); con.execute("SET threads=1"); con.execute("SET memory_limit='400MB'")
for t in ("episodes", "bid_outcome", "bid_routed", "producer_state"):
    con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{D}/{t}/*.parquet')")
arm, ttl = sys.argv[1], int(sys.argv[2])
eps = [e for e, k in con.execute(f"SELECT episode_id, job_key FROM episodes WHERE world LIKE 'ws-m6-ttl-v1-12-%' AND arm='{arm}' AND order_ttl={ttl} ORDER BY job_key").fetchall() if json.loads(k)[2] == "0"]
agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])   # final outcome of a consumer bid -> n, units, sum price*units, sum qty
byq = collections.Counter(); util = collections.defaultdict(lambda: [0, 0.0, 0])
for e in eps:
    rows = con.execute(f"""SELECT o.outcome, coalesce(o.reason,''), r.quantity, r.price FROM bid_outcome o JOIN bid_routed r USING (episode_id, bid_key)
                           WHERE o.episode_id={e} AND o.order_kind='consumer' AND o.outcome IN ('completed','failed','rejected')""").fetchall()
    for out, reason, q, p in rows:
        k = out + ("_" + reason if reason else "")
        a = agg[k]; a[0] += 1; a[1] += q; a[2] += p * q; a[3] += q
        if out in ("completed", "failed"):
            byq[(min(q, 12) // 3, out)] += q
    for prod, caps, req in con.execute(f"SELECT producer, capacities, requested_capacity FROM producer_state WHERE episode_id={e}").fetchall():
        lv = int(prod[1:].split("_")[0]); cap = sum(v for _, v in json.loads(caps))
        u = util[lv]; u[0] += 1; u[1] += (req / cap if cap else 0); u[2] += 1 if req > cap else 0
n = len(eps)
print(arm, "TTL", ttl, n, "episodes")
for k, (c, units, pu, qs) in sorted(agg.items()):
    print(f"  consumer bids {k}: {c/n:.0f} bids, {units/n:.0f} units per episode, mean size {units/c:.1f}, unit-weighted price {pu/units:.1f}")
print("  expired share of accepted units by bid size (1-2, 3-5, 6-8, 9-11, 12+):",
      [round(byq[(b, 'failed')] / max(1, byq[(b, 'failed')] + byq[(b, 'completed')]), 3) for b in range(5)])
for lv in sorted(util):
    c, s, over = util[lv]
    print(f"  level {lv}: capacity requested / capacity {s/c:.2f}, producer-cycles with requested > capacity {over/c:.2f}")
