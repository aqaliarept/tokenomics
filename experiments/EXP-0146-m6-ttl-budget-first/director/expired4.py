import duckdb, json, sys, collections, statistics
D = "/srv/research/event-data/EXP-0146-m6-ttl-budget-first"
con = duckdb.connect(); con.execute("SET threads=1"); con.execute("SET memory_limit='400MB'")
for t in ("episodes", "bid_outcome", "bid_routed", "order_placed"):
    con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{D}/{t}/*.parquet')")
arm, ttl = sys.argv[1], int(sys.argv[2])
eps = [e for e, k in con.execute(f"SELECT episode_id, job_key FROM episodes WHERE world LIKE 'ws-m6-ttl-v1-12-%' AND arm='{arm}' AND order_ttl={ttl} ORDER BY job_key").fetchall() if json.loads(k)[2] == "0"]
bucket = lambda q: min(q, 12) // 3
rows = []; orders = []
for e in eps:
    rows += con.execute(f"""SELECT o.outcome, r.quantity, r.price, r.tokens FROM bid_outcome o JOIN bid_routed r USING (episode_id, bid_key)
                            WHERE o.episode_id={e} AND o.order_kind='consumer' AND o.outcome IN ('completed','failed')""").fetchall()
    base = con.execute(f"SELECT min(tokens) FROM order_placed WHERE episode_id={e} AND kind='consumer'").fetchone()[0]
    orders += [(q, t, base) for q, t in con.execute(f"SELECT quantity, tokens FROM order_placed WHERE episode_id={e} AND kind='consumer'").fetchall()]
print(arm, "TTL", ttl, len(eps), "episodes; accepted consumer bids", len(rows))
names = ["1-2", "3-5", "6-8", "9-11", "12+"]
for b in range(5):
    rb = [r for r in rows if bucket(r[1]) == b]
    med = statistics.median(r[2] for r in rb)
    lo = [r for r in rb if r[2] < med]; hi = [r for r in rb if r[2] >= med]
    sh = lambda rs: sum(r[1] for r in rs if r[0] == "failed") / max(1, sum(r[1] for r in rs))
    mp = lambda rs: sum(r[2] for r in rs) / max(1, len(rs))
    print(f"  size {names[b]}: units {sum(r[1] for r in rb)/len(eps):.0f}/episode; cheaper half: price {mp(lo):.1f}, expired {sh(lo):.3f}; dearer half: price {mp(hi):.1f}, expired {sh(hi):.3f}")
ref = [o for o in orders if o[1] > o[2]]
print(f"  consumer orders carrying a refund (tokens above the plain share): {len(ref)/len(orders):.3f} of orders; their mean tokens / share {sum(o[1]/o[2] for o in ref)/max(1,len(ref)):.2f}")
