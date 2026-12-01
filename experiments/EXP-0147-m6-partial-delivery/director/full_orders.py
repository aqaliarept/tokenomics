"""Director: orders delivered in full / in part / not at all, by order size (EXP-0147's event record)."""
import duckdb, json, collections, sys
D = "/srv/research/event-data/EXP-0147-m6-partial-delivery"
con = duckdb.connect(); con.execute("SET threads=1"); con.execute("SET memory_limit='400MB'")
for t in ("episodes", "order_resolved"):
    con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{D}/{t}/*.parquet')")
size = sys.argv[1]
eps = con.execute(f"SELECT episode_id, job_key, arm FROM episodes WHERE world LIKE 'ws-m6-ttl-v1-{size}-%' ORDER BY job_key").fetchall()
if len(sys.argv) > 2:
    print(eps[0][1], eps[-1][1]); sys.exit()
bucket = lambda q: min(q, 12) // 3
names = ["1-2", "3-5", "6-8", "9-11", "12+"]
agg = collections.defaultdict(lambda: collections.Counter()); n_ep = collections.Counter()
for e, key, arm in eps:
    k = json.loads(key)
    if k[2] != "0" or not arm.startswith("k5_rf5"):
        continue
    cell = tuple(x for x in k[3:] if x not in ("k5_rf5", "2", "spend_cutoff"))
    n_ep[cell] += 1
    for out, q, cq in con.execute(f"SELECT outcome, quantity, completed_qty FROM order_resolved WHERE episode_id={e} AND kind='consumer'").fetchall():
        b = bucket(q); a = agg[cell]
        state = "full" if cq == q else "part" if cq > 0 else "none"
        a[(b, "orders")] += 1; a[(b, state)] += 1; a[(b, "units")] += q; a[(b, "delivered")] += cq
        if state == "part":
            a[(b, "part_frac")] += cq / q
for cell in sorted(agg):
    a = agg[cell]; n = n_ep[cell]
    tot = {s: sum(a[(b, s)] for b in range(5)) for s in ("orders", "full", "part", "none", "units", "delivered")}
    print(f"{size} {cell}: {n} episodes; per episode orders {tot['orders']/n:.0f}, full {tot['full']/tot['orders']:.3f}, part {tot['part']/tot['orders']:.3f}, none {tot['none']/tot['orders']:.3f}; units delivered {tot['delivered']/tot['units']:.3f}")
    for b in range(5):
        o = a[(b, "orders")]
        if not o: continue
        pf = a[(b, "part_frac")] / a[(b, "part")] if a[(b, "part")] else 0
        print(f"    size {names[b]:>5}: orders {o/n:5.0f}  full {a[(b,'full')]/o:.3f}  part {a[(b,'part')]/o:.3f} (mean share delivered {pf:.2f})  none {a[(b,'none')]/o:.3f}  units delivered {a[(b,'delivered')]/a[(b,'units')]:.3f}")
