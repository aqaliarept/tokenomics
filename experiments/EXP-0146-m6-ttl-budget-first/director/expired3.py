import duckdb, json, sys, collections
D = "/srv/research/event-data/EXP-0146-m6-ttl-budget-first"
con = duckdb.connect(); con.execute("SET threads=1"); con.execute("SET memory_limit='400MB'")
for t in ("episodes", "producer_state", "producer_stock", "order_placed", "bid_routed", "bid_outcome"):
    con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{D}/{t}/*.parquet')")
arm, ttl = sys.argv[1], int(sys.argv[2])
eps = [e for e, k in con.execute(f"SELECT episode_id, job_key FROM episodes WHERE world LIKE 'ws-m6-ttl-v1-12-%' AND arm='{arm}' AND order_ttl={ttl} ORDER BY job_key").fetchall() if json.loads(k)[2] == "0"]
lvl = lambda p: int(p[1:].split("_")[0])
fill = collections.defaultdict(list); full = collections.Counter(); n_pc = collections.Counter()
inb = collections.defaultdict(list); cover = collections.defaultdict(list); wrong = collections.defaultdict(list)
for e in eps:
    lim = {}; outb = {}
    for c, p, l, ob in con.execute(f"SELECT cycle, producer, inventory_limit, outstanding_inbound FROM producer_state WHERE episode_id={e}").fetchall():
        lim[(c, p)] = l; outb[(c, p)] = sum(v for _, v in json.loads(ob)) if ob else 0
    st = collections.defaultdict(dict)
    for c, p, x, q in con.execute(f"SELECT cycle, producer, product, quantity FROM producer_stock WHERE episode_id={e}").fetchall():
        st[(c, p)][x] = q
    # input need of the bids routed to a producer in the next cycle, by input product
    need = collections.defaultdict(collections.Counter)
    for c, p, inp in con.execute(f"SELECT cycle, producer, inputs FROM bid_routed WHERE episode_id={e}").fetchall():
        for i, n in json.loads(inp):
            need[(c, p)][i] += n
    for (c, p), l in lim.items():
        lv = lvl(p)
        if lv == 0 or not l:
            continue
        s = sum(st.get((c, p), {}).values())
        n_pc[lv] += 1
        fill[lv].append(s / l)
        if s + outb[(c, p)] >= l:
            full[lv] += 1
        inb[lv].append(outb[(c, p)] / l)
        nx = need.get((c + 1, p))
        if nx:
            tot = sum(nx.values()); have = st.get((c, p), {})
            cover[lv].append(sum(min(have.get(i, 0), n) for i, n in nx.items()) / tot)
            wrong[lv].append((s - sum(min(have.get(i, 0), n) for i, n in nx.items())) / l)
mean = lambda v: sum(v) / len(v)
print(arm, "TTL", ttl, len(eps), "episodes")
for lv in (1, 2):
    print(f"  level {lv}: stock / inventory limit mean {mean(fill[lv]):.2f}; producer-cycles where stock + inbound >= limit {full[lv]/n_pc[lv]:.2f};",
          f"end-of-cycle stock covers {mean(cover[lv]):.2f} of the next cycle's routed input need; stock not matching that need / limit {mean(wrong[lv]):.2f}")
