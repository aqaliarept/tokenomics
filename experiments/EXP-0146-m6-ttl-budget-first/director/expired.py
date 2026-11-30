"""Director's diagnosis (EXP-0146, D5 branch): where the input supply breaks for expired consumer bids.
Per episode, from the event record only. Approximate attribution, see RESULT.md addendum."""
import duckdb, json, sys, collections, time
D = "/srv/research/event-data/EXP-0146-m6-ttl-budget-first"
con = duckdb.connect(); con.execute("SET threads=1"); con.execute("SET memory_limit='400MB'")
for t in ("episodes", "bid_outcome", "bid_routed", "order_placed", "order_resolved", "producer_stock"):
    con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{D}/{t}/*.parquet')")
size, arm, ttl, limit = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
eps = con.execute(f"""SELECT episode_id, job_key FROM episodes WHERE world LIKE 'ws-m6-ttl-v1-{size}-%'
                      AND arm='{arm}' AND order_ttl={ttl} ORDER BY job_key""").fetchall()
eps = [e for e, k in eps if json.loads(k)[2] == "0"][:limit]
level = lambda p: int(p[1:].split("_")[0])
tot = collections.Counter(); orders_tab = collections.Counter(); deep = collections.Counter(); misc = collections.Counter()
t0 = time.time()
for e in eps:
    q = lambda s: con.execute(s.replace("{e}", str(e))).fetchall()
    placed = {o: (c, own, prod, qty) for c, o, own, prod, qty in q(
        "SELECT cycle, order_id, owner, product, quantity FROM order_placed WHERE episode_id={e} AND kind='replenishment'")}
    resolved = {o: (c, out, cq) for c, o, out, cq in q(
        "SELECT cycle, order_id, outcome, completed_qty FROM order_resolved WHERE episode_id={e} AND kind='replenishment'")}
    outs = collections.defaultdict(list)
    for c, s, key, prod, o, kind, out, reason, rc in q(
            "SELECT cycle, seq, bid_key, producer, order_id, order_kind, outcome, reason, routed_cycle FROM bid_outcome WHERE episode_id={e} ORDER BY cycle, seq"):
        outs[(kind, o)].append((c, key, prod, out, reason, rc))
    routed = {key: (prod, x, qty, json.loads(inp)) for key, prod, x, qty, inp in q(
        "SELECT bid_key, producer, product, quantity, inputs FROM bid_routed WHERE episode_id={e}")}
    stock = collections.defaultdict(dict)
    for c, p, x, qty in q("SELECT cycle, producer, product, quantity FROM producer_stock WHERE episode_id={e}"):
        stock[(p, x)][c] = qty
    by_owner = collections.defaultdict(list)
    for o, (c, own, prod, qty) in placed.items():
        by_owner[(own, prod)].append((c, o, qty))
    def fate(o):
        """(class, supplier bid key of the last failing bid, cycle)"""
        c0 = placed[o][0]
        r = resolved.get(o)
        bids = outs.get(("replenishment", o), [])
        if r and r[1] == "completed":
            return ("delivered", None, r[0])
        fails = [b for b in bids if b[3] in ("rejected", "failed")]
        if not bids:
            return ("unrouted", None, None)
        if not fails:
            return ("open_at_end", None, None)
        c, key, prod, out, reason, rc = fails[-1]
        return ("lost_" + (reason or "none"), key, c)
    # table of all input orders by buyer level
    for o, (c, own, prod, qty) in placed.items():
        f = fate(o)
        name = f[0] if f[0] != "delivered" else "delivered_lag%d" % min(f[2] - c, 3)
        orders_tab[(level(own), name)] += qty
    def window_fates(owner, prod, r, f, units, sink, depth):
        ords = [(c, o, qty) for c, o, qty in by_owner.get((owner, prod), []) if r - 1 <= c <= f - 1]
        if not ords:
            sink[(depth, "not_ordered")] += units; return
        total = sum(qty for _, _, qty in ords)
        for c, o, qty in ords:
            w = units * qty / total
            cls, key, cyc = fate(o)
            if cls == "delivered":
                name = "delivered_by_f-2" if cyc <= f - 2 else "delivered_at_f-1" if cyc == f - 1 else "delivered_late"
                sink[(depth, name)] += w
            else:
                sink[(depth, cls)] += w
                if cls == "lost_ttl" and depth == 1 and key in routed:
                    S, i2, q2, inp2 = routed[key]
                    rc = [b[5] for b in outs[("replenishment", o)] if b[1] == key][-1]
                    for j, n in inp2:
                        window_fates(S, j, rc, cyc, w, sink, 2)
                    if not inp2:
                        sink[(2, "no_input_needed")] += w
    # balance at the final level: input units the accepted consumer bids need, against input orders and deliveries
    for (kind, o), bids in outs.items():
        for c, key, F, out, reason, rc in bids:
            if kind == "consumer" and out in ("accepted", "completed", "failed"):
                need = sum(n for _, n in routed[key][3])
                tot["need_" + out] += need
            if kind == "consumer" and out == "rejected":
                tot["cons_rejected_units_" + (reason or "none")] += routed[key][2]
            if kind == "replenishment" and out in ("accepted", "completed", "failed") and level(F) == 1:
                tot["mid_" + out] += routed[key][2]
    for o, (c, own, prod, qty) in placed.items():
        if level(own) == 2:
            tot["final_ordered"] += qty
            r = resolved.get(o)
            tot["final_delivered"] += r[2] if r else 0
    last = max((c for d in stock.values() for c in d), default=0)
    tot["final_stock_end"] += sum(d.get(last, 0) for (p_, x_), d in stock.items() if level(p_) == 2)
    for (kind, o), bids in outs.items():
        if kind != "consumer":
            continue
        for c, key, F, out, reason, rc in bids:
            if not (out == "failed" and reason == "ttl"):
                continue
            _, x, qty, inp = routed[key]
            tot["expired_units"] += qty
            for i, n in inp:
                s_route = stock[(F, i)].get(rc - 1, 0)
                misc["stock_at_routing>=need" if s_route >= n else "stock_at_routing_part" if s_route > 0 else "stock_at_routing_zero"] += qty
                s_fail = stock[(F, i)].get(c - 1, 0)
                misc["stock_before_fail>=need" if s_fail >= n else "stock_before_fail<need"] += qty
                window_fates(F, i, rc, c, qty, deep, 1)
n = len(eps)
print(f"{size} {arm} TTL {ttl}: {n} episodes, {time.time()-t0:.0f}s; expired consumer units per episode {tot['expired_units']/n:.0f}")
print(" stock of the needed input at the final producer (share of expired units):", {k: round(v / tot["expired_units"], 3) for k, v in sorted(misc.items())})
print(' balance per episode:', {k: round(v / n) for k, v in sorted(tot.items())})
for depth, label in ((1, "final producer's input orders in the window"), (2, "after lost_ttl: the intermediate supplier's raw orders")):
    s = sum(v for (d, _), v in deep.items() if d == depth)
    print(f" {label} (share; {s/n:.0f} units per episode):", {k: round(v / s, 3) for (d, k), v in sorted(deep.items()) if d == depth})
for lv in (1, 2):
    s = sum(v for (l, _), v in orders_tab.items() if l == lv)
    print(f" all input orders of level-{lv} buyers ({s/n:.0f} units per episode):", {k: round(v / s, 3) for (l, k), v in sorted(orders_tab.items()) if l == lv})
