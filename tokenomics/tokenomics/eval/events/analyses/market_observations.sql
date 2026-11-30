-- The producing agent's market view from the store (add-producer-market-observations task 1.3, design.md D4.3, ADR-0067):
-- every value of `domain.market_view.ProducerMarketView` at every played cycle t, computed from the recorded flows only, so
-- a test can prove the view equals the record (`tests/test_event_market_parity.py`). Long form, one row per value:
--   (episode_id, cycle, producer, level, slot, product, supplier, field, value)
-- level 'producer' (slot, product, supplier NULL), 'declared' (product), 'slot' (slot, product), 'supplier' (slot,
-- product, supplier). Own-order signals are keyed by order slot (ruling 10): slot = role (`input`, `restoration`,
-- `upgrade`, `inventory_expansion`) with its product. Inside the query the buyer key is `producer|role`, so every
-- join on (buyer, product) keys by slot; market prices join through the product only; the output splits it back.
-- The view of cycle t holds statistics folded through cycle t - 1 and quantities taken at the start of cycle t: the
-- end-of-cycle snapshot of t - 1 plus the consumer orders placed for t. EMAs (alpha 0.3, from 0, every cycle) are run
-- cycle by cycle with the domain's expression `0.3 * x + (1.0 - 0.3) * prev` in DOUBLE, so they match bit for bit.
-- Reads order_placed, fund_grant, fund_budget, bid_routed, bid_outcome, order_resolved, order_state, producer_state,
-- producer_stock, episodes, world_config and the world views (views.sql).
WITH RECURSIVE
grid AS (SELECT episode_id, unnest(range(1, cycles + 1)) AS t FROM episodes),
cyc AS (SELECT episode_id, unnest(range(1, cycles + 1)) AS c FROM episodes),
cfg AS (
    SELECT e.episode_id, w.config,
           CAST(json_extract(w.config, '$.cycleEmission') AS BIGINT) // 2 AS fund,
           json_extract_string(w.config, '$.fundMechanism') AS mechanism,
           -- ADR-0069: under partial delivery a part is delivered when it completes and an order loses only the rest
           coalesce(json_extract_string(w.config, '$.partialDelivery') = 'by_part', false) AS by_part
    FROM episodes e JOIN world_config w USING (config_digest)
),
pcfg AS (
    SELECT c.episode_id, json_extract_string(p, '$.id') AS producer, p
    FROM cfg c, unnest(from_json(json_extract(c.config, '$.producerConfigs'), '["JSON"]')) AS u(p)
),
producers AS (SELECT DISTINCT episode_id, producer FROM pcfg),
declared AS (SELECT episode_id, producer, unnest(CAST(produces AS INTEGER[])) AS product FROM world_producers),
declarers AS (SELECT episode_id, product, count(*) AS n FROM declared GROUP BY ALL),
edges AS (SELECT episode_id, product, input_product AS input, qty FROM world_sheets WHERE kind = 'input'),
units AS (SELECT episode_id, product, sum(qty) AS n FROM world_sheets WHERE kind = 'capacity' GROUP BY ALL),
-- content(f, x): units of x one unit of f takes over simple recipe paths (a product already on the path is not expanded)
walk(episode_id, f, x, mult, path) AS (
    SELECT DISTINCT episode_id, product, product, CAST(1 AS BIGINT), [product] FROM world_sheets
    UNION ALL
    SELECT w.episode_id, w.f, e.input, w.mult * e.qty, list_append(w.path, e.input)
    FROM walk w JOIN edges e ON e.episode_id = w.episode_id AND e.product = w.x
    WHERE NOT list_contains(w.path, e.input)
),
content AS (SELECT episode_id, f, x, sum(mult) AS n FROM walk GROUP BY ALL),
-- each producer's order slots (ruling 10): ('input', g) per recipe input g of what it declares, one per investment kind
slots_raw AS (
    SELECT DISTINCT d.episode_id, d.producer, 'input' AS role, e.input AS product
    FROM declared d JOIN edges e ON e.episode_id = d.episode_id AND e.product = d.product
    UNION
    SELECT episode_id, producer, 'restoration', CAST(json_extract(p, '$.restoration.product') AS INTEGER) FROM pcfg
    UNION
    SELECT episode_id, producer, 'upgrade', CAST(json_extract(p, '$.upgrade.product') AS INTEGER) FROM pcfg
    UNION
    SELECT episode_id, producer, 'inventory_expansion', CAST(json_extract(p, '$.inventoryExpansion.product') AS INTEGER)
    FROM pcfg WHERE json_extract(p, '$.inventoryExpansion') IS NOT NULL
),
-- the slot key: `producer|role` stands in for the buyer, the product stays the product
bought AS (SELECT episode_id, producer || '|' || role AS producer, product FROM slots_raw),
-- the suppliers a buyer's ordering agent may route a product to: every declarer (ADR-0028), the buyer included
sup AS (
    SELECT b.episode_id, b.producer AS buyer, b.product, d.producer AS supplier
    FROM bought b JOIN declared d ON d.episode_id = b.episode_id AND d.product = b.product
),
-- the producer-funded orders and their bids
own AS (
    SELECT episode_id, order_id,
           owner || '|' || CASE kind WHEN 'replenishment' THEN 'input' ELSE detail END AS buyer,
           product, quantity, cycle AS placed
    FROM order_placed WHERE kind <> 'consumer'
),
funded AS (SELECT episode_id, order_id, granted FROM fund_grant WHERE granted > 0),
outc AS (
    SELECT o.episode_id, o.cycle, o.seq, o.outcome, o.reason, o.order_id, o.routed_cycle, r.producer AS supplier,
           r.product, r.quantity, r.tokens
    FROM bid_outcome o JOIN bid_routed r ON r.episode_id = o.episode_id AND r.bid_key = o.bid_key
),
own_outc AS (
    SELECT x.*, w.buyer, w.placed,
           CASE WHEN x.outcome IN ('rejected', 'failed') THEN
                CASE x.reason WHEN 'displaced' THEN 'price' WHEN 'no_fit' THEN 'capacity' WHEN 'dropped' THEN 'capacity'
                              WHEN 'ttl' THEN 'late' WHEN 'outage' THEN 'hidden' WHEN 'declined' THEN 'declined'
                    -- another rejection reason is an acceptance policy's own (ADR-0061): `declined`, as the domain;
                    -- a failure with an unknown reason stops the query, as `market_view.reason_group` raises
                    ELSE CASE WHEN x.outcome = 'rejected' THEN 'declined'
                              ELSE error('market_observations: a failed bid with unknown reason '
                                         || coalesce(x.reason, 'NULL')) END END END AS grp
    FROM outc x JOIN own w ON w.episode_id = x.episode_id AND w.order_id = x.order_id
),
last_grp AS (
    SELECT episode_id, order_id, arg_max(grp, cycle * 1000000 + seq) AS grp
    FROM own_outc WHERE grp IS NOT NULL GROUP BY ALL
),
-- per-cycle flows, economy level (follows the order) and supplier level (follows the bid)
eflow AS (
    SELECT episode_id, placed AS c, buyer, product, 'ordered' AS name, sum(quantity) AS x FROM own GROUP BY ALL
    UNION ALL
    SELECT w.episode_id, w.placed, w.buyer, w.product, 'funded', sum(w.quantity)
    FROM own w JOIN funded f USING (episode_id, order_id) GROUP BY ALL
    UNION ALL
    SELECT episode_id, cycle, buyer, product, 'accepted', sum(quantity) FROM own_outc WHERE outcome = 'accepted'
    GROUP BY ALL
    UNION ALL
    SELECT r.episode_id, r.cycle, w.buyer, w.product,
           CASE WHEN r.outcome = 'completed' THEN 'delivered' WHEN r.outcome = 'expired' THEN 'lost_unfunded'
                ELSE 'lost_' || coalesce(g.grp, 'unrouted') END,
           sum(CASE WHEN k.by_part THEN w.quantity - r.completed_qty ELSE w.quantity END)
    FROM order_resolved r JOIN own w USING (episode_id, order_id) JOIN cfg k USING (episode_id)
    LEFT JOIN last_grp g USING (episode_id, order_id)
    WHERE NOT (k.by_part AND r.outcome = 'completed')  -- under the rule a completed order came in with its parts
    GROUP BY ALL
    UNION ALL  -- ADR-0069: a completed part is delivered in the cycle it completes
    SELECT o.episode_id, o.cycle, o.buyer, o.product, 'delivered', sum(o.quantity)
    FROM own_outc o JOIN cfg k USING (episode_id) WHERE k.by_part AND o.outcome = 'completed' GROUP BY ALL
),
sflow AS (
    SELECT r.episode_id, r.cycle AS c, w.buyer, w.product, r.producer AS supplier, 'ordered' AS name,
           sum(r.quantity) AS x
    FROM bid_routed r JOIN own w USING (episode_id, order_id) GROUP BY ALL
    UNION ALL
    SELECT episode_id, cycle, buyer, product, supplier,
           CASE outcome WHEN 'accepted' THEN 'accepted' WHEN 'completed' THEN 'delivered' ELSE 'lost_' || grp END,
           sum(quantity)
    FROM own_outc GROUP BY ALL
),
eflows AS (SELECT * FROM (VALUES ('ordered'), ('funded'), ('accepted'), ('delivered'), ('lost_price'),
                                 ('lost_capacity'), ('lost_late'), ('lost_declined'), ('lost_unfunded'),
                                 ('lost_unrouted'), ('lost_hidden')) AS v(name)),
sflows AS (SELECT * FROM (VALUES ('ordered'), ('accepted'), ('delivered'), ('lost_price'), ('lost_capacity'),
                                 ('lost_late'), ('lost_declined'), ('lost_hidden')) AS v(name)),
ein AS (
    SELECT b.episode_id, b.producer AS buyer, b.product, n.name, k.c, CAST(coalesce(f.x, 0) AS DOUBLE) AS x
    FROM bought b CROSS JOIN eflows n JOIN cyc k ON k.episode_id = b.episode_id
    LEFT JOIN eflow f ON f.episode_id = b.episode_id AND f.c = k.c AND f.buyer = b.producer
         AND f.product = b.product AND f.name = n.name
),
sin AS (
    SELECT s.episode_id, s.buyer, s.product, s.supplier, n.name, k.c, CAST(coalesce(f.x, 0) AS DOUBLE) AS x
    FROM sup s CROSS JOIN sflows n JOIN cyc k ON k.episode_id = s.episode_id
    LEFT JOIN sflow f ON f.episode_id = s.episode_id AND f.c = k.c AND f.buyer = s.buyer AND f.product = s.product
         AND f.supplier = s.supplier AND f.name = n.name
),
eema(episode_id, buyer, product, name, c, v) AS (
    SELECT DISTINCT episode_id, buyer, product, name, 0, CAST(0 AS DOUBLE) FROM ein
    UNION ALL
    SELECT e.episode_id, e.buyer, e.product, e.name, e.c + 1,
           CAST(0.3 AS DOUBLE) * i.x + (CAST(1.0 AS DOUBLE) - CAST(0.3 AS DOUBLE)) * e.v
    FROM eema e JOIN ein i ON i.episode_id = e.episode_id AND i.buyer = e.buyer AND i.product = e.product
         AND i.name = e.name AND i.c = e.c + 1
),
sema(episode_id, buyer, product, supplier, name, c, v) AS (
    SELECT DISTINCT episode_id, buyer, product, supplier, name, 0, CAST(0 AS DOUBLE) FROM sin
    UNION ALL
    SELECT e.episode_id, e.buyer, e.product, e.supplier, e.name, e.c + 1,
           CAST(0.3 AS DOUBLE) * i.x + (CAST(1.0 AS DOUBLE) - CAST(0.3 AS DOUBLE)) * e.v
    FROM sema e JOIN sin i ON i.episode_id = e.episode_id AND i.buyer = e.buyer AND i.product = e.product
         AND i.supplier = e.supplier AND i.name = e.name AND i.c = e.c + 1
),
-- delivery delay: unit-weighted (delivery cycle - placement cycle); set by the first delivery, held between
edel AS (
    SELECT r.episode_id, r.cycle AS c, w.buyer, w.product, sum((r.cycle - w.placed) * w.quantity) AS s,
           sum(w.quantity) AS u
    FROM order_resolved r JOIN own w USING (episode_id, order_id) JOIN cfg k USING (episode_id)
    WHERE r.outcome = 'completed' AND NOT k.by_part GROUP BY ALL
    UNION ALL  -- ADR-0069: each part from the order's placement, in the cycle it completes
    SELECT o.episode_id, o.cycle, o.buyer, o.product, sum((o.cycle - o.placed) * o.quantity), sum(o.quantity)
    FROM own_outc o JOIN cfg k USING (episode_id) WHERE k.by_part AND o.outcome = 'completed' GROUP BY ALL
),
sdel AS (
    -- from routing: a supplier is not charged for the cycles an earlier supplier lost
    SELECT episode_id, cycle AS c, buyer, product, supplier, sum((cycle - routed_cycle) * quantity) AS s,
           sum(quantity) AS u
    FROM own_outc WHERE outcome = 'completed' GROUP BY ALL
),
edin AS (
    SELECT b.episode_id, b.producer AS buyer, b.product, k.c, d.s, d.u
    FROM bought b JOIN cyc k ON k.episode_id = b.episode_id
    LEFT JOIN edel d ON d.episode_id = b.episode_id AND d.c = k.c AND d.buyer = b.producer AND d.product = b.product
),
sdin AS (
    SELECT s.episode_id, s.buyer, s.product, s.supplier, k.c, d.s, d.u
    FROM sup s JOIN cyc k ON k.episode_id = s.episode_id
    LEFT JOIN sdel d ON d.episode_id = s.episode_id AND d.c = k.c AND d.buyer = s.buyer AND d.product = s.product
         AND d.supplier = s.supplier
),
edelay(episode_id, buyer, product, c, v) AS (
    SELECT DISTINCT episode_id, buyer, product, 0, CAST(NULL AS DOUBLE) FROM edin
    UNION ALL
    SELECT e.episode_id, e.buyer, e.product, e.c + 1,
           CASE WHEN coalesce(i.u, 0) = 0 THEN e.v
                WHEN e.v IS NULL THEN CAST(i.s AS DOUBLE) / CAST(i.u AS DOUBLE)
                ELSE CAST(0.3 AS DOUBLE) * (CAST(i.s AS DOUBLE) / CAST(i.u AS DOUBLE))
                     + (CAST(1.0 AS DOUBLE) - CAST(0.3 AS DOUBLE)) * e.v END
    FROM edelay e JOIN edin i ON i.episode_id = e.episode_id AND i.buyer = e.buyer AND i.product = e.product
         AND i.c = e.c + 1
),
sdelay(episode_id, buyer, product, supplier, c, v) AS (
    SELECT DISTINCT episode_id, buyer, product, supplier, 0, CAST(NULL AS DOUBLE) FROM sdin
    UNION ALL
    SELECT e.episode_id, e.buyer, e.product, e.supplier, e.c + 1,
           CASE WHEN coalesce(i.u, 0) = 0 THEN e.v
                WHEN e.v IS NULL THEN CAST(i.s AS DOUBLE) / CAST(i.u AS DOUBLE)
                ELSE CAST(0.3 AS DOUBLE) * (CAST(i.s AS DOUBLE) / CAST(i.u AS DOUBLE))
                     + (CAST(1.0 AS DOUBLE) - CAST(0.3 AS DOUBLE)) * e.v END
    FROM sdelay e JOIN sdin i ON i.episode_id = e.episode_id AND i.buyer = e.buyer AND i.product = e.product
         AND i.supplier = e.supplier AND i.c = e.c + 1
),
-- receipts: tokens of the bids a producer accepted in a cycle (producer_state.funds) and their EMA
rin AS (
    SELECT p.episode_id, p.producer, k.c, CAST(coalesce(s.funds, 0) AS DOUBLE) AS x
    FROM producers p JOIN cyc k ON k.episode_id = p.episode_id
    LEFT JOIN producer_state s ON s.episode_id = p.episode_id AND s.cycle = k.c AND s.producer = p.producer
),
rema(episode_id, producer, c, v) AS (
    SELECT DISTINCT episode_id, producer, 0, CAST(0 AS DOUBLE) FROM rin
    UNION ALL
    SELECT e.episode_id, e.producer, e.c + 1,
           CAST(0.3 AS DOUBLE) * i.x + (CAST(1.0 AS DOUBLE) - CAST(0.3 AS DOUBLE)) * e.v
    FROM rema e JOIN rin i ON i.episode_id = e.episode_id AND i.producer = e.producer AND i.c = e.c + 1
),
-- prices (tokens per unit of product): every accepted bid sets its product's round; the buyer's own prices
mround AS (
    SELECT episode_id, cycle AS c, product, max(CAST(tokens AS DOUBLE) / quantity) AS hi,
           min(CAST(tokens AS DOUBLE) / quantity) AS lo
    FROM outc WHERE outcome = 'accepted' GROUP BY ALL
),
sround AS (
    SELECT episode_id, cycle AS c, product, supplier, max(CAST(tokens AS DOUBLE) / quantity) AS hi,
           min(CAST(tokens AS DOUBLE) / quantity) AS lo
    FROM outc WHERE outcome = 'accepted' GROUP BY ALL
),
-- ruling 12: the round's highest displaced price (any buyer); the lowest accepted price's average over the rounds
-- with an accepted bid (the first round sets it), run round by round with the domain's expression
dround AS (
    SELECT episode_id, cycle AS c, product, max(CAST(tokens AS DOUBLE) / quantity) AS hi
    FROM outc WHERE outcome = 'rejected' AND reason = 'displaced' GROUP BY ALL
),
sdround AS (
    SELECT episode_id, cycle AS c, product, supplier, max(CAST(tokens AS DOUBLE) / quantity) AS hi
    FROM outc WHERE outcome = 'rejected' AND reason = 'displaced' GROUP BY ALL
),
mlow_seq AS (
    SELECT episode_id, product, c, lo, row_number() OVER (PARTITION BY episode_id, product ORDER BY c) AS n FROM mround
),
mlow(episode_id, product, n, c, v) AS (
    SELECT episode_id, product, n, c, lo FROM mlow_seq WHERE n = 1
    UNION ALL
    SELECT m.episode_id, m.product, q.n, q.c, CAST(0.3 AS DOUBLE) * q.lo + (CAST(1.0 AS DOUBLE) - CAST(0.3 AS DOUBLE)) * m.v
    FROM mlow m JOIN mlow_seq q ON q.episode_id = m.episode_id AND q.product = m.product AND q.n = m.n + 1
),
slow_seq AS (
    SELECT episode_id, product, supplier, c, lo,
           row_number() OVER (PARTITION BY episode_id, product, supplier ORDER BY c) AS n
    FROM sround
),
slow(episode_id, product, supplier, n, c, v) AS (
    SELECT episode_id, product, supplier, n, c, lo FROM slow_seq WHERE n = 1
    UNION ALL
    SELECT m.episode_id, m.product, m.supplier, q.n, q.c, CAST(0.3 AS DOUBLE) * q.lo + (CAST(1.0 AS DOUBLE) - CAST(0.3 AS DOUBLE)) * m.v
    FROM slow m JOIN slow_seq q ON q.episode_id = m.episode_id AND q.product = m.product AND q.supplier = m.supplier
         AND q.n = m.n + 1
),
low_e AS (
    SELECT g.episode_id, g.t, m.product, arg_max(m.v, m.c) AS v, g.t - 1 - max(m.c) AS age
    FROM grid g JOIN mlow m ON m.episode_id = g.episode_id AND m.c < g.t GROUP BY g.episode_id, g.t, m.product
),
low_s AS (
    SELECT g.episode_id, g.t, m.product, m.supplier, arg_max(m.v, m.c) AS v, g.t - 1 - max(m.c) AS age
    FROM grid g JOIN slow m ON m.episode_id = g.episode_id AND m.c < g.t
    GROUP BY g.episode_id, g.t, m.product, m.supplier
),
disp_e AS (
    SELECT g.episode_id, g.t, d.product, arg_max(d.hi, d.c) AS v, g.t - 1 - max(d.c) AS age
    FROM grid g JOIN dround d ON d.episode_id = g.episode_id AND d.c < g.t GROUP BY g.episode_id, g.t, d.product
),
disp_s AS (
    SELECT g.episode_id, g.t, d.product, d.supplier, arg_max(d.hi, d.c) AS v, g.t - 1 - max(d.c) AS age
    FROM grid g JOIN sdround d ON d.episode_id = g.episode_id AND d.c < g.t
    GROUP BY g.episode_id, g.t, d.product, d.supplier
),
e_order_price AS (
    SELECT w.episode_id, w.placed AS c, w.buyer, w.product,
           CAST(sum(f.granted) AS DOUBLE) / CAST(sum(w.quantity) AS DOUBLE) AS v
    FROM own w JOIN funded f USING (episode_id, order_id) GROUP BY ALL
),
s_routed_price AS (
    SELECT r.episode_id, r.cycle AS c, w.buyer, w.product, r.producer AS supplier,
           CAST(sum(r.tokens) AS DOUBLE) / CAST(sum(r.quantity) AS DOUBLE) AS v
    FROM bid_routed r JOIN own w USING (episode_id, order_id) GROUP BY ALL
),
e_lost_price AS (
    SELECT episode_id, cycle AS c, buyer, product, max(CAST(tokens AS DOUBLE) / quantity) AS v
    FROM own_outc WHERE outcome = 'rejected' AND reason = 'displaced' GROUP BY ALL
),
s_lost_price AS (
    SELECT episode_id, cycle AS c, buyer, product, supplier, max(CAST(tokens AS DOUBLE) / quantity) AS v
    FROM own_outc WHERE outcome = 'rejected' AND reason = 'displaced' GROUP BY ALL
),
e_acc_price AS (
    SELECT episode_id, cycle AS c, buyer, product, min(CAST(tokens AS DOUBLE) / quantity) AS v
    FROM own_outc WHERE outcome = 'accepted' GROUP BY ALL
),
s_acc_price AS (
    SELECT episode_id, cycle AS c, buyer, product, supplier, min(CAST(tokens AS DOUBLE) / quantity) AS v
    FROM own_outc WHERE outcome = 'accepted' GROUP BY ALL
),
-- held values as of view cycle t: the last cycle c < t that set one; age = t - 1 - c
held_e AS (
    SELECT g.episode_id, g.t, b.producer AS buyer, b.product, k.kind,
           arg_max(k.v, k.c) AS v, g.t - 1 - max(k.c) AS age
    FROM grid g JOIN bought b ON b.episode_id = g.episode_id
    JOIN (SELECT 'own_order_price' AS kind, * FROM e_order_price
          UNION ALL SELECT 'own_lost_on_price', * FROM e_lost_price
          UNION ALL SELECT 'own_accepted_price', * FROM e_acc_price) k
      ON k.episode_id = g.episode_id AND k.buyer = b.producer AND k.product = b.product AND k.c < g.t
    GROUP BY g.episode_id, g.t, b.producer, b.product, k.kind
),
held_s AS (
    SELECT g.episode_id, g.t, s.buyer, s.product, s.supplier, k.kind,
           arg_max(k.v, k.c) AS v, g.t - 1 - max(k.c) AS age
    FROM grid g JOIN sup s ON s.episode_id = g.episode_id
    JOIN (SELECT 'own_routed_price' AS kind, * FROM s_routed_price
          UNION ALL SELECT 'own_lost_on_price', * FROM s_lost_price
          UNION ALL SELECT 'own_accepted_price', * FROM s_acc_price) k
      ON k.episode_id = g.episode_id AND k.buyer = s.buyer AND k.product = s.product AND k.supplier = s.supplier
         AND k.c < g.t
    GROUP BY g.episode_id, g.t, s.buyer, s.product, s.supplier, k.kind
),
range_e AS (
    SELECT g.episode_id, g.t, b.producer AS buyer, b.product, arg_max(m.hi, m.c) AS hi, arg_max(m.lo, m.c) AS lo,
           g.t - 1 - max(m.c) AS age
    FROM grid g JOIN bought b ON b.episode_id = g.episode_id
    JOIN mround m ON m.episode_id = g.episode_id AND m.product = b.product AND m.c < g.t
    GROUP BY g.episode_id, g.t, b.producer, b.product
),
range_s AS (
    SELECT g.episode_id, g.t, s.buyer, s.product, s.supplier, arg_max(m.hi, m.c) AS hi, arg_max(m.lo, m.c) AS lo,
           g.t - 1 - max(m.c) AS age
    FROM grid g JOIN sup s ON s.episode_id = g.episode_id
    JOIN sround m ON m.episode_id = g.episode_id AND m.product = s.product AND m.supplier = s.supplier AND m.c < g.t
    GROUP BY g.episode_id, g.t, s.buyer, s.product, s.supplier
),
-- entry price at t: the supplier's held cut-off (end of t - 1) x the product's capacity units over all types; its age
-- = cycles since the supplier last accepted any bid (the cut-off covers all its products)
last_accept AS (
    SELECT g.episode_id, g.t, o.supplier, max(o.cycle) AS c
    FROM grid g JOIN outc o ON o.episode_id = g.episode_id AND o.outcome = 'accepted' AND o.cycle < g.t
    GROUP BY g.episode_id, g.t, o.supplier
),
entry AS (
    SELECT g.episode_id, g.t, s.buyer, s.product, s.supplier,
           CAST(p.cut_off_price AS DOUBLE) * CAST(u.n AS DOUBLE) AS v,
           CASE WHEN p.cut_off_price IS NULL OR a.c IS NULL THEN 0 ELSE g.t - 1 - a.c END AS age
    FROM grid g JOIN sup s ON s.episode_id = g.episode_id
    JOIN units u ON u.episode_id = s.episode_id AND u.product = s.product
    LEFT JOIN producer_state p ON p.episode_id = g.episode_id AND p.cycle = g.t - 1 AND p.producer = s.supplier
    LEFT JOIN last_accept a ON a.episode_id = g.episode_id AND a.t = g.t AND a.supplier = s.supplier
),
-- start of cycle t: open consumer quantity (orders carried from t - 1 + placed for t), every producer's stock and
-- inbound at the end of t - 1
open_qty AS (
    SELECT g.episode_id, g.t, o.product, sum(o.quantity - o.accepted_qty) AS q
    FROM grid g JOIN order_state o ON o.episode_id = g.episode_id AND o.cycle = g.t - 1 AND o.kind = 'consumer'
    GROUP BY ALL
    UNION ALL
    SELECT g.episode_id, g.t, o.product, sum(o.quantity)
    FROM grid g JOIN order_placed o ON o.episode_id = g.episode_id AND o.cycle = g.t AND o.kind = 'consumer'
    GROUP BY ALL
),
derived AS (
    SELECT q.episode_id, q.t, c.x AS product, sum(q.q * c.n) AS v
    FROM open_qty q JOIN content c ON c.episode_id = q.episode_id AND c.f = q.product GROUP BY ALL
),
held_units AS (
    SELECT g.episode_id, g.t, s.product, s.quantity AS q
    FROM grid g JOIN producer_stock s ON s.episode_id = g.episode_id AND s.cycle = g.t - 1
    UNION ALL
    SELECT g.episode_id, g.t, CAST(i[1] AS INTEGER), CAST(i[2] AS BIGINT)
    FROM grid g JOIN producer_state p ON p.episode_id = g.episode_id AND p.cycle = g.t - 1,
         unnest(from_json(p.outstanding_inbound, '[["BIGINT"]]')) AS u(i)
),
downstream AS (
    SELECT h.episode_id, h.t, c.x AS product, sum(h.q * c.n) AS v
    FROM held_units h JOIN content c ON c.episode_id = h.episode_id AND c.f = h.product GROUP BY ALL
),
budgets AS (
    SELECT g.episode_id, g.t, p.producer, c.fund, c.mechanism IS NOT NULL AS known,
           CASE WHEN c.mechanism IS NULL THEN 0 ELSE b.budget END AS budget
    FROM grid g JOIN producers p ON p.episode_id = g.episode_id JOIN cfg c ON c.episode_id = g.episode_id
    LEFT JOIN fund_budget b ON b.episode_id = g.episode_id AND b.cycle = g.t AND b.producer = p.producer
),
-- the long form
out_producer AS (
    SELECT b.episode_id, b.t AS cycle, b.producer, 'producer' AS level, CAST(NULL AS VARCHAR) AS slot,
           CAST(NULL AS INTEGER) AS product,
           CAST(NULL AS VARCHAR) AS supplier, f.field, f.value
    FROM budgets b
    LEFT JOIN rin r ON r.episode_id = b.episode_id AND r.producer = b.producer AND r.c = b.t - 1
    JOIN rema m ON m.episode_id = b.episode_id AND m.producer = b.producer AND m.c = b.t - 1,
    LATERAL (VALUES ('fund', CAST(b.fund AS DOUBLE)), ('budget', CAST(b.budget AS DOUBLE)),
                    ('budget_known', CAST(b.known AS DOUBLE)),
                    ('budget_share', CASE WHEN b.known AND b.fund > 0 THEN CAST(b.budget AS DOUBLE) / CAST(b.fund AS DOUBLE)
                                          ELSE 0.0 END),
                    ('receipts', coalesce(r.x, 0.0)), ('receipts_ema', m.v)) AS f(field, value)
),
out_declared AS (
    SELECT g.episode_id, g.t, d.producer, 'declared', CAST(NULL AS VARCHAR), d.product, CAST(NULL AS VARCHAR),
           f.field, f.value
    FROM grid g JOIN declared d ON d.episode_id = g.episode_id
    JOIN declarers n ON n.episode_id = d.episode_id AND n.product = d.product
    LEFT JOIN derived v ON v.episode_id = g.episode_id AND v.t = g.t AND v.product = d.product
    LEFT JOIN downstream w ON w.episode_id = g.episode_id AND w.t = g.t AND w.product = d.product,
    LATERAL (VALUES ('derived_demand', CAST(coalesce(v.v, 0) AS DOUBLE)), ('declarers', CAST(n.n AS DOUBLE)),
                    ('downstream_stock', CAST(coalesce(w.v, 0) AS DOUBLE))) AS f(field, value)
),
out_bought_ema AS (
    SELECT g.episode_id, g.t, split_part(e.buyer, '|', 1), 'slot', split_part(e.buyer, '|', 2), e.product,
           CAST(NULL AS VARCHAR),
           CASE WHEN e.name LIKE 'lost_%' THEN e.name ELSE 'ema_' || e.name END, e.v
    FROM grid g JOIN eema e ON e.episode_id = g.episode_id AND e.c = g.t - 1
),
out_bought AS (
    SELECT g.episode_id, g.t, split_part(b.producer, '|', 1), 'slot', split_part(b.producer, '|', 2), b.product,
           CAST(NULL AS VARCHAR), f.field, f.value
    FROM grid g JOIN bought b ON b.episode_id = g.episode_id
    LEFT JOIN declarers n ON n.episode_id = b.episode_id AND n.product = b.product
    LEFT JOIN range_e r ON r.episode_id = g.episode_id AND r.t = g.t AND r.buyer = b.producer AND r.product = b.product
    LEFT JOIN (SELECT episode_id, t, buyer, product, min(v) AS v, count(*) - count(v) AS unknown
               FROM entry GROUP BY ALL) x
           ON x.episode_id = g.episode_id AND x.t = g.t AND x.buyer = b.producer AND x.product = b.product
    LEFT JOIN low_e le ON le.episode_id = g.episode_id AND le.t = g.t AND le.product = b.product
    LEFT JOIN disp_e de ON de.episode_id = g.episode_id AND de.t = g.t AND de.product = b.product
    LEFT JOIN held_e o ON o.episode_id = g.episode_id AND o.t = g.t AND o.buyer = b.producer
         AND o.product = b.product AND o.kind = 'own_order_price'
    LEFT JOIN held_e l ON l.episode_id = g.episode_id AND l.t = g.t AND l.buyer = b.producer
         AND l.product = b.product AND l.kind = 'own_lost_on_price'
    LEFT JOIN held_e a ON a.episode_id = g.episode_id AND a.t = g.t AND a.buyer = b.producer
         AND a.product = b.product AND a.kind = 'own_accepted_price'
    LEFT JOIN edelay d ON d.episode_id = g.episode_id AND d.c = g.t - 1 AND d.buyer = b.producer
         AND d.product = b.product,
    LATERAL (VALUES ('suppliers', CAST(coalesce(n.n, 0) AS DOUBLE)),
                    ('price_high', coalesce(r.hi, 0.0)), ('price_low', coalesce(r.lo, 0.0)),
                    ('price_age', CAST(coalesce(r.age, 0) AS DOUBLE)), ('price_known', CAST(r.hi IS NOT NULL AS DOUBLE)),
                    ('accepted_low_avg_value', coalesce(le.v, 0.0)),
                    ('accepted_low_avg_age', CAST(coalesce(le.age, 0) AS DOUBLE)),
                    ('accepted_low_avg_known', CAST(le.v IS NOT NULL AS DOUBLE)),
                    ('displaced_price_value', coalesce(de.v, 0.0)),
                    ('displaced_price_age', CAST(coalesce(de.age, 0) AS DOUBLE)),
                    ('displaced_price_known', CAST(de.v IS NOT NULL AS DOUBLE)),
                    ('lowest_entry_price', coalesce(x.v, 0.0)), ('entry_known', CAST(x.v IS NOT NULL AS DOUBLE)),
                    ('entry_unknown', CAST(coalesce(x.unknown, 0) AS DOUBLE)),
                    ('own_order_price_value', coalesce(o.v, 0.0)), ('own_order_price_age', CAST(coalesce(o.age, 0) AS DOUBLE)),
                    ('own_order_price_known', CAST(o.v IS NOT NULL AS DOUBLE)),
                    ('own_lost_on_price_value', coalesce(l.v, 0.0)),
                    ('own_lost_on_price_age', CAST(coalesce(l.age, 0) AS DOUBLE)),
                    ('own_lost_on_price_known', CAST(l.v IS NOT NULL AS DOUBLE)),
                    ('own_accepted_price_value', coalesce(a.v, 0.0)),
                    ('own_accepted_price_age', CAST(coalesce(a.age, 0) AS DOUBLE)),
                    ('own_accepted_price_known', CAST(a.v IS NOT NULL AS DOUBLE)),
                    ('delay', coalesce(d.v, 0.0)), ('delivered_any', CAST(d.v IS NOT NULL AS DOUBLE))) AS f(field, value)
),
out_supplier_ema AS (
    SELECT g.episode_id, g.t, split_part(e.buyer, '|', 1), 'supplier', split_part(e.buyer, '|', 2), e.product,
           e.supplier,
           CASE WHEN e.name LIKE 'lost_%' THEN e.name ELSE 'ema_' || e.name END, e.v
    FROM grid g JOIN sema e ON e.episode_id = g.episode_id AND e.c = g.t - 1
),
out_supplier AS (
    SELECT g.episode_id, g.t, split_part(s.buyer, '|', 1), 'supplier', split_part(s.buyer, '|', 2), s.product,
           s.supplier, f.field, f.value
    FROM grid g JOIN sup s ON s.episode_id = g.episode_id
    LEFT JOIN range_s r ON r.episode_id = g.episode_id AND r.t = g.t AND r.buyer = s.buyer AND r.product = s.product
         AND r.supplier = s.supplier
    LEFT JOIN entry x ON x.episode_id = g.episode_id AND x.t = g.t AND x.buyer = s.buyer AND x.product = s.product
         AND x.supplier = s.supplier
    LEFT JOIN low_s le ON le.episode_id = g.episode_id AND le.t = g.t AND le.product = s.product
         AND le.supplier = s.supplier
    LEFT JOIN disp_s de ON de.episode_id = g.episode_id AND de.t = g.t AND de.product = s.product
         AND de.supplier = s.supplier
    LEFT JOIN held_s o ON o.episode_id = g.episode_id AND o.t = g.t AND o.buyer = s.buyer AND o.product = s.product
         AND o.supplier = s.supplier AND o.kind = 'own_routed_price'
    LEFT JOIN held_s l ON l.episode_id = g.episode_id AND l.t = g.t AND l.buyer = s.buyer AND l.product = s.product
         AND l.supplier = s.supplier AND l.kind = 'own_lost_on_price'
    LEFT JOIN held_s a ON a.episode_id = g.episode_id AND a.t = g.t AND a.buyer = s.buyer AND a.product = s.product
         AND a.supplier = s.supplier AND a.kind = 'own_accepted_price'
    LEFT JOIN sdelay d ON d.episode_id = g.episode_id AND d.c = g.t - 1 AND d.buyer = s.buyer
         AND d.product = s.product AND d.supplier = s.supplier,
    LATERAL (VALUES ('price_high', coalesce(r.hi, 0.0)), ('price_low', coalesce(r.lo, 0.0)),
                    ('price_age', CAST(coalesce(r.age, 0) AS DOUBLE)), ('price_known', CAST(r.hi IS NOT NULL AS DOUBLE)),
                    ('accepted_low_avg_value', coalesce(le.v, 0.0)),
                    ('accepted_low_avg_age', CAST(coalesce(le.age, 0) AS DOUBLE)),
                    ('accepted_low_avg_known', CAST(le.v IS NOT NULL AS DOUBLE)),
                    ('displaced_price_value', coalesce(de.v, 0.0)),
                    ('displaced_price_age', CAST(coalesce(de.age, 0) AS DOUBLE)),
                    ('displaced_price_known', CAST(de.v IS NOT NULL AS DOUBLE)),
                    ('entry_price', coalesce(x.v, 0.0)), ('entry_known', CAST(x.v IS NOT NULL AS DOUBLE)),
                    ('entry_age', CAST(x.age AS DOUBLE)),
                    ('own_routed_price_value', coalesce(o.v, 0.0)),
                    ('own_routed_price_age', CAST(coalesce(o.age, 0) AS DOUBLE)),
                    ('own_routed_price_known', CAST(o.v IS NOT NULL AS DOUBLE)),
                    ('own_lost_on_price_value', coalesce(l.v, 0.0)),
                    ('own_lost_on_price_age', CAST(coalesce(l.age, 0) AS DOUBLE)),
                    ('own_lost_on_price_known', CAST(l.v IS NOT NULL AS DOUBLE)),
                    ('own_accepted_price_value', coalesce(a.v, 0.0)),
                    ('own_accepted_price_age', CAST(coalesce(a.age, 0) AS DOUBLE)),
                    ('own_accepted_price_known', CAST(a.v IS NOT NULL AS DOUBLE)),
                    ('delay', coalesce(d.v, 0.0)), ('delivered_any', CAST(d.v IS NOT NULL AS DOUBLE))) AS f(field, value)
)
SELECT * FROM out_producer
UNION ALL SELECT * FROM out_declared
UNION ALL SELECT * FROM out_bought_ema
UNION ALL SELECT * FROM out_bought
UNION ALL SELECT * FROM out_supplier_ema
UNION ALL SELECT * FROM out_supplier
ORDER BY 1, 2, 3, 4, 5, 6, 7, 8
