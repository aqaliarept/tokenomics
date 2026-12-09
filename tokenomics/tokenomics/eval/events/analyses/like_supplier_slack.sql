-- Could a like supplier have made what was lost? (rebuild ruling 78, the record read after EXP-0176). For every
-- consumer and input order not delivered in full, the unfilled units are given to the order's **last failing bid**
-- (`lost_by_reason.sql`'s rule: the latest rejected or failed bid by cycle and sequence) at producer P, product g,
-- cycle c, with its group (`rejected:declined`, `rejected:displaced`, `failed:ttl`, ...). A **like supplier** is
-- another producer that declares g (`world_producers.produces`). In cycle c a like supplier Q:
-- - held **unused stock** of g when its stock of g at the end of cycle c (`producer_stock`, after that cycle's
--   production and deliveries) is above 0;
-- - had **free capacity** for one unit of g when, for every capacity type g's process sheet needs, its capacity at the
--   end of cycle c - 1 (`producer_state`; cycle 1: the world's configured capacity) less the capacity of the bids it
--   accepted in cycle c (`bid_outcome` accepted) covers one unit (an upper bound: carried reservations and the unit's
--   inputs are not counted).
-- - had **free capacity and the inputs** for one unit when, besides the free capacity, its stock of every input of g at
--   the end of cycle c, net of the inputs promised to its carried reservations then (the stock-net rule's netting),
--   covers one unit's need (a primal product needs none).
-- Class of the lost order: `like_stock` (some like supplier held unused stock), else `like_capacity_inputs` (some like
-- supplier had free capacity and the inputs for a unit), else `like_capacity` (free capacity only), else `none`; `no_like` when g has no other declarer; `unrouted` when the order
-- has no failing bid. Per arm, world-episode, order kind, the last failing bid's group and its supplier's tier, and
-- class: the orders and their unfilled units.
--
-- **Pre-stated branch (ruling 78; the threshold committed with this query, `rb_record_read78.ROUTING_SHARE`):** on the
-- read world-episodes, when more than 0.50 of the unfilled units (consumer and input orders) sit with a last failing bid
-- of group `rejected:declined` and class `like_stock` or `like_capacity`, the cause is where the orders are sent
-- (`routing`); otherwise the tables go to the director.
WITH RECURSIVE depth(episode_id, product, d) AS (
    SELECT DISTINCT s.episode_id, s.product, 0 FROM world_sheets s
    WHERE NOT EXISTS (SELECT 1 FROM world_sheets i WHERE i.episode_id = s.episode_id AND i.product = s.product
                      AND i.kind = 'input')
    UNION ALL
    SELECT s.episode_id, s.product, depth.d + 1 FROM world_sheets s
    JOIN depth ON s.episode_id = depth.episode_id AND s.kind = 'input' AND s.input_product = depth.product
),
level AS (SELECT episode_id, product, max(d) AS lv FROM depth GROUP BY episode_id, product),
top AS (SELECT episode_id, max(lv) AS top FROM level GROUP BY episode_id),
declared AS (
    SELECT w.episode_id, w.producer, u.x AS product
    FROM world_producers w, unnest(from_json(w.produces, '["INTEGER"]')) AS u(x)
),
tier AS (
    SELECT d.episode_id, d.producer,
           CASE WHEN max(l.lv) = 0 THEN 'raw' WHEN max(l.lv) = any_value(t.top) THEN 'final' ELSE 'intermediate' END AS tier
    FROM declared d JOIN level l USING (episode_id, product) JOIN top t USING (episode_id)
    GROUP BY d.episode_id, d.producer
),
done AS (
    SELECT episode_id, order_id, max(completed_qty) AS delivered FROM order_resolved GROUP BY ALL
),
lost AS (
    SELECT p.episode_id, p.order_id, p.kind, p.product, p.quantity - coalesce(d.delivered, 0) AS unfilled
    FROM order_placed p LEFT JOIN done d ON d.episode_id = p.episode_id AND d.order_id = p.order_id
    WHERE p.kind IN ('consumer', 'replenishment') AND p.quantity - coalesce(d.delivered, 0) > 0
),
last_fail AS (
    SELECT episode_id, order_id,
           arg_max(struct_pack(producer := producer, cycle := cycle, grp := outcome || ':' || coalesce(reason, '')),
                   CAST(cycle AS BIGINT) * 1000000000 + seq) AS f
    FROM bid_outcome WHERE outcome IN ('rejected', 'failed') AND order_kind IN ('consumer', 'replenishment')
    GROUP BY ALL
),
cases AS (
    SELECT l.episode_id, l.order_id, l.kind, l.product, l.unfilled, f.f.producer AS supplier, f.f.cycle AS cycle,
           coalesce(f.f.grp, 'unrouted') AS grp
    FROM lost l LEFT JOIN last_fail f ON f.episode_id = l.episode_id AND f.order_id = l.order_id
),
likes AS (
    SELECT c.episode_id, c.order_id, c.product, c.cycle, d.producer AS q
    FROM cases c JOIN declared d ON d.episode_id = c.episode_id AND d.product = c.product AND d.producer <> c.supplier
    WHERE c.supplier IS NOT NULL
),
stock AS (
    SELECT k.episode_id, k.order_id, max(s.quantity) AS stock
    FROM likes k JOIN producer_stock s ON s.episode_id = k.episode_id AND s.producer = k.q AND s.product = k.product
         AND s.cycle = k.cycle
    GROUP BY ALL
),
cap_prev AS (  -- each producer's capacity per type at the end of every cycle, and the configured one at cycle 0
    SELECT ps.episode_id, ps.cycle, ps.producer, json_extract_string(x, '$[0]') AS ctype,
           CAST(json_extract(x, '$[1]') AS BIGINT) AS qty
    FROM producer_state ps, unnest(from_json(ps.capacities, '["JSON"]')) AS t(x)
    UNION ALL
    SELECT w.episode_id, 0, w.producer, k, CAST(json_extract(w.capacities, '$."' || k || '"') AS BIGINT)
    FROM world_producers w, unnest(json_keys(w.capacities)) AS u(k)
),
used AS (
    SELECT b.episode_id, b.cycle, b.producer, json_extract_string(x, '$[0]') AS ctype,
           sum(CAST(json_extract(x, '$[1]') AS BIGINT)) AS qty
    FROM bid_outcome b, unnest(from_json(b.capacities, '["JSON"]')) AS t(x)
    WHERE b.outcome = 'accepted'
    GROUP BY ALL
),
need AS (SELECT episode_id, product, capacity_type AS ctype, qty FROM world_sheets WHERE kind = 'capacity' AND qty > 0),
free_units AS (  -- per like supplier: units of the product its free capacity covers (min over the needed types)
    SELECT k.episode_id, k.order_id, k.q,
           min(floor((coalesce(cp.qty, 0) - coalesce(u.qty, 0)) / n.qty)) AS units
    FROM likes k JOIN need n ON n.episode_id = k.episode_id AND n.product = k.product
    LEFT JOIN cap_prev cp ON cp.episode_id = k.episode_id AND cp.producer = k.q AND cp.cycle = k.cycle - 1
         AND cp.ctype = n.ctype
    LEFT JOIN used u ON u.episode_id = k.episode_id AND u.producer = k.q AND u.cycle = k.cycle AND u.ctype = n.ctype
    GROUP BY ALL
),
promised AS (  -- the inputs held for each producer's carried reservations at the end of every cycle
    SELECT r.episode_id, r.cycle, r.producer, CAST(json_extract(x, '$[0]') AS INTEGER) AS product,
           sum(CAST(json_extract(x, '$[1]') AS BIGINT)) AS qty
    FROM reservation_state r, unnest(from_json(r.inputs, '["JSON"]')) AS t(x)
    GROUP BY ALL
),
inputs_ok AS (  -- per like supplier with free capacity for a unit: its stock at the end of cycle c, net of the inputs
                -- promised to its reservations then, covers one unit's inputs
    SELECT fu.episode_id, fu.order_id, fu.q,
           bool_and(coalesce(st.quantity, 0) - coalesce(pr.qty, 0) >= i.qty) AS ok
    FROM free_units fu JOIN likes k ON k.episode_id = fu.episode_id AND k.order_id = fu.order_id AND k.q = fu.q
    JOIN world_sheets i ON i.episode_id = k.episode_id AND i.product = k.product AND i.kind = 'input'
    LEFT JOIN producer_stock st ON st.episode_id = k.episode_id AND st.producer = k.q AND st.cycle = k.cycle
         AND st.product = i.input_product
    LEFT JOIN promised pr ON pr.episode_id = k.episode_id AND pr.producer = k.q AND pr.cycle = k.cycle
         AND pr.product = i.input_product
    WHERE fu.units >= 1
    GROUP BY ALL
),
free AS (
    SELECT fu.episode_id, fu.order_id, max(fu.units) AS units,
           bool_or(fu.units >= 1 AND coalesce(io.ok, true)) AS with_inputs  -- a primal product needs no inputs
    FROM free_units fu LEFT JOIN inputs_ok io ON io.episode_id = fu.episode_id AND io.order_id = fu.order_id
         AND io.q = fu.q
    GROUP BY ALL
),
nlike AS (SELECT episode_id, order_id, count(*) AS n FROM likes GROUP BY ALL),
classed AS (
    SELECT c.*, CASE WHEN c.supplier IS NULL THEN 'unrouted'
                     WHEN coalesce(n.n, 0) = 0 THEN 'no_like'
                     WHEN coalesce(s.stock, 0) > 0 THEN 'like_stock'
                     WHEN coalesce(fr.with_inputs, false) THEN 'like_capacity_inputs'
                     WHEN coalesce(fr.units, 0) >= 1 THEN 'like_capacity'
                     ELSE 'none' END AS class
    FROM cases c
    LEFT JOIN nlike n ON n.episode_id = c.episode_id AND n.order_id = c.order_id
    LEFT JOIN stock s ON s.episode_id = c.episode_id AND s.order_id = c.order_id
    LEFT JOIN free fr ON fr.episode_id = c.episode_id AND fr.order_id = c.order_id
)
SELECT e.arm, e.world, e.episode_seed AS episode, x.episode_id, e.job_key, x.kind, x.grp,
       coalesce(t.tier, 'none') AS supplier_tier, x.class, count(*) AS orders, sum(x.unfilled) AS unfilled
FROM classed x JOIN episodes e USING (episode_id)
LEFT JOIN tier t ON t.episode_id = x.episode_id AND t.producer = x.supplier
GROUP BY ALL
ORDER BY e.world, e.episode_seed, e.job_key, x.kind, x.grp, supplier_tier, x.class;
