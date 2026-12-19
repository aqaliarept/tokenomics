-- rebuild-learned-stack ruling 85 (eval/rb_start_check.py, EXP-0185): where the stock sits against where the orders
-- go, per episode, supplier tier and cycle (2 to 31). Ported from the director's scratch
-- /srv/research/scratch/pv183/match_v.py (read there by match_v_read.py); the tier by the recipe depth of what a
-- producer declares, as supplier_spread.sql (the scratch named the tiers by producer id prefix, p1 / p2).
-- Per supplier and composite product: `makeable` = units its input stock at the end of the previous cycle can make
-- (min over the recipe's inputs of stock // units); `routed` = units of the consumer and input sub-orders routed to it
-- in the cycle; `matched` = min(routed, makeable), summed; `colocatable` = per product min(routed, makeable) summed over
-- the tier first (what could meet product by product); `declined_larger` / `declined_nostock` = routed units not
-- accepted on a bid larger than the supplier's makeable units / at a supplier with none; `holders` / `receivers` =
-- suppliers per product with makeable > 0 / routed > 0 (mean over products); `demand` = consumer units placed in the cycle.
WITH RECURSIVE depth(episode_id, product, d) AS (
    SELECT DISTINCT s.episode_id, s.product, 0 FROM world_sheets s
    WHERE NOT EXISTS (SELECT 1 FROM world_sheets i WHERE i.episode_id = s.episode_id AND i.product = s.product AND i.kind = 'input')
    UNION ALL
    SELECT s.episode_id, s.product, depth.d + 1 FROM world_sheets s
    JOIN depth ON s.episode_id = depth.episode_id AND s.kind = 'input' AND s.input_product = depth.product
),
level AS (SELECT episode_id, product, max(d) AS lv FROM depth GROUP BY episode_id, product),
top AS (SELECT episode_id, max(lv) AS top FROM level GROUP BY episode_id),
declared AS (SELECT w.episode_id, w.producer, u.x AS product FROM world_producers w, unnest(from_json(w.produces, '["INTEGER"]')) AS u(x)),
tier AS (SELECT d.episode_id, d.producer, CASE WHEN max(l.lv) = 0 THEN 'raw' WHEN max(l.lv) = any_value(t.top) THEN 'final' ELSE 'intermediate' END AS tier
    FROM declared d JOIN level l USING (episode_id, product) JOIN top t USING (episode_id) GROUP BY d.episode_id, d.producer),
ep AS (SELECT episode_id, job_key, world, episode_seed FROM episodes WHERE arm NOT LIKE 'twin%'),
inp AS (SELECT episode_id, product, input_product, qty FROM world_sheets WHERE kind = 'input'),
dem AS (SELECT o.episode_id, o.cycle, sum(o.quantity) AS demand FROM order_placed o JOIN ep USING (episode_id)
        WHERE o.kind = 'consumer' AND o.cycle BETWEEN 2 AND 31 GROUP BY ALL),
s AS (SELECT s.episode_id, s.cycle + 1 AS cycle, s.producer, i.product, min(s.quantity // i.qty) AS makeable
      FROM producer_stock s JOIN ep USING (episode_id) JOIN inp i ON i.episode_id = s.episode_id AND i.input_product = s.product
      WHERE s.cycle BETWEEN 1 AND 30 GROUP BY ALL),
b AS (SELECT b.episode_id, b.cycle, b.producer, b.product, b.quantity, (o.bid_key IS NOT NULL) AS acc, coalesce(s.makeable, 0) AS makeable
      FROM bid_routed b JOIN ep USING (episode_id)
      LEFT JOIN (SELECT episode_id, bid_key FROM bid_outcome WHERE outcome = 'accepted') o ON o.episode_id = b.episode_id AND o.bid_key = b.bid_key
      LEFT JOIN s ON s.episode_id = b.episode_id AND s.cycle = b.cycle AND s.producer = b.producer AND s.product = b.product
      WHERE b.order_kind IN ('consumer', 'replenishment') AND b.cycle BETWEEN 2 AND 31),
r AS (SELECT episode_id, cycle, producer, product, sum(quantity) AS routed, sum(CASE WHEN acc THEN quantity ELSE 0 END) AS accepted,
             sum(CASE WHEN NOT acc AND quantity > makeable THEN quantity ELSE 0 END) AS declined_larger,
             sum(CASE WHEN NOT acc AND makeable = 0 THEN quantity ELSE 0 END) AS declined_nostock,
             count(*) AS bids FROM b GROUP BY ALL),
cell AS (SELECT coalesce(r.episode_id, s.episode_id) AS episode_id, coalesce(r.cycle, s.cycle) AS cycle,
                coalesce(r.producer, s.producer) AS producer, coalesce(r.product, s.product) AS product,
                coalesce(r.routed, 0) AS routed, coalesce(r.accepted, 0) AS accepted, coalesce(s.makeable, 0) AS makeable,
                coalesce(r.declined_larger, 0) AS declined_larger, coalesce(r.declined_nostock, 0) AS declined_nostock,
                coalesce(r.bids, 0) AS bids
         FROM r FULL JOIN s ON r.episode_id = s.episode_id AND r.cycle = s.cycle AND r.producer = s.producer AND r.product = s.product),
prod AS (SELECT c.episode_id, c.cycle, t.tier, c.product, sum(c.routed) AS routed, sum(c.accepted) AS accepted,
                sum(c.makeable) AS makeable, sum(least(c.routed, c.makeable)) AS matched, sum(c.declined_larger) AS declined_larger,
                sum(c.declined_nostock) AS declined_nostock, sum(c.bids) AS bids,
                count(*) FILTER (WHERE c.makeable > 0) AS holders, count(*) FILTER (WHERE c.routed > 0) AS receivers
         FROM cell c JOIN tier t ON t.episode_id = c.episode_id AND t.producer = c.producer
         WHERE t.tier IN ('intermediate', 'final') GROUP BY ALL)
SELECT ep.episode_id, ep.job_key, ep.world, ep.episode_seed, p.tier, p.cycle, any_value(d.demand) AS demand,
       sum(p.routed) AS routed, sum(p.accepted) AS accepted, sum(p.makeable) AS makeable, sum(p.matched) AS matched,
       sum(least(p.routed, p.makeable)) AS colocatable, sum(p.declined_larger) AS declined_larger,
       sum(p.declined_nostock) AS declined_nostock, sum(p.bids) AS bids, avg(p.holders) AS holders, avg(p.receivers) AS receivers
FROM prod p JOIN ep USING (episode_id) JOIN dem d ON d.episode_id = p.episode_id AND d.cycle = p.cycle
GROUP BY ALL ORDER BY ALL
