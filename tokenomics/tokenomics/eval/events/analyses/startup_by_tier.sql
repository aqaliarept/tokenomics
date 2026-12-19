-- rebuild-learned-stack ruling 84 (add-gate-v4 ruling 8; eval/rb_start_check.py): the start of the episode per tier
-- and cycle (cycles 1 to 40), long form, one row per (episode, tier, cycle, measure). Ported from the director's
-- scratch /srv/research/scratch/pv183/startup.py (its five queries; read by su_read.py and su_bids.py there); the tier
-- of a producer by the recipe depth of what it declares (raw / intermediate / final), as supplier_spread.sql.
-- Measures: `input_units` input (replenishment) order units placed; `consumer_units` consumer order units placed
-- (tier `consumer`); `stock` units held at the end of the cycle; `budget` and `fund` (the tier's budgets, the cycle's
-- fund); `granted` / `asked` fund tokens on input orders; `outbid_input_units` input-bid units displaced at their
-- supplier's auction (tier = the supplier's), `accepted_input_units` input-bid units accepted there.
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
m AS (
  SELECT o.episode_id, coalesce(t.tier, 'consumer') AS tier, o.cycle,
         CASE WHEN o.kind = 'consumer' THEN 'consumer_units' ELSE o.kind || '_units' END AS measure, sum(o.quantity) AS value
  FROM order_placed o LEFT JOIN tier t ON t.episode_id = o.episode_id AND t.producer = o.owner
  WHERE o.cycle <= 40 AND o.kind IN ('consumer', 'replenishment') GROUP BY ALL
  UNION ALL
  SELECT s.episode_id, t.tier, s.cycle, 'stock', sum(s.quantity)
  FROM producer_stock s JOIN tier t ON t.episode_id = s.episode_id AND t.producer = s.producer WHERE s.cycle <= 40 GROUP BY ALL
  UNION ALL
  SELECT b.episode_id, t.tier, b.cycle, 'budget', sum(b.budget)
  FROM fund_budget b JOIN tier t ON t.episode_id = b.episode_id AND t.producer = b.producer WHERE b.cycle <= 40 GROUP BY ALL
  UNION ALL
  SELECT b.episode_id, 'all', b.cycle, 'fund', any_value(b.fund) FROM fund_budget b WHERE b.cycle <= 40 GROUP BY ALL
  UNION ALL
  SELECT g.episode_id, t.tier, g.cycle, x.measure, sum(CASE x.measure WHEN 'granted' THEN g.granted ELSE g.asked END)
  FROM fund_grant g JOIN tier t ON t.episode_id = g.episode_id AND t.producer = g.producer,
       (VALUES ('granted'), ('asked')) AS x(measure)
  WHERE g.cycle <= 40 AND g.kind = 'replenishment' GROUP BY ALL
  UNION ALL
  SELECT b.episode_id, t.tier, b.cycle,
         CASE WHEN b.outcome = 'rejected' AND b.reason = 'displaced' THEN 'outbid_input_units' ELSE 'accepted_input_units' END,
         sum(r.quantity)
  FROM bid_outcome b JOIN tier t ON t.episode_id = b.episode_id AND t.producer = b.producer
  JOIN bid_routed r ON r.episode_id = b.episode_id AND r.bid_key = b.bid_key
  WHERE b.cycle <= 40 AND b.order_kind = 'replenishment'
    AND (b.outcome = 'accepted' OR (b.outcome = 'rejected' AND b.reason = 'displaced')) GROUP BY ALL)
SELECT ep.episode_id, ep.job_key, ep.world, ep.episode_seed, m.tier, m.cycle, m.measure, m.value
FROM m JOIN ep USING (episode_id) ORDER BY ALL
