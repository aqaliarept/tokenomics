-- add-gate-v4 ruling 23 / task 9.5 (ported from r190_match.py): the bids routed in cycles 31-100 for orders of the kind
-- in `match_kind` (a temp table: kind), by arm, family and regime: routed, accepted, declined, declined where the whole
-- tier could not make it (tier short) or another supplier held the stock (misplaced), declined at a supplier holding
-- none, the tier's makeable units and holders per product (makeable = start-of-cycle input stock // recipe content).
WITH inp AS (SELECT s.episode_id, s.product, s.input_product, s.qty FROM world_sheets s JOIN ep USING (episode_id) WHERE s.kind = 'input'),
declared AS (SELECT w.episode_id, w.producer, u.x AS product FROM world_producers w JOIN ep USING (episode_id), unnest(from_json(w.produces, '["INTEGER"]')) AS u(x)),
stock AS (SELECT s.episode_id, s.cycle + 1 AS cycle, s.producer, s.product, s.quantity FROM producer_stock s JOIN ep USING (episode_id) WHERE s.cycle >= 29),
mk AS (SELECT d.episode_id, c.cycle, d.producer, d.product, min(coalesce(st.quantity, 0) // i.qty) AS makeable
       FROM declared d JOIN inp i ON i.episode_id = d.episode_id AND i.product = d.product
       CROSS JOIN (SELECT unnest(range(31, 101)) AS cycle) c
       LEFT JOIN stock st ON st.episode_id = d.episode_id AND st.producer = d.producer AND st.product = i.input_product AND st.cycle = c.cycle
       GROUP BY ALL),
tierm AS (SELECT episode_id, cycle, product, sum(makeable) AS M, count(*) FILTER (WHERE makeable > 0) AS holders FROM mk GROUP BY ALL),
b AS (SELECT b.episode_id, b.cycle, b.producer, b.product, b.quantity, (o.bid_key IS NOT NULL) AS acc, coalesce(m.makeable, 0) AS makeable
      FROM bid_routed b JOIN ep USING (episode_id)
      LEFT JOIN (SELECT episode_id, bid_key FROM bid_outcome WHERE outcome = 'accepted') o ON o.episode_id = b.episode_id AND o.bid_key = b.bid_key
      LEFT JOIN mk m ON m.episode_id = b.episode_id AND m.cycle = b.cycle AND m.producer = b.producer AND m.product = b.product
      WHERE b.order_kind = (SELECT kind FROM match_kind) AND b.cycle BETWEEN 31 AND 100),
r AS (SELECT episode_id, cycle, product, sum(quantity) AS routed, sum(CASE WHEN acc THEN quantity ELSE 0 END) AS accepted,
             sum(CASE WHEN NOT acc AND makeable = 0 THEN quantity ELSE 0 END) AS declined_nostock,
             sum(CASE WHEN NOT acc AND makeable > 0 THEN quantity ELSE 0 END) AS declined_some FROM b GROUP BY ALL),
c AS (SELECT r.*, coalesce(t.M, 0) AS M, coalesce(t.holders, 0) AS holders, r.routed - r.accepted AS declined,
             least(r.routed - r.accepted, greatest(0, r.routed - coalesce(t.M, 0))) AS short FROM r LEFT JOIN tierm t USING (episode_id, cycle, product))
SELECT e.arm, split_part(e.world, '-', 2) AS fam, split_part(e.world, '-', 4) AS regime, sum(c.routed) AS routed, sum(c.accepted) AS accepted,
       sum(c.declined) AS declined, sum(c.short) AS tier_short, sum(c.declined - c.short) AS misplaced, sum(c.declined_nostock) AS at_empty_supplier,
       sum(c.M) AS makeable, avg(c.holders) AS holders
FROM c JOIN ep e USING (episode_id) GROUP BY ALL ORDER BY 2, 3, 1
