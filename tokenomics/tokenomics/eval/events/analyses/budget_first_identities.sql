-- Budget-first mechanism identities per episode (add-budget-first-fund-diagnostic design.md D4.5; ADR-0066), from the
-- recorded budgets, grants and end-of-cycle producer state: one row per episode with its mechanism (read from the
-- world configuration it ran under; NULL = today's fund) and a count per identity. Every count must be 0; the driver
-- (train/m6_fund_budget_first.py, IDENTITIES) decides.
--   budget_rows      a fund cycle whose budget rows are not one per producer of the world
--   budgets_not_fund a fund cycle whose budgets do not sum to the fund
--   no_budget        a producer granted without a budget row
--   over_budget      a producer's grants above its budget
--   not_whole        a producer with an ask whose grants differ from its budget (the budget is spent whole)
--   asks_mismatch    a budget row whose n_asks differs from its grant rows
--   split_mismatch   a grant row with stage2 <> granted or extra <> 0 (no stage 3 under a mechanism); negative grants
--   share_miss       a budget outside [floor(q) .. ceil(q)] (+-1e-3) of its quota q = fund x share, the share
--                    recomputed from the producer state at the end of the previous cycle:
--                    spend_cutoff   no price (NULL / NaN, or cycle 1) = 1 / N; the priced split the rest (|H| / N) in
--                                   proportion to their prices (equally if every price is 0);
--                    spend_receipts r = sum over played cycles k < t of 0.5^(t - k) funds_k (r <- 0.5 r + 0.5 funds,
--                                   from 0); share = 0.10 / N + 0.90 r / sum r, 1 / N while sum r = 0.
--                    Prices are stored as FLOAT (float32), hence the tolerance; a largest-remainder budget is the
--                    floor or the ceiling of its exact quota.
--   funds_miss       a producer-cycle whose recorded receipts (producer_state.funds) differ from the tokens of the bids
--                    it accepted that cycle (bid_outcome 'accepted' joined to bid_routed)
--   cutoff_miss      a producer-cycle whose recorded held cut-off price differs from the lowest price it accepted that
--                    cycle, or, with nothing accepted, from its price held at the end of the previous cycle (none before
--                    cycle 1); NULL and NaN both mean no price. These two tie the share inputs above to the auction.
-- Reads episodes, world_config (via world_producers), fund_budget, fund_grant, producer_state, bid_outcome, bid_routed.
WITH ep AS (
    SELECT e.episode_id, json_extract_string(w.config, '$.fundMechanism') AS mechanism
    FROM episodes e JOIN world_config w USING (config_digest)
),
nprod AS (SELECT episode_id, count(*) AS n FROM world_producers GROUP BY episode_id),
cyc AS (
    SELECT b.episode_id, b.cycle, count(*) AS rows_, any_value(n.n) AS n, sum(b.budget) AS budgets, max(b.fund) AS fund,
           min(b.fund) AS fund_min
    FROM fund_budget b JOIN nprod n USING (episode_id) GROUP BY b.episode_id, b.cycle
),
cyc_miss AS (
    SELECT episode_id, count(*) AS fund_cycles,
           count(*) FILTER (WHERE rows_ <> n) AS budget_rows,
           count(*) FILTER (WHERE budgets <> fund OR fund <> fund_min) AS budgets_not_fund
    FROM cyc GROUP BY episode_id
),
gp AS (
    SELECT episode_id, cycle, producer, sum(granted) AS granted, count(*) AS asks
    FROM fund_grant GROUP BY episode_id, cycle, producer
),
prod_miss AS (
    SELECT coalesce(gp.episode_id, b.episode_id) AS episode_id,
           count(*) FILTER (WHERE b.budget IS NULL) AS no_budget,
           count(*) FILTER (WHERE gp.granted > b.budget) AS over_budget,
           count(*) FILTER (WHERE b.n_asks > 0 AND coalesce(gp.granted, 0) <> b.budget) AS not_whole,
           count(*) FILTER (WHERE coalesce(gp.asks, 0) <> coalesce(b.n_asks, 0)) AS asks_mismatch
    FROM gp FULL OUTER JOIN fund_budget b
      ON b.episode_id = gp.episode_id AND b.cycle = gp.cycle AND b.producer = gp.producer
    GROUP BY 1
),
ord_miss AS (
    SELECT episode_id,
           count(*) FILTER (WHERE stage2 <> granted OR extra <> 0 OR granted < 0) AS split_mismatch
    FROM fund_grant GROUP BY episode_id
),
-- the state each budget was set from: the end of the previous played cycle (none before cycle 1); `cycle` is
-- unsigned in the store, so it is cast before any negation
prev AS (
    SELECT episode_id, CAST(cycle AS INTEGER) + 1 AS cycle, producer,
           CASE WHEN cut_off_price IS NULL OR isnan(cut_off_price) THEN NULL ELSE CAST(cut_off_price AS DOUBLE) END
               AS price,
           sum(CAST(funds AS DOUBLE) * pow(2.0, CAST(cycle AS DOUBLE)))
               OVER (PARTITION BY episode_id, producer ORDER BY cycle ROWS UNBOUNDED PRECEDING)
               * pow(2.0, -(CAST(cycle AS DOUBLE) + 1.0)) AS receipts
    FROM producer_state
),
inp AS (
    SELECT b.episode_id, b.cycle, b.producer, b.budget, b.fund, ep.mechanism, n.n,
           p.price, coalesce(p.receipts, 0.0) AS receipts
    FROM fund_budget b JOIN ep USING (episode_id) JOIN nprod n USING (episode_id)
    LEFT JOIN prev p ON p.episode_id = b.episode_id AND p.cycle = b.cycle AND p.producer = b.producer
),
agg AS (
    SELECT episode_id, cycle, count(price) AS h, coalesce(sum(price), 0.0) AS price_sum,
           sum(receipts) AS receipts_sum
    FROM inp GROUP BY episode_id, cycle
),
quota AS (
    SELECT i.episode_id, i.budget, i.mechanism,
           i.fund * CASE
               WHEN i.mechanism = 'spend_cutoff' THEN
                   CASE WHEN i.price IS NULL OR a.price_sum <= 0 THEN 1.0 / i.n
                        ELSE (a.h * 1.0 / i.n) * i.price / a.price_sum END
               WHEN i.mechanism = 'spend_receipts' THEN
                   CASE WHEN a.receipts_sum <= 0 THEN 1.0 / i.n
                        ELSE 0.10 / i.n + 0.90 * i.receipts / a.receipts_sum END
               ELSE NULL END AS q
    FROM inp i JOIN agg a USING (episode_id, cycle)
),
share_miss AS (
    SELECT episode_id,
           count(*) FILTER (WHERE q IS NULL OR budget < floor(q - 0.001) OR budget > ceil(q + 0.001)) AS share_miss
    FROM quota GROUP BY episode_id
),
acc_bids AS (
    SELECT o.episode_id, CAST(o.cycle AS INTEGER) AS cycle, o.producer, sum(rt.tokens) AS tokens, min(rt.price) AS low
    FROM bid_outcome o JOIN bid_routed rt ON rt.episode_id = o.episode_id AND rt.bid_key = o.bid_key
    WHERE o.outcome = 'accepted' GROUP BY 1, 2, 3
),
st AS (
    SELECT episode_id, CAST(cycle AS INTEGER) AS cycle, producer, funds,
           CASE WHEN cut_off_price IS NULL OR isnan(cut_off_price) THEN NULL ELSE cut_off_price END AS price,
           lag(CASE WHEN cut_off_price IS NULL OR isnan(cut_off_price) THEN NULL ELSE cut_off_price END)
               OVER (PARTITION BY episode_id, producer ORDER BY cycle) AS held
    FROM producer_state
),
state_miss AS (
    SELECT st.episode_id,
           count(*) FILTER (WHERE st.funds <> coalesce(a.tokens, 0)) AS funds_miss,
           count(*) FILTER (WHERE CASE WHEN a.low IS NOT NULL THEN st.price IS DISTINCT FROM a.low
                                       ELSE st.price IS DISTINCT FROM st.held END) AS cutoff_miss
    FROM st LEFT JOIN acc_bids a ON a.episode_id = st.episode_id AND a.cycle = st.cycle AND a.producer = st.producer
    GROUP BY st.episode_id
)
SELECT ep.episode_id, ep.mechanism,
       coalesce(c.fund_cycles, 0) AS fund_cycles,
       coalesce(c.budget_rows, 0) AS budget_rows, coalesce(c.budgets_not_fund, 0) AS budgets_not_fund,
       coalesce(p.no_budget, 0) AS no_budget, coalesce(p.over_budget, 0) AS over_budget,
       coalesce(p.not_whole, 0) AS not_whole, coalesce(p.asks_mismatch, 0) AS asks_mismatch,
       coalesce(o.split_mismatch, 0) AS split_mismatch, coalesce(s.share_miss, 0) AS share_miss,
       coalesce(m.funds_miss, 0) AS funds_miss, coalesce(m.cutoff_miss, 0) AS cutoff_miss
FROM ep
LEFT JOIN cyc_miss c ON c.episode_id = ep.episode_id
LEFT JOIN prod_miss p ON p.episode_id = ep.episode_id
LEFT JOIN ord_miss o ON o.episode_id = ep.episode_id
LEFT JOIN share_miss s ON s.episode_id = ep.episode_id
LEFT JOIN state_miss m ON m.episode_id = ep.episode_id
ORDER BY ep.episode_id;
