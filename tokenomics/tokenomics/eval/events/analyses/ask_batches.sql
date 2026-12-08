-- How the producers' input asks come in batches (rebuild-learned-stack ruling 62; the director's scratch script
-- `ask_form_ruling62.py` is the specification). One series = episode x producer x input product; its cycles = every cycle
-- in which any series of the same arm asked, from cycle 3 on; q = the units the producer's replenishment orders placed
-- for the product in the cycle (0 when none). Per arm (the driver) and world family (`ws_loaded`, `sparse_wide`,
-- `other`): rows, series, the share of zero rows, the mean ask and the mean ask given one, the median / p90 / p99 ask
-- given one (linear interpolation, as numpy's percentile), and over series the median share of cycles with an ask and
-- the median lag-1 autocorrelation of q (series with at least 5 asks and q not constant; NaN pairs left out, as
-- numpy's nanmedian). Equals a numpy reading of the same series (tests/test_event_ask_batches.py).
WITH ep AS (
    SELECT episode_id, arm, world,
           CASE WHEN world LIKE '%ws_loaded%' THEN 'ws_loaded'
                WHEN world LIKE '%sparse_wide%' THEN 'sparse_wide' ELSE 'other' END AS family
    FROM episodes
),
asks AS (
    SELECT o.episode_id, o.cycle, o.owner, o.product, sum(o.quantity) AS q
    FROM order_placed o JOIN ep USING (episode_id)
    WHERE o.kind = 'replenishment'
    GROUP BY o.episode_id, o.cycle, o.owner, o.product
),
series AS (
    SELECT DISTINCT a.episode_id, ep.arm, ep.family, a.owner, a.product FROM asks a JOIN ep USING (episode_id)
),
arm_cycles AS (
    SELECT DISTINCT ep.arm, a.cycle FROM asks a JOIN ep USING (episode_id) WHERE a.cycle >= 3
),
grid AS (
    SELECT s.episode_id, s.arm, s.family, s.owner, s.product, c.cycle, coalesce(a.q, 0)::DOUBLE AS q
    FROM series s JOIN arm_cycles c ON c.arm = s.arm
    LEFT JOIN asks a ON a.episode_id = s.episode_id AND a.owner = s.owner AND a.product = s.product
                    AND a.cycle = c.cycle
),
lagged AS (
    SELECT *, lag(q) OVER (PARTITION BY episode_id, owner, product ORDER BY cycle) AS q_prev FROM grid
),
per_series AS (
    SELECT arm, family, episode_id, owner, product,
           avg(CASE WHEN q > 0 THEN 1.0 ELSE 0.0 END) AS ask_share,
           sum(CASE WHEN q > 0 THEN 1 ELSE 0 END) AS asks,
           stddev_pop(q) AS sd,
           corr(q, q_prev) AS ac
    FROM lagged
    GROUP BY arm, family, episode_id, owner, product
),
by_series AS (
    SELECT arm, family, count(*) AS series, median(ask_share) AS ask_share_median,
           median(CASE WHEN asks >= 5 AND sd > 0 AND NOT isnan(ac) THEN ac END) AS lag1_autocorr_median
    FROM per_series
    GROUP BY arm, family
),
by_rows AS (
    SELECT arm, family, count(*) AS rows,
           avg(CASE WHEN q = 0 THEN 1.0 ELSE 0.0 END) AS zero_share,
           avg(q) AS mean_q,
           avg(CASE WHEN q > 0 THEN q END) AS mean_q_given_ask,
           quantile_cont(CASE WHEN q > 0 THEN q END, 0.5) AS q_p50,
           quantile_cont(CASE WHEN q > 0 THEN q END, 0.9) AS q_p90,
           quantile_cont(CASE WHEN q > 0 THEN q END, 0.99) AS q_p99
    FROM grid
    GROUP BY arm, family
)
SELECT r.arm, r.family, r.rows, s.series, r.zero_share, r.mean_q, r.mean_q_given_ask, r.q_p50, r.q_p90, r.q_p99,
       s.ask_share_median, s.lag1_autocorr_median
FROM by_rows r JOIN by_series s USING (arm, family)
ORDER BY r.arm, r.family;
