-- Driver tables added in schema version 4 (rebuild ruling 77, the superviser's settlement of its composition question),
-- beside `driver_schema.sql` and `driver_schema_v3.sql` (a frozen pre-registration may hash those; later tables go here).
-- accept_parallel: on every accept turn the stock-net rule played, the default-accepted composite bids, those the rule
--   declined (sequential: it nets only the bids it accepted), those the learned head's parallel stock input would
--   decline (it nets every higher-priced composite the default accepted; `eval/stock_net_parallel.py`), and the bids on
--   which the two decisions differ.
CREATE TABLE accept_parallel (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, composites INTEGER, rule INTEGER, parallel INTEGER, differ INTEGER);
