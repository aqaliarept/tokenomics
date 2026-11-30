-- Event store schema v1 (add-event-store prototype, task 0.2). One CREATE TABLE per table; `store.parse_schema`
-- reads this file, so it is the single definition of the columns (a test checks every record field against it).
-- Key of every row: episode_id, cycle, seq. episode_id = record.episode_id(dataset, job_key): a 64-bit hash, unique across
-- datasets and the same on a re-run (queries may union datasets). Dict-valued fields are JSON text of [[key, value], ...] pairs in the
-- dict's order; prices are 32-bit floats (the domain's f32 values), NaN is NULL.

-- written by the eval layer: one episodes / schedule row set per episode, one world_config row per digest.
-- `world_producers` and `world_sheets` are views over world_config (views.sql)
CREATE TABLE episodes (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, dataset VARCHAR, job_key VARCHAR, arm VARCHAR, world VARCHAR, world_seed BIGINT, episode_seed BIGINT, horizon INTEGER, order_ttl INTEGER, fund_rule VARCHAR, producer_turns BOOLEAN, product_stream_ordering BOOLEAN, record_events BOOLEAN, replayable BOOLEAN, config_digest VARCHAR, cycles INTEGER, dead BOOLEAN, demand_digest VARCHAR, shock_digest VARCHAR, row VARCHAR);
-- keyed by its digest, not by episode: the canonical JSON `load_config` reads (world.config_json), once per digest
CREATE TABLE world_config (config_digest VARCHAR, config VARCHAR);
CREATE TABLE demand_schedule (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, consumer VARCHAR, product INTEGER, quantity BIGINT);
CREATE TABLE shock_schedule (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, event VARCHAR);

-- decisions (domain)
CREATE TABLE producer_command (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, do_restoration BOOLEAN, do_upgrade BOOLEAN, do_inventory_expansion BOOLEAN, replenishments VARCHAR);
CREATE TABLE funding_priority (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, slot INTEGER, order_id VARCHAR, score DOUBLE);
CREATE TABLE turn_decision (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, bid_keys VARCHAR[], accept BOOLEAN[], bid_priority DOUBLE[], reservation_keys VARCHAR[], reservation_priority DOUBLE[], pending_keys VARCHAR[], pending_priority DOUBLE[]);
CREATE TABLE ordering_command (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, agent VARCHAR, order_id VARCHAR, producer VARCHAR, quantity BIGINT, tokens BIGINT);

-- flows (domain)
CREATE TABLE order_placed (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, order_id VARCHAR, kind VARCHAR, owner VARCHAR, product INTEGER, quantity BIGINT, tokens BIGINT, ttl INTEGER, detail VARCHAR, target BIGINT, cut_off_price FLOAT);
CREATE TABLE shock_applied (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, kind VARCHAR, producer VARCHAR, capacity_type VARCHAR, before BIGINT, removed BIGINT);
CREATE TABLE fund_budget (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, fund BIGINT, budget BIGINT, cut_off_price FLOAT, n_asks INTEGER);
CREATE TABLE fund_grant (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, order_id VARCHAR, kind VARCHAR, slot INTEGER, asked BIGINT, granted BIGINT, stage2 BIGINT, extra BIGINT);
CREATE TABLE bid_routed (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, bid_key VARCHAR, producer VARCHAR, agent VARCHAR, order_id VARCHAR, product INTEGER, quantity BIGINT, tokens BIGINT, capacities VARCHAR, inputs VARCHAR, price FLOAT, order_kind VARCHAR, remaining_ttl INTEGER);
CREATE TABLE bid_outcome (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, bid_key VARCHAR, producer VARCHAR, order_id VARCHAR, order_kind VARCHAR, outcome VARCHAR, reason VARCHAR, routed_cycle INTEGER, capacities VARCHAR, inputs_consumed VARCHAR, tokens_burnt BIGINT);
CREATE TABLE delivery (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, product INTEGER, quantity BIGINT, order_id VARCHAR);
CREATE TABLE investment_applied (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, investment_type VARCHAR, capacity_type VARCHAR, measure VARCHAR, before BIGINT, after BIGINT);
CREATE TABLE order_resolved (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, order_id VARCHAR, kind VARCHAR, outcome VARCHAR, quantity BIGINT, completed_qty BIGINT, tokens_burnt BIGINT, refund BIGINT, consumer VARCHAR);

-- snapshot at the end of every played cycle (domain)
CREATE TABLE system_state (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, id_counter BIGINT, investment_fund BIGINT);
CREATE TABLE producer_state (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, capacities VARCHAR, max_capacities VARCHAR, inventory_limit BIGINT, requested_capacity BIGINT, requested_by_type VARCHAR, funds BIGINT, cut_off_price FLOAT, outstanding_inbound VARCHAR, upgrade_running BOOLEAN, restoration_running BOOLEAN, inventory_expansion_running BOOLEAN);
CREATE TABLE producer_stock (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, product INTEGER, quantity BIGINT);
CREATE TABLE reservation_state (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, kind VARCHAR, bid_key VARCHAR, order_id VARCHAR, product INTEGER, quantity BIGINT, tokens BIGINT, routed_cycle INTEGER, cycles_waited INTEGER, priority DOUBLE, capacities VARCHAR, inputs VARCHAR);
CREATE TABLE order_state (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, order_id VARCHAR, kind VARCHAR, product INTEGER, quantity BIGINT, tokens BIGINT, funded BOOLEAN, age INTEGER, accepted_qty BIGINT, completed_qty BIGINT, failed_qty BIGINT, burnt_tokens BIGINT);
CREATE TABLE consumer_state (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, consumer VARCHAR, balance BIGINT, schedule_index INTEGER);
CREATE TABLE telemetry_state (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, series VARCHAR, producer VARCHAR, product INTEGER, value DOUBLE);
CREATE TABLE sub_order_outcome_state (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, agent VARCHAR, order_id VARCHAR, producer VARCHAR, product INTEGER, quantity BIGINT, kind VARCHAR, reason VARCHAR);
