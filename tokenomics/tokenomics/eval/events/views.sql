-- Views over `world_config` for SQL analyses (add-event-store ruling 5): the producers and the process sheets of each
-- episode's world, read from the canonical configuration JSON. Created by `store.attach_views` after the tables.
CREATE OR REPLACE VIEW world_producers AS
SELECT e.episode_id,
       json_extract_string(p, '$.id') AS producer,
       json_extract(p, '$.produces')::VARCHAR AS produces,
       json_extract(p, '$.capacities')::VARCHAR AS capacities,
       coalesce(CAST(json_extract(p, '$.inventoryLimit') AS BIGINT), 0) AS inventory_limit,
       CAST(json_extract(p, '$.degradation') AS BIGINT) AS degradation,
       CAST(json_extract(p, '$.replenishCostPerUnit') AS BIGINT) AS replenish_cost_per_unit
FROM episodes e JOIN world_config w USING (config_digest),
     unnest(from_json(json_extract(w.config, '$.producerConfigs'), '["JSON"]')) AS t(p);

CREATE OR REPLACE VIEW world_sheets AS
SELECT e.episode_id, CAST(json_extract_string(s, '$.product') AS INTEGER) AS product, 'capacity' AS kind,
       CAST(NULL AS INTEGER) AS input_product, k AS capacity_type,
       CAST(json_extract(s, '$.require."' || k || '"') AS BIGINT) AS qty
FROM episodes e JOIN world_config w USING (config_digest),
     unnest(from_json(json_extract(w.config, '$.processSheets'), '["JSON"]')) AS t(s),
     unnest(json_keys(json_extract(s, '$.require'))) AS u(k)
UNION ALL
SELECT e.episode_id, CAST(json_extract_string(s, '$.product') AS INTEGER), 'input',
       CAST(k AS INTEGER), CAST(NULL AS VARCHAR), CAST(json_extract(s, '$.inputs."' || k || '"') AS BIGINT)
FROM episodes e JOIN world_config w USING (config_digest),
     unnest(from_json(json_extract(w.config, '$.processSheets'), '["JSON"]')) AS t(s),
     unnest(json_keys(json_extract(s, '$.inputs'))) AS u(k);
