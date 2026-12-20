-- rebuild-learned-stack 5.7 (ruling 88): every recorded episode's world hash, read from a dataset (EXP-0192's), by
-- `eval/buffer_check.py --mode digests` into `config_digests.json` (the arm's rows reused by EXP-0193 where it equals
-- the read's job's world hash).
SELECT episode_id, config_digest FROM episodes ORDER BY episode_id
