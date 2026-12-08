"""`level_from_asks.sql` (EXP-0169's diagnosis; DIAGNOSTICS 65): per producer, input and cycle the recorded ask, the
position (stock + outstanding inbound when the producer decides), the inventory headroom and `bound`, equal to what the
live system held at each decision; where `bound` is false the recorded ask is the policy's own (before decode fitted it
into the headroom), so ask + position = max(level, position) for a level-buying policy."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("duckdb")

from tokenomics.env import TokenomicsAECEnv  # noqa: E402
from tokenomics.env.decode import decode_producing  # noqa: E402
from tokenomics.eval import baselines as bl  # noqa: E402
from tokenomics.eval.events import rb_record as rr  # noqa: E402
from tokenomics.eval.events import record, store  # noqa: E402
from tokenomics.eval.rotation_routers import ordering_round_robin  # noqa: E402
from tokenomics.eval.runner import run_episode  # noqa: E402

AN = Path(store.__file__).parent / "analyses"
HORIZON = 30


@pytest.fixture(scope="module")
def played(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("level")
    cfg = replace(record.world_config(3, regime="calm"), fund_mechanism="spend_receipts")
    env = TokenomicsAECEnv(config=cfg, horizon=HORIZON)
    env.record_events = True
    base = bl.producing_policy("entity_planner_buyahead_k5_rf5")
    seen: dict[tuple[int, str, int], dict[str, Any]] = {}
    heads: dict[tuple[int, str], int] = {}

    def policy(e: Any, agent: str) -> Any:
        act = np.asarray(base(e, agent), dtype=np.float64).copy()
        pid = e._role[agent][1]
        if int(e.system.cycle_counter) % 3 == 0:  # over-ask every third cycle, so decode must fit asks into the headroom
            g_n = e.spec_.num_inputs
            act[:g_n] = np.where(act[:g_n] > 0, act[:g_n], 0.0) + 5.0
        pa = e.system.producing_agents[pid]
        view = pa.view()
        t = int(e.system.cycle_counter)
        wide = decode_producing(e.spec_, np.asarray(act), replace(view, headroom=10**9))  # the policy's own asks
        heads[(t, pid)] = int(view.headroom)
        for g in e.spec_.producer_inputs[pid]:
            seen[(t, pid, int(g))] = {"desired": int(wide.replenishments.get(g, 0)),
                                      "position": int(pa.inventory.get(g, 0)) + int(pa.outstanding_inbound.get(g, 0))}
        return act

    run_episode(env, policy, ordering_round_robin, seed=1)
    eid = record.episode_id("level-test", "bar")
    segs = rr.Segments(out, "level-test")
    rr.write_job(out / "work" / str(eid), eid, rr.job_tables(env, dataset="level-test", job_key="bar", arm="bar",
                                                              world="w-a", world_seed=3, seed=1, horizon=HORIZON,
                                                              seconds=0.0))
    segs.close([(eid, out / "work" / str(eid))])
    segs.finish("0" * 40)
    con = store.connect()
    store.attach_views(con, str(out / "dataset"))
    return {"con": con, "seen": seen, "heads": heads}


def test_level_from_asks_equals_the_live_decisions(played: dict) -> None:
    cur = played["con"].execute((AN / "level_from_asks.sql").read_text())
    cols = [d[0] for d in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    seen, heads = played["seen"], played["heads"]
    assert len(rows) == len(seen)
    n_bound = n_free = 0
    for r in rows:
        k = (int(r["cycle"]), r["producer"], int(r["input"]))
        want = seen[k]
        assert r["position"] == want["position"], k
        assert r["headroom"] == heads[k[:2]], k
        assert r["ask_plus_position"] == r["ask"] + r["position"]
        total = sum(v["desired"] for (t, p, _), v in seen.items() if (t, p) == k[:2])
        if total > max(heads[k[:2]], 0):
            assert r["bound"], k  # decode scaled the asks into the headroom
        if not r["bound"]:
            assert r["ask"] == want["desired"], k  # the recorded ask is the policy's
            n_free += 1
        else:
            n_bound += 1
    assert n_free > 50 and n_bound > 0  # both cases exercised
    assert {r["tier"] for r in rows} <= {"raw", "intermediate", "final"}
