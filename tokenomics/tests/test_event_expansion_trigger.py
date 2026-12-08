"""`expansion_trigger.sql` (EXP-0169's diagnosis, rebuild ruling 67's additions): per arm, the inventory expansions placed
and the producer-cycles whose asks filled the inventory headroom, and the conditional shares between them, equal to a
Python reading of the live decisions."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("duckdb")

from tokenomics.env import TokenomicsAECEnv  # noqa: E402
from tokenomics.env.decode import decode_producing  # noqa: E402
from tokenomics.env.spaces import ACTION_LOGIT_BOUND as B  # noqa: E402
from tokenomics.eval import baselines as bl  # noqa: E402
from tokenomics.eval.events import driver_tables as dt  # noqa: E402
from tokenomics.eval.events import rb_record as rr  # noqa: E402
from tokenomics.eval.events import record, store  # noqa: E402
from tokenomics.eval.rotation_routers import ordering_round_robin  # noqa: E402
from tokenomics.eval.runner import run_episode  # noqa: E402

AN = Path(store.__file__).parent / "analyses"
HORIZON = 30


@pytest.fixture(scope="module")
def played(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("expand")
    cfg = replace(record.world_config(3, regime="calm"), fund_mechanism="spend_receipts")
    env = TokenomicsAECEnv(config=cfg, horizon=HORIZON)
    env.record_events = True
    base = bl.producing_policy("entity_planner_buyahead_k5_rf5")
    live: dict[tuple[int, str], dict[str, Any]] = {}
    labels: list[dict[str, Any]] = []

    def policy(e: Any, agent: str) -> Any:
        act = np.asarray(base(e, agent), dtype=np.float64).copy()
        pid = e._role[agent][1]
        t = int(e.system.cycle_counter)
        g_n = e.spec_.num_inputs
        if t % 3 == 0:  # over-ask every third cycle so some producer-cycles fill the headroom
            act[:g_n] = np.where(act[:g_n] > 0, act[:g_n], 0.0) + 5.0
        act[g_n + 2] = B if t in (7, 16, 25) and pid.endswith(("0", "2")) else -B  # a few expansions, fixed
        view = e.system.producing_agents[pid].view()
        got = decode_producing(e.spec_, act, view)
        wide = decode_producing(e.spec_, act, replace(view, headroom=10**9))
        asked = sum(got.replenishments.values())
        live[(t, pid)] = {"expand": got.do_inventory_expansion, "headroom": int(view.headroom),
                          "bound": asked > 0 and asked >= max(0, int(view.headroom)),
                          "wanted": sum(wide.replenishments.values()), "limit": int(view.inventory_limit)}
        labels.append({"cycle": t, "seq": len(labels), "agent": pid, "role": "producer", "acted_by": "teacher",
                       "driver_action": __import__("json").dumps({"asks": {str(k): v for k, v in
                                                                           wide.replenishments.items()}}),
                       "label_action": "{}"})
        return act

    run_episode(env, policy, ordering_round_robin, seed=1)
    eid = record.episode_id("expand-test", "arm-x")
    segs = rr.Segments(out, "expand-test")
    rr.write_job(out / "work" / str(eid), eid, rr.job_tables(env, dataset="expand-test", job_key="arm-x", arm="arm-x",
                                                              world="w-a", world_seed=3, seed=1, horizon=HORIZON,
                                                              seconds=0.0), {"label_decision": labels})
    segs.close([(eid, out / "work" / str(eid))])
    segs.finish("0" * 40)
    con = store.connect()
    store.attach_views(con, str(out / "dataset"))
    dt.attach_views(con, str(out / "dataset"))
    return {"con": con, "live": live}


def test_expansion_trigger_equals_the_live_decisions(played: dict) -> None:
    cur = played["con"].execute((AN / "expansion_trigger.sql").read_text())
    cols = [d[0] for d in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    assert len(rows) == 1 and rows[0]["arm"] == "arm-x"
    r = rows[0]
    live = {k: v for k, v in played["live"].items() if v["limit"] > 0}
    exp = {k for k, v in live.items() if v["expand"]}
    bound = {k for k, v in live.items() if v["bound"]}
    assert r["producer_cycles"] == len(live)
    assert r["expansions"] == len(exp) and r["bound_cycles"] == len(bound)
    assert len(exp) > 0 and len(bound) > 0
    assert r["p_expand_given_bound"] == pytest.approx(len(exp & bound) / len(bound))
    assert r["p_bound_given_expand"] == pytest.approx(len(exp & bound) / len(exp))
    before = sum(any((t - d, p) in bound for d in (1, 2, 3)) for t, p in exp)
    after = sum(any((t + d, p) in bound for d in (1, 2, 3)) for t, p in exp)
    exp_after = sum(any((t + d, p) in exp for d in (1, 2, 3)) for t, p in bound)
    assert r["p_bound_before_given_expand"] == pytest.approx(before / len(exp))
    assert r["p_bound_after_given_expand"] == pytest.approx(after / len(exp))
    assert r["p_expand_after_given_bound"] == pytest.approx(exp_after / len(bound))
    over = [live[k]["wanted"] - live[k]["headroom"] for k in exp]
    assert r["expansions_with_wanted"] == len(exp)
    assert r["wanted_over_headroom_at_expand"] == pytest.approx(float(np.mean(over)))
    assert r["share_wanted_above_headroom_at_expand"] == pytest.approx(float(np.mean([x > 0 for x in over])))
