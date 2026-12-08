"""`ask_batches.sql` (rebuild-learned-stack ruling 62): the batch form of the producers' input asks as a query over the
event record equals a numpy reading of the same series (the director's scratch script `ask_form_ruling62.py`, the
specification), arm by arm and family by family, on recorded episodes of two arms at 12 producers."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("duckdb")

from tokenomics.env import TokenomicsAECEnv  # noqa: E402
from tokenomics.eval import baselines as bl  # noqa: E402
from tokenomics.eval.events import rb_record as rr  # noqa: E402
from tokenomics.eval.events import record, store  # noqa: E402
from tokenomics.eval.rotation_routers import ordering_round_robin  # noqa: E402
from tokenomics.eval.runner import run_episode  # noqa: E402

AN = Path(store.__file__).parent / "analyses"
# (arm, world name, world seed, regime, producing policy)
CASES = (("bar", "rb-t-ws_loaded-12-calm-001", 3, "calm", "entity_planner_buyahead_k5_rf5"),
         ("bar", "rb-t-sparse_wide-12-calm-002", 4, "shocked", "entity_planner_buyahead_k5_rf5"),
         ("plain", "rb-t-ws_loaded-12-calm-003", 5, "calm", "entity_planner"),
         ("plain", "rb-t-ws_loaded-12-calm-004", 6, "calm", "entity_planner_buyahead_k5_rf5"))


def _family(world: str) -> str:
    return "ws_loaded" if "ws_loaded" in world else ("sparse_wide" if "sparse_wide" in world else "other")


def _numpy_reading(asks: dict[str, dict[tuple[int, str, str, int], float]], worlds: dict[int, str]) -> dict:
    """The script's reading: per arm, a grid of series x the arm's ask cycles (cycle >= 3), then the statistics."""
    out: dict = {}
    for arm, a in asks.items():
        cycles = sorted({c for (_, _, _, c) in a if c >= 3})
        series = sorted({(e, o, p) for (e, o, p, _) in a})
        for fam in ("ws_loaded", "sparse_wide", "other"):
            ss = [s for s in series if _family(worlds[s[0]]) == fam]
            if not ss:
                continue
            xs = [np.array([a.get((*s, c), 0.0) for c in cycles]) for s in ss]
            q = np.concatenate(xs)
            share, ac = [], []
            for x in xs:
                share.append((x > 0).mean())
                if (x > 0).sum() >= 5 and x.std() > 0:
                    ac.append(np.corrcoef(x[:-1], x[1:])[0, 1])
            pos = q[q > 0]
            out[(arm, fam)] = {"rows": len(q), "series": len(ss), "zero_share": (q == 0).mean(), "mean_q": q.mean(),
                               "mean_q_given_ask": pos.mean(), "q_p50": np.percentile(pos, 50),
                               "q_p90": np.percentile(pos, 90), "q_p99": np.percentile(pos, 99),
                               "ask_share_median": float(np.median(share)),
                               "lag1_autocorr_median": float(np.nanmedian(ac)) if ac and not all(map(math.isnan, ac))
                               else None}
    return out


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    out = tmp_path_factory.mktemp("ask-batches")
    asks: dict[str, dict] = {}
    worlds: dict[int, str] = {}
    done = []
    for i, (arm, world, seed, regime, policy) in enumerate(CASES):
        cfg = replace(record.world_config(seed, regime=regime), fund_mechanism="spend_receipts")
        env = TokenomicsAECEnv(config=cfg, horizon=24)
        env.record_events = True
        run_episode(env, bl.producing_policy(policy), ordering_round_robin, seed=1)
        key = f"k{i}"
        eid = record.episode_id("ask-test", key)
        worlds[eid] = world
        a = asks.setdefault(arm, {})
        for cyc in env.event_log:
            for row in cyc:
                if type(row).__name__ == "OrderPlacedRow" and row.kind == "replenishment":
                    k = (eid, str(row.owner), str(row.product), int(row.cycle))
                    a[k] = a.get(k, 0.0) + float(row.quantity)
        t = rr.job_tables(env, dataset="ask-test", job_key=key, arm=arm, world=world, world_seed=seed, seed=1,
                          horizon=24, seconds=0.0)
        rr.write_job(out / "work" / str(eid), eid, t)
        done.append((eid, out / "work" / str(eid)))
    segs = rr.Segments(out, "ask-test")
    segs.close(done)
    segs.finish("0" * 40)
    return out / "dataset", _numpy_reading(asks, worlds)


def test_ask_batches_equals_the_numpy_reading(dataset: tuple[Path, dict]) -> None:
    root, want = dataset
    assert {k[1] for k in want} >= {"ws_loaded", "sparse_wide"} and len({k[0] for k in want}) == 2
    assert any(v["lag1_autocorr_median"] is not None for v in want.values())  # the autocorrelation is exercised
    con = store.connect()
    store.attach_views(con, str(root))
    cur = con.execute((AN / "ask_batches.sql").read_text())
    cols = [d[0] for d in cur.description]
    got = {(r["arm"], r["family"]): r for r in (dict(zip(cols, row)) for row in cur.fetchall())}
    assert set(got) == set(want)
    for k, w in want.items():
        for f, v in w.items():
            g = got[k][f]
            if v is None:
                assert g is None, (k, f, g)
            else:
                assert g == pytest.approx(float(v), rel=1e-9, abs=1e-12), (k, f, g, v)


def test_the_query_text_is_used_unchanged() -> None:
    """The script's reading pins the grid: the arm's ask cycles from 3 on, the replenishment orders only."""
    sql = (AN / "ask_batches.sql").read_text()
    assert "kind = 'replenishment'" in sql and "cycle >= 3" in sql and "asks >= 5" in sql
