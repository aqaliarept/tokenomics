"""Enrichments (a) and (c) as queries (rebuild-learned-stack; the events-first rule): `burnt_vs_granted.sql` equals the
fund probe's budget and grants and the burn per buyer (`budget_used.burnt_by_buyer`), cell by cell; `bid_lists.sql`
equals `rb_teacher_read.Probe`'s bid-list and past-the-slots counts per episode. Recorded episodes at 12 producers under
`spend_receipts`, the plain auction and producer turns."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")

from tokenomics.domain.budget_used import burnt_by_buyer, own_orders  # noqa: E402
from tokenomics.env import TokenomicsAECEnv  # noqa: E402
from tokenomics.eval import baselines as bl  # noqa: E402
from tokenomics.eval import rb_fund_signal_read as fsr  # noqa: E402
from tokenomics.eval import rb_teacher_read as tr  # noqa: E402
from tokenomics.eval.events import rb_record as rr  # noqa: E402
from tokenomics.eval.events import record, store  # noqa: E402
from tokenomics.eval.rotation_routers import ordering_round_robin  # noqa: E402
from tokenomics.eval.runner import run_episode  # noqa: E402

AN = Path(store.__file__).parent / "analyses"
BAR = "entity_planner_buyahead_k5_rf5"
CASES = ((3, "calm", False), (4, "shocked", True))


class _Burn:
    """The burn per (cycle, buyer), by `budget_used`'s accounting: the orders held at each fund step, read again at the
    next one (and at the end)."""

    def __init__(self) -> None:
        self.cells: dict[tuple[int, str], int] = {}
        self._held: list = []
        self._c = 0

    def attach(self, sysm: Any) -> None:
        inner = sysm.start_ordering

        def start_ordering() -> Any:
            self.close()
            out = inner()
            self._c, self._held = int(sysm.cycle_counter), own_orders(sysm.orders)
            return out

        sysm.start_ordering = start_ordering

    def close(self) -> None:
        for pid, v in burnt_by_buyer(self._held).items():
            if v:
                self.cells[(self._c, str(pid))] = self.cells.get((self._c, str(pid)), 0) + v
        self._held = []


@pytest.fixture(scope="module")
def played(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("bb")
    segs = rr.Segments(out, "bb-test")
    eps = {}
    for seed, regime, turns in CASES:
        cfg = replace(record.world_config(seed, regime=regime), fund_mechanism="spend_receipts")
        env = TokenomicsAECEnv(config=cfg, horizon=16, producer_turns=turns)
        fund, burn, probe = fsr.FundProbe(), _Burn(), tr.Probe()
        orig = env.reset

        def reset(*a: Any, _env: Any = env, _f: Any = fund, _b: Any = burn, _o: Any = orig, **k: Any) -> Any:
            r = _o(*a, **k)
            _f.attach_system(_env.system)
            _b.attach(_env.system)
            return r

        env.reset = reset  # wrapped before any block: the record is turned on on the env itself
        env.record_events = True
        envs = [env]
        run_episode(env, probe.producing(bl.producing_policy(BAR)), ordering_round_robin, seed=1)
        burn.close()
        key = f"{seed}|{regime}|{turns}"
        eid = record.episode_id("bb-test", key)
        rr.write_job(out / "work" / str(eid), eid, rr.job_tables(envs[0], dataset="bb-test", job_key=key, arm="bar",
                                                                  world="w", world_seed=seed, seed=1, horizon=16,
                                                                  seconds=0.0))
        eps[eid] = {"fund": fund, "burn": burn, "probe": probe.summary(), "env": env}
    segs.close([(e, out / "work" / str(e)) for e in eps])
    segs.finish("0" * 40)
    con = store.connect()
    store.attach_views(con, str(out / "dataset"))
    return {"con": con, "eps": eps}


def _rows(con: Any, name: str) -> list[dict]:
    cur = con.execute((AN / name).read_text())
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def test_burnt_vs_granted_equals_the_probes_cell_by_cell(played: dict) -> None:
    rows = _rows(played["con"], "burnt_vs_granted.sql")
    cells = {(int(r["episode_id"]), int(r["cycle"]), str(r["producer"])): r for r in rows}
    n_burnt = 0
    for eid, e in played["eps"].items():
        sysm = e["env"].system
        pids = list(sysm.producing_agents)
        for i, c in enumerate(e["fund"].cyc):  # FundProbe: one row per cycle and producer, in producer order
            cyc, pid = int(c["c"]), str(pids[i % len(pids)])
            r = cells[(eid, cyc, pid)]
            assert (int(r["budget"]), int(r["granted"])) == (c["budget"], c["granted"]), (eid, cyc, pid)
        for (cyc, pid), v in e["burn"].cells.items():
            assert int(cells[(eid, cyc, pid)]["burnt"]) == v, (eid, cyc, pid)
            n_burnt += 1
        for (e2, cyc, pid), r in cells.items():
            if e2 == eid:
                assert int(r["burnt"]) == e["burn"].cells.get((cyc, pid), 0)
    assert n_burnt > 10  # the equality is not all zero


def test_bid_lists_equal_the_probe_per_episode(played: dict) -> None:
    rows = {int(r["episode_id"]): r for r in _rows(played["con"], "bid_lists.sql")}
    for eid, e in played["eps"].items():
        p, r = e["probe"], rows[eid]
        assert (int(r["max_bid_list"]), int(r["bids_past_slots"]), int(r["claims_past_slots"])) == \
            (p["max_bid_list"], p["bids_past_slots"], p["claims_past_slots"]), eid
        assert p["max_bid_list"] > 0
