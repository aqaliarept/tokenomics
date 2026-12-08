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
CASES = ((3, "calm", False, None), (4, "shocked", True, None), (5, "calm", True, (128, 96, 96)))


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
    for seed, regime, turns, slots in CASES:
        cfg = replace(record.world_config(seed, regime=regime), fund_mechanism="spend_receipts")
        if slots is not None:  # the acceptSlots path of bid_lists.sql (ADR-0075)
            cfg = replace(cfg, accept_slots=slots)
        env = TokenomicsAECEnv(config=cfg, horizon=16, producer_turns=turns)
        fund, burn, probe = fsr.FundProbe(), _Burn(), tr.Probe()
        held: dict = {}
        orig = env.reset

        def reset(*a: Any, _env: Any = env, _f: Any = fund, _b: Any = burn, _o: Any = orig, _h: dict = held,
                  **k: Any) -> Any:
            r = _o(*a, **k)
            _f.attach_system(_env.system)
            _b.attach(_env.system)
            for pid, prod in _env.system.producing_agents.items():  # the claims held at each production's entry
                inner = prod.produce

                def produce(*x: Any, _i: Any = inner, _p: Any = prod, _pid: Any = pid, **y: Any) -> Any:
                    _h[(int(_env.system.cycle_counter), str(_pid))] = (len(_p.reservations), len(_p.pending))
                    return _i(*x, **y)

                prod.produce = produce
            return r

        env.reset = reset  # wrapped before any block: the record is turned on on the env itself
        env.record_events = True
        envs = [env]
        run_episode(env, probe.producing(bl.producing_policy(BAR)), ordering_round_robin, seed=1)
        burn.close()
        key = f"{seed}|{regime}|{turns}|{slots}"
        eid = record.episode_id("bb-test", key)
        rr.write_job(out / "work" / str(eid), eid, rr.job_tables(envs[0], dataset="bb-test", job_key=key, arm="bar",
                                                                  world="w", world_seed=seed, seed=1, horizon=16,
                                                                  seconds=0.0))
        eps[eid] = {"fund": fund, "burn": burn, "probe": probe.summary(), "env": env, "held": held}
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
    con = played["con"]
    slots = {int(e): (b, r) for e, b, r in con.execute(
        "SELECT e.episode_id, json_extract(w.config, '$.acceptSlots[0]'), json_extract(w.config, '$.acceptSlots[1]') "
        "FROM episodes e JOIN world_config w ON w.config_digest = e.config_digest").fetchall()}
    assert sorted(str(b) for b, _ in slots.values()).count("128") == 1  # one world reads its own slots


def test_the_claims_are_counted_from_the_previous_snapshot(played: dict) -> None:
    """bid_lists.sql's `held` rows (reserved and pending from the end-of-cycle c - 1 snapshot) equal the lists each
    producer holds at its production in cycle c, producer-cycle by producer-cycle (the slot thresholds aside)."""
    sql = (AN / "bid_lists.sql").read_text()
    held_sql = sql.split("held AS (", 1)[1].split("\n),\nclaims AS", 1)[0]
    con = played["con"]
    rows = con.execute(f"WITH held AS ({held_sql}) "
                       "SELECT episode_id, cycle, producer, n_res, n_pend FROM held").fetchall()
    got = {(int(e), int(c), str(p)): (int(r), int(n)) for e, c, p, r, n in rows}
    nonzero = 0
    for eid, e in played["eps"].items():
        for (c, pid), (r, n) in e["held"].items():
            if c == 1:
                continue
            assert got.get((eid, c, pid), (0, 0)) == (r, n), (eid, c, pid)
            nonzero += (r + n) > 0
    assert nonzero > 0  # some producer carries claims into a production


def test_fund_idle_equals_the_probes_sums(played: dict) -> None:
    """`fund_idle.sql` (rebuild ruling 63): 1 - sum(granted) / sum(budget) per arm equals the fund probe's sums."""
    rows = _rows(played["con"], "fund_idle.sql")
    assert [r["arm"] for r in rows] == ["bar"]
    budget = sum(c["budget"] for e in played["eps"].values() for c in e["fund"].cyc)
    granted = sum(c["granted"] for e in played["eps"].values() for c in e["fund"].cyc)
    r = rows[0]
    assert int(r["episodes"]) == len(played["eps"]) and int(r["budget"]) == budget and int(r["granted"]) == granted
    assert float(r["idle_share"]) == pytest.approx(1 - granted / budget, rel=1e-12) and 0 < r["idle_share"] < 1
