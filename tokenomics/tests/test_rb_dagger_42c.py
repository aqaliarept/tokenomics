"""Round C at 42 (`train/rb_dagger_42c.py`, rebuild ruling 77 items 4-6) and the students' accept head
(`train/rb_accept_head.py`): the unfitted head plays the default decision exactly; its stock input is the parallel
input (`eval/stock_net_parallel.py`); the rule's labels; the fit learns the rule's declines; the 42-producer orderer cap
(the superviser's (2)); the plan; the off-plan query."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")

from tokenomics.train import rb_accept_head as H  # noqa: E402
from tokenomics.train import rb_dagger as dg  # noqa: E402
from tokenomics.train import rb_dagger_42c as C  # noqa: E402


def _play(accept: Any, horizon: int = 20) -> Any:
    from tokenomics.env import TokenomicsAECEnv
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval import baselines as bl
    from tokenomics.eval.events import record
    from tokenomics.eval.rotation_routers import ordering_round_robin
    from tokenomics.eval.runner import run_episode

    cfg = replace(record.world_config(3, regime="calm"), fund_mechanism="spend_receipts")
    env = TokenomicsAECEnv(config=cfg, horizon=horizon, producer_turns=True)
    env.record_events = True
    run_episode(env, bl.producing_policy("entity_planner_buyahead_k5_rf5"), ordering_round_robin, seed=1,
                fund_policy=default_fund_policy, accept_policy=accept)
    return env


def test_the_unfitted_head_plays_the_default_decision() -> None:
    from tokenomics.env.producer_turns import default_accept_policy

    pol = H.StudentAccept(H.make_head())
    a = _play(pol)
    b = _play(default_accept_policy)
    assert a.episode_stats["consumer_fulfilled_units"] == b.episode_stats["consumer_fulfilled_units"]
    assert sum(r["composites"] for r in pol.rows) > 0 and sum(r["declined"] for r in pol.rows) == 0


def test_the_inputs_and_labels_match_the_parallel_input_and_the_rule() -> None:
    """On every accept turn of a hand-written play: the slots are the default-accepted composites, the stock input is
    negative exactly where the parallel input declines, and the labels are the rule's declines."""
    from tokenomics.eval.stock_net_accept import stock_net_decision
    from tokenomics.eval.stock_net_parallel import default_composites, parallel_declines
    from tokenomics.env.producer_turns import default_accept_policy

    seen = {"turns": 0, "rule": 0}

    def acc(env: Any, agent: str) -> Any:
        pa = env.system.producing_agents[env._role[agent][1]]
        slots, x = H.bid_inputs(pa)
        assert len(slots) == default_composites(pa) == len(x)
        par = set(parallel_declines(pa))
        assert {j for j, r in zip(slots, x) if r[1] < 0} == par
        y = H.rule_labels(pa, slots)
        assert {j for j, v in zip(slots, y) if v > 0} == set(stock_net_decision(pa)[1])
        seen["turns"] += 1
        seen["rule"] += int(y.sum())
        return default_accept_policy(env, agent)

    _play(acc)
    assert seen["turns"] > 0 and seen["rule"] > 0


def test_the_fit_learns_the_rule_and_saves_every_epoch(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(110_000, H.N_IN)).astype(np.float32)
    y = (x[:, 1] < -0.3).astype(np.float32)  # declines where the stock input is short
    head = H.make_head()
    r = H.fit_accept(head, (x[:100_000], y[:100_000]), (x[100_000:], y[100_000:]), tmp_path)
    assert len(r["epoch_sha256"]) == H.FIT["epochs"] and (tmp_path / f"epoch_{H.FIT['epochs']}.pt").exists()
    assert r["held"][0]["head_decline"] == 0.0  # before the fit it declines nothing
    assert r["held"][r["played_epoch"]]["agree"] > 0.97
    got = H.head_declines(H.load_head(tmp_path / f"epoch_{r['played_epoch']}.pt"), x[100_000:])
    assert np.array_equal(got, H.head_declines(head, x[100_000:]))


def test_the_orderer_cap_strides_across_rounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The 42-producer orderer training records are capped at `ORDERER_CAP_42` of the sample by a fixed stride over
    their job order; producers whole; held worlds whole and apart."""
    monkeypatch.setattr(dg, "SAMPLE", {"producer": 100, "orderer": 100})

    def recs(tag: str, n_or: int, n_pr: int) -> dict:
        return {"producer": [(f"{tag}p{i}", None) for i in range(n_pr)],
                "orderer": [(f"{tag}o{i}", None) for i in range(n_or)]}

    f42 = []
    for i, (w, no) in enumerate((("wA", 40), ("wB", 40), ("wH", 10), ("wC", 40))):
        p = tmp_path / f"{i}.pkl.gz"
        dg.save_records(p, recs(w, no, 5))
        f42.append((w, p))
    monkeypatch.setattr(dg, "aggregate", lambda f12, held: ({"producer": [], "orderer": []},
                                                            {"producer": [], "orderer": []}, {}))
    train, hold, hold42, counts = C.aggregate_c([], f42, {"wH"})
    cap = int(C.ORDERER_CAP_42 * 100)
    assert len(train["orderer"]) == cap == counts["rounds_42"]["orderer_cap"]
    assert counts["rounds_42"]["orderer_before_cap"] == 120
    kept = [x for x, _ in train["orderer"]]
    assert {k[:2] for k in kept} == {"wA", "wB", "wC"}  # spread across the rounds
    assert len(train["producer"]) == 15 and len(hold42["orderer"]) == 10 and len(hold["orderer"]) == 10


def test_the_plan() -> None:
    rj = C.round_jobs(C.D.worlds()["round"])
    assert len(rj) == 16 and all(j["slots"] == [1024, 128, 96] for j in rj)
    j12 = C.jobs12()
    assert len(j12) == 83 and all(j["job_id"].startswith("acc12:s2rule|") for j in j12)
    p = C.size_plan("ccx23", 0)
    assert p["guard_vcpu_h"] == pytest.approx(1.5 * p["estimate_vcpu_h"], abs=2e-3)


def test_the_offplan_table_is_read_by_a_query(tmp_path: Path) -> None:
    from tokenomics.eval.events import driver_tables, record, store
    from tokenomics.eval.events import rb_record as rr

    env = _play(H.StudentAccept(H.make_head()))
    rows = [{"cycle": 1, "producer": p, "bids": 3, "routed": 2, "off_plan": 1, "off_plan_composite": 1,
             "unrouted": 1} for p in list(env.system.producing_agents)[:3]]
    eid = record.episode_id("off-test", "k")
    rr.write_job(tmp_path / "work" / str(eid), eid,
                 rr.job_tables(env, dataset="off-test", job_key="k", arm="a", world="w", world_seed=3, seed=1,
                               horizon=20, seconds=0.0),
                 {"accept_offplan": [dict(r, seq=i) for i, r in enumerate(rows)]})
    segs = rr.Segments(tmp_path, "off-test")
    segs.close([(eid, tmp_path / "work" / str(eid))])
    man = segs.finish("0" * 40)
    assert man["driver_tables"]["schema_version"] == 5 and "schema_v5_sha256" in man["driver_tables"]
    con = store.connect()
    store.attach_views(con, str(tmp_path / "dataset"))
    driver_tables.attach_views(con, str(tmp_path / "dataset"))
    got = C._query(con, "accept_offplan_by_tier.sql")
    for k in ("bids", "routed", "off_plan", "off_plan_composite", "unrouted"):
        assert sum(int(r[k]) for r in got) == sum(r[k] for r in rows)


class _Stop(Exception):
    pass


def test_a_rerun_after_a_killed_fit_skips_the_rollouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The superviser's insurance: a fit killed after the rollouts; a rerun on the same out-dir plays no rollout again
    and runs the fits from the saved records."""
    import contextlib

    from tokenomics.eval.events import rb_record as rr

    calls = {"c": 0, "12": 0, "level": 0, "accept": 0}

    class Segs:
        def __init__(self, *a: Any) -> None:
            pass

        def close(self, *a: Any) -> None:
            pass

    def rec(kind: str) -> Any:
        def f(args: Any) -> dict:
            calls[kind] += 1
            job = args[0]
            return {"job_id": job["job_id"], "dead": False, "labeller": {"solves": 0, "solve_s": 0.0},
                    "records": {"producer": 0, "orderer": 0, "accept": 0}, "accept_declines": 0,
                    "es_episode_id": "1", "es_work": str(tmp_path / "none")}
        return f

    def level(*a: Any, **k: Any) -> dict:
        calls["level"] += 1
        if calls["level"] == 1:
            raise _Stop("killed")  # the first fit dies after the rollouts
        return {"diverged": None}

    def accept_fit(*a: Any, **k: Any) -> dict:
        calls["accept"] += 1
        return {"held": [{}], "played_epoch": 0}

    def gate(*a: Any) -> dict:
        raise _Stop("the gate: past the fits")

    monkeypatch.setattr(rr, "Segments", Segs)
    monkeypatch.setattr(C, "record_c", rec("c"))
    monkeypatch.setattr(C, "record_12", rec("12"))
    monkeypatch.setattr(C.D, "files12", lambda *a: [])
    monkeypatch.setattr(C, "aggregate_c", lambda *a: ({}, {}, {}, {}))
    monkeypatch.setattr(C, "fit_level_c", level)
    monkeypatch.setattr(C.A2, "own_state_heads", contextlib.nullcontext)
    monkeypatch.setattr(C.A2, "load_level", lambda p: (None, None))
    monkeypatch.setattr(C.A2, "save_level", lambda p, a, b: (p.parent.mkdir(parents=True, exist_ok=True),
                                                            p.write_text("m"), "sha")[-1])
    monkeypatch.setattr(C, "accept_sets", lambda *a: {"train": None, "held42": ([], []), "held12": ([], []),
                                                       "held42_tier": [], "held12_tier": []})
    monkeypatch.setattr(C, "head_against_rule", lambda *a: {})
    monkeypatch.setattr(C.H, "fit_accept", accept_fit)
    monkeypatch.setattr(C.H, "save_head", lambda p, h: (p.write_text("h"), "sha")[-1])
    monkeypatch.setattr(C, "play5", gate)
    kw = dict(records_r0=tmp_path, records_r12=tmp_path, records_a=tmp_path, records_b=tmp_path, sizes={}, workers=1,
              source_commit="0" * 40, dry=True, filt={"worlds": 2, "acc12": 2, "gate": 1, "v42": 1, "v12": 1})
    with pytest.raises(_Stop, match="killed"):
        C.run(tmp_path / "out", **kw)
    assert (calls["c"], calls["12"], calls["level"], calls["accept"]) == (2, 2, 1, 0)
    assert '"level_fit"' in (tmp_path / "out" / "phase.json").read_text()
    with pytest.raises(_Stop, match="the gate"):
        C.run(tmp_path / "out", **kw)
    assert (calls["c"], calls["12"], calls["level"], calls["accept"]) == (2, 2, 2, 1)  # rollouts skipped, fits ran


def test_the_reads_play_the_learned_head_never_the_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.eval import rb_accept12_probe as P

    seen = []

    def replaced(policy: Any) -> Any:
        seen.append(policy)
        raise _Stop("captured")

    monkeypatch.setattr(P, "_accept_replaced", replaced)
    monkeypatch.setattr(C.H, "load_head", lambda p: H.make_head())
    with pytest.raises(_Stop):
        C.play5(({}, "m.pt", "h.pt", "/tmp", "v42"))
    assert len(seen) == 1 and type(seen[0]) is H.StudentAccept
    assert not isinstance(seen[0], C.RuleWithLabels)


def test_the_memory_estimate_and_its_line(monkeypatch: pytest.MonkeyPatch) -> None:
    pr = C.prices()
    m = C.memory_estimate(pr)
    assert m["ratio"] > 1.0 and m["peak_mb"] > pr["level_fit_peak_mb"]  # more 42-producer records than round B
    assert m["records_42"]["train"]["orderer"] == int(C.ORDERER_CAP_42 * dg.SAMPLE["orderer"])
    monkeypatch.setattr(C, "MEMORY_LINE_MB", m["peak_mb"] - 1)
    p = C.size_plan()
    assert not p["run"] and not p["memory"]["under_line"]


def test_the_head_check(monkeypatch: pytest.MonkeyPatch) -> None:
    q = [{"episode_id": 1, "composites": 10, "declined": 2}]
    monkeypatch.setattr(C, "_query", lambda con, name: q)
    plays = [{"es_episode_id": "1", "head_composites": 10, "head_declines": 2, "play_key": "a"},
             {"es_episode_id": "2", "head_composites": 0, "head_declines": 0, "play_key": "b"}]
    assert C.head_check(None, plays) == []
    plays[0]["head_declines"] = 3
    assert C.head_check(None, plays) == ["accept_head a: query (10, 2) != row (10, 3)"]


def test_the_head_against_the_rule_by_tier() -> None:
    head = H.make_head()  # unfitted: declines nothing
    x = np.zeros((4, H.N_IN), np.float32)
    y = np.asarray([1, 0, 1, 0], np.float32)
    r = C.head_against_rule(head, x, y, np.asarray(["final", "final", "intermediate", "intermediate"]))
    assert r["rows"] == 4 and r["agree"] == 0.5 and r["head_decline"] == 0.0 and r["rule_decline"] == 0.5
    assert r["by_tier"]["final"] == {"rows": 2, "agree": 0.5, "rule_decline": 0.5, "head_decline": 0.0}
    assert C.head_against_rule(head, x[:0], y[:0], np.zeros(0, dtype=str)) == {"rows": 0}
