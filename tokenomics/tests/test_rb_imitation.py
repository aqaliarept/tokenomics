"""The rebuilt stack's networks and imitation (rebuild-learned-stack D2, D8.1, task 1.2; notes/1.2.md)."""

from __future__ import annotations

import json
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from tokenomics.train import m6_gnn as g  # noqa: E402
from tokenomics.train import rb_nets as rn  # noqa: E402


def _market_env(horizon: int = 4) -> Any:
    from tokenomics.eval.joint_stack import joint_stack_env
    from tokenomics.eval.market_env import enable_market_view
    from tokenomics.train import rb_worlds as rb

    e = rb.train_list({12: {"ws_loaded": (1, 0)}})[0]
    env = enable_market_view(joint_stack_env(e.config(), horizon))
    env.reset(seed=e.episode_seeds[0])
    return env


def test_the_v5_producer_net_reads_the_market_view_and_keeps_the_m6_heads() -> None:
    env = _market_env()
    pid = sorted(env.system.producing_agents)[0]
    f = g.features_for(env.system.producer_entity_view(pid), g.producer_context(env, pid), g.FEATURES_V5)
    assert {k: f[k].shape[1] for k in rn.V5_DIMS} == rn.V5_DIMS
    net = rn.RbProducerNet()
    gates, frac = net(f)
    assert gates.shape == (3,) and frac.shape == (len(f["inputs"]),) and bool(((frac > 0) & (frac < 1)).all())
    assert net.embed(f).shape == (4 * g.HIDDEN,)
    net.add_turn_heads()
    assert net.turn is not None
    with pytest.raises(NotImplementedError):
        g.ProducerGNN(features=g.FEATURES_V5)  # m6_gnn is not edited: v5 is this class's


def test_the_orderer_scores_each_edge_with_its_size_against_makeable() -> None:
    from tokenomics.eval.rotation_routers import _slots

    env = _market_env(horizon=3)
    net = rn.RbOrdererNet()
    seen = 0
    for agent in env.agent_iter():
        if env.terminations.get(agent) or env.truncations.get(agent):
            env.step(None)
            continue
        role, aid = env._role[agent]
        if role == "order" and env.system.cycle_counter >= 1:
            slots = _slots(env, agent)
            if slots:
                view = env.system.product_stream_view(aid)
                f = g.orderer_features(view, slots, env.spec_.producer_ids)
                f["edge"] = rn.orderer_edges(view, slots, f)
                out = net(f)
                assert [len(x) for x in out] == [len(el) for el in f["elig"]]
                assert all(e.shape == (len(el), rn.EDGE_DIM) for e, el in zip(f["edge"], f["elig"]))
                seen += 1
        env.step(env.action_space(agent).sample() * 0)
    assert seen


def test_the_edge_feature_reads_the_ordering_agents_view_only() -> None:
    """Ruling 13: `orderer_edges` takes the ordering agent's own view (its backlog and producer rows), nothing of the
    system: a bare view stand-in gives the same edges."""
    import inspect
    from types import SimpleNamespace

    assert list(inspect.signature(rn.orderer_edges).parameters) == ["view", "slots", "feats"]
    view = SimpleNamespace(backlog=[SimpleNamespace(order_id="o1", unresolved_quantity=6)],
                           producer_products={"p1": SimpleNamespace(makeable_qty_now=3),
                                              "p2": SimpleNamespace(makeable_qty_now=0)})
    feats = {"elig": [[0, 1]], "pids": ["p1", "p2"]}
    edges = rn.orderer_edges(view, [(0, "o1", 6, [0, 1])], feats)
    assert edges[0].shape == (2, rn.EDGE_DIM)
    assert edges[0][:, 0].tolist() == pytest.approx([float(g.slog1p(__import__("numpy").array([2.0]))[0]),
                                                     float(g.slog1p(__import__("numpy").array([6.0]))[0])])


def test_the_reading_is_faithful_unless_units_or_a_guard_fall() -> None:
    from tokenomics.train import rb_imitation as im

    def row(stack: str, arm: str, world: str, ep: int, rep: int, units: float, full: int = 9, dead: bool = False
            ) -> dict:
        return {"stack": stack, "arm": arm, "world": world, "size": "12", "episode": str(ep), "replicate": str(rep),
                "units": str(units), "dead": "true" if dead else "false", "r_start": "1.0", "r_end": "1.0",
                "consumer_fill_rate": '{"c0": 1.0}', "orders_placed": "10", "orders_full": str(full),
                "holding_units_per_cycle": "1.0"}

    rows = []
    for stack in im.STACKS:
        for w in range(4):
            for ep in (1, 2):
                rows.append(row(stack, "teacher", f"w{w}", ep, 0, 100 + w))
                rows.append(row(stack, stack, f"w{w}", ep, 0, 100 + w + (0.1 if ep == 1 else -0.1)))
                rows.append(row(stack, stack + im.DEF, f"w{w}", ep, 0, 80 + w + ep))
    doc = im.reading(rows, [12])
    assert {s: v["reading"] for s, v in doc["stacks"].items()} == {s: im.FAITHFUL for s in im.STACKS}
    split = "rb_imit_split"
    bad = [r if not (r["stack"] == split and r["arm"] == split) else {**r, "orders_full": "5"} for r in rows]
    d2 = im.reading(bad, [12])["stacks"][split]
    assert d2["reading"] == im.NOT_FAITHFUL and "full_order_share" in d2["failing"][0]
    assert doc["stacks"][split]["sizes"]["12"][split + im.DEF]["deciding"] is False


def test_the_imitation_pre_registration_matches_the_code() -> None:
    from tokenomics.train import rb_imitation as im

    assert im.prereg_problems() == []


def _timing(price12: float = 10.0, price42: float = 100.0, rss: float = 1000.0, fit: float = 0.0) -> dict:
    kinds = {f"{ph}/{z}/{fam}/{arm}": (price12 if z == 12 else price42)
             for ph in ("record", "monitor") for z, fams in ((12, ("ws_loaded", "sparse_wide")),
                                                              (42, ("ws_loaded", "ws_wide", "sparse_wide")))
             for fam in fams for arm in (("teacher",) if ph == "record" else ("teacher", "learned"))}
    return {"price_s": kinds, "rss_mb": {k: rss for k in kinds}, "fit_s_per_decision": fit, "fit_rss_mb": 500.0}


def _counts(rec12: int, rec42: int, mon12: int, mon42: int, worlds42: int, dec12: int = 0) -> dict:
    return {"jobs": {"record/12/ws_loaded/teacher": rec12, "record/42/ws_wide/teacher": rec42,
                     "monitor/12/ws_loaded/learned": mon12, "monitor/42/ws_wide/teacher": mon42},
            "42_worlds": worlds42, "decisions": {"12": dec12, "42": 0}}


def test_the_size_rule_cuts_42_training_then_the_second_42_monitor_replicate() -> None:
    """notes/1.2.md: cuts in order train@42 36 -> 24 -> 12, then the 42 monitor's second replicate; 12 never; below
    the floor `run` is false."""
    from tokenomics.train import rb_imitation as im

    roomy = im.size_plan(_timing(), _counts(10, 12, 10, 24, 6), 0.0, 8)
    assert roomy["run"] and roomy["cuts"] == [] and roomy["monitor_reps_42"] == [0, 1]
    tight = im.size_plan(_timing(), _counts(100, 1200, 100, 6000, 48), 0.0, 8)
    assert tight["cuts"][:3] == ["train@42:36", "train@42:24", "train@42:12"]
    assert tight["cuts"][-1] == "monitor@42:replicate1" and tight["monitor_reps_42"] == [0]
    assert tight["run"] is False and tight["prereg_sha256"] == im.PREREG_SHA256


def test_the_size_rule_picks_the_cheapest_type_within_the_load_width_and_memory() -> None:
    """Ruling 20 for stage 1: each class priced by its loaded wall; wall = per stack max(record / W, longest) + fit +
    max(monitor / W, longest) + setup; billed on each dedicated type, the least chosen, within the load width; W capped
    by memory (85% of RAM over the largest job's peak); the fit is serial."""
    from tokenomics.eval.plan_ceiling_read import CCX_TYPES
    from tokenomics.train import rb_imitation as im

    c = _counts(200, 0, 200, 0, 0, dec12=3600)
    plan = im.size_plan(_timing(fit=1.0), c, 0.0, 4)
    assert CCX_TYPES[plan["type"]] <= 4 and plan["max_vcpu"] == 4
    rec, mon = 200 * 10.0, 200 * 10.0
    want = {t: (sum(max(rec / 2 / v, 10.0) for _ in range(2)) + 3600 + max(mon / v, 10.0) + im.SETUP_S) * v / 3600
            for t, v in CCX_TYPES.items() if v <= 4}
    assert plan["type"] == min(want, key=want.get) and plan["estimate_vcpu_h"] == pytest.approx(min(want.values()))
    big = im.size_plan(_timing(rss=5000.0), _counts(10, 0, 10, 0, 0), 0.0)  # 5 GB jobs: ccx13 (8 GB) holds 1
    assert big["workers"] == min(CCX_TYPES[big["type"]], int({"ccx13": 8, "ccx23": 16, "ccx33": 32, "ccx43": 64,
                                                             "ccx53": 128, "ccx63": 192}[big["type"]] * 1024 * 0.85
                                                            // 5000))
    with pytest.raises(ValueError, match="priced no job"):
        im.size_plan({**_timing(), "price_s": {}}, c, 0.0)


def test_job_classes_and_counts() -> None:
    from tokenomics.train import rb_imitation as im

    job = {"arm": "rb_imit_split_def", "size": 42, "entry": {"family": "ws_wide"}}
    assert im.kind_of(job, "monitor") == "monitor/42/ws_wide/learned"
    assert im.kind_of({**job, "arm": "teacher"}, "record") == "record/42/ws_wide/teacher"


def test_records_and_rows_resume_after_a_kill(tmp_path) -> None:
    """Ruling 20: each record job is saved as it completes and a rerun plays only the missing ones; monitor rows are
    one write per job, a last line cut by a kill is dropped and a bad line before it raises."""
    from tokenomics.train import rb_imitation as im

    job = {"job_id": "rb_imit_split|teacher|w|1|0", "stack": "rb_imit_split"}
    assert not im._rec_path(tmp_path, job).exists()
    im._save_rec(tmp_path, job, {"job": job["job_id"], "producer": [1], "orderer": [], "accept": [], "row": {}})
    assert im._rec_path(tmp_path, job).exists() and not im._rec_path(tmp_path, job).with_suffix(".tmp").exists()
    rows = tmp_path / "monitor_rows.jsonl"
    im._append_row(rows, {"job_id": "a"})
    with rows.open("a") as fh:
        fh.write('{"job_id": "b", "un')
    assert [r["job_id"] for r in im._read(rows)] == ["a"]
    rows.write_text('{bad\n{"job_id": "a"}\n')
    with pytest.raises(ValueError):
        im._read(rows)


def test_a_resume_with_other_pins_is_refused(tmp_path) -> None:
    from tokenomics.train import rb_imitation as im

    (tmp_path / "run.json").write_text(json.dumps({"format": im.FORMAT, "pins": {"horizon": 100}}))
    with pytest.raises(ValueError, match="other pins"):
        im.run(tmp_path, [], [], horizon=12, workers=1, epochs=1, dry_run=True, log=lambda s: None)


def test_the_reading_reports_held_stock_and_names_the_lines() -> None:
    """Ruling 17: held stock per arm and size against the teacher, never deciding; reading.json names v2's X / Y."""
    from tokenomics.train import rb_imitation as im

    rows = []
    for stack in im.STACKS:
        for w in range(3):
            for arm, held in (("teacher", 10.0), (stack, 14.0 + w), (stack + im.DEF, 10.0)):
                rows.append({"stack": stack, "arm": arm, "world": f"w{w}", "size": "12", "episode": "1",
                             "replicate": "0", "units": "100", "dead": "false", "r_start": "1.0", "r_end": "1.0",
                             "consumer_fill_rate": '{"c0": 1.0}', "orders_placed": "10", "orders_full": "9",
                             "holding_units_per_cycle": str(held)})
    doc = im.reading(rows, [12])
    h = doc["stacks"]["rb_imit_split"]["sizes"]["12"]["rb_imit_split"]["held_stock"]
    assert h["mean"] == pytest.approx(5.0) and h["deciding"] is False
    assert doc["stacks"]["rb_imit_split"]["reading"] == im.FAITHFUL
    assert set(doc["lines"]) >= {"run_down_x", "starvation_y", "side_effect_params"}
    assert "held stock" in im.result_skeleton(doc, {})


def test_a_resume_with_other_samples_is_refused(tmp_path) -> None:
    """Review fix 3: a samples pickle that is not the one run.json records is refused."""
    from tokenomics.train import rb_imitation as im

    pins = {"horizon": 12, "epochs": 1, "dry_run": True, "train_per_size": {}, "monitor_reps_42": [0, 1]}
    (tmp_path / "run.json").write_text(json.dumps({"format": im.FORMAT, "pins": pins,
                                                   "samples": {"rb_imit_split": "0" * 64}}))
    (tmp_path / "local").mkdir(exist_ok=True)
    (tmp_path / "local" / "samples_rb_imit_split.pkl").write_bytes(b"other")
    with pytest.raises(ValueError, match="not the samples run.json records"):
        im.run(tmp_path, [], [], horizon=12, workers=1, epochs=1, dry_run=True, log=lambda s: None)
