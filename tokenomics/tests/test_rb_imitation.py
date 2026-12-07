"""The rebuilt stack's networks and imitation (rebuild-learned-stack D2, D8.1, task 1.2; notes/1.2.md)."""

from __future__ import annotations

import json

import numpy as np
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
    return {"price_s": kinds, "rss_mb": {k: rss for k in kinds}, "fit_s_per_decision_epoch": fit / 20,
            "load_s_per_decision": 0.0, "fit_rss_mb": 500.0,
            "decisions_per_job": {k: 1800 for k in kinds if k.startswith("record/")},
            "decisions_per_job_kind": {k: {"producer": 400, "orderer": 1000, "accept": 400}
                                       for k in kinds if k.startswith("record/")},
            "memory": {"base_mb": 400.0, "mb_per_decision": 0.003, "norm_picked": 1400}}


def _counts(rec12: int, rec42: int, mon12: int, mon42: int, worlds42: int) -> dict:
    return {"jobs": {"record/12/ws_loaded/teacher": rec12, "record/42/ws_wide/teacher": rec42,
                     "monitor/12/ws_loaded/learned": mon12, "monitor/42/ws_wide/teacher": mon42},
            "42_worlds": worlds42}


def test_ruling_25s_plan_trains_on_12_only_and_monitors_42_once() -> None:
    """Ruling 25: no 42-producer training world, the 42 monitor with one replicate, no cut; a plan whose 1.5 x
    estimate does not fit the allowance less what is billed says `run: false` and names stop, room and billed (ruling
    28); the held-out evaluation is priced."""
    from tokenomics.train import rb_imitation as im

    assert im.PLAN_TRAIN_42 == 0 and im.PLAN_MONITOR_REPS_42 == ()
    assert im.MONITOR42_REPS == (0,)  # ruling 27: 42 is the second mode
    roomy = im.size_plan(_timing(), _counts(10, 12, 10, 24, 6), 0.0, 8, allowance=27.0)
    assert roomy["run"] and roomy["cuts"] == [] and roomy["train_worlds_42"] == 0 and roomy["monitor_reps_42"] == []
    assert roomy["decisions"] == 10 * 1800  # the 42-producer record jobs are not trained on
    tight = im.size_plan(_timing(), _counts(20000, 1200, 20000, 6000, 48), 0.0, 8, allowance=27.0)  # the 12 part alone too big
    assert tight["run"] is False and tight["cuts"] == [] and tight["prereg_sha256"] == im.PREREG_SHA256
    assert tight["reason"] == (f"stop {tight['stop_vcpu_h']:.3f} vCPU-h > room 27.000 = allowance 27.0 - billed 0.0")
    assert roomy["reason"] is None and roomy["allowance_vcpu_h"] == 27.0 and roomy["room_vcpu_h"] == 27.0
    billed = im.size_plan(_timing(), _counts(10, 12, 10, 24, 6), 26.99, 8, allowance=27.0)
    assert billed["run"] is False and billed["room_vcpu_h"] == pytest.approx(0.01) and "billed 26.99" in billed["reason"]
    t = _timing() | {"heldout_s_per_decision": 0.01}
    c = _counts(10, 0, 10, 0, 0)
    c["jobs"]["monitor/12/ws_loaded/teacher"] = 8  # 8 teacher monitor jobs: 4 at replicate 0 are held out
    a, b = im.size_plan(_timing(), c, 0.0, allowance=27.0), im.size_plan(t, c, 0.0, allowance=27.0)
    assert b["heldout_decisions"] == 4 * 1800 and b["fit_s"] == pytest.approx(a["fit_s"] + 4 * 1800 * 20 * 0.01)


def test_the_size_rule_picks_the_cheapest_type_within_the_load_width_and_memory() -> None:
    """Ruling 20 for stage 1: each class priced by its loaded wall; wall = per stack max(record / W, longest) + fit +
    max(monitor / W, longest) + setup; billed on each dedicated type, the least chosen, within the load width; W capped
    by memory (85% of RAM over the largest job's peak); the fit is serial."""
    from tokenomics.eval.plan_ceiling_read import CCX_TYPES
    from tokenomics.train import rb_imitation as im

    c = _counts(2, 0, 200, 0, 0)  # 2 record jobs x 1800 measured decisions = 3600 decisions, 1 s each
    plan = im.size_plan(_timing(fit=1.0), c, 0.0, 4, allowance=27.0)
    assert plan["decisions"] == 3600
    assert CCX_TYPES[plan["type"]] <= 4 and plan["max_vcpu"] == 4
    rec, mon = 2 * 10.0, 200 * 10.0
    # the two stacks' fits run in parallel processes (one per stack): the fit's wall is half its serial seconds
    want = {t: (sum(max(rec / 2 / v, 10.0) for _ in range(2)) + 3600 / 2 + max(mon / v, 10.0) + im.SETUP_S) * v / 3600
            for t, v in CCX_TYPES.items() if v <= 4}
    assert plan["type"] == min(want, key=want.get) and plan["estimate_vcpu_h"] == pytest.approx(min(want.values()))
    big = im.size_plan(_timing(rss=5000.0), _counts(10, 0, 10, 0, 0), 0.0, allowance=27.0)  # 5 GB jobs: ccx13 (8 GB) holds 1
    assert big["workers"] == min(CCX_TYPES[big["type"]], int({"ccx13": 8, "ccx23": 16, "ccx33": 32, "ccx43": 64,
                                                             "ccx53": 128, "ccx63": 192}[big["type"]] * 1024 * 0.85
                                                            // 5000))
    with pytest.raises(ValueError, match="priced no job"):
        im.size_plan({**_timing(), "price_s": {}}, c, 0.0, allowance=27.0)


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


def test_the_fit_processes_hold_their_stride_samples_and_a_type_that_cannot_is_run_false() -> None:
    """The random-access fit: each fit process peaks while its normalisers' stride samples are held (every
    n // norm_decisions-th producer and orderer decision of one stack), the stacks' processes run together, and the
    parent holds the largest record job's result while it saves it; a type whose 85% RAM does not hold that is
    skipped; when none within the width does, the plan says `run: false` (exit 3), never a refusal."""
    from tokenomics.train import rb_imitation as im

    t = _timing()
    small = im.size_plan(t, _counts(10, 0, 10, 0, 0), 0.0, allowance=27.0)  # per stack 2,000 producer + 5,000 orderer, stride 1
    assert small["fit_process_mb"] == pytest.approx(400.0 + 0.003 * 7000)
    assert small["record_parent_mb"] == pytest.approx(400.0 + 0.003 * 1800)
    many = im.size_plan(t, _counts(1000, 0, 10, 0, 0), 0.0, allowance=27.0)  # 200,000 / 500,000 per stack: strides 4 / 10
    assert many["fit_process_mb"] == pytest.approx(400.0 + 0.003 * 100_000)
    t["memory"] = t["memory"] | {"mb_per_decision": 1.0}  # 100 GB of stride samples: no type within 4 vCPU
    no = im.size_plan(t, _counts(1000, 0, 10, 0, 0), 0.0, 4, allowance=27.0)
    assert no["run"] is False and no["type"] is None and "holds" in no["reason"]
    with pytest.raises(ValueError, match="measured no decisions"):
        im.size_plan({**t, "decisions_per_job": {}}, _counts(10, 0, 10, 0, 0), 0.0, allowance=27.0)


def test_the_size_mode_exits_3_when_no_type_holds_the_fit(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review fix 3 of 1.3's size step: a memory refusal reaches the superviser as exit 3 (`run: false`), not 2."""
    from tokenomics.train import rb_imitation as im

    t = _timing() | {"load_measured": True, "load_workers": 4, "host": {"server_type": "ccx23", "cpu": "x"}}
    t["memory"] = t["memory"] | {"mb_per_decision": 1.0}
    (tmp_path / "timing.json").write_text(json.dumps(t))
    monkeypatch.setattr(im, "counts_of", lambda js, horizon: _counts(1000, 0, 10, 0, 0))
    monkeypatch.setattr(im, "jobs", lambda *a, **k: {"record": [], "monitor": []})
    import tokenomics.train.rb_worlds as rw

    monkeypatch.setattr(rw, "train_list", lambda: [])
    monkeypatch.setattr(im, "entries_of", lambda p: [])
    monkeypatch.setattr(im, "prereg_problems", lambda: [])
    valid = tmp_path / "valid.json"
    valid.write_text("{}")
    code = im.main(["--mode", "size", "--valid", str(valid), "--out-dir", str(tmp_path), "--billed-vcpu-h", "0",
                    "--allowance-vcpu-h", "27", "--source-commit", "0" * 40])
    assert code == 3 and json.loads((tmp_path / "size.exit").read_text())["exit_code"] == 3


def test_an_append_after_a_cut_line_resumes_to_valid_rows(tmp_path) -> None:
    """Review fix 1: a kill mid-line leaves a fragment; the next append truncates it away, so every row reads."""
    from tokenomics.train import rb_imitation as im

    rows = tmp_path / "monitor_rows.jsonl"
    im._append_row(rows, {"job_id": "a"})
    with rows.open("a") as fh:
        fh.write('{"job_id": "b", "un')
    im._append_row(rows, {"job_id": "b"})
    im._append_row(rows, {"job_id": "c"})
    assert [r["job_id"] for r in im._read(rows)] == ["a", "b", "c"]
    rows.write_text('{"job_id": "x", "cut')  # a fragment with no newline at all
    im._append_row(rows, {"job_id": "y"})
    assert [r["job_id"] for r in im._read(rows)] == ["y"]


def _tiny_samples(horizon: int = 12) -> dict:
    """The samples of one recorded 12-producer `ws_loaded` T episode (producer views with and without input rows,
    accept turns with claims and without bids, orderer slots)."""
    from tokenomics.train import rb_imitation as im
    from tokenomics.train import rb_worlds as rw

    e = next(x for x in rw.train_list() if x.size == 12 and x.family == "ws_loaded")
    return im.record_job(im.jobs([e], [], horizon)["record"][0])


def _equivalence_batch(rec: dict) -> dict:
    """A minibatch covering the shapes the batched forwards must get right: producer views with and without input
    rows; accept turns with claims, and one without bids; orderer views, one with a single-eligible slot (built by
    trimming a slot: recorded orderer samples always have some slot with more than one eligible producer)."""
    from tokenomics.train import rb_nets as rn

    prod = [x for x in rec["producer"] if x[0]["input"].shape[0] == 0][:8] + \
        [x for x in rec["producer"] if x[0]["input"].shape[0]][:24]
    acc = [x for x in rec["accept"] if x[1]["claim"].shape[0]][:16] + \
        [x for x in rec["accept"] if x[1]["bid"].shape[0] == 0][:2] + \
        [x for x in rec["accept"] if x[1]["bid"].shape[0] and not x[1]["claim"].shape[0]][:14]
    orde = list(rec["orderer"][:30])
    f, ys = orde[0]
    k = next(i for i, el in enumerate(f["elig"]) if len(el) > 1)
    base = {key: v for key, v in f.items() if key not in ("elig_ix", "elig_n", "edge_cat")}
    base["elig"] = [list(el[:1]) if i == k else list(el) for i, el in enumerate(f["elig"])]
    base["edge"] = [np.asarray(e)[:1] if i == k else e for i, e in enumerate(f["edge"])]
    orde[0] = (rn.orderer_arrays(base), [np.asarray(y)[:1] if i == k else y for i, y in enumerate(ys)])
    assert any(x[0]["input"].shape[0] == 0 for x in prod) and any(x[1]["claim"].shape[0] for x in acc)
    assert any(x[1]["bid"].shape[0] == 0 for x in acc) and any(len(el) == 1 for el in orde[0][0]["elig"])
    return {"producer": prod, "orderer": orde, "accept": acc}


def test_the_batched_losses_and_gradients_equal_the_per_sample_loop() -> None:
    """Option (a): one forward per minibatch and kind equals the per-sample loop up to the order of float sums: every
    loss within 1e-6 relative, the whole gradient within 1e-6 relative (L2). Per-parameter relative is not used: the
    softmax and pair losses are shift-invariant, so two biases have an exact gradient of 0 and both values are float
    noise there (`om.out.bias`, `turn.out.claim.bias`). The records' index arrays (lever 2) collate exactly what the
    lists do."""
    import torch

    from tokenomics.train import rb_imitation as im

    rec = _tiny_samples()
    full = _equivalence_batch(rec)
    torch.manual_seed(0)
    pm, om = im.rn.RbProducerNet(), im.rn.RbOrdererNet()
    pm.add_turn_heads()
    pm.norm.fit([f for f, _ in rec["producer"]])
    om.norm.fit([f for f, _ in rec["orderer"]])
    params = list(pm.parameters()) + list(om.parameters())

    def run(fn, batch):  # noqa: ANN001, ANN202
        for p in params:
            p.grad = None
        ls = fn(pm, om, batch)
        sum(ls.values()).backward()
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in params])
        return {k: float(v.detach()) for k, v in ls.items()}, g

    l1, g1 = run(im.losses, full)
    l2, g2 = run(im.losses_batched, full)
    for k in l1:
        assert abs(l1[k] - l2[k]) <= 1e-6 * max(1.0, abs(l1[k])), k
    assert float((g1 - g2).norm() / g1.norm()) <= 1e-6
    strip = {"producer": [({k: v for k, v in f.items() if not k.endswith("_ix")}, y) for f, y in full["producer"]],
             "orderer": [({k: v for k, v in f.items() if k not in ("elig_ix", "elig_n", "edge_cat")}, y)
                         for f, y in full["orderer"]],
             "accept": [({k: v for k, v in f.items() if not k.endswith("_ix")},
                         {k: v for k, v in t.items() if not k.endswith("_ix")}, y) for f, t, y in full["accept"]]}
    assert all("prod_cap_ix" in f for f, _ in full["producer"]) and all("elig_ix" in f for f, _ in full["orderer"])
    l3, g3 = run(im.losses_batched, strip)
    assert l3 == l2 and torch.equal(g3, g2)


def _records(tmp_path, rec: dict, parts: int, stack: str = "rb_imit_split") -> list:
    from tokenomics.train import rb_imitation as im

    paths = []
    for i in range(parts):
        job = {"job_id": f"{stack}|teacher|w|{i}|0", "stack": stack}
        im._save_rec(tmp_path, job, {"job": job["job_id"], **{k: rec[k][i::parts] for k in im.KINDS}, "row": {}})
        paths.append(im._rec_path(tmp_path, job))
    return paths


def test_the_random_access_fit_is_the_in_memory_fit(tmp_path) -> None:
    """The review of 08637987: the fit keeps the per-sample method's global permutation per kind, steps and seeds,
    reading each minibatch by index. Records split over several files give the same weights, bit for bit, as the
    same decisions held in memory (same order), after several epochs; the index matches its data; a changed byte
    in a record's index is found."""
    import torch

    from tokenomics.train import rb_imitation as im

    rec = _tiny_samples(6)
    paths = _records(tmp_path, rec, 3)
    cnt = [im._rec_counts(p) for p in paths]
    assert [c for c in cnt] == [{k: len(rec[k][i::3]) for k in im.KINDS} for i in range(3)]
    assert all(not im._rec_problems(p) for p in paths)
    st = im.RecStore(paths)
    mem = {k: [x for i in range(3) for x in rec[k][i::3]] for k in im.KINDS}  # the records' global job order
    a = im.fit_store(st, epochs=3, batch=16)
    st.close()
    b = im.fit_store(im.MemoryStore(mem), epochs=3, batch=16)
    flat = lambda r: torch.cat([p.detach().flatten() for p in list(r[0].parameters()) + list(r[1].parameters())])  # noqa: E731
    assert torch.equal(flat(a), flat(b)) and a[2]["steps_per_epoch"] == b[2]["steps_per_epoch"]
    p0 = paths[0].with_suffix(".dec")
    p0.write_bytes(p0.read_bytes() + b"x")
    assert im._rec_problems(paths[0])


def test_a_resume_on_other_records_is_refused(tmp_path) -> None:
    """The review of 08637987: run.json's samples digest for a stack, once written, refuses other records."""
    from types import SimpleNamespace

    from tokenomics.train import rb_imitation as im

    e = SimpleNamespace(id="w", size=12, regime="calm", family="ws_loaded", episode_seeds=[7],
                        fund_mechanism=None, partial_delivery=None, to_dict=lambda: {"family": "ws_loaded"})
    for j in im.jobs([e], [], 12)["record"]:
        im._save_rec(tmp_path, j, {"job": j["job_id"], "producer": [], "orderer": [], "accept": [], "row": {}})
    pins = {"horizon": 12, "epochs": 1, "dry_run": True, "train_per_size": {}, "monitor_reps_42": [0, 1]}
    (tmp_path / "run.json").write_text(json.dumps({"format": im.FORMAT, "pins": pins,
                                                   "samples": {s: "0" * 64 for s in im.STACKS}}))
    with pytest.raises(ValueError, match="not the ones run.json records"):
        im.run(tmp_path, [e], [], horizon=12, workers=1, epochs=1, dry_run=True, log=lambda s: None)


def test_the_stacks_fit_in_parallel_processes_as_they_fit_serially(tmp_path) -> None:
    """Lever 1: one process per stack, single-threaded torch, the same seeds: the same checkpoints as a serial fit."""
    from tokenomics.train import rb_imitation as im

    rec = _tiny_samples(6)
    (tmp_path / "serial").mkdir()
    (tmp_path / "par").mkdir()
    tasks = [(stack, [str(p) for p in _records(tmp_path, rec, 2, stack)], 1, str(tmp_path / "serial" / f"m_{stack}.pt"))
             for stack in im.STACKS]
    serial = im.fit_stacks(tasks, 1)  # same file names in both (torch's archive records the file's stem)
    par = im.fit_stacks([t[:3] + (str(tmp_path / "par" / f"m_{t[0]}.pt"),) for t in tasks], 2)
    assert {k: v["models_sha256"] for k, v in serial.items()} == {k: v["models_sha256"] for k, v in par.items()}


def test_the_heldout_teacher_rows_and_records_and_the_reported_section(tmp_path) -> None:
    """Ruling 25: a teacher monitor job played through `record_job` gives `play_job`'s row; the held-out loss per head
    is computed each epoch without changing the fit; the input head's fidelity splits by whether the teacher's
    fraction moved since the producer's previous cycle; the reported section names the 42 transfer reading."""
    import torch

    from tokenomics.train import rb_imitation as im
    from tokenomics.train import rb_worlds as rw

    e = next(x for x in rw.train_list() if x.size == 12 and x.family == "ws_loaded")
    j = next(x for x in im.jobs([], [e], 6)["monitor"] if x["arm"] == "teacher" and x["replicate"] == 0)
    rec = im.record_job(j)
    assert {k: v for k, v in im.play_job(j).items() if k != "seconds"} == rec["row"]
    im._save_rec(tmp_path, j, rec, "heldout")
    held = im.RecStore([im._rec_path(tmp_path, j, "heldout")])
    train = _tiny_samples(6)
    a = im.fit_store(im.MemoryStore(train), epochs=2, batch=16)
    b = im.fit_store(im.MemoryStore(train), epochs=2, batch=16, heldout=held)
    flat = lambda r: torch.cat([p.detach().flatten() for p in list(r[0].parameters()) + list(r[1].parameters())])  # noqa: E731
    assert torch.equal(flat(a), flat(b)) and len(b[2]["heldout_curve"]) == 2
    assert set(b[2]["heldout_curve"][0]) == {"gates", "inputs", "orderer", "accept", "priority"}
    fid = im.input_fidelity(b[0], held, 12)
    assert set(fid) == {"moved", "unchanged"} and fid["moved"]["decisions"] + fid["unchanged"]["decisions"] > 0
    held.close()
    rep = im.reported({"s": {"curve": [{"gates": 1.0}], "heldout_curve": [{"gates": 2.0}], "input_fidelity": fid}},
                      {12: 1, 42: 0})
    assert rep["deciding"] is False and "transfer reading" in rep["note_42"]
    assert im.reported({}, None)["note_42"] is None


def test_the_size_rule_prices_each_record_class_at_its_own_rate_and_the_fit_process_at_its_own_base() -> None:
    """Per-class compute, reads and held-out rates when the timing has them (a 12-only plan is not priced at a rate
    blended with 42-producer records); a fit process starts from its own measured base, not the parent's."""
    from tokenomics.train import rb_imitation as im

    t = _timing(fit=20.0)  # blend: 1 s per decision-epoch
    c = _counts(10, 0, 10, 0, 0)
    blended = im.size_plan(t, c, 0.0, allowance=27.0)
    t2 = t | {"fit_by_class": {"record/12/ws_loaded/teacher": {"compute_s_per_decision_epoch": 0.25,
                                                                 "load_s_per_decision": 0.0,
                                                                 "heldout_s_per_decision": 0.0}}}
    per = im.size_plan(t2, c, 0.0, allowance=27.0)
    assert per["fit_s"] == pytest.approx(blended["fit_s"] / 4)
    t3 = t | {"memory": t["memory"] | {"fit_base_mb": 100.0}}
    assert im.size_plan(t3, c, 0.0, allowance=27.0)["fit_process_mb"] == pytest.approx(100.0 + 0.003 * 7000)


def test_the_orderer_fidelity_and_the_flat_epoch() -> None:
    """The director's report: the orderer head's top-1 agreement and cross-entropy on held-out routing decisions;
    per head the first epoch within 1% of the last."""
    import torch

    from tokenomics.train import rb_imitation as im

    assert im.flat_epoch([{"a": 10.0, "b": 5.0}, {"a": 2.01, "b": 4.0}, {"a": 2.0, "b": 3.0}]) == {"a": 2, "b": 3}
    assert im.flat_epoch(None) == {}
    import tempfile
    from pathlib import Path

    rec = _tiny_samples(6)
    with tempfile.TemporaryDirectory() as d:
        job = {"job_id": "rb_imit_split|teacher|w|1|0", "stack": "rb_imit_split"}
        im._save_rec(Path(d), job, {"job": job["job_id"], **{k: rec[k] for k in im.KINDS}}, "heldout")
        st = im.RecStore([im._rec_path(Path(d), job, "heldout")])
        torch.manual_seed(0)
        om = im.rn.RbOrdererNet()
        fid = im.orderer_fidelity(om, st)
        st.close()
    assert fid["slots"] == sum(1 for _, ys in rec["orderer"] for y in ys if len(y) > 1)
    assert 0.0 <= fid["top1"] <= 1.0 and fid["nll"] > 0


def test_the_main_run_reads_12_and_names_42_pending_and_the_42_mode_needs_a_faithful_stack(tmp_path) -> None:
    """Ruling 27: with only 12 played a stack reads `pending_42` and its `reading_12` decides whether the 42 mode
    plays it; with no stack faithful at 12 the 42 mode does not start (exit 3)."""
    from tokenomics.train import rb_imitation as im

    rows = []
    for stack in im.STACKS:
        for w in range(3):
            for arm, u in (("teacher", 100.0), (stack, 100.0 + w), (stack + im.DEF, 100.0)):
                rows.append({"stack": stack, "arm": arm, "world": f"w{w}", "size": "12", "episode": "1",
                             "replicate": "0", "units": str(u), "dead": "false", "r_start": "1.0", "r_end": "1.0",
                             "consumer_fill_rate": '{"c0": 1.0}', "orders_placed": "10", "orders_full": "9",
                             "holding_units_per_cycle": "1.0"})
    doc = im.reading(rows, list(im.SIZES))
    for stack in im.STACKS:
        assert doc["stacks"][stack]["reading"] == "pending_42" and doc["stacks"][stack]["reading_12"] == im.FAITHFUL
    for stack in im.STACKS:
        doc["stacks"][stack]["reading_12"] = im.NOT_FAITHFUL
    (tmp_path / "reading.json").write_text(json.dumps(doc))
    (tmp_path / "fit.json").write_text("{}")
    assert im.monitor42(tmp_path, [], horizon=12, workers=1, billed=0.0, size_only=True, dry_run=True,
                        allowance=32.0) == 3


def test_ruling_28_the_allowances_are_launch_arguments_never_frozen_never_defaulted(tmp_path: Path) -> None:
    """Ruling 28: the pre-registration holds the size rule's form, not the allowances; `size` and `size42` refuse
    without `--allowance-vcpu-h` (exit 2, a marker); the size rule needs it as an argument; R's member per size named."""
    from tokenomics.train import rb_imitation as im

    doc = im.document()
    text = json.dumps(doc)
    assert "stage_share" not in text and not hasattr(im, "STAGE_SHARE") and not hasattr(im, "STAGE_SHARE_42")
    assert doc["size_rule"]["stop_factor"] == 1.5 and "launch argument" in doc["size_rule"]["allowance"]
    assert doc["r_member"] == {"12": "k5_rf5x x makeable_split", "42": "k5_rf5x x MWW"}
    with pytest.raises(TypeError):
        im.size_plan(_timing(), _counts(10, 12, 10, 24, 6), 0.0, 8)  # type: ignore[call-arg]
    for mode in ("size", "size42"):
        assert im.main(["--mode", mode, "--out-dir", str(tmp_path), "--dry-run"]) == 2
        mark = json.loads((tmp_path / f"{mode}.exit").read_text())
        assert mark["exit_code"] == 2 and "--allowance-vcpu-h" in mark["error"]
    with pytest.raises(ValueError, match="allowance"):
        im.monitor42(tmp_path, [], horizon=12, workers=1, billed=0.0, size_only=True, dry_run=True)
    rep = im.reported({}, {42: 0})
    assert rep["r_member"]["42"] == "k5_rf5x x MWW" and "far below R" in rep["r_member_note"]


def test_ruling_32s_safeguards_the_schedule_the_played_epoch_and_the_divergence_stop() -> None:
    """Provisional (ruling 32): lr 1e-3 -> 1e-4 geometric over the epochs; the played epoch = the lowest equal-weight
    mean over heads of held-out / epoch-1 held-out, the earlier on a tie; the stop = a head's training loss above 10x
    its epoch-1 value, or the median |slot mean logit| above 10x epoch 1's (the director's change with ruling 33)."""
    from tokenomics.train import rb_imitation as im

    assert im.epoch_lr(0, 20) == pytest.approx(1e-3) and im.epoch_lr(19, 20) == pytest.approx(1e-4)
    assert im.epoch_lr(10, 21) == pytest.approx(10 ** -3.5)
    held = [{"a": 1.0, "b": 2.0}, {"a": 0.5, "b": 2.0}, {"a": 0.4, "b": 1.2}, {"a": 0.5, "b": 2.0}]
    assert im.played_epoch(held) == 2  # equal-weight means 1.0, 0.75, 0.5, 0.75
    held[2] = {"a": 0.6, "b": 1.8}  # 0.75 at epochs 1, 2 and 3: the tie goes to the earliest
    assert im.played_epoch(held) == 1
    curve = [{"orderer": 0.8, "gates": 0.1}, {"orderer": 7.9, "gates": 0.1}]
    assert im.diverged(curve, [1.0, 9.0]) is None
    assert im.diverged(curve + [{"orderer": 8.1, "gates": 0.1}], [1.0, 9.0, 9.5])["heads"] == ["orderer"]
    d = im.diverged(curve, [1.0, 10.01])
    assert d["slot_offset"] and d["heads"] == [] and d["epoch"] == 2 and d["slot_offset_median"] == 10.01


def test_a_diverged_fit_stops_and_keeps_its_last_epoch(tmp_path) -> None:
    """The stop ends the fit at the epoch that crossed the line and reports it; without held-out curves the last
    trained epoch is played."""
    from tokenomics.train import rb_imitation as im

    e = next(x for x in __import__("tokenomics.train.rb_worlds", fromlist=["x"]).train_list() if x.size == 12)
    rec = im.record_job(im.jobs([e], [], 6)["record"][0])
    pm, om, info = im.fit_store(im.MemoryStore(rec), epochs=4, batch=16, diverge_factor=1e-9)
    assert info["diverged"] is not None and info["diverged"]["epoch"] == 2 and len(info["curve"]) == 2
    assert info["played_epoch"] == 2 and len(info["epoch_lr"]) == 2
    r = im.diverged_reading({"rb_imit_split": info, "rb_imit_whole": info | {"diverged": None}}, {42: 0})
    assert r["status"] == "diverged" and list(r["diverged"]) == ["rb_imit_split"]
    assert r["reported"]["curves"]["rb_imit_split"]["slot_offset_median"] == info["slot_offset_median"]


def test_the_offset_penalty_gives_the_common_logit_offset_a_restoring_force() -> None:
    """The director, after the fit trace (DIAGNOSTICS 53): the orderer's cross-entropy is blind to a term common to a
    slot's options (its gradient on the output bias, which shifts every option alike, is 0); the offset penalty gives
    that term a gradient towards 0. At initialisation the network is the same either way (the penalty changes only
    the loss), so its decisions there are unchanged."""
    import torch

    from tokenomics.train import rb_imitation as im
    from tokenomics.train import rb_nets as rn

    e = next(x for x in __import__("tokenomics.train.rb_worlds", fromlist=["x"]).train_list() if x.size == 12)
    rec = im.record_job(im.jobs([e], [], 6)["record"][0])
    torch.manual_seed(0)
    pm, om = rn.RbProducerNet(), rn.RbOrdererNet()
    pm.add_turn_heads()
    om.norm.fit([f for f, _ in rec["orderer"]])
    with torch.no_grad():
        om.out.bias.fill_(5.0)  # a common offset
    batch = {"producer": [], "orderer": rec["orderer"][:32], "accept": []}
    grads = {}
    for pen in (0.0, 1e-3):
        old = im.FIT["offset_penalty"]
        im.FIT["offset_penalty"] = pen
        try:
            om.zero_grad()
            im.losses_batched(pm, om, batch)["orderer"].backward()
            grads[pen] = float(om.out.bias.grad)
        finally:
            im.FIT["offset_penalty"] = old
    assert abs(grads[0.0]) < 1e-5 and grads[1e-3] > 1e-4  # blind without; pulled back (down from +5) with


def test_ruling_33s_training_set_adds_the_t_hard_extension_disjoint_from_v() -> None:
    """Ruling 33: imitation's T = T and the 11 kept worlds of EXP-0159's locked extension; none is in V (ids and
    seeds); the job counts carry the T-hard record jobs for the size rule."""
    from tokenomics.train import rb_imitation as im
    from tokenomics.train import rb_worlds as rw

    t, base = im.train_list(), rw.train_list()
    base_ids = {x.id for x in base}
    ext = [e for e in t if e.id not in base_ids]
    assert len(ext) == 11 and all(e.id in im.T_HARD for e in ext) and len(t) == len(base) + 11
    v = im.entries_of(im.REPO / "experiments" / "EXP-0156-rb-v-ceiling" / "artifacts" / "v_select" / "valid_worlds.json")
    seeds = lambda es: {int(e.world_seed) for e in es} | {int(s) for e in es for s in e.episode_seeds}  # noqa: E731
    assert not ({e.id for e in t} & {e.id for e in v}) and not (seeds(ext) & seeds(v))
    js = im.jobs(t, [], 100, train_per_size={42: 0})
    c = im.counts_of(js, 100)
    assert sum(c["hard_records"].values()) == sum(1 for j in js["record"] if j["world"] in im.T_HARD) > 0


def test_the_fit_reports_t_hard_and_the_rest_apart() -> None:
    """Ruling 33: each epoch the fit evaluates the given groups (T-hard and a sample of the rest of T); the curves come
    out per epoch and head, and the reported section carries them."""
    from tokenomics.train import rb_imitation as im
    from tokenomics.train import rb_worlds as rw

    e = next(x for x in rw.train_list() if x.size == 12)
    rec = im.record_job(im.jobs([e], [], 6)["record"][0])
    st = im.MemoryStore(rec)
    pm, om, info = im.fit_store(st, epochs=2, batch=16, train_eval={"hard": st, "rest": st})
    assert len(info["train_eval_curve"]) == 2 and set(info["train_eval_curve"][0]) == {"hard", "rest"}
    rep = im.reported({"rb_imit_split": info}, {42: 0})
    assert rep["curves"]["rb_imit_split"]["train_hard"][1] == info["train_eval_curve"][1]["hard"]
    c = rep["curves"]["rb_imit_split"]
    assert len(info["slot_offset_median"]) == len(info["slot_spread_median"]) == len(info["max_orderer_logit"]) == 2
    assert c["slot_offset_median"] == info["slot_offset_median"] and c["slot_spread_median"][0] > 0


def test_the_slot_probe_reads_training_steps_only_and_both_loss_forms_agree() -> None:
    """The director's change to the stop (ruling 33): the stop reads the median |slot mean logit| over the multi-option
    orderer slots of the training steps; the per-sample and batched losses record the same slots (means and spreads
    within 1e-5), and nothing is recorded outside a fit's training steps (held-out and training-set evaluations)."""
    import torch

    from tokenomics.train import rb_imitation as im
    from tokenomics.train import rb_nets as rn
    from tokenomics.train import rb_worlds as rw

    e = next(x for x in rw.train_list() if x.size == 12)
    st = im.MemoryStore(im.record_job(im.jobs([e], [], 6)["record"][0]))
    torch.manual_seed(0)
    pm, om = rn.RbProducerNet(), rn.RbOrdererNet()
    pm.add_turn_heads()
    b = {k: st.get(k, range(st.count(k))) for k in im.KINDS}
    got = []
    for fn in (im.losses, im.losses_batched):
        probe: list = []
        im._SLOT_PROBE = probe
        try:
            fn(pm, om, b)
        finally:
            im._SLOT_PROBE = None
        got.append((np.concatenate([a for a, _ in probe]), np.concatenate([s for _, s in probe])))
    assert got[0][0].size > 0 and got[0][0].shape == got[1][0].shape
    assert np.allclose(got[0][0], got[1][0], atol=1e-5) and np.allclose(got[0][1], got[1][1], atol=1e-5)
    assert (got[0][1] >= 0).all()
    off, spr = im.slot_stats([got[1]])
    assert off == pytest.approx(float(np.median(np.abs(got[1][0])))) and spr == pytest.approx(float(np.median(got[1][1])))
    assert im.slot_stats([]) == (0.0, 0.0)
    im.evaluate(pm, om, st)
    assert im._SLOT_PROBE is None


def test_a_sharpening_orderer_does_not_stop_and_an_offset_drift_does() -> None:
    """The director's change to the stop (ruling 33): per epoch the slots' mean logits and spreads go through
    `slot_stats` into `diverged`. An orderer that sharpens (within-slot spread x20, slot means flat around 1, so the
    largest logit grows far beyond 10x) is not stopped; a common offset that drifts (slot means x12, spread flat) is."""
    from tokenomics.train import rb_imitation as im

    rng = np.random.default_rng(0)
    curve = [{"orderer": 1.0, "gates": 0.5}] * 3

    def epoch(offset: float, spread: float) -> tuple[float, float]:
        means = offset * rng.choice([-1.0, 1.0], 400) * rng.uniform(0.9, 1.1, 400)
        return im.slot_stats([(means, spread * rng.uniform(0.9, 1.1, 400))])

    sharp = [epoch(1.0, s) for s in (0.5, 4.0, 10.0)]
    assert sharp[-1][1] > 10 * sharp[0][1] and max(o for o, _ in sharp) < 1.2
    assert im.diverged(curve, [o for o, _ in sharp]) is None
    drift = [epoch(o, 0.5) for o in (1.0, 4.0, 12.0)]
    d = im.diverged(curve, [o for o, _ in drift])
    assert d is not None and d["slot_offset"] and d["heads"] == [] and d["epoch"] == 3


def test_every_feature_norm_in_the_stack_is_fitted() -> None:
    """The director's audit C1 (2026-12-07): the turn heads carry their own `FeatureNorm`, which the fit left at the
    identity (centre 0, scale 1, clip 5). After `fit_store` every normaliser block that has rows in the records is
    fitted, the turn heads' included."""
    from tokenomics.train import rb_imitation as im
    from tokenomics.train import rb_worlds as rw
    from tokenomics.train.m6_gnn import FeatureNorm

    e = next(x for x in rw.train_list() if x.size == 12)
    st = im.MemoryStore(im.record_job(im.jobs([e], [], 12)["record"][0]))
    pm, om, _ = im.fit_store(st, epochs=1, batch=16)
    norms = [(n, m) for net in (pm, om) for n, m in net.named_modules() if isinstance(m, FeatureNorm)]
    assert any(n.startswith("turn") for n, _ in norms)
    acc = st.get("accept", range(st.count("accept")))
    for name, m in norms:
        for k in m.blocks:
            identity = bool((getattr(m, f"c_{k}") == 0).all()) and bool((getattr(m, f"s_{k}") == 1).all())
            if name.startswith("turn"):
                has_rows = any(t.get(k) is not None and t[k].shape[0] for _, t, _ in acc)
            else:
                has_rows = True
            assert not (has_rows and identity), f"{name}.{k} is not fitted"
