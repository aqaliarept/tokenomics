"""add-rl-fork-audit 6.1-6.4 (m6_fork_audit): fork independence, the null fork, one changed decision, refused
changes, shared hooks; coordinated moves, the second future, the training-policy subsample; deterministic
sampling, resume, the size rule, refusals; the readings and the clairvoyant bound's exclusion. Horizon <= 8."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tokenomics.train import m6_fork_audit as fa

REPO = Path(__file__).resolve().parents[2]
E = REPO / "experiments"
TURNS = E / "EXP-0126-m6-turn-imitation-v15/artifacts/models.pt"
START = E / "EXP-0110-m6-stage0/artifacts/start_models.pt"
TRAINING = E / "EXP-0058-es-gradient-probe/bar"
WORLD = "ws-atlas-v1-12-0060"  # burst demand (resamplable), shocked


def _lfs(p: Path) -> bool:
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


needs = pytest.mark.skipif(not (_lfs(TURNS) and _lfs(START) and (TRAINING / "training_worlds.json").exists()),
                           reason="records absent")


def _job(world: str = WORLD, horizon: int = 8) -> dict[str, Any]:
    from tokenomics.train import m6_imitation as im
    from tokenomics.train import m6_turn_imitation as ti

    ts, train, _ = im._training(str(TRAINING))
    job = ti._jobs(ts, [w for w in train if w[0] == world][:1], "t", "x", horizon)[0]
    job.update({"arm": "main", "replicate": 100, "unit_scale": 1.0,
                "weights": {"lam": 1.0, "mu": 1.0, "x": 0.7, "y": 0.7, "nu": float(horizon)}})
    return job


CFG = fa.AuditConfig()


@pytest.fixture(scope="module")
def models() -> tuple:
    pytest.importorskip("torch")
    from tokenomics.train import m6_onpolicy as op

    return op.load_start(str(TURNS), str(START))


@pytest.fixture(scope="module")
def episode(models: tuple) -> dict[str, Any]:
    """One census run and one run with a fork per class, two null forks (one with the training draws), one
    second-future fork, one training-policy single, one refused change and one held coordinated move."""
    job = _job()
    cen = fa.run_episode_audit(job, *models, [], CFG, census=True, log_actions=True)
    specs = fa.plan_episode(job, cen["census"], dict.fromkeys(fa.CLASSES, 1), 2, 1, CFG)
    singles = [s for s in specs if s["kind"] == "single"]
    next(s for s in singles if s["cls"] in fa.GATE_CLASSES)["sf"] = True
    next(s for s in singles if s["cls"] == "routing")["train"] = True
    next(s for s in specs if s["kind"] == "null")["train"] = True
    bad = next(d for d in cen["census"]["decisions"] if not d[5])
    specs.append({"fork_id": "refused", "kind": "single", "cls": bad[2], "cycle": bad[0], "agent": bad[1],
                  "item": bad[3], "taken": bad[4], "stratum": "x", "pop": 1, "nsamp": 1, "sf": False,
                  "train": False})
    doc = fa.run_episode_audit(job, *models, specs, CFG, log_actions=True)
    return {"job": job, "cen": cen, "specs": specs, "doc": doc}


def _spec_env(job: dict[str, Any]) -> Any:
    env, _tr = fa.make_env(job)
    return env.spec_


# --- 6.1 the fork core ---


@needs
def test_the_base_episode_is_unchanged_by_its_forks(episode: dict[str, Any]) -> None:
    cen, doc = episode["cen"], episode["doc"]
    assert len([r for r in doc["rows"] if r["status"] == "ok"]) >= 10
    assert fa.base_signature(doc["base"]) == fa.base_signature(cen["base"])
    assert doc["actions"] == cen["actions"]


@needs
def test_a_null_fork_is_exact(episode: dict[str, Any]) -> None:
    nulls = [r for r in episode["doc"]["rows"] if r["kind"] == "null"]
    assert len(nulls) == 2
    for r in nulls:
        assert r["status"] == "ok" and r["d"]["units"] == 0.0 and r["d"]["reward"] == 0.0
        assert all(x == 0.0 for x in r["d"]["reward_trace"])


@needs
def test_the_first_differing_action_is_the_target_decision(episode: dict[str, Any]) -> None:
    from tokenomics.domain.producing_agent import K_BID

    base = {tuple(k): np.asarray(v) for k, v in episode["cen"]["actions"]}
    sp = _spec_env(episode["job"])
    seen = set()
    for r in episode["doc"]["rows"]:
        if r["kind"] != "single" or r["status"] != "ok":
            continue
        first_key, first_a = tuple(r["actions"][0][0]), np.asarray(r["actions"][0][1])
        assert first_key == (r["cycle"], r["agent"])
        diff = set(np.flatnonzero(first_a != base[first_key]).tolist())
        c = r["cls"]
        if c in fa.GATE_CLASSES:
            assert diff == {sp.num_inputs + fa.GATE_CLASSES.index(c)}
        elif c == "accept_bit":
            assert diff == {r["item"]} and r["item"] < K_BID
        elif c in ("priority_swap", "fund_order"):
            assert len(diff) == 2
        elif c == "replenish":
            assert len(diff) == 1 and max(diff) < sp.num_inputs
        elif c == "routing":
            assert diff and all(i // sp.num_producers == r["item"] for i in diff)
        seen.add(c)
    assert {"restore", "routing", "accept_bit"} <= seen


@needs
def test_a_refused_change_is_recorded_and_excluded(episode: dict[str, Any]) -> None:
    rows = episode["doc"]["rows"]
    r = next(r for r in rows if r["fork_id"] == "refused")
    assert r["status"] == "infeasible" and "d" not in r
    rep = fa.reported(rows, {}, CFG, None, None)
    assert rep["infeasible_forks"] == 1
    ok = [x for x in rows if x["kind"] == "single" and x["status"] == "ok" and x["cls"] == r["cls"]]
    assert rep["per_class"].get(f"main/{r['cls']}", {"forks": 0})["forks"] == len(ok)
    # the sampler never draws it: every planned single is feasible in the census
    feas = {(d[0], d[1], d[2], d[3]) for d in episode["cen"]["census"]["decisions"] if d[5]}
    assert all((s["cycle"], s["agent"], s["cls"], s["item"]) in feas
               for s in episode["specs"] if s["kind"] == "single" and s["fork_id"] != "refused")


def _advance(env: Any, model: Any, om: Any, cycles: int) -> tuple[str, np.ndarray]:
    """Step the live env with the deployed policy until `cycles` have been played; return the next agent and
    its deployed action (not stepped)."""
    pols = fa.audit_policies(model, om)
    for agent in env.agent_iter(max_iter=10 ** 6):
        a = np.asarray(pols[fa.ROLE_KEY[env._role[agent][0]]](env, agent), np.float32)
        if env.current_cycle >= cycles and env._role[agent][0] == "prod":
            return agent, a
        env.step(a)
    raise AssertionError("episode ended")


@needs
def test_a_shared_end_of_cycle_hook_is_refused(models: tuple) -> None:
    from tokenomics.eval.routing_diagnostics import draw_key

    job = _job()
    env, tr = fa.make_env(job)
    fa.reset(env, job)
    _advance(env, *models, 1)
    clone, tr2, _secs = fa.fork_copy(env, tr)  # the tracker's own hooks are detached, not refused
    assert draw_key(clone) == draw_key(env)
    assert clone.system is not env.system and tr2.terms == tr.terms and tr2 is not tr
    inner = env.system.complete_cycle
    env.system.complete_cycle = lambda: inner()  # a tracer over the tracker
    with pytest.raises(fa.ForkRefused, match=r"system\.complete_cycle"):
        fa.fork_copy(env, tr)
    env.system.complete_cycle = inner
    pid = sorted(env.system.producing_agents)[0]
    p = env.system.producing_agents[pid]
    orig = p.produce
    p.produce = lambda *a, **k: orig(*a, **k)  # an observer on a producer (eval/split_need style)
    with pytest.raises(fa.ForkRefused, match=r"producing_agents\[" + pid + r"\]\.produce"):
        fa.fork_copy(env, tr)
    del p.produce
    fa.fork_copy(env, tr)


# --- 6.2 coordinated moves, the second future, the training-policy subsample ---


@needs
def test_both_branches_of_a_second_future_pair_see_identical_demand(models: tuple,
                                                                     episode: dict[str, Any]) -> None:
    from tokenomics.env.future_fork import resample_future_demand

    job = _job()
    env, tr = fa.make_env(job)
    fa.reset(env, job)
    _advance(env, *models, 3)
    a_env, _, _ = fa.fork_copy(env, tr)
    b_env, _, _ = fa.fork_copy(env, tr)
    resample_future_demand(a_env, fa._resample_seed("fid", job["world"], job["episode"]))
    resample_future_demand(b_env, fa._resample_seed("fid", job["world"], job["episode"]))
    assert fa.demand_tail(a_env) == fa.demand_tail(b_env)
    assert fa.demand_tail(a_env) != fa.demand_tail(env)
    sf = [r for r in episode["doc"]["rows"] if r.get("sf")]
    assert len(sf) == 1 and sf[0]["sf_status"] == "ok" and sf[0]["sf_changed_demand"] is True and "d2" in sf[0]


@needs
def test_a_moving_hit_world_is_skipped_and_counted(models: tuple) -> None:
    from tokenomics.domain.config import PATTERN_HIT, DemandPattern

    job = _job()
    env, tr = fa.make_env(job)
    fa.reset(env, job)
    agent, a = _advance(env, *models, 2)
    env.config = dataclasses.replace(env.config, demand_pattern=DemandPattern(kind=PATTERN_HIT))
    d = next(d for d in fa.step_decisions(env, agent, a, models[1], 0.1) if d.feasible and d.cls == "restore")
    spec = {"fork_id": "hit", "kind": "single", "cls": d.cls, "cycle": d.cycle, "agent": agent, "item": d.item,
            "taken": d.taken, "stratum": "x", "pop": 1, "nsamp": 1, "sf": True, "train": False}
    ctx = fa.Ctx(job, models[0], models[1], CFG, 1.0, 0.7)
    row = fa.run_fork(env, tr, spec, a, ctx)
    assert row["sf_status"] == "refused:pattern:hit" and "sf_out" not in row
    rep = fa.reported([{**row, "d": {k: 0.0 for k in fa.DELTA_KEYS}, "status": "ok"}], {}, CFG, None, None)
    assert rep["second_future_refused"] == 1 and rep["second_future_refused_worlds"] == [job["world"]]


@needs
def test_a_coordinated_move_changes_exactly_its_named_set(models: tuple, episode: dict[str, Any],
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    job, cen = episode["job"], episode["cen"]
    rng = np.random.default_rng(5)
    moves = [s for s in fa.plan_coordinated(job, cen["census"], 2, CFG, rng) if s["kind"] == "coord"]
    assert {m["coord_type"] for m in moves} == {"hold", "product"}
    base = {tuple(k): np.asarray(v) for k, v in cen["actions"]}
    sp = _spec_env(job)
    gates = {ag: {int(c): v for c, v in cyc.items()} for ag, cyc in cen["census"]["gates"].items()}
    for m in moves:
        ovs = m["overrides"]
        if m["coord_type"] == "hold":
            assert len({o[1] for o in ovs}) == 1 and [o[0] for o in ovs] == list(range(ovs[0][0], ovs[0][0] + len(ovs)))
        else:
            assert len({o[0] for o in ovs}) == 1 and len({o[1] for o in ovs}) == len(ovs)
        assert all(o[3] == 1 - gates[o[1]][o[0]][o[2]] % 2 for o in ovs)  # opposite of the base bit
        singles = [s for s in fa.plan_coordinated(job, cen["census"], 2, CFG, np.random.default_rng(5))
                   if s["kind"] == "coord_single" and s["move"] == m["move"]]
        assert sorted((s["cycle"], s["agent"]) for s in singles) == sorted((o[0], o[1]) for o in ovs)
    calls: list[tuple] = []
    orig = fa._gate_override

    def rec(gate: int, target: int, stats: dict) -> Any:
        fn = orig(gate, target, stats)

        def w(env: Any, agent: str, a: np.ndarray) -> np.ndarray:
            calls.append((int(env.current_cycle), agent, gate, target))
            return fn(env, agent, a)

        return w

    monkeypatch.setattr(fa, "_gate_override", rec)
    m = next(m for m in moves if m["coord_type"] == "hold")
    doc = fa.run_episode_audit(job, *models, [m], CFG, log_actions=True)
    row = doc["rows"][0]
    assert sorted(calls) == sorted(tuple(o) for o in m["overrides"][1:])
    first_key, first_a = tuple(row["actions"][0][0]), np.asarray(row["actions"][0][1])
    assert set(np.flatnonzero(first_a != base[first_key]).tolist()) == {sp.num_inputs + m["item"]}
    log = {tuple(k): np.asarray(v) for k, v in row["actions"]}
    for c, ag, g, t in m["overrides"]:
        assert (log[(c, ag)][sp.num_inputs + g] > 0) == bool(t)
    assert row["status"] == "ok" and row["effective"] >= 1


@needs
def test_the_training_policy_draws_are_paired(episode: dict[str, Any]) -> None:
    rows = episode["doc"]["rows"]
    null = next(r for r in rows if r["kind"] == "null" and r.get("train"))
    assert len(null["train_d"]) == CFG.train_draws
    assert all(t["units"] == 0.0 and t["reward"] == 0.0 for t in null["train_d"])  # same draws in both branches
    single = next(r for r in rows if r["kind"] == "single" and r.get("train"))
    assert len(single["train_d"]) == CFG.train_draws


# --- 6.3 the job layer ---


@needs
def test_one_seed_gives_one_sample(episode: dict[str, Any]) -> None:
    job, cen = episode["job"], episode["cen"]
    q = dict.fromkeys(fa.CLASSES, 3)
    a = fa.plan_episode(job, cen["census"], q, 2, 2, CFG)
    b = fa.plan_episode(job, cen["census"], q, 2, 2, CFG)
    c = fa.plan_episode(job, cen["census"], q, 2, 2, dataclasses.replace(CFG, sample_seed=CFG.sample_seed + 1))
    assert a == b and a != c
    for s in [s for s in a if s["kind"] == "single"]:
        assert s["pop"] >= s["nsamp"] >= 1
    x, y = copy.deepcopy(a), copy.deepcopy(a)
    fa.select_subsamples(x, dataclasses.replace(CFG, train_share=0.2))
    fa.select_subsamples(y, dataclasses.replace(CFG, train_share=0.2))
    assert x == y and any(s["sf"] for s in x) and any(s["train"] for s in x)


def _tiny_cfg() -> fa.AuditConfig:
    return dataclasses.replace(CFG, quotas={"restore": 1, "routing": 1}, null_per_episode=1, coord_per_episode=0,
                               sf_share=1.0, sf_classes=["restore"], train_share=0.0, segments=2)


def _strip(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k not in fa.TIMING_KEYS} for r in rows]


@pytest.fixture(scope="module")
def run_dir(models: tuple, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("audit") / "a"
    fa.run_audit([_job(horizon=6)], _tiny_cfg(), out, str(TURNS), str(START), 1)
    return out


@needs
def test_a_resumed_run_completes_to_identical_rows(run_dir: Path, tmp_path: Path) -> None:
    rows_a, _s, probs = fa.collect(run_dir)
    assert not probs and len(rows_a) == 3
    b = tmp_path / "b"
    shutil.copytree(run_dir, b)
    seg = sorted((b / "segments").glob("*.json"))
    assert len(seg) == 2
    seg[0].unlink()  # the pod stopped before this segment was saved
    fa.run_audit([_job(horizon=6)], _tiny_cfg(), b, str(TURNS), str(START), 1)
    rows_b, _s, probs = fa.collect(b)
    assert not probs and _strip(rows_b) == _strip(rows_a)
    # a plan drawn with another config refuses to resume
    with pytest.raises(ValueError, match="plan.json differs"):
        fa.run_audit([_job(horizon=6)], dataclasses.replace(_tiny_cfg(), sample_seed=1), b, str(TURNS),
                     str(START), 1)


@needs
def test_a_null_mismatch_or_a_missing_row_is_invalid_and_recompute_matches(run_dir: Path, tmp_path: Path) -> None:
    c = tmp_path / "c"
    shutil.copytree(run_dir, c)
    spec = {"config": dataclasses.asdict(_tiny_cfg()), "dry_run": True}
    assert fa.finalize(c, _tiny_cfg(), spec, True, None, None) == 0
    doc = json.loads((c / "reading.json").read_text())
    assert doc["status"] == "not a reading" and doc["reading"] == "not a reading"
    assert fa.recompute(c) == 0
    (c / "reading.json").write_text(json.dumps({**doc, "readings": {"gates": "hidden_headroom"}}))
    assert fa.recompute(c) == 2
    d = tmp_path / "d"
    shutil.copytree(run_dir, d)
    for p in (d / "segments").glob("*.json"):
        sdoc = json.loads(p.read_text())
        for r in sdoc["rows"]:
            if r["kind"] == "null":
                r["d"]["units"] = 1.0
        p.write_text(json.dumps(sdoc))
    assert fa.finalize(d, _tiny_cfg(), spec, True, None, None) == 2
    assert json.loads((d / "reading.json").read_text())["status"] == "invalid"
    e = tmp_path / "e"
    shutil.copytree(run_dir, e)
    sorted((e / "segments").glob("*.json"))[0].unlink()
    _rows, _s, probs = fa.collect(e)
    assert any("have no row" in p for p in probs)
    assert fa.finalize(e, _tiny_cfg(), spec, True, None, None) == 2


TIMING = {"arms": {
    "main": {"census_base_seconds": 6.0, "base_seconds": 4.0, "copy_seconds": 0.01,
             "fork_seconds": dict.fromkeys(fa.CLASSES, 2.0), "fork_seconds_mean": 2.0, "coord_move_seconds": 2.0,
             "coord_singles_per_move": 3.5, "train_seconds_per_fork": 8.0},
    "control": {"census_base_seconds": 6.0, "base_seconds": 4.0, "copy_seconds": 0.01,
                "fork_seconds": dict.fromkeys(fa.GATE_CLASSES, 2.0), "fork_seconds_mean": 2.0},
    "p42": {"census_base_seconds": 60.0, "base_seconds": 40.0, "copy_seconds": 0.05,
            "fork_seconds": dict.fromkeys(fa.CLASSES, 20.0), "fork_seconds_mean": 20.0}},
    "scored_episode_seconds": 10.2, "e3_decisions_per_episode": 1200}


def test_the_size_rule_cuts_in_the_registered_order_and_refuses_below_the_floor() -> None:
    cfg = fa.AuditConfig()
    stages = [copy.deepcopy(cfg)]
    x = copy.deepcopy(cfg)
    x.train_share = 0.0
    stages.append(copy.deepcopy(x))
    x.quotas.update({"fund_order": 0, "replenish": 0})
    stages.append(copy.deepcopy(x))
    x.p42_episodes = 0
    stages.append(copy.deepcopy(x))
    x.coord_per_episode = cfg.coord_min
    stages.append(copy.deepcopy(x))
    est = [fa.estimate(TIMING, s)["billed_vcpu_h"] for s in stages]
    assert est == sorted(est, reverse=True) and len(set(est)) == len(est)
    expected = [[], ["training_policy"], ["training_policy", "fund_order_replenish"],
                ["training_policy", "fund_order_replenish", "p42"]]
    for k, want in enumerate(expected):
        limit = est[k] + 1e-6 if k == 0 else (est[k] + est[k - 1]) / 2
        doc = fa.size_rule(TIMING, cfg, cfg.tranche_vcpu_h - cfg.stop_factor * limit)
        assert doc["cuts"] == want and doc["run"], (k, doc["cuts"])
    # coordinated moves partly cut, then the common single factor
    doc = fa.size_rule(TIMING, cfg, cfg.tranche_vcpu_h - cfg.stop_factor * (est[3] + est[4]) / 2)
    assert doc["cuts"][:3] == expected[3] and doc["cuts"][3].startswith("coordinated:15->")
    assert cfg.coord_min < doc["config"]["coord_per_episode"] < 15 and doc["run"]
    doc = fa.size_rule(TIMING, cfg, cfg.tranche_vcpu_h - cfg.stop_factor * est[4] * 0.97)
    assert doc["cuts"][-1].startswith("single_factor:") and doc["factor"] < 1 and doc["run"]
    for d in (doc,):  # never cut: null forks, control, second-future share
        c = d["config"]
        assert (c["null_per_episode"], c["control_seeds"], c["sf_share"], c["control_quotas"]) == (
            cfg.null_per_episode, cfg.control_seeds, cfg.sf_share, cfg.control_quotas)
    doc = fa.size_rule(TIMING, cfg, cfg.tranche_vcpu_h - cfg.stop_factor * est[4] * 0.3)
    assert not doc["run"] and doc["shortfall"] and "floor" in doc["reason"]
    assert doc["default_estimate"]["sf_forks"] == {"gates": 634, "accept_turn": 422, "routing": 288}
    no42 = {**TIMING, "arms": {k: v for k, v in TIMING["arms"].items() if k != "p42"}}
    doc = fa.size_rule(no42, cfg, 0.0)
    assert not doc["run"] and "p42" in doc["reason"]  # a timing without an arm the sizes still need


def test_a_held_out_world_is_refused(tmp_path: Path) -> None:
    jobs = [{"world": "ws-atlas-v1-12-0005", "episode": 1, "size": 12},
            {"world": "ws-atlas-v1-12-0999", "episode": 2, "size": 12},
            {"world": "ws-atlas-v1-42-0125", "episode": 3, "size": 42},
            {"world": "ws-atlas-v1-42-0000", "episode": 4, "size": 42}]
    views = {"ws-atlas-v1-42-0125": {"split": "held-out"}, "ws-atlas-v1-42-0000": {"split": "train"}}
    p = fa.split_problems(jobs, {("ws-atlas-v1-12-0005", 1)}, views)
    assert len(p) == 2 and "ws-atlas-v1-12-0999" in p[0] and "ws-atlas-v1-42-0125" in p[1] and "held-out" in p[1]
    f = tmp_path / "m.pt"
    f.write_bytes(b"x")
    p = fa.real_run_problems(prereg=["no pin"], turn_models=str(f), start_models=str(f), source_commit="abc",
                             jobs=jobs, train_12={("ws-atlas-v1-12-0005", 1)}, views=views, atlas_hash="0")
    assert any("EXP-0126" in x for x in p) and any("EXP-0110" in x for x in p) and any("40-hex" in x for x in p)
    assert any("ws-atlas-v1-42-0125" in x for x in p) and "no pin" in p


def test_the_pre_registration_pin_is_refused_unless_it_matches(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.eval.provenance import sha256_file

    path = tmp_path / "m6_prereg_v23.json"
    path.write_text(json.dumps({"format": fa.PREREG_FORMAT, "config": dataclasses.asdict(fa.AuditConfig())}))
    sha = sha256_file(str(path))
    assert fa.PREREG_V23_SHA256 is None or len(fa.PREREG_V23_SHA256) == 64
    assert fa.prereg_problems(path, None) == (["no pinned m6_prereg_v23.json (task 6.6)"]
                                              if fa.PREREG_V23_SHA256 is None else fa.prereg_problems(path, None))
    assert fa.prereg_problems(path, sha) == []
    assert fa.prereg_problems(path, "0" * 64) == ["m6_prereg_v23.json does not match its pinned SHA-256"]
    path.write_text(json.dumps({"format": "m6-prereg-v22", "config": {}}))
    assert "not a m6-prereg-v23" in fa.prereg_problems(path, sha256_file(str(path)))[0]
    path.write_text(json.dumps({"format": fa.PREREG_FORMAT, "config": {"f_ref": 1.0}}))
    monkeypatch.setattr(fa, "PREREG_V23_PATH", path)
    monkeypatch.setattr(fa, "PREREG_V23_SHA256", sha256_file(str(path)))
    assert fa.registered_config(False).f_ref == 1.0
    monkeypatch.setattr(fa, "PREREG_V23_SHA256", "0" * 64)
    with pytest.raises(SystemExit) as exc:
        fa.registered_config(False)
    assert exc.value.code == 2  # review ruling 4: every refusal exits 2
    with pytest.raises(ValueError, match="unknown audit config keys"):
        fa.AuditConfig.from_dict({"nope": 1})


# --- 6.4 the readings (synthetic fork rows) ---


def _row(fid: str, world: str, cls: str, d1: float, d2: float | None, kind: str = "single", **kw: Any) -> dict:
    r = {"fork_id": fid, "arm": "main", "size": 12, "world": world, "episode": 1, "regime": "calm", "kind": kind,
         "cls": cls, "status": "ok", "pop": 1, "nsamp": 1, "timing": {},
         "d": {**dict.fromkeys(fa.DELTA_KEYS, 0.0), "units": float(d1)}}
    if d2 is not None:
        r["d2"] = {**dict.fromkeys(fa.DELTA_KEYS, 0.0), "units": float(d2)}
    r.update(kw)
    return r


def synth(cases: dict[str, str], seed: int = 0, worlds: int = 12, per: int = 30) -> tuple[list, dict, dict]:
    """Fork rows per reading group. Δ1 / Δ2 per case: `exhausted` independent -1 / 0 / +1; `hidden` ±5 by the
    sign of a local feature, Δ2 = Δ1; `global` ±5 by a pooled-only feature; `unstable` ±30 by a local feature,
    Δ2 = ±Δ1 at random (sign agreement ~0.55); `inconclusive` ±1.2 by a local feature (H1 ~60 on routing);
    `clair` Δ1 = +20, Δ2 = 0."""
    rng = np.random.default_rng(seed)
    rows, feats = [], {}
    summary = {f"main|w{i}|1": {"arm": "main", "size": 12, "world": f"w{i}", "episode": 1, "regime": "calm",
                                "decisions": dict.fromkeys(fa.CLASSES, 100), "infeasible": {}, "horizon": 100,
                                "producers": 12, "products_multi": 2, "base": {}} for i in range(worlds)}
    for g, classes in fa.READING_GROUPS.items():
        case = cases.get(g, "exhausted")
        for w in range(worlds):
            for k in range(per):
                loc, ext = rng.normal(size=fa.LOCAL_DIM), rng.normal(size=256)
                s_loc, s_glob = (1 if loc[0] > 0 else -1), (1 if ext[0] > 0 else -1)
                if case == "exhausted":
                    d1, d2 = float(rng.integers(-1, 2)), float(rng.integers(-1, 2))
                elif case == "hidden":
                    d1 = d2 = 5.0 * s_loc
                elif case == "global":
                    d1 = d2 = 5.0 * s_glob
                elif case == "unstable":
                    d1 = 30.0 * s_loc
                    d2 = d1 if rng.random() < 0.55 else -d1
                elif case == "inconclusive":
                    d1 = d2 = 1.2 * s_loc
                elif case == "clair":
                    d1, d2 = 20.0, 0.0
                elif case == "clustered":  # Δ set by the world only: 8 worlds +10, 4 worlds −12 (± small noise)
                    d1 = d2 = (10.0 if w < 8 else -12.0) + float(rng.normal(0.0, 0.05))
                else:
                    raise ValueError(case)
                fid = f"{g}|{w}|{k}"
                rows.append(_row(fid, f"w{w}", classes[k % len(classes)], d1, d2))
                feats[fid] = {"local": loc.tolist(), "global": np.concatenate([loc, ext]).tolist()}
    return rows, summary, feats


def _read(cases: dict[str, str], seed: int = 0, extra: list | None = None) -> dict:
    rows, summary, feats = synth(cases, seed)
    return fa.analyse(rows + (extra or []), summary, feats, fa.AuditConfig(), [], False)


def test_reading_exhausted() -> None:
    doc = _read({})
    assert doc["status"] == "reading"
    assert doc["readings"] == dict.fromkeys(fa.READING_GROUPS, "exhausted")
    assert all(doc["groups"][g]["probes_testable"] for g in fa.READING_GROUPS)
    assert doc["coordinated_only"] is False


def test_reading_hidden_headroom() -> None:
    doc = _read({"gates": "hidden"})
    g = doc["groups"]["gates"]
    assert doc["readings"]["gates"] == "hidden_headroom"
    assert g["H1"] > 83.7 and g["sign_agreement"] == 1.0 and g["local_pass"]


def test_reading_global_only() -> None:
    doc = _read({"accept_turn": "global"})
    g = doc["groups"]["accept_turn"]
    assert doc["readings"]["accept_turn"] == "global_only", g["probes"]
    assert g["global_pass"] and not g["local_pass"]


def test_reading_unstable() -> None:
    doc = _read({"routing": "unstable"})
    g = doc["groups"]["routing"]
    assert doc["readings"]["routing"] == "unstable"
    assert g["H1"] > 83.7 and g["sign_agreement"] < 0.7


def test_reading_inconclusive() -> None:
    doc = _read({"routing": "inconclusive"})
    g = doc["groups"]["routing"]
    assert doc["readings"]["routing"] == "inconclusive" and 83.7 / 2 < g["H1"] <= 83.7


def test_reading_inconclusive_when_probes_cannot_be_fitted() -> None:
    rows, summary, feats = synth({})
    rows = [r for r in rows if r["cls"] != "routing"] + [_row(f"z{i}", f"w{i % 12}", "routing", 0.0, 0.0)
                                                          for i in range(40)]
    doc = fa.analyse(rows, summary, feats, fa.AuditConfig(), [], False)
    assert not doc["groups"]["routing"]["probes_testable"] and doc["readings"]["routing"] == "inconclusive"


def test_reading_coordinated_only() -> None:
    moves = [_row(f"m{i}", f"w{i % 12}", "restore", 10.0, 10.0, kind="coord", coord_type="hold", move=f"m{i}")
             for i in range(24)]
    doc = _read({}, extra=moves)
    assert doc["readings"] == dict.fromkeys(fa.READING_GROUPS, "exhausted")
    assert doc["coordinated"]["H1"] > 83.7 and doc["coordinated"]["sign_agreement"] == 1.0
    assert doc["coordinated_only"] is True
    doc = _read({"gates": "hidden"}, extra=moves)
    assert doc["coordinated_only"] is False


def test_the_clairvoyant_bound_never_enters_a_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = _read({"gates": "clair"})
    g = doc["groups"]["gates"]
    assert g["clairvoyant_bound"] > 1000 and g["H1"] == 0.0
    assert doc["readings"]["gates"] not in fa.HEADROOM_READINGS
    orig = fa.headroom

    def fake(rows: Any, d: Any, classes: Any, future: str = "second") -> float:
        return 1e12 if future == "clairvoyant" else orig(rows, d, classes, future)

    for cases in ({"gates": "clair"}, {}, {"gates": "hidden"}, {"routing": "unstable"}):
        before = _read(cases)
        monkeypatch.setattr(fa, "headroom", fake)
        after = _read(cases)
        monkeypatch.setattr(fa, "headroom", orig)
        assert after["readings"] == before["readings"] and after["coordinated_only"] == before["coordinated_only"]
        assert all(after["groups"][x]["H1"] == before["groups"][x]["H1"] for x in fa.READING_GROUPS)
        assert after["groups"]["gates"]["clairvoyant_bound"] == 1e12


def test_flagged_forks_never_carry_a_reading_and_the_calm_guard() -> None:
    rows, summary, feats = synth({"gates": "hidden"})
    # every positive gate fork's branch dies: without flagged forks no headroom remains
    rows2 = [{**r, "dead_base": True} if r["cls"] in fa.GATE_CLASSES and r["d"]["units"] > 0 else r for r in rows]
    doc = fa.analyse(rows2, summary, feats, fa.AuditConfig(), [], False)
    assert doc["readings"]["gates"] != "hidden_headroom"
    assert doc["groups"]["gates"]["with_flagged"]["reading"] == "hidden_headroom"
    # review ruling 6, branch 1: calm worlds shown to lack headroom (90 non-zero calm forks, calm H1 <= F_ref / 2)
    def calm_as(v: float) -> list[dict]:
        return [{**r, "regime": "shocked"} if r["cls"] in fa.GATE_CLASSES and int(r["world"][1:]) < 9
                else ({**r, "d": {**r["d"], "units": v}, "d2": {**r["d2"], "units": v}}
                      if r["cls"] in fa.GATE_CLASSES else r) for r in rows]
    doc = fa.analyse(calm_as(-1.0), summary, feats, fa.AuditConfig(), [], False)
    g = doc["groups"]["gates"]
    assert g["calm_check"]["calm_nonzero_forks"] == 90 and g["calm_check"]["calm_H1"] <= 83.7 / 2
    assert g.get("reading_before_regime_check") == "hidden_headroom" and doc["readings"]["gates"] == "inconclusive"
    assert not g["calm_underpowered"]
    # branch 2: too few non-zero calm forks to tell -> the pooled reading stands, flagged calm_underpowered
    doc = fa.analyse(calm_as(0.0), summary, feats, fa.AuditConfig(), [], False)
    g = doc["groups"]["gates"]
    assert g["calm_check"]["calm_nonzero_forks"] == 0 and not g["calm_check"]["calm_powered"]
    assert doc["readings"]["gates"] == "hidden_headroom" and g["calm_underpowered"]
    assert "reading_before_regime_check" not in g
    # calm with headroom: the reading stands, no flag
    doc = fa.analyse(rows, summary, feats, fa.AuditConfig(), [], False)
    assert doc["readings"]["gates"] == "hidden_headroom" and not doc["groups"]["gates"]["calm_underpowered"]


def test_an_invalid_run_gives_no_reading() -> None:
    rows, summary, feats = synth({})
    doc = fa.analyse(rows, summary, feats, fa.AuditConfig(), ["1 null forks are not exact"], False)
    assert doc["status"] == "invalid" and doc["readings"] is None


def test_the_probe_se_is_clustered_by_world_episode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Supervisor ruling 4 (v23): forks of one world-episode are correlated, so the probe's 2 SE is clustered by
    world-episode. A case where the per-fork SE passes and the clustered SE fails must not pass the probe."""
    x = np.array([10.0] * 240 + [-12.0] * 120)
    w = np.ones(len(x))
    clus = np.array([f"w{i // 30}|1" for i in range(len(x))])
    m, se_fork, se_cl = fa._wmean(x, w), fa._wse(x, w), fa._wse_clustered(x, w, clus)
    assert m > 2 * se_fork and m < 2 * se_cl
    # one fork per cluster: the clustered SE is the per-fork SE × sqrt(n / (n − 1))
    one = np.array([f"c{i}" for i in range(len(x))])
    assert fa._wse_clustered(x, w, one) == pytest.approx(se_fork * math.sqrt(len(x) / (len(x) - 1)))
    assert fa._wse_clustered(x, w, np.array(["c"] * len(x))) == math.inf
    # probe_result with a rule that changes every decision: realised = Δ1 itself
    rows = [_row(f"f{i}", f"w{i // 30}", "restore", v, v) for i, v in enumerate(x)]
    feats = {r["fork_id"]: {"local": [0.0], "global": [0.0]} for r in rows}
    monkeypatch.setattr(fa, "probe", lambda xx, yy, g, model, cfg: np.ones(len(yy)))
    p = fa.probe_result(rows, feats, "local", "ridge", {"restore": 100.0}, 0.0, fa.AuditConfig())
    assert p["testable"] and p["mean_realised"] > 2 * p["se_per_fork"] and not p["passes"]
    assert p["se"] == pytest.approx(se_cl) and p["clusters"] == 12
    # the full reading: per-fork SE would read hidden_headroom; clustered, no probe passes
    monkeypatch.undo()
    doc = _read({"gates": "clustered"})
    g = doc["groups"]["gates"]
    assert g["H1"] > 83.7 and g["sign_agreement"] == 1.0 and g["probes_testable"]
    assert not g["local_pass"] and not g["global_pass"] and doc["readings"]["gates"] == "unstable", g["probes"]
    assert any(q["mean_realised"] > 2 * q["se_per_fork"] for q in g["probes"].values())


# --- 6.5 / 6.6 the second-future sample and v23 ---


def test_the_second_future_is_drawn_only_from_accepted_worlds_and_keeps_its_count() -> None:
    cfg = dataclasses.replace(CFG, sf_classes=["restore"], train_share=0.0)
    specs = [{"fork_id": f"main|w{w}|{w}|single|{k}|prod_0|restore|0", "kind": "single", "cls": "restore",
              "sf": False, "train": False} for w in range(4) for k in range(10)]
    fa.select_subsamples(specs, cfg, {"w0|0", "w1|1"})
    sf = [s for s in specs if s["sf"]]
    assert len(sf) == round(0.4 * 40) and all(fa._we(s["fork_id"]) in ("w2|2", "w3|3") for s in sf)
    # fewer accepted forks than the target: all of them, never a refused world's
    specs2 = copy.deepcopy(specs)
    for s in specs2:
        s["sf"] = False
    fa.select_subsamples(specs2, dataclasses.replace(cfg, sf_share=0.9), {"w0|0", "w1|1"})
    assert sum(s["sf"] for s in specs2) == 20
    # plan_run: the registered refusal list must agree with the jobs' configs
    decs = [[c, "prod_0", "restore", 0, c % 2, 1] for c in range(10)]
    cen = {"decisions": decs, "horizon": 10, "gates": {}, "declarers": {}}
    jobs = [{"arm": "main", "world": f"w{w}", "episode": w, "sf_excluded": "pattern:hit" if w < 2 else None}
            for w in range(4)]
    cens = {fa.job_key(j): cen for j in jobs}
    cfg2 = dataclasses.replace(cfg, quotas={"restore": 10}, null_per_episode=0, coord_per_episode=0,
                               sf_excluded_12=[["w0", 0], ["w1", 1]])
    plan = fa.plan_run(jobs, cens, cfg2)
    assert {fa._we(s["fork_id"]) for v in plan.values() for s in v if s["sf"]} == {"w2|2", "w3|3"}
    with pytest.raises(ValueError, match="second-future exclusions"):
        fa.plan_run(jobs, cens, dataclasses.replace(cfg2, sf_excluded_12=[["w0", 0]]))
    # the estimate counts only what the accepted worlds can hold
    est = fa.estimate(TIMING, fa.AuditConfig())
    assert est["sf_forks"] == {"gates": 634, "accept_turn": 422, "routing": 288}
    v23 = fa.registered_audit_config()
    assert fa.estimate(TIMING, v23)["sf_forks"] == est["sf_forks"]  # 15 forkable of 24 hold 40%
    assert all(est["sf_forks"][g] <= 15 * sum(fa.AuditConfig().quotas[c] for c in cls)
               for g, cls in fa.READING_GROUPS.items())
    few = dataclasses.replace(v23, sf_excluded_12=[list(x) for x in fa.V23_WORLDS_12[:15]])
    assert fa.estimate(TIMING, few)["sf_forks"]["routing"] == 9 * 30
    assert fa.estimate(TIMING, few)["cpu_seconds"]["second_future"] < est["cpu_seconds"]["second_future"]


def test_v23_is_frozen_pinned_and_equal_to_the_code() -> None:
    from tokenomics.eval.provenance import sha256_file

    assert fa.PREREG_V23_SHA256 == sha256_file(str(fa.PREREG_V23_PATH))
    assert fa.prereg_problems() == []
    doc = json.loads(fa.PREREG_V23_PATH.read_text())
    assert doc == json.loads(json.dumps(fa.registered_prereg_v23()))
    cfg = fa.registered_config(False)
    assert dataclasses.asdict(cfg) == dataclasses.asdict(fa.registered_audit_config())
    assert len(cfg.worlds_12) == 24 and len(cfg.worlds_42) == 3 and len(cfg.sf_excluded_12) == 9
    assert (cfg.train_share, cfg.p42_episodes, cfg.sf_share, cfg.sf_floor, cfg.f_ref) == (0.03, 3, 0.4, 250, 83.7)
    assert {(w, int(e)) for w, e in cfg.sf_excluded_12} == {(k.split("|")[0], int(k.split("|")[1]))
                                                         for k, v in fa.V23_PREFLIGHT_12.items() if not (v[5] and v[6])}
    assert sum(v[5] and v[6] for v in fa.V23_PREFLIGHT_12.values()) == 15  # forkable for a second future
    assert doc["checkpoints_sha256"] and fa.TURN_MODELS_SHA256 in doc["checkpoints_sha256"].values()
    assert any("clustered by world-episode" in r for r in doc["supervisor_rulings_2026_11_26"])


def test_scripted_demand_worlds_get_no_second_future_and_cannot_raise_sign_agreement() -> None:
    """Supervisor ruling (2026-11-26): a scripted-only world-episode's two futures are identical; its forks are
    never selected for the second future and never enter H1, sign agreement or the probes."""
    cfg = dataclasses.replace(CFG, sf_classes=["restore"], train_share=0.0, quotas={"restore": 10},
                              null_per_episode=0, coord_per_episode=0)
    decs = [[c, "prod_0", "restore", 0, c % 2, 1] for c in range(10)]
    cen = {"decisions": decs, "horizon": 10, "gates": {}, "declarers": {}}
    jobs = [{"arm": "main", "world": f"w{w}", "episode": w,
             "sf_excluded": fa.SCRIPTED if w == 0 else ("pattern:switch" if w == 1 else None)} for w in range(4)]
    plan = fa.plan_run(jobs, {fa.job_key(j): cen for j in jobs}, cfg)
    sf = [s for v in plan.values() for s in v if s["sf"]]
    assert len(sf) == 16 and not any(fa._we(s["fork_id"]) in ("w0|0", "w1|1") for s in sf)
    # planted identical-future rows (Δ2 = Δ1, flagged scripted_demand) change no deciding number
    rows, summary, feats = synth({"routing": "unstable"})
    base = fa.analyse(rows, summary, feats, fa.AuditConfig(), [], False)
    planted = [_row(f"s{i}", f"w{i % 12}", "routing", 30.0 * (1 if i % 2 else -1), 30.0 * (1 if i % 2 else -1),
                    scripted_demand=True) for i in range(400)]
    for r in planted:
        feats[r["fork_id"]] = {"local": [0.0] * fa.LOCAL_DIM, "global": [0.0] * (fa.LOCAL_DIM + 256)}
    doc = fa.analyse(rows + planted, summary, feats, fa.AuditConfig(), [], False)
    g0, g1 = base["groups"]["routing"], doc["groups"]["routing"]
    assert g0["sign_agreement"] < 0.7 and g1["sign_agreement"] == g0["sign_agreement"]
    assert g1["H1"] == g0["H1"] and g1["reading"] == g0["reading"] == "unstable"
    assert g1["probes"] == g0["probes"] and g1["scripted_demand_forks"] == 400
    # they are reported: the clairvoyant bound and D9 see them
    assert g1["clairvoyant_bound"] != g0["clairvoyant_bound"]
    assert doc["reported"]["scripted_demand_forks"] == 400


# --- review rulings (2026-11-26) ---


def test_a_group_below_the_second_future_floor_reads_inconclusive() -> None:
    rows, summary, feats = synth({"gates": "hidden"})
    doc = fa.analyse(rows, summary, feats, fa.AuditConfig(), [], False)
    assert doc["second_future_forks_realised"]["gates"] == 360 and not doc["below_floor"]["gates"]
    # drop second futures until 249 remain on the gates (deaths and scripted rows also leave the count)
    gates = [r for r in rows if r["cls"] in fa.GATE_CLASSES]
    cut = {r["fork_id"] for r in gates[249:]}
    rows2 = [{k: v for k, v in r.items() if k != "d2"} if r["fork_id"] in cut else r for r in rows]
    rows2[0] = {**rows2[0], "dead_fork2": True}  # a death-flagged fork leaves the realised count
    doc = fa.analyse(rows2, summary, feats, fa.AuditConfig(), [], False)
    g = doc["groups"]["gates"]
    assert doc["second_future_forks_realised"]["gates"] == 248 and doc["below_floor"]["gates"]
    assert g["reading"] == "inconclusive" and g["reading_before_floor"] == "hidden_headroom"
    assert doc["readings"]["gates"] == "inconclusive"
    assert fa.analyse(rows2, summary, feats, dataclasses.replace(fa.AuditConfig(), sf_floor=200), [],
                      False)["readings"]["gates"] == "hidden_headroom"


def test_sign_agreement_at_exactly_the_line_passes() -> None:
    cfg = fa.AuditConfig()
    assert fa.reading_rule(100.0, 0.7, True, False, True, cfg) == "hidden_headroom"
    assert fa.reading_rule(100.0, 0.7, False, True, True, cfg) == "global_only"
    assert fa.reading_rule(100.0, 0.7 - 1e-9, True, False, True, cfg) == "unstable"

    def moves(agree: int) -> list[dict]:
        return [_row(f"m{i}", f"w{i}", "restore", 10.0, 10.0 if i < agree else -10.0, kind="coord",
                     coord_type="hold", move=f"m{i}") for i in range(10)]
    doc = _read({}, extra=moves(7))
    assert doc["coordinated"]["sign_agreement"] == 0.7 and doc["coordinated_only"] is True
    assert _read({}, extra=moves(6))["coordinated_only"] is False


def test_h1_is_also_reported_with_decisions_over_the_forkable_episodes() -> None:
    rows, summary, feats = synth({"gates": "hidden"})
    for i, k in enumerate(sorted(summary)):
        summary[k] = {**summary[k], "sf_excluded": "scripted_demand" if i < 3 else None,
                      "decisions": dict.fromkeys(fa.CLASSES, 50 if i < 3 else 100)}
    doc = fa.analyse(rows, summary, feats, fa.AuditConfig(), [], False)
    assert doc["forkable_episodes"] == 9 and doc["decisions_per_episode_forkable"]["restore"] == 100
    assert doc["decisions_per_episode"]["restore"] == pytest.approx((3 * 50 + 9 * 100) / 12)
    g = doc["groups"]["gates"]
    assert g["H1_forkable_d"] == pytest.approx(g["H1"] * 100 / ((3 * 50 + 9 * 100) / 12))


def _tjobs() -> list[dict]:
    main = [{"arm": "main", "size": 12, "world": w, "episode": e,
             "sf_excluded": "x" if [w, e] in [list(x) for x in fa.V23_SF_EXCLUDED_12] else None}
            for w, e in fa.V23_WORLDS_12]
    ctrl = [{**j, "arm": "control"} for j in main[::2][:12]]
    p42 = [{"arm": "p42", "size": 42, "world": w, "episode": e, "sf_excluded": None} for w, e in fa.V23_WORLDS_42]
    return main + ctrl + p42


def test_timing_worlds_are_the_median_and_slowest_forkable_ones_and_scale_to_the_arm_mean() -> None:
    picks = fa.timing_picks(_tjobs(), fa.EXP0130_EPISODE_SECONDS)
    got = {a: [[p["job"]["world"], p["job"]["episode"]] for p in ps] for a, ps in picks.items()}
    assert got == fa.V23_TIMING_PICKS
    rec = fa.EXP0130_EPISODE_SECONDS
    main_mean = sum(rec.values()) / 24
    assert picks["main"][0]["arm_recorded_mean"] == pytest.approx(main_mean)  # 23.64 s
    for arm in ("main", "control"):
        forkable = sorted(rec[f"{j['world']}|{j['episode']}"] for j in _tjobs()
                          if j["arm"] == arm and not j["sf_excluded"])
        assert [p["recorded_seconds"] for p in picks[arm]] == [forkable[len(forkable) // 2], forkable[-1]]
        assert all(p["scale"] == pytest.approx(p["arm_recorded_mean"] / p["recorded_seconds"]) for p in picks[arm])
    assert picks["p42"][0]["scale"] == 1.0
    src = REPO / fa.EXP0130_EPISODE_ROWS
    if src.exists():
        from tokenomics.eval.provenance import sha256_file

        assert sha256_file(str(src)) == fa.EXP0130_EPISODE_ROWS_SHA256
        assert fa.recorded_episode_seconds(src) == rec
    # the estimate scales each variant and takes the larger per arm
    cheap = {**TIMING["arms"]["main"], "world": "a", "episode": 1, "scale": 1.0, "pick": "median"}
    dear = {**TIMING["arms"]["main"], "world": "b", "episode": 2, "scale": 2.0, "pick": "slowest"}
    two = {**TIMING, "arms": {**TIMING["arms"], "main": {"variants": [cheap, dear]}}}
    one = {**TIMING, "arms": {**TIMING["arms"], "main": fa.scaled_variants({"variants": [dear]})[0]}}
    assert fa.estimate(two, fa.AuditConfig())["cpu_seconds"] == fa.estimate(one, fa.AuditConfig())["cpu_seconds"]
    assert fa.scaled_variants({"variants": [dear]})[0]["fork_seconds"]["restore"] == 4.0
    assert fa.timing_worlds(two)["main"] == [["a", 1], ["b", 2]]


def test_size_refuses_an_inexact_timing_and_every_refusal_exits_2(tmp_path: Path,
                                                                   capsys: pytest.CaptureFixture) -> None:
    f = tmp_path / "timing.json"
    f.write_text(json.dumps({**TIMING, "null_exact": False}))
    for extra in ([], ["--billed-vcpu-h", "0"]):
        with pytest.raises(SystemExit) as exc:
            fa.main(["--mode", "size", "--dry-run", "--timing", str(f), "--out-dir", str(tmp_path / "o"), *extra])
        assert exc.value.code == 2
    assert "null forks were not exact" in capsys.readouterr().err and not (tmp_path / "o").exists()
    f.write_text(json.dumps({**TIMING, "null_exact": True}))
    assert fa.main(["--mode", "size", "--dry-run", "--timing", str(f), "--billed-vcpu-h", "0",
                    "--out-dir", str(tmp_path / "o")]) == 0
