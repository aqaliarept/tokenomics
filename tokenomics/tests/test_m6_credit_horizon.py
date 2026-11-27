"""add-credit-horizon-test 1.1 (m6_credit_horizon, the gradient set): E3's advantages are m6_stage0's, the gates'
gradient is the PPO surrogate's (clip and KL off), the orderer's matches a finite difference on a tiny model, the
three discounts come from one rollout set, the job is deterministic, and the recorded routing plays EXP-0130's
episode. 1.2 (directions and matched steps): the directions are unit means and m6_power's random one, a zero step
leaves every output identical, the calibrated KL is within tolerance for both roles, the bisection's void rules,
and + and − steps of the same ε are mirror images in parameters. Horizon <= 6."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tokenomics.train import m6_credit_horizon as ch  # noqa: E402
from tokenomics.train import m6_onpolicy as op  # noqa: E402
from tokenomics.train import m6_stage0 as s0  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
E = REPO / "experiments"
TURNS = E / "EXP-0126-m6-turn-imitation-v15/artifacts/models.pt"
START = E / "EXP-0110-m6-stage0/artifacts/start_models.pt"
CAL = E / "EXP-0110-m6-stage0/artifacts/calibration.json"
EXP0130_CAL = E / "EXP-0130-m6-power-f40-gates/artifacts/calibration.json"
TRAINING = E / "EXP-0058-es-gradient-probe/bar"
WORLD = "ws-atlas-v1-12-0060"
HORIZON = 6


def _lfs(p: Path) -> bool:
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


needs = pytest.mark.skipif(not (_lfs(TURNS) and _lfs(START) and CAL.exists()
                                and (TRAINING / "training_worlds.json").exists()), reason="records absent")


def _job(npz_dir: Path, horizon: int = HORIZON) -> dict[str, Any]:
    from tokenomics.train import m6_imitation as im
    from tokenomics.train import m6_turn_imitation as ti

    ts, train, _ = im._training(str(TRAINING))
    job = ti._jobs(ts, [w for w in train if w[0] == WORLD][:1], "credit_horizon_test", "x", horizon)[0]
    cal = json.loads(CAL.read_text())
    job.update({"turn_models": str(TURNS), "replenish_models": str(START), "weights": ch.reward_weights(cal, horizon),
                "unit_scale": ch.unit_scale(cal, job), "npz_dir": str(npz_dir)})
    return job


def _strip(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in ("seconds", "npz")}


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One gradient job, with its rollouts captured and its calls counted."""
    job = _job(tmp_path_factory.mktemp("npz"))
    calls = {"play_sibling": 0, "weighted_score": 0}
    captured: dict[str, Any] = {}
    play_sibling, weighted_score, play_seed = ch.play_sibling, ch.weighted_score, ch.play_seed

    def count_play(*a: Any, **k: Any) -> Any:
        calls["play_sibling"] += 1
        return play_sibling(*a, **k)

    def count_ws(*a: Any, **k: Any) -> Any:
        calls["weighted_score"] += 1
        return weighted_score(*a, **k)

    def capture(*a: Any, **k: Any) -> Any:
        captured["sibs"] = play_seed(*a, **k)
        return captured["sibs"]

    with pytest.MonkeyPatch.context() as mpatch:
        mpatch.setattr(ch, "play_sibling", count_play)
        mpatch.setattr(ch, "weighted_score", count_ws)
        mpatch.setattr(ch, "play_seed", capture)
        row = ch.gradient_job(job)
    return {"job": job, "row": row, "calls": calls, "sibs": captured["sibs"], "npz": ch.load_npz(row["npz"])}


# --- advantages ---


def test_advantages_equal_stage0_on_synthetic_rewards() -> None:
    rng = np.random.default_rng(3)
    lengths = (7, 5, 7, 6)  # a sibling that died early: zero advantage past the shortest
    sibs = [{"rewards": rng.normal(size=n).tolist()} for n in lengths]
    adv = ch.seed_advantages(sibs, ch.GAMMAS)
    rows = [{"seed": "a", "sibling": i, "rewards": s["rewards"]} for i, s in enumerate(sibs)]
    for k, gm in enumerate(ch.GAMMAS):
        ref = s0.advantages(s0._by_seed(rows), "E3", gm)["a"]
        for i in range(4):
            assert np.array_equal(adv[k][i], ref[i])
            assert len(adv[k][i]) == lengths[i] and not adv[k][i][5:].any()
    # E3 by hand at one cycle: return-to-go minus the mean of the other three
    gm, t = 0.8, 2
    rtg = [sum(gm ** j * x for j, x in enumerate(s["rewards"][t:])) for s in sibs]
    assert adv[1][0][t] == pytest.approx(rtg[0] - (rtg[1] + rtg[2] + rtg[3]) / 3, rel=1e-12)


@needs
def test_job_advantages_equal_stage0(run: dict[str, Any]) -> None:
    rows = [{"seed": "x", "sibling": i, "rewards": s["rewards"]} for i, s in enumerate(run["sibs"])]
    adv = ch.seed_advantages(run["sibs"])
    for k, gm in enumerate(ch.GAMMAS):
        ref = s0.advantages(s0._by_seed(rows), "E3", gm)["x"]
        assert all(np.array_equal(a, b) for a, b in zip(adv[k], ref))


# --- the gates: the PPO surrogate's gradient ---


@needs
def test_gates_gradient_equals_ppo_loss_without_clip_and_kl(run: dict[str, Any], monkeypatch: pytest.MonkeyPatch
                                                            ) -> None:
    model, _om = ch._models(run["job"])
    sibs = run["sibs"]
    adv = ch.seed_advantages(sibs)
    params = model.trainable()
    monkeypatch.setitem(op.CFG, "clip", 1e9)
    monkeypatch.setitem(op.CFG, "kl_coef", 0.0)
    for k in range(len(ch.GAMMAS)):
        batch = [{**d, "adv": float(adv[k][i][d["cycle"]]) if d["cycle"] < len(adv[k][i]) else 0.0}
                 for i, s in enumerate(sibs) for d in s["decisions"]["gates"]]
        loss, st = op.ppo_loss(model, model, batch, ch.EXPLORE_TEMPS)
        assert st["clip_frac"] == 0 and st["kl"] == 0.0
        ref = ch._flat(torch.autograd.grad(loss, params, allow_unused=True), params).double().numpy()
        # ppo_loss = −(1 / n) Σ ratio·A, ratio = 1 at the rollout's weights: its gradient = −(G / n) g_s
        got = run["npz"]["grads"]["gates"][k]
        assert np.linalg.norm(got) > 0
        np.testing.assert_allclose(got, -len(batch) / ch.SIBLINGS * ref, rtol=1e-4,
                                   atol=1e-6 * np.abs(got).max())


# --- the orderer: a finite difference on a tiny model ---


def _double_features(f: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.astype(np.float64) if isinstance(v, np.ndarray) and v.dtype == np.float32 else v)
            for k, v in f.items()}


@needs
def test_orderer_gradient_matches_finite_difference(run: dict[str, Any]) -> None:
    from tokenomics.train import m6_gnn as g
    from tokenomics.train import m6_mappo as mp

    torch.manual_seed(11)
    tiny = g.OrdererGNN(hidden=4, rounds=1)
    model, _om = ch._models(run["job"])
    sibs = ch.play_seed({**run["job"], "horizon": 4}, model, tiny)
    grads = ch.seed_gradients(sibs, model, tiny)["orderer"]
    adv = ch.seed_advantages(sibs)
    om64 = copy.deepcopy(tiny).double()
    decs = [(i, {**d, "f": _double_features(d["f"])}) for i, s in enumerate(sibs) for d in s["decisions"]["orderer"]]
    assert sum(len(d["picks"]) > 0 for _i, d in decs) > 0

    def objective(om: Any, k: int) -> float:
        """(1 / G) Σ_i Σ_d A_i,t(γ) log π(a_d) in float64 (m6_gnn builds some buffers at the default dtype)."""
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            with torch.no_grad():
                tot = 0.0
                for i, d in decs:
                    a = adv[k][i]
                    if d["cycle"] < len(a) and a[d["cycle"]] != 0:
                        tot += float(a[d["cycle"]]) * float(mp.orderer_logp(om, d["f"], d["picks"])[0])
        finally:
            torch.set_default_dtype(prev)
        return tot / ch.SIBLINGS

    ps = list(om64.parameters())
    n = sum(p.numel() for p in ps)
    h = 1e-5
    gen = torch.Generator().manual_seed(5)
    for k in range(len(ch.GAMMAS)):
        assert np.linalg.norm(grads[k]) > 0
        for _ in range(2):
            u = torch.randn(n, generator=gen, dtype=torch.float64)
            u /= u.norm()
            side = []
            for sign in (1, -1):
                m = copy.deepcopy(om64)
                with torch.no_grad():
                    j = 0
                    for p in m.parameters():
                        p.add_(sign * h * u[j:j + p.numel()].view_as(p))
                        j += p.numel()
                side.append(objective(m, k))
            fd = (side[0] - side[1]) / (2 * h)
            assert float(grads[k] @ u.numpy()) == pytest.approx(fd, rel=1e-3, abs=1e-7)


# --- one rollout set for the three discounts ---


@needs
def test_three_discounts_come_from_one_rollout_set(run: dict[str, Any]) -> None:
    # 4 sibling episodes, one weighted backward pass per sibling and role, whatever the number of discounts
    assert run["calls"] == {"play_sibling": ch.SIBLINGS, "weighted_score": ch.SIBLINGS * len(ch.ROLES)}
    z = run["npz"]
    model, om = ch._models(run["job"])
    assert z["gammas"] == ch.GAMMAS
    for role, ps in (("gates", model.trainable()), ("orderer", list(om.parameters()))):
        assert z["grads"][role].shape == (len(ch.GAMMAS), sum(p.numel() for p in ps))
    # each discount's row = that discount alone on the same recorded rollouts
    for k, gm in enumerate(ch.GAMMAS):
        one = ch.seed_gradients(run["sibs"], model, om, gammas=(gm,))
        for role in ch.ROLES:
            np.testing.assert_allclose(z["grads"][role][k], one[role][0], rtol=1e-12, atol=0)
    # the discounts differ (they are not one gradient saved three times)
    for role in ch.ROLES:
        assert not np.allclose(z["grads"][role][0], z["grads"][role][2])


@needs
def test_npz_holds_rewards_and_gradients(run: dict[str, Any]) -> None:
    z, row = run["npz"], run["row"]
    assert (z["world"], z["episode"]) == (WORLD, int(run["job"]["episode"]))
    assert z["rewards"] == [s["rewards"] for s in run["sibs"]] == row["rewards"]
    assert all(len(r) == HORIZON for r in z["rewards"])
    assert z["units"] == row["units"] and z["dead"] == row["dead"]
    assert z["decisions"].tolist() == [[row["decisions"][r][i] for r in ch.ROLES] for i in range(ch.SIBLINGS)]
    assert all(n > 0 for r in ch.ROLES for n in row["decisions"][r])
    assert row["grad_norm"]["gates"] == pytest.approx([float(np.linalg.norm(x)) for x in z["grads"]["gates"]])


# --- determinism and fidelity to EXP-0130's exploring policy ---


@needs
def test_job_is_deterministic(run: dict[str, Any], tmp_path: Path) -> None:
    row2 = ch.gradient_job({**run["job"], "npz_dir": str(tmp_path)})
    assert _strip(row2) == _strip(run["row"])
    z2 = ch.load_npz(row2["npz"])
    for role in ch.ROLES:
        assert np.array_equal(z2["grads"][role], run["npz"]["grads"][role])
    assert z2["rewards"] == run["npz"]["rewards"]


@needs
def test_recorded_routing_plays_exp0130s_episode(run: dict[str, Any]) -> None:
    """`GradientPolicy` (routing by m6_mappo's recorder) plays the episode `m6_onpolicy.OnPolicy` plays (routing by
    m6_stage0b's explorer), the EXP-0130 path: the same rewards, gate draws and routing."""
    from tokenomics.eval.runner import run_episode

    job = run["job"]
    model, om = ch._models(job)

    def play(pol: Any) -> tuple[list[float], list[np.ndarray]]:
        env, tr = ch._env_tracker({**job, "replicate": ch.REPLICATE_BASE})
        acts: list[np.ndarray] = []

        def ordering(e: Any, a: str) -> np.ndarray:
            acts.append(pol.ordering(e, a))
            return acts[-1]

        run_episode(env, pol.producing, ordering, seed=job["episode"], action_seed=None, fund_policy=pol.fund,
                    accept_policy=pol.accept)
        return [float(x) for x in tr.rewards(float(job["unit_scale"]))], acts

    pol = op.OnPolicy(model, model, om, ch.sibling_rng(job, 0), ch.EXPLORE_TEMPS)
    rewards, acts = play(pol)
    rec = ch.GradientPolicy(model, om, ch.sibling_rng(job, 0))
    rewards_rec, acts_rec = play(rec)
    sib = run["sibs"][0]
    assert rewards == rewards_rec == sib["rewards"]
    assert len(acts) == len(acts_rec) >= len(sib["decisions"]["orderer"]) > 0
    assert all(np.array_equal(a, b) for a, b in zip(acts, acts_rec))  # the routing, action by action
    assert [d["bits"].tolist() for d in pol.decisions] == [d["bits"].tolist() for d in sib["decisions"]["gates"]]
    assert sib["counts"] == pol.counts == rec.counts


@pytest.mark.skipif(not EXP0130_CAL.exists(), reason="EXP-0130 record absent")
def test_explore_temps_are_exp0130s() -> None:
    t = op.temps_from(json.loads(EXP0130_CAL.read_text()))
    assert t.gates == ch.EXPLORE_TEMPS.gates and t.replenish_sigma == ch.EXPLORE_TEMPS.replenish_sigma == 0.0
    assert t.explore_turns is ch.EXPLORE_TEMPS.explore_turns is False  # the turn temperatures are never read


# --- 1.2: directions and matched steps (design.md D4, D5) ---


def _bits(t: torch.Tensor) -> np.ndarray:
    """The raw bit pattern (tells −0.0 from 0.0)."""
    return t.detach().reshape(-1).contiguous().numpy().view(np.uint8)


def _all_params(model: Any, om: Any) -> list[torch.Tensor]:
    return [*model.parameters(), *om.parameters()]


@pytest.fixture(scope="module")
def dirs(run: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    model, om = ch._models(run["job"])
    return {r: ch.directions([run["npz"]], model, om, r) for r in ch.ROLES}


def test_bisection_finds_the_target_and_voids() -> None:
    search = (1e-5, 1e3, 24)
    r = ch.bisect_eps(lambda e: e * e, 0.3, search)
    assert not r["void"] and r["eps"] == pytest.approx(0.3 ** 0.5, rel=1e-5) and r["kl"] == pytest.approx(0.3, rel=1e-5)
    assert r["kl_evaluations"] == 25
    up = ch.bisect_eps(lambda e: min(e * e, 0.2), 0.3, search)  # never reaches the target inside the bound
    assert up["void"] and up["at_bound"] and up["void_reason"] == "upper_bound"
    low = ch.bisect_eps(lambda e: 1.0, 0.3, search)  # above the target at the smallest ε
    assert low["void"] and low["at_bound"] and low["void_reason"] == "lower_bound"
    jump = ch.bisect_eps(lambda e: 0.0 if e < 2.0 else 1.0, 0.3, search)  # no ε gives the target
    assert jump["void"] and not jump["at_bound"] and jump["void_reason"] == "tolerance"
    # 5% is the line: a KL 4% off (either side of the jump) passes, 6% off is void
    assert not ch.bisect_eps(lambda e: 0.288 if e < 2.0 else 0.312, 0.3, search)["void"]
    assert ch.bisect_eps(lambda e: 0.282 if e < 2.0 else 0.318, 0.3, search)["void_reason"] == "tolerance"


@needs
def test_directions_are_unit_mean_gradients_and_m6_powers_random(run: dict[str, Any],
                                                                dirs: dict[str, dict[str, np.ndarray]]) -> None:
    from tokenomics.train import m6_power as pw
    from tokenomics.train import m6_stage0c as sc

    model, om = ch._models(run["job"])
    z = run["npz"]
    rng = np.random.default_rng(1)
    other = {**z, "grads": {r: rng.normal(size=z["grads"][r].shape) for r in ch.ROLES}}
    for role in ch.ROLES:
        assert tuple(dirs[role]) == ch.DIRECTIONS
        for k, gm in enumerate(ch.GAMMAS):
            d = dirs[role][f"g{gm}"]
            assert np.linalg.norm(d) == pytest.approx(1.0, abs=1e-12)
            np.testing.assert_allclose(d, z["grads"][role][k] / np.linalg.norm(z["grads"][role][k]), rtol=1e-12)
        two = ch.directions([z, other], model, om, role)
        mean = (z["grads"][role] + other["grads"][role]) / 2
        np.testing.assert_allclose(two["g0.8"], mean[1] / np.linalg.norm(mean[1]), rtol=1e-12)
        n = dirs[role]["random"].shape[0]
        u = pw.direction(n, "producer" if role == "gates" else "orderer", ch.RANDOM_K).double().numpy()
        np.testing.assert_allclose(dirs[role]["random"], u / np.linalg.norm(u), rtol=1e-12)
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)  # the draw does not depend on the default dtype
        try:
            assert np.array_equal(ch.random_direction(n, role), dirs[role]["random"])
        finally:
            torch.set_default_dtype(prev)
        assert abs(float(dirs[role]["random"] @ dirs[role]["g0.5"])) < 0.1
        with pytest.raises(ValueError):
            ch.stepped(model, om, role, dirs[role]["random"][:-1], 1.0)
    # the gates' random direction is EXP-0130's direction k = 0 (`m6_stage0c.perturbed`)
    m1 = sc.perturbed(model, 0, 1.0)
    moved = torch.cat([(a - b).detach().reshape(-1) for a, b in zip(m1.trainable(), model.trainable())])
    moved = moved.double().numpy()
    np.testing.assert_allclose(moved, dirs["gates"]["random"], atol=1e-6)
    with pytest.raises(ValueError):
        ch.directions([{**z, "grads": {r: 0 * z["grads"][r] for r in ch.ROLES}}], model, om, "gates")


def _deployed(job: dict[str, Any], model: Any, om: Any) -> tuple[list[float], list[np.ndarray], dict]:
    """A deployed episode (`m6_onpolicy.deployed_policies`): rewards, every action of every policy, the stats."""
    from tokenomics.eval.runner import run_episode

    env, tr = ch._env_tracker({**job, "replicate": ch.REPLICATE_BASE})
    pols = op.deployed_policies(model, om)
    acts: list[np.ndarray] = []

    def rec(f: Any) -> Any:
        def h(e: Any, a: str) -> Any:
            x = f(e, a)
            acts.append(np.array(x, copy=True))
            return x
        return h

    run_episode(env, rec(pols["producing"]), rec(pols["ordering"]), seed=job["episode"], action_seed=None,
                fund_policy=rec(pols["fund"]), accept_policy=rec(pols["accept"]))
    return [float(x) for x in tr.rewards(float(job["unit_scale"]))], acts, dict(env.episode_stats)


def _outputs(model: Any, om: Any, sib: dict[str, Any]) -> list[torch.Tensor]:
    with torch.no_grad():
        out = [t for d in sib["decisions"]["gates"] for t in op.decision_logp(model, d, ch.EXPLORE_TEMPS)[1].values()]
        out += [t for d in sib["decisions"]["orderer"] for t in om(d["f"])]
    return out


@needs
def test_zero_step_leaves_every_output_identical(run: dict[str, Any], dirs: dict[str, dict[str, np.ndarray]]) -> None:
    model, om = ch._models(run["job"])
    sib = run["sibs"][0]
    base_out = _outputs(model, om, sib)
    base_ep = _deployed(run["job"], model, om)
    assert len(base_ep[1]) > 0
    for role in ch.ROLES:
        d = dirs[role]["g0.8"]
        m0, o0 = ch.stepped(model, om, role, d, 0.0)
        assert all(np.array_equal(_bits(a), _bits(b)) for a, b in zip(_all_params(m0, o0), _all_params(model, om)))
        out = _outputs(m0, o0, sib)
        assert len(out) == len(base_out) and all(np.array_equal(_bits(a), _bits(b)) for a, b in zip(out, base_out))
        rewards, acts, stats = _deployed(run["job"], m0, o0)
        assert rewards == base_ep[0] and stats == base_ep[2]
        assert len(acts) == len(base_ep[1]) and all(np.array_equal(a, b) for a, b in zip(acts, base_ep[1]))
        assert ch.KLProbe(model, om, role, sib["decisions"][role][:10])(d, 0.0) == 0.0
        # the check can fail: a non-zero step moves the role's outputs
        m1, o1 = ch.stepped(model, om, role, d, 1.0)
        assert not all(torch.equal(a, b) for a, b in zip(_outputs(m1, o1, sib), base_out))


def _direct_kl(model: Any, om: Any, m1: Any, o1: Any, role: str, decs: list) -> float:
    """The mean per-decision KL as `m6_stage0c.mean_kl` (gates) and `m6_power.mean_kl` (orderer) compute it."""
    kls = []
    with torch.no_grad():
        for d in decs:
            if role == "gates":
                p0 = op.decision_logp(model, d, ch.EXPLORE_TEMPS)[1]
                p1 = op.decision_logp(m1, d, ch.EXPLORE_TEMPS)[1]
                kls.append(float(op.decision_kl(p0, p1, d, ch.EXPLORE_TEMPS)))
            else:
                tot = 0.0
                for a, b in zip(om(d["f"]), o1(d["f"])):
                    if a.shape[0] > 1:
                        la, lb = torch.log_softmax(a, 0), torch.log_softmax(b, 0)
                        tot += float((la.exp() * (la - lb)).sum())
                kls.append(tot)
    return float(np.mean(kls))


@needs
def test_calibrated_kl_is_within_tolerance_for_both_roles(run: dict[str, Any],
                                                           dirs: dict[str, dict[str, np.ndarray]]) -> None:
    model, om = ch._models(run["job"])
    before = [p.detach().clone() for p in _all_params(model, om)]
    cases = (("gates", "g0.5", 1, 0.1), ("gates", "random", -1, 0.3),
             ("orderer", "g0.8", 1, 0.3), ("orderer", "random", 1, 0.1))
    for role, name, sign, target in cases:
        decs = ch.calibration_set([d for s in run["sibs"] for d in s["decisions"][role]], 40)
        assert len(decs) == 40
        r = ch.eps_for(model, om, role, dirs[role][name], sign, target, decs)
        print(f"[1.2] {role} {name} {sign:+d} {target}: eps {r['eps']:.4g} kl {r['kl']:.5f} "
              f"evals {r['kl_evaluations']} {r['seconds']:.2f}s")
        assert not r["void"] and r["void_reason"] is None
        assert abs(r["kl"] / target - 1.0) <= ch.KL_TOLERANCE
        assert r["step"] == sign * r["eps"] and r["iterations"] == ch.EPS_SEARCH[role][2] == 24
        assert ch.EPS_SEARCH[role] == (1e-5, 1e3, 24)  # `m6_stage0c.eps_for`'s search, both roles
        assert r["calibration_digest"] == ch.calibration_digest(role, decs) and r["calibration_decisions"] == 40
        # the arm's model has that KL, recomputed without the probe
        m1, o1 = ch.stepped(model, om, role, dirs[role][name], r["step"])
        assert _direct_kl(model, om, m1, o1, role, decs) == pytest.approx(r["kl"], rel=1e-6)
    assert all(torch.equal(a, b) for a, b in zip(_all_params(model, om), before))  # the start is untouched


@needs
def test_plus_and_minus_steps_are_mirror_images(run: dict[str, Any], dirs: dict[str, dict[str, np.ndarray]]) -> None:
    """For one ε: δ(−ε) = −δ(ε) bit for bit, θ± = fl(θ0 ± δ), so (θ+ − θ0) + (θ− − θ0) is only the float32
    rounding of the two sums (within one ulp). (+0.3 and −0.3 arms are mirrors only when their ε are equal: each
    side's ε is calibrated on its own.)"""
    model, om = ch._models(run["job"])
    eps = 0.7
    for role, name in ((r, n) for r in ch.ROLES for n in ("g0.99", "random")):
        d = dirs[role][name]
        p0 = [p.detach().clone() for p in ch.role_params(model, om, role)]
        mp_, op_ = ch.stepped(model, om, role, d, eps)
        mm_, om_ = ch.stepped(model, om, role, d, -eps)
        dp, dm = ch.step_tensors(p0, d, eps), ch.step_tensors(p0, d, -eps)
        plus, minus = ch.role_params(mp_, op_, role), ch.role_params(mm_, om_, role)
        assert len(plus) == len(minus) == len(p0)
        for a, x, y, sp, sm in zip(p0, plus, minus, dp, dm):
            assert torch.equal(sm, -sp) and np.array_equal(_bits(sm), _bits(-sp))
            assert torch.equal(x, a + sp) and torch.equal(y, a - sp)
            res = (x.double() - a.double()) + (y.double() - a.double())
            ulp = torch.from_numpy(np.spacing(torch.maximum(x.abs(), y.abs()).detach().numpy())).double()
            assert bool((res.abs() <= ulp).all())
        # entry by entry against the flat direction (catches a direction laid onto the wrong parameters)
        flat = torch.cat([x.reshape(-1) for x in dp])
        assert torch.equal(flat, torch.from_numpy(eps * d).float())
        assert torch.equal(torch.cat([x.reshape(-1) for x in dm]), torch.from_numpy(-eps * d).float())
        moved = torch.cat([(x - a).detach().reshape(-1) for a, x in zip(p0, plus)])
        big = torch.cat([torch.maximum(a.abs(), x.detach().abs()).reshape(-1) for a, x in zip(p0, plus)]).numpy()
        tol = np.spacing(big) + np.spacing(np.abs(flat.numpy()))  # rounding of θ0 + δ, and of δ to float32
        assert bool((np.abs(moved.double().numpy() - eps * d) <= tol).all())
        assert bool((moved[torch.from_numpy(np.abs(eps * d) > 1e-6)] != 0).all())  # every entry the step reaches
        assert float(moved.double().norm()) == pytest.approx(eps, rel=1e-3)
        # the other role's network is the start's own, untouched
        other_plus = om is op_ if role == "gates" else model is mp_
        assert other_plus


@needs
def test_calibration_digest_identifies_the_set(run: dict[str, Any]) -> None:
    """Matched steps need one calibration set per role (D5): every search row names it, and two sets differ."""
    model, om = ch._models(run["job"])
    for role in ch.ROLES:
        a = run["sibs"][0]["decisions"][role][:30]
        b = run["sibs"][1]["decisions"][role][:30]
        da = ch.calibration_digest(role, a)
        assert da == ch.calibration_digest(role, [dict(x) for x in a]) == ch.KLProbe(model, om, role, a).digest
        assert da != ch.calibration_digest(role, b)  # another episode's decisions
        assert da != ch.calibration_digest(role, a[:29])  # one decision fewer
        assert da != ch.calibration_digest(role, a[1:] + a[:1])  # another order
    g = run["sibs"][0]["decisions"]["gates"][:30]
    assert ch.calibration_digest("gates", g) != ch.calibration_digest(
        "gates", g, op.Temps(replenish_sigma=0.0, explore_turns=False, gates=(1.0, 1.0, 1.0)))
