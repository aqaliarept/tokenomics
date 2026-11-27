"""add-credit-horizon-test 1.1 (m6_credit_horizon, the gradient set): E3's advantages are m6_stage0's, the gates'
gradient is the PPO surrogate's (clip and KL off), the orderer's matches a finite difference on a tiny model, the
three discounts come from one rollout set, the job is deterministic, and the recorded routing plays EXP-0130's
episode. 1.2 (directions and matched steps): the directions are unit means and m6_power's random one, a zero step
leaves every output identical, the calibrated KL is within tolerance for both roles, the bisection's void rules,
and + and − steps of the same ε are mirror images in parameters. 1.3 / 1.4: lists, arms, the size rule, the
readings. 1.5: the pinned pre-registration v24 and the real-run refusals against it. Horizon <= 6."""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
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


# --- 1.3: the fresh lists, the job layer, timing / size (design.md D6, D9; sizing.md) ---

ATLAS = E / "EXP-0052-headroom-atlas-confirm/reclassified/atlas_v2.json"
needs_inputs = pytest.mark.skipif(not (_lfs(TURNS) and _lfs(START) and CAL.exists() and ATLAS.exists()
                                       and (TRAINING / "training_worlds.json").exists()), reason="records absent")
WORLDS = [f"ws-test-12-{i:04d}" for i in range(10)]


def test_same_seed_gives_the_same_lists() -> None:
    cfg = ch.CHConfig(grad_episodes=6, eval_episodes=25)
    a, b = ch.fresh_lists(WORLDS, cfg), ch.fresh_lists(list(reversed(WORLDS)), cfg)
    assert a == b and len(a["grad"]) == 6 and len(a["eval"]) == 25
    other = ch.fresh_lists(WORLDS, ch.CHConfig(grad_episodes=6, eval_episodes=25, sample_seed=1))
    assert other["grad"] != a["grad"]  # the seed orders the worlds
    assert {w for w, _ in other["eval"]} == set(WORLDS)
    # the evaluation set's episode j of every world precedes episode j + 1: a cut keeps a balanced prefix
    cut = ch.fresh_lists(WORLDS, ch.CHConfig(grad_episodes=6, eval_episodes=20))["eval"]
    assert cut == a["eval"][:20] and sorted(w for w, _ in cut) == sorted(WORLDS * 2)
    # its own stages: disjoint from each other and from the dry-run salts
    assert not ch.seed_problems(a, ch.earlier_stages())
    dry = ch.fresh_lists(WORLDS, cfg, dry_run=True)
    assert not set(map(tuple, dry["eval"])) & set(map(tuple, a["eval"]))


def test_an_overlap_or_an_earlier_episode_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.eval.world_space import episode_seeds

    cfg = ch.CHConfig(grad_episodes=4, eval_episodes=10)
    lists = ch.fresh_lists(WORLDS, cfg)
    clash = {"grad": lists["grad"], "eval": lists["eval"] + [lists["grad"][0]]}
    p = ch.seed_problems(clash, ch.earlier_stages())
    assert any("overlap" in x and lists["grad"][0][0] in x for x in p)
    # the same salt for both sets overlaps by construction
    monkeypatch.setattr(ch, "GRAD_STAGE", ch.EVAL_STAGE)
    same = ch.fresh_lists(WORLDS, ch.CHConfig(grad_episodes=10, eval_episodes=10, sample_seed=5))
    assert any("overlap" in x for x in ch.seed_problems(same, ch.earlier_stages()))
    # an episode an earlier M6 stage played (m6-final-read's 5th) is named with its stage
    w = WORLDS[3]
    old = int(episode_seeds(w, 5, "m6-final-read")[4])
    p = ch.seed_problems({"eval": [[w, old]]}, ch.earlier_stages())
    assert p == [f"eval: {w}|{old} was played by stage 'm6-final-read'"]
    assert ch.seed_problems({"eval": [[w, old], [w, old]]}, [])[0].startswith("eval: duplicate")


def test_a_world_outside_the_train_split_is_refused() -> None:
    views = {"ws-atlas-v1-12-0049": {"split": "validation"}, "ws-atlas-v1-12-0060": {"split": "train"}}
    train = {"ws-atlas-v1-12-0049", "ws-atlas-v1-12-0060", "ws-m4-es-train-v1-12-0000"}
    ok = {"eval": [["ws-atlas-v1-12-0060", 1], ["ws-m4-es-train-v1-12-0000", 2]]}
    assert ch.split_problems(ok, train, views) == []
    p = ch.split_problems({"eval": [["ws-atlas-v1-12-0049", 1], ["ws-atlas-v1-12-0999", 3]]}, train, views)
    assert p == ["eval: ws-atlas-v1-12-0049 is not a train-split world (split validation)",
                 "eval: ws-atlas-v1-12-0999 is not a training world"]


def test_fresh_unit_scale_is_the_worlds_mean_bar() -> None:
    cal = {"bar": {"w-a|1": 100.0, "w-a|2": 300.0, "w-b|5": 50.0}}
    assert ch.fresh_unit_scale(cal, "w-a", 100, False) == (0.5, True)
    assert ch.bar_problems({"eval": [["w-a", 9], ["w-c", 1]]}, cal) == ["no recorded EXP-0110 bar for ['w-c']"]
    with pytest.raises(ch.Refused):
        ch.fresh_unit_scale(cal, "w-c", 100, False)
    assert ch.fresh_unit_scale(cal, "w-c", 100, True) == (1.0, False)


def test_arms_follow_the_design_and_the_cuts() -> None:
    cfg = ch.CHConfig()
    arms = ch.stepped_arms(cfg)
    assert len(arms) == 24 and len({a["arm"] for a in arms}) == 24
    assert len(ch.calibrations(cfg)) == 24  # the tempered + 0.3 steps are the deployed arms' own
    steps = {c["arm"]: {"void": c["arm"] == "gates:g0.5:-0.3", "step": 0.1} for c in ch.calibrations(cfg)}
    e0 = ch.episode_arms(cfg, 0, steps)
    kinds = [a["kind"] for a in e0]
    assert kinds.count("base") == 1 and kinds.count("stepped") == 23 and kinds.count("zero") == 2
    assert kinds.count("tempered") == 9  # the tempered base + 8 directions at + 0.3
    assert [a["kind"] for a in ch.episode_arms(cfg, 8, steps)].count("zero") == 0
    assert [a["kind"] for a in ch.episode_arms(cfg, 48, steps)].count("tempered") == 0
    cut = replace_cfg(cfg, minus_arms=False, random_plus01=False, tempered=False)
    names = {a["arm"] for a in ch.stepped_arms(cut)}
    assert len(names) == 14 and "gates:random:+0.1" not in names and "gates:random:+0.3" in names
    assert all(not n.endswith("-0.3") for n in names)


def replace_cfg(cfg: Any, **kw: Any) -> Any:
    from dataclasses import replace

    return replace(cfg, **kw)


TIMING = {"scale": 1.0, "zero_exact": True, "gradient": {"seed_seconds": 60.0}, "tempered_episode_seconds": 8.0,
          "deployed": {"base": 8.0, "gates": 8.0, "orderer": 8.0},
          "calibration": {r: {"search_seconds": 15.0, "set_seconds_per_seed": 0.0} for r in ch.ROLES}}


def test_estimate_reproduces_sizing_md_at_its_rates() -> None:
    est = ch.estimate(TIMING, ch.CHConfig())
    c = est["cpu_seconds"]
    assert c["gradient"] == 2880 and c["eval_base"] == 1536 and c["eval_arms"] == 36864 and c["zero"] == 128
    assert c["tempered"] == 48 * 9 * 8  # sizing.md's 8 x 48 plus the paired tempered base
    assert c["calibration"] == 24 * 15
    # 32 workers: the gradient set in 2 rounds, the calibrations in 1, the arms by CPU-s / workers
    w = est["wall_seconds"]
    assert w["gradient"] == 120 and w["calibration"] == 15
    assert w["eval"] == pytest.approx((1536 + 36864 + 128 + 3456) / 32)
    assert 13 <= est["billed_vcpu_h"] <= 17  # sizing.md: 13 to 17 billed vCPU-h


def _limit_between(timing: dict[str, Any], hi: Any, lo: Any) -> float:
    """A billed-so-far that puts the limit between the two configs' estimates."""
    a, b = ch.estimate(timing, hi)["billed_vcpu_h"], ch.estimate(timing, lo)["billed_vcpu_h"]
    assert a > b
    return 30.0 - 1.5 * (a + b) / 2


def test_size_rule_cuts_in_the_registered_order_and_refuses_below_the_floor() -> None:
    cfg = ch.CHConfig()
    doc = ch.size_rule(TIMING, cfg, 0.0)
    assert doc["run"] and doc["cuts"] == [] and doc["limit_vcpu_h"] == 20.0
    t1 = replace_cfg(cfg, tempered=False)
    t2 = replace_cfg(t1, minus_arms=False)
    t3 = replace_cfg(t2, random_plus01=False)
    for hi, lo, want in ((cfg, t1, ["tempered_subsample"]), (t1, t2, ["tempered_subsample", "minus_arms"]),
                         (t2, t3, ["tempered_subsample", "minus_arms", "random_plus_0.1"])):
        slow = {**TIMING, "deployed": {k: 20.0 for k in TIMING["deployed"]}}
        doc = ch.size_rule(slow, cfg, _limit_between(slow, hi, lo))
        assert doc["run"] and doc["cuts"] == want, doc["cuts"]
    # then the evaluation set, down to the largest size that fits and never below 128
    slow = {**TIMING, "deployed": {k: 30.0 for k in TIMING["deployed"]}}
    lim = _limit_between(slow, t3, replace_cfg(t3, eval_episodes=160))
    doc = ch.size_rule(slow, cfg, lim)
    n = doc["config"]["eval_episodes"]
    assert doc["run"] and doc["cuts"][:3] == want and doc["cuts"][3] == f"eval_episodes:192->{n}" and 160 <= n < 192
    assert ch.estimate(slow, replace_cfg(t3, eval_episodes=n + 1))["billed_vcpu_h"] > doc["limit_vcpu_h"]
    # never cut: the base, the gradient directions' + arms, the zero steps, the gradient set
    kept = ch.CHConfig.from_dict(doc["config"])
    assert kept.grad_episodes == 48 and kept.zero_episodes == 8 and kept.roles == list(ch.ROLES)
    assert {a["arm"] for a in ch.stepped_arms(kept)} >= {ch.arm_id(r, f"g{gm}", 1, t) for r in ch.ROLES
                                                          for gm in ch.GAMMAS for t in (0.1, 0.3)}
    # below the floor: no run, the shortfall and the default cost named
    lim = _limit_between(slow, replace_cfg(t3, eval_episodes=128), replace_cfg(t3, eval_episodes=100))
    doc = ch.size_rule(slow, cfg, lim)
    assert not doc["run"] and doc["config"]["eval_episodes"] == 128
    assert doc["shortfall"]["vcpu_h_over_limit"] > 0
    assert doc["shortfall"]["default_vcpu_h"] == ch.estimate(slow, cfg)["billed_vcpu_h"]
    assert "does not fit" in doc["reason"]
    # a timing seed whose zero steps were not exact sizes nothing
    assert not ch.size_rule({**TIMING, "zero_exact": False}, cfg, 0.0)["run"]


def test_real_run_refuses_without_the_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Task 1.5 (i): v24 is pinned and the packaged file matches; no pin, another file or another SHA refuses."""
    from tokenomics.eval.provenance import sha256_file

    assert ch.PREREG_V24_SHA256 == sha256_file(str(ch.PREREG_V24_PATH))
    assert ch.prereg_problems() == []
    assert ch.registered_config(dry_run=False) == ch.CHConfig()
    monkeypatch.setattr(ch, "PREREG_V24_SHA256", None)
    assert ch.prereg_problems() == ["no pinned m6_prereg_v24.json (task 1.5)"]
    with pytest.raises(SystemExit) as e:
        ch.registered_config(dry_run=False)
    assert e.value.code == 2
    monkeypatch.setattr(ch, "PREREG_V24_SHA256", "0" * 64)
    assert ch.prereg_problems() == ["m6_prereg_v24.json does not match its pinned SHA-256"]
    with pytest.raises(SystemExit) as e:
        ch.registered_config(dry_run=False)
    assert e.value.code == 2
    monkeypatch.undo()
    tampered = tmp_path / "m6_prereg_v24.json"
    tampered.write_text(ch.PREREG_V24_PATH.read_text().replace('"aligned_se": 3.0', '"aligned_se": 2.0'))
    assert ch.prereg_problems(tampered) == ["m6_prereg_v24.json does not match its pinned SHA-256"]
    # a dry-run filter without --dry-run is refused before anything loads
    with pytest.raises(SystemExit) as e:
        ch.main(["--mode", "run", "--horizon", "3"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        ch.main(["--mode", "run", "--siblings", "2"])
    assert e.value.code == 2


@pytest.fixture(scope="module")
def inputs() -> Any:
    return ch.load_inputs(str(TRAINING), str(ATLAS), str(CAL.parent), str(TURNS), str(START))


@needs_inputs
def test_real_run_problems_name_every_guard(inputs: Any) -> None:
    lists = ch.fresh_lists(inputs.train_worlds, ch.CHConfig())
    assert ch.list_problems(inputs, lists, dry_run=False) == []
    good = ch.real_run_problems(prereg=[], inp=inputs, source_commit="a" * 40, lists=lists)
    assert good == []
    bad = copy.copy(inputs)
    bad.turn_models = str(START)
    bad.cal = {"bar": {}}
    views = dict(inputs.views)
    views["ws-atlas-v1-12-0060"] = {**views["ws-atlas-v1-12-0060"], "split": "validation"}
    bad.views = views
    p = ch.real_run_problems(prereg=["unpinned"], inp=bad, source_commit="abc", lists=lists)
    assert p[0] == "unpinned" and "--turn-models is not EXP-0126's models.pt" in p
    assert "--source-commit is not a 40-hex commit" in p
    assert any("ws-atlas-v1-12-0060 is not a train-split world" in x for x in p)
    assert any(x.startswith("no recorded EXP-0110 bar") for x in p)


TINY = dict(horizon=3, grad_episodes=1, calibration_seeds=1, eval_episodes=2, zero_episodes=1, tempered_episodes=1,
            directions=["g0.5"], steps=[[1, 0.3]], kl_decisions=20)


def _rows(out: Path) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if k != "seconds"} for r in ch.collect(out)[0]]


@pytest.fixture(scope="module")
def tiny_run(inputs: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    cfg = ch.CHConfig(**TINY)
    lists = ch.fresh_lists(inputs.train_worlds, cfg, dry_run=True)
    assert ch.list_problems(inputs, lists, dry_run=True) == []
    out = tmp_path_factory.mktemp("run")
    ch.run(inputs, cfg, lists, out, 1, True)
    code = ch.finalize(out, {"dry_run": True})
    return {"cfg": cfg, "lists": lists, "out": out, "code": code}


@needs_inputs
def test_dry_run_is_valid_and_zero_steps_equal_the_base(tiny_run: dict[str, Any]) -> None:
    out = tiny_run["out"]
    assert tiny_run["code"] == 0
    spec = json.loads((out / "spec.json").read_text())
    assert spec["status"] == "valid" and spec["reading"] == "not a reading (dry run)"
    rows = ch.collect(out)[0]
    by = {(r["world"], r["episode"], r["arm"]): r for r in rows}
    (w, e) = tiny_run["lists"]["eval"][0]
    base = by[(w, e, "base")]
    for r in ("gates", "orderer"):
        z = by[(w, e, f"zero:{r}")]
        assert ch.signature(z) == ch.signature(base) and z["differ"][0] == 0 and z["differ"][1] > 0
    assert len(rows) == 1 + 2 + 2 + 3 + (1 + 2)  # ep 0: base, 2 stepped, 2 zero, 3 tempered; ep 1: base, 2 stepped
    keys = {"units", "reward", "dead", "r_end", "rundown", "starved", "differ_share"}
    assert all(keys <= set(r) for r in rows)
    assert {r["kind"] for r in rows} == {"base", "stepped", "zero", "tempered"}
    # the stepped arms play their own policy: some arm leaves the base episode, and every one counts decisions
    st = [r for r in rows if r["kind"] == "stepped"]
    for role in ch.ROLES:
        assert any(ch.signature(r) != ch.signature(by[(r["world"], r["episode"], "base")])
                   for r in st if r["role"] == role), role
    assert all(r["differ"][1] > 0 for r in st) and any(r["differ"][0] > 0 for r in st)
    # turn decisions: counted on every stepped and zero row; a gates step moves them, an orderer step cannot
    for r in rows:
        if r["kind"] in ("stepped", "zero"):
            assert set(r["differ_turns"]) == {"fund", "accept"} and r["differ_turns"]["accept"][1] > 0
        if r["kind"] == "zero" or (r["kind"] == "stepped" and r["role"] == "orderer"):
            assert all(c[0] == 0 for c in r["differ_turns"].values()), r["arm"]
    assert any(sum(c[0] for c in r["differ_turns"].values()) > 0 for r in st if r["role"] == "gates")
    assert by[(w, e, "zero:gates")]["params_digest"] == base["params_digest"] != by[(w, e, "gates:g0.5:+0.3")][
        "params_digest"]


@needs_inputs
def test_resumed_run_completes_to_identical_rows(tiny_run: dict[str, Any], inputs: Any, tmp_path: Path) -> None:
    import shutil

    out = tmp_path / "run"
    shutil.copytree(tiny_run["out"], out)
    before = _rows(out)
    seg = sorted((out / "segments").glob("*.json"))
    seg[0].unlink()
    next((out / "calibration").glob("orderer*.json")).unlink()
    (out / "grad" / next(p.name for p in (out / "grad").glob("*.json"))).unlink()
    assert ch.collect(out)[3]  # a missing row (and seed, calibration) makes it invalid
    ch.run(inputs, tiny_run["cfg"], tiny_run["lists"], out, 1, True)
    assert ch.finalize(out, {"dry_run": True}) == 0
    assert _rows(out) == before
    # a resume with another config or other lists is refused
    with pytest.raises(ch.Refused):
        ch.run(inputs, replace_cfg(tiny_run["cfg"], kl_decisions=21), tiny_run["lists"], out, 1, True)


@needs_inputs
def test_zero_step_difference_or_missing_row_is_invalid(tiny_run: dict[str, Any], tmp_path: Path) -> None:
    import shutil

    out = tmp_path / "run"
    shutil.copytree(tiny_run["out"], out)
    p = next(q for q in (out / "segments").glob("*.json") if "zero" in q.read_text())
    doc = json.loads(p.read_text())
    for r in doc["rows"]:
        if r["arm"] == "zero:orderer":
            r["units"] += 1.0
    p.write_text(json.dumps(doc))
    assert ch.finalize(out, {"dry_run": True}) == 2
    spec = json.loads((out / "spec.json").read_text())
    assert spec["status"] == "invalid" and any("zero-step arm zero:orderer differs" in x for x in spec["problems"])
    for r in doc["rows"]:
        if r["arm"] == "zero:orderer":
            r["units"] -= 1.0
        if r["arm"] == "zero:gates":
            r["differ_turns"]["fund"][0] = 1  # same outcome, one turn decision differs
    p.write_text(json.dumps(doc))
    probs = ch.collect(out)[3]
    assert any("zero:gates differs" in x for x in probs) and not any("zero:orderer" in x for x in probs)
    doc["rows"] = [r for r in doc["rows"] if r["arm"] != "base"]
    p.write_text(json.dumps(doc))
    assert any("planned rows are missing" in x for x in ch.collect(out)[3])


def test_differ_observer_plays_the_arm_and_counts_against_the_base(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from tokenomics.eval import rotation_routers as rr

    env = SimpleNamespace(spec_=SimpleNamespace(num_inputs=2, k_stream=3, num_producers=4))
    arm_a = np.array([0.5, 0.5, 1.0, -1.0, 1.0], np.float32)
    base_a = np.array([0.1, 0.2, 1.0, 1.0, -1.0], np.float32)
    pols = {"producing": lambda e, ag: arm_a, "ordering": lambda e, ag: np.zeros(12, np.float32), "fund": 1,
            "accept": 2}
    base = {"producing": lambda e, ag: base_a, "ordering": lambda e, ag: np.zeros(12, np.float32)}
    c = [0, 0]
    w = ch._role_differ(pols, base, "gates", c)
    assert w["producing"](env, "p") is arm_a and c == [2, 3]  # bits 2 and 3 differ; replenish ignored
    assert w["ordering"] is pols["ordering"] and w["fund"] == 1 and w["accept"] == 2
    om_arm = np.zeros((3, 4), np.float32)
    om_arm[0, 1], om_arm[1, 2], om_arm[2, 0] = 1, 1, 1
    om_base = om_arm.copy()
    om_base[0] = 0
    om_base[0, 3] = 1  # slot 0 routed elsewhere; slot 2 has one eligible producer (not a decision)
    monkeypatch.setattr(rr, "_slots", lambda e, ag: [(0, "o0", 2, [1, 3]), (1, "o1", 1, [0, 2]), (2, "o2", 1, [0])])
    c = [0, 0]
    w = ch._role_differ({**pols, "ordering": lambda e, ag: om_arm.flatten()},
                        {**base, "ordering": lambda e, ag: om_base.flatten()}, "orderer", c)
    assert np.array_equal(w["ordering"](env, "o"), om_arm.flatten()) and c == [1, 2]
    assert w["producing"] is pols["producing"]


@needs_inputs
def test_timing_seed_records_every_cost_and_sizes(inputs: Any, tmp_path: Path) -> None:
    cfg = ch.CHConfig(horizon=3, kl_decisions=20)
    picks, scale = ch.timing_list(inputs.ts.costs, inputs.train_worlds, dry_run=True)
    assert len(picks) == 5 and ch.list_problems(inputs, {"timing": picks}, dry_run=True) == []
    doc = ch.run_timing(inputs, cfg, picks, scale, tmp_path, 1, True)
    assert doc["zero_exact"] is True and doc["scale"] == scale
    assert doc["gradient"]["seed_seconds"] > 0 and len(doc["gradient"]["per_sibling_seconds"]) == 4
    assert set(doc["deployed"]) == {"base", "gates", "orderer"} and all(v > 0 for v in doc["deployed"].values())
    assert all(doc["calibration"][r]["search_seconds"] > 0 and doc["calibration"][r]["set_seconds_per_seed"] > 0
               for r in ch.ROLES)
    kinds = [r["kind"] for r in doc["rows"]]
    assert kinds.count("base") == 4 and kinds.count("stepped") == 8 and kinds.count("zero") == 2
    assert ch.main(["--mode", "size", "--dry-run", "--timing", str(tmp_path / "timing.json"), "--billed-vcpu-h", "0",
                    "--out-dir", str(tmp_path)]) == 0
    sizes = json.loads((tmp_path / "sizes.json").read_text())
    assert sizes["run"] and sizes["config"] == json.loads(json.dumps(ch.size_rule(doc, ch.CHConfig(), 0.0)["config"]))


@needs_inputs
def test_a_real_list_is_checked_against_this_changes_other_stages(inputs: Any) -> None:
    """A real evaluation list must not hold an episode the timing seed (or a dry run) played."""
    lists = ch.fresh_lists(inputs.train_worlds, ch.CHConfig(grad_episodes=4, eval_episodes=4))
    assert ch.list_problems(inputs, lists, dry_run=False) == []
    for stage in (ch.TIMING_STAGE, ch.EVAL_STAGE + ch.DRY_SUFFIX):
        played = ch.round_robin(inputs.train_worlds, stage, 2, 0, "x")
        p = ch.list_problems(inputs, {"grad": lists["grad"], "eval": played}, dry_run=False)
        assert len(p) == 2 and all(f"was played by stage {stage!r}" in x for x in p), p


@needs_inputs
def test_a_zero_step_off_by_1e7_is_not_exact(tiny_run: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Review round 1: a stepping error that flips no decision still breaks the zero step's exactness."""
    cfg, (w, e) = tiny_run["cfg"], tiny_run["lists"]["eval"][0]
    inp = ch.load_inputs(str(TRAINING), str(ATLAS), str(CAL.parent), str(TURNS), str(START))
    job = ch.world_job(inp, w, e, cfg, "credit_horizon_eval", True)
    model, om = ch._models(job)
    dirs = ch.load_directions(tiny_run["out"] / "directions.npz")
    base = ch.play_arm(job, {"arm": "base", "kind": "base", "role": None}, model, om, dirs)
    zero = {"arm": "zero:gates", "kind": "zero", "role": "gates", "direction": "random", "step": 0.0}
    assert ch.signature(ch.play_arm(job, zero, model, om, dirs)) == ch.signature(base)
    stepped = ch.stepped

    def off(m: Any, o: Any, role: str, d: np.ndarray, eps: float) -> Any:
        m1, o1 = stepped(m, o, role, d, eps)
        with torch.no_grad():
            for p in ch.role_params(m1, o1, role):
                p.add_(1e-7)
        return m1, o1

    monkeypatch.setattr(ch, "stepped", off)
    bad = ch.play_arm(job, zero, model, om, dirs)
    assert bad["params_digest"] != base["params_digest"] and ch.signature(bad) != ch.signature(base)
    assert {"params_digest", "actions_digest"} <= set(ch.ZERO_SIGNATURE)


def test_a_real_run_refuses_a_dry_or_inconsistent_sizes_json() -> None:
    """Review round 1: sizes.json must come from a real size on a real, exact timing under the pin."""
    real_t = {**TIMING, "dry_run": False}
    good = {**ch.size_rule(real_t, ch.CHConfig(), 0.0), "dry_run": False, "prereg_sha256": "p" * 64}
    good = json.loads(json.dumps(good))
    assert ch.sizes_problems(good, ch.CHConfig(), pinned="p" * 64) == []
    dry = json.loads(json.dumps({**ch.size_rule({**TIMING, "dry_run": True}, ch.CHConfig(), 0.0), "dry_run": True,
                                 "prereg_sha256": None}))
    p = ch.sizes_problems(dry, ch.CHConfig(), pinned="p" * 64)
    assert "sizes.json comes from a dry --mode size" in p and "its timing.json comes from a dry run" in p
    assert "it was not sized under the pinned v24" in p
    assert ch.sizes_problems(good, ch.CHConfig()) == ["it was not sized under the pinned v24"]  # no pin yet
    inexact = json.loads(json.dumps({**good, "timing": {**good["timing"], "zero_exact": False}}))
    assert "its timing.json's zero-step arms were not exact" in ch.sizes_problems(inexact, ch.CHConfig(), "p" * 64)
    # hand-set run: true over a timing whose estimate does not fit
    slow = {**real_t, "deployed": {k: 100.0 for k in TIMING["deployed"]}}
    forged = json.loads(json.dumps({**ch.size_rule(slow, ch.CHConfig(), 0.0), "run": True, "dry_run": False,
                                    "prereg_sha256": "p" * 64}))
    assert ch.sizes_problems(forged, ch.CHConfig(), "p" * 64) == [
        "the registered rule on its timing says the test must not run"]


def test_turn_decisions_compare_decisions_not_scores() -> None:
    """Review round 1: a turn counts as differing only when what it decides differs (fund order; accept bits and
    run order), not when a score moves."""
    from types import SimpleNamespace

    from tokenomics.env.producer_turns import ACCEPT_ACTION_DIM, K_BID, K_RES

    lists = SimpleNamespace(bids=[0, 1], reservations=[0], pending=[])
    system = SimpleNamespace(funding_requests=lambda pid: [0, 1, 2], producer_turn_lists=lambda pid: lists)
    env = SimpleNamespace(system=system, _role={"a": ("producing", "p0")})
    f = lambda *x: np.array(list(x) + [-10.0] * 5, np.float32)  # noqa: E731
    d = ch.turn_decision(env, "a", "fund", f(1, 2, 3))
    assert d == (2, 1, 0) and ch.turn_decision(env, "a", "fund", f(1.1, 2.5, 3.9)) == d
    assert ch.turn_decision(env, "a", "fund", f(3, 2, 1)) != d

    def acc(bits: tuple[float, float], bp: tuple[float, float], rp: float) -> np.ndarray:
        a = np.full(ACCEPT_ACTION_DIM, -10.0, np.float32)
        a[0], a[1], a[K_BID], a[K_BID + 1], a[2 * K_BID] = *bits, *bp, rp
        return a

    a0 = ch.turn_decision(env, "a", "accept", acc((1, -1), (0.5, 0.2), 0.9))
    assert a0 == ((True, False), (("res", 0), ("bid", 0)))
    assert ch.turn_decision(env, "a", "accept", acc((1, -1), (0.6, 0.9), 0.95)) == a0  # scores moved, same order
    assert ch.turn_decision(env, "a", "accept", acc((1, 1), (0.5, 0.2), 0.9)) != a0  # a bit flipped
    assert ch.turn_decision(env, "a", "accept", acc((1, -1), (0.95, 0.2), 0.9)) != a0  # run order changed
    assert K_RES >= 1
    system.funding_requests = lambda pid: [0]
    assert ch.turn_decision(env, "a", "fund", f(1)) is None  # one request: nothing to order


def test_differ_observer_counts_turn_decisions() -> None:
    """Review round 2: `_role_differ` counts a turn whose decision differs from the base's, and only that."""
    from types import SimpleNamespace

    from tokenomics.env.producer_turns import ACCEPT_ACTION_DIM

    lists = SimpleNamespace(bids=[0], reservations=[], pending=[])
    env = SimpleNamespace(system=SimpleNamespace(funding_requests=lambda pid: [0, 1, 2],
                                                 producer_turn_lists=lambda pid: lists),
                          _role={"a": ("producing", "p0")})
    f = lambda *x: np.array(list(x) + [-10.0] * 5, np.float32)  # noqa: E731
    acc = np.full(ACCEPT_ACTION_DIM, -10.0, np.float32)
    acc[0] = 1.0
    acc2 = acc.copy()
    acc2[0] = 2.0  # a score moved, the decision did not
    arm = {"producing": None, "ordering": None, "fund": lambda e, ag: f(1, 2, 3), "accept": lambda e, ag: acc}
    base = {"producing": None, "ordering": None, "fund": lambda e, ag: f(3, 2, 1), "accept": lambda e, ag: acc2}
    c, turns = [0, 0], {}
    w = ch._role_differ(arm, base, "orderer", c, turns)
    assert np.array_equal(w["fund"](env, "a"), f(1, 2, 3)) and w["accept"](env, "a") is acc
    w["fund"](env, "a")
    assert turns == {"fund": [2, 2], "accept": [0, 1]}
    same = ch._role_differ({**arm, "fund": lambda e, ag: f(1.5, 2.5, 3.5)}, base | {"fund": arm["fund"]}, "gates",
                           [0, 0], t2 := {})
    same["fund"](env, "a")
    assert t2["fund"] == [0, 1]
    assert ch._role_differ(arm, base, "gates", [0, 0], None)["fund"] is arm["fund"]  # no counters, no wrap


# --- task 1.4: the readings (design.md D3, D7, D8) and --mode recompute, on synthetic rows ---


def _seeds(n: int = 48, p: int = 300, signal: float = 0.0, seed: int = 0) -> list[dict[str, Any]]:
    """`load_npz`-like dicts: per role, (3 discounts × p) gradients = signal · u_γ + N(0, 1) per seed."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(len(ch.GAMMAS), p))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return [{"world": f"ws-test-12-{i:04d}", "episode": 7, "gammas": ch.GAMMAS,
             "grads": {r: signal * u + rng.normal(size=(len(ch.GAMMAS), p)) for r in ch.ROLES}} for i in range(n)]


def _steps(cfg: Any, void: set[str] = frozenset()) -> dict[str, dict[str, Any]]:
    return {c["arm"]: {**c, "void": c["arm"] in void, "step": None if c["arm"] in void else 0.01 * (1 + i),
                       "kl": None if c["arm"] in void else c["target"], "calibration_digest": c["role"]}
            for i, c in enumerate(ch.calibrations(cfg))}


def _synth(cfg: Any = None, effects: dict[tuple[str, str], float] | None = None, n: int = 40, noise: float = 10.0,
           void: set[str] = frozenset(), deaths: dict[str, int] | None = None,
           rundown: dict[str, int] | None = None, reward_effects: dict[tuple[str, str], float] | None = None,
           seed: int = 1, exact: bool = False, quiet: set[str] = frozenset()) -> tuple[Any, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Rows for `n` evaluation episodes: base units ~ 3000 ± 60; a stepped arm = base + sign · effect[(role, dir)]
    + N(0, noise) (`exact`: ± noise alternating by episode, so every arm's mean Δ is the effect exactly);
    `quiet` directions get no noise; `deaths` / `rundown` = arm id → how many of its episodes die / run down (the
    base never)."""
    cfg = cfg or ch.CHConfig(eval_episodes=n, zero_episodes=2, tempered_episodes=4)
    effects, reward_effects = effects or {}, reward_effects or {}
    steps = _steps(cfg, void)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        w, e = f"ws-test-12-{i % 10:04d}", 100 + i
        base = {"world": w, "episode": e, "arm": "base", "kind": "base", "role": None, "units": 3000 + rng.normal(0, 60),
                "reward": 40 + rng.normal(0, 2), "dead": False, "rundown": False, "starved": i % 7 == 0,
                "differ": None, "differ_turns": None}
        rows.append(base)
        for a in ch.episode_arms(cfg, i, steps)[1:]:
            r = {**base, **{k: a.get(k) for k in ("arm", "kind", "role", "direction", "sign", "target", "step")}}
            if a["kind"] == "zero":
                r["differ"], r["differ_turns"] = [0, 50], {"fund": [0, 5], "accept": [0, 9]}
            elif a["kind"] == "stepped":
                key = (a["role"], a["direction"])
                eps_noise = (noise if i % 2 == 0 else -noise) if exact else rng.normal(0, noise)
                eps_noise = 0.0 if a["direction"] in quiet else eps_noise
                r["units"] = base["units"] + a["sign"] * effects.get(key, 0.0) + eps_noise
                r["reward"] = base["reward"] + a["sign"] * reward_effects.get(key, 0.0) + rng.normal(0, 0.1)
                r["dead"] = i < (deaths or {}).get(a["arm"], 0)
                r["rundown"] = i < (rundown or {}).get(a["arm"], 0)
                r["differ"], r["differ_turns"] = [5, 50], {"fund": [1, 5], "accept": [0, 9]}
            rows.append(r)
    # the tempered subsample: tempered:base and its arms on the first episodes
    return cfg, rows, steps


def _b(cfg: Any, rows: list[dict[str, Any]], steps: dict[str, Any], role: str = "gates") -> dict[str, Any]:
    return ch.part_b(rows, cfg, steps, role)


def test_part_a_reads_reproducible_and_not_reproducible() -> None:
    pa = ch.part_a(_seeds(signal=6.0))
    assert set(pa) == set(ch.ROLES) and set(pa["gates"]) == {"g0.5", "g0.8", "g0.99"}
    for r in ch.ROLES:
        for v in pa[r].values():
            assert v["reading"] == "reproducible" and v["median_cos"] > v["null_q95"] > 0
            assert v["seeds"] == 48 and v["per_half"] == 24 and v["splits"] == 2000
    pn = ch.part_a(_seeds(signal=0.0))
    for r in ch.ROLES:
        for v in pn[r].values():
            assert v["reading"] == "not_reproducible" and v["median_cos"] <= v["null_q95"]
    # order of the seeds does not matter; the streams are fixed
    s = _seeds(signal=0.5)
    assert ch.part_a(s) == ch.part_a(list(reversed(s)))
    assert ch.part_a(_seeds(n=1))["gates"]["g0.5"]["reading"] is None


def test_part_a_null_is_m6_power_detection_unchanged() -> None:
    """The row-space coordinates keep every cosine: m6_power.detection's null q95 and the split-half cosines are
    those of the full-parameter gradients."""
    from tokenomics.train import m6_power as pw

    x = np.stack([s["grads"]["gates"][1] for s in _seeds(p=400, signal=1.0)])
    c = ch.row_space_coords(x)
    assert c.shape == (48, 48)
    q_full = pw.detection(x, 0.0, 24, np.random.default_rng(5))[1]
    q_red = pw.detection(c, 0.0, 24, np.random.default_rng(5))[1]
    assert abs(q_full - q_red) < 1e-10
    a = ch.split_half_cosines(x, np.random.default_rng(6))
    b = ch.split_half_cosines(c, np.random.default_rng(6))
    assert np.max(np.abs(a - b)) < 1e-10
    # D3's numbers: the reading's null is detection(·, 0, 24, ·) on its own stream
    pa = ch.part_a(_seeds(p=400, signal=1.0))
    ri, gi = ch.ROLES.index("gates"), 1
    want = pw.detection(c, 0.0, 24, np.random.default_rng([ch.PART_A_SEED, ri, gi, 1]))[1]
    assert abs(pa["gates"]["g0.8"]["null_q95"] - want) < 1e-10
    med = float(np.median(ch.split_half_cosines(c, np.random.default_rng([ch.PART_A_SEED, ri, gi, 0]))))
    assert abs(pa["gates"]["g0.8"]["median_cos"] - med) < 1e-10


def test_p_se_slope_and_contrast_follow_d7() -> None:
    cfg, rows, steps = _synth(effects={("gates", "g0.8"): 20.0}, reward_effects={("gates", "g0.8"): 1.0})
    b = _b(cfg, rows, steps)
    by = {(r["world"], r["episode"], r["arm"]): r for r in rows}
    eps = sorted({(r["world"], r["episode"]) for r in rows})
    d = lambda k, a, o="units": by[(*k, a)][o] - by[(*k, "base")][o]  # noqa: E731
    avg = [(d(k, "gates:g0.8:+0.1") + d(k, "gates:g0.8:+0.3")) / 2 for k in eps]
    p = b["directions"]["g0.8"]["p_units"]
    assert p["n"] == 40 and abs(p["mean"] - np.mean(avg)) < 1e-9
    assert abs(p["se"] - np.std(avg, ddof=1) / np.sqrt(40)) < 1e-9
    sl = [(d(k, "gates:g0.8:+0.3") - d(k, "gates:g0.8:-0.3")) / 2 for k in eps]
    assert abs(b["directions"]["g0.8"]["slope_units"]["mean"] - np.mean(sl)) < 1e-9
    assert abs(b["arms"]["gates:g0.8:-0.3"]["d_units"]["mean"] - np.mean([d(k, "gates:g0.8:-0.3") for k in eps])) < 1e-9
    avg99 = [(d(k, "gates:g0.99:+0.1") + d(k, "gates:g0.99:+0.3")) / 2 for k in eps]
    c = b["contrasts"]["g0.8"]
    diff = np.asarray(avg) - np.asarray(avg99)
    assert abs(c["units"]["mean"] - diff.mean()) < 1e-9 and abs(c["units"]["se"] - diff.std(ddof=1) / np.sqrt(40)) < 1e-9
    assert c["horizon_matters"] and b["horizon_matters"] == ["g0.8"] and not b["contrasts"]["g0.5"]["horizon_matters"]
    assert abs(b["directions"]["g0.8"]["p_reward"]["mean"] - 1.0) < 0.05 and c["reward"]["horizon_matters"]
    assert b["arms"]["gates:g0.8:+0.3"]["differ_share"] == 0.1
    assert b["arms"]["gates:g0.8:+0.3"]["differ_turns"]["fund"] == [40, 200]
    assert b["zero"] == {"n": 2, "exact": True}


def test_horizon_matters_at_2_se_and_split_halves_are_disjoint() -> None:
    se = 10.0 / np.sqrt(39)
    for k, want in ((1 + 1e-9, True), (1 - 1e-9, False)):
        cfg, rows, steps = _synth(effects={("gates", "g0.8"): 2 * se * k}, noise=10.0, exact=True, quiet={"g0.99"})
        c = _b(cfg, rows, steps)["contrasts"]["g0.8"]
        assert abs(c["units"]["se"] - se) < 1e-9 and c["horizon_matters"] is want
    # a negative contrast never sets the flag
    cfg, rows, steps = _synth(effects={("gates", "g0.8"): -20.0}, noise=10.0, exact=True, quiet={"g0.99"})
    assert _b(cfg, rows, steps)["contrasts"]["g0.8"]["horizon_matters"] is False
    # equal, disjoint halves: on orthonormal seeds every split's half means are orthogonal
    cos = ch.split_half_cosines(np.eye(8), np.random.default_rng(0), 50)
    assert cos.shape == (50,) and np.allclose(cos, 0.0)
    cos = ch.split_half_cosines(np.eye(9), np.random.default_rng(0), 50)  # odd: one seed out, still disjoint
    assert np.allclose(cos, 0.0)


def test_reading_aligned() -> None:
    cfg, rows, steps = _synth(effects={("gates", "g0.8"): 20.0})
    b = _b(cfg, rows, steps)
    assert b["reading"] == "aligned" and b["deciding"] == ["g0.8"] and b["failed_clauses"] == []
    assert b["underpowered"] is False
    assert _b(cfg, rows, steps, "orderer")["reading"] == "flat"
    # P > 0 alone is not enough: below 3 SE it is flat
    cfg, rows, steps = _synth(effects={("gates", "g0.5"): 3.0}, noise=10.0, exact=True)
    b = _b(cfg, rows, steps)
    p = b["directions"]["g0.5"]["p_units"]
    assert 0 < p["mean"] < 3 * p["se"] and b["reading"] == "flat"
    # the bound is P >= 3 SE, inclusive: just above → aligned, just below → flat
    se = 10.0 / np.sqrt(39)
    for k, want in ((1 + 1e-9, "aligned"), (1 - 1e-9, "flat")):
        cfg, rows, steps = _synth(effects={("gates", "g0.5"): 3 * se * k}, noise=10.0, exact=True)
        assert _b(cfg, rows, steps)["reading"] == want
    # P = 0 with SE = 0 (a step that changed nothing) is not aligned
    cfg, rows, steps = _synth(noise=0.0, exact=True)
    p = _b(cfg, rows, steps)["directions"]["g0.5"]["p_units"]
    assert p["mean"] == 0.0 and p["se"] == 0.0 and _b(cfg, rows, steps)["reading"] == "flat"


def test_reading_myopic_trap() -> None:
    cfg, rows, steps = _synth(effects={("gates", "g0.5"): -20.0, ("gates", "g0.8"): -2.0})
    b = _b(cfg, rows, steps)
    assert b["reading"] == "myopic_trap" and b["underpowered"] is False
    # one short discount at P >= 0 → not a trap
    cfg, rows, steps = _synth(effects={("gates", "g0.5"): -20.0, ("gates", "g0.8"): 0.5}, noise=10.0, exact=True)
    b = _b(cfg, rows, steps)
    assert b["directions"]["g0.8"]["p_units"]["mean"] > 0 and b["reading"] == "flat"
    # both negative, neither at 3 SE → flat
    cfg, rows, steps = _synth(effects={("gates", "g0.5"): -1.0, ("gates", "g0.8"): -1.0}, noise=10.0, exact=True)
    b = _b(cfg, rows, steps)
    ps = [b["directions"][d]["p_units"] for d in ch.SHORT]
    assert all(abs(p["mean"] + 1.0) < 1e-9 and p["mean"] > -3 * p["se"] for p in ps) and b["reading"] == "flat"
    # one at exactly −3 SE (the bound is inclusive), the other below 0 → trap
    se = 10.0 / np.sqrt(39)
    cfg, rows, steps = _synth(effects={("gates", "g0.5"): -3 * se * (1 + 1e-9), ("gates", "g0.8"): -0.1},
                              noise=10.0, exact=True)
    assert _b(cfg, rows, steps)["reading"] == "myopic_trap"


def test_reading_flat_underpowered_and_reward_reported() -> None:
    cfg, rows, steps = _synth(reward_effects={("gates", "g0.8"): 2.0})
    b = _b(cfg, rows, steps)
    assert b["reading"] == "flat" and b["underpowered"] is False and b["failed_clauses"] == []
    assert b["directions"]["g0.8"]["p_reward"]["mean"] > 1.9  # training reward up, units flat → flat, reported
    cfg, rows, steps = _synth(noise=200.0)
    b = _b(cfg, rows, steps)
    assert b["reading"] == "flat" and b["underpowered"] is True and b["max_short_se"] > ch.UNDERPOWERED_SE


def test_a_failed_side_effect_clause_is_named() -> None:
    cfg, rows, steps = _synth(effects={("gates", "g0.8"): 20.0}, deaths={"gates:g0.8:+0.3": 1})
    b = _b(cfg, rows, steps)
    assert b["reading"] == "flat" and b["failed_clauses"] == ["g0.8 gates:g0.8:+0.3: deaths 1 > base 0 (of 40)"]
    cfg, rows, steps = _synth(effects={("gates", "g0.8"): 20.0}, rundown={"gates:g0.8:+0.1": 2})
    b = _b(cfg, rows, steps)
    assert b["reading"] == "flat" and len(b["failed_clauses"]) == 1 and "run-down share 0.0500 > base 0.0000" in \
        b["failed_clauses"][0]
    # a death on the − arm, or on another direction, is not a clause of g0.8's reading
    cfg, rows, steps = _synth(effects={("gates", "g0.8"): 20.0}, deaths={"gates:g0.8:-0.3": 3, "gates:g0.5:+0.3": 3})
    assert _b(cfg, rows, steps)["reading"] == "aligned"
    # the other short discount passes → aligned on that one
    cfg, rows, steps = _synth(effects={("gates", "g0.8"): 20.0, ("gates", "g0.5"): 20.0},
                              deaths={"gates:g0.8:+0.3": 1})
    b = _b(cfg, rows, steps)
    assert b["reading"] == "aligned" and b["deciding"] == ["g0.5"] and b["failed_clauses"] == []


def test_a_void_step() -> None:
    cfg, rows, steps = _synth(effects={("gates", "g0.8"): 20.0}, void={"gates:g0.8:+0.1"})
    assert not any(r["arm"] == "gates:g0.8:+0.1" for r in rows)
    b = _b(cfg, rows, steps)
    dg = b["directions"]["g0.8"]
    assert dg["p_arms"] == ["gates:g0.8:+0.3"] and dg["p_status"]["gates:g0.8:+0.1"] == "void"
    assert abs(dg["p_units"]["mean"] - b["arms"]["gates:g0.8:+0.3"]["d_units"]["mean"]) < 1e-9
    assert b["arms"]["gates:g0.8:+0.1"]["status"] == "void" and b["reading"] == "aligned"
    # both + arms void: P undefined; it cannot read aligned and it blocks myopic_trap
    cfg, rows, steps = _synth(effects={("gates", "g0.8"): -20.0, ("gates", "g0.5"): -20.0},
                              void={"gates:g0.8:+0.1", "gates:g0.8:+0.3"})
    b = _b(cfg, rows, steps)
    assert b["directions"]["g0.8"]["p_units"]["mean"] is None and b["contrasts"]["g0.8"]["units"]["mean"] is None
    assert b["reading"] == "flat" and any("g0.8: P undefined" in x for x in b["notes"])
    # a void − arm leaves P alone and makes the slope undefined; a void tempered step plays no tempered arm
    cfg, rows, steps = _synth(effects={("gates", "g0.8"): 20.0}, void={"gates:g0.8:-0.3"})
    b = _b(cfg, rows, steps)
    assert b["directions"]["g0.8"]["slope_units"]["mean"] is None and b["reading"] == "aligned"


def test_arms_cut_by_the_size_rule_leave_the_reading_defined() -> None:
    cfg = ch.CHConfig(eval_episodes=40, zero_episodes=2, tempered=False, minus_arms=False, random_plus01=False)
    cfg, rows, steps = _synth(cfg, effects={("gates", "g0.5"): 20.0, ("gates", "random"): 5.0})
    b = _b(cfg, rows, steps)
    assert b["reading"] == "aligned" and b["deciding"] == ["g0.5"] and b["tempered"] is None
    assert b["arms"]["gates:g0.5:-0.3"]["status"] == "cut" and b["directions"]["g0.5"]["slope_units"]["mean"] is None
    assert b["directions"]["random"]["p_arms"] == ["gates:random:+0.3"]
    assert b["directions"]["random"]["p_status"]["gates:random:+0.1"] == "cut"


def test_tempered_subsample_is_paired_with_its_own_base() -> None:
    cfg, rows, steps = _synth()
    by = {}
    for r in rows:
        if r["arm"] == "tempered:base":
            r["units"] = 2000.0 + r["episode"]
        elif r["arm"] == "tempered:gates:g0.8:+0.3":
            r["units"] = 2010.0 + r["episode"]
        by[r["arm"]] = by.get(r["arm"], 0) + 1
    b = _b(cfg, rows, steps)
    t = b["tempered"]["tempered:gates:g0.8:+0.3"]
    assert t["status"] == "played" and t["n"] == 4 and abs(t["d_units"]["mean"] - 10.0) < 1e-9


def test_part_a_never_changes_a_part_b_reading() -> None:
    cfg, rows, steps = _synth(effects={("gates", "g0.8"): 20.0, ("orderer", "g0.5"): -20.0,
                                       ("orderer", "g0.8"): -20.0})
    rep = ch.analyse(rows, steps, cfg, _seeds(signal=6.0), [], False)
    non = ch.analyse(rows, steps, cfg, _seeds(signal=0.0), [], False)
    assert rep["reproducibility"]["gates"]["g0.8"] == "reproducible"
    assert non["reproducibility"]["gates"]["g0.8"] == "not_reproducible"
    assert rep["readings"] == non["readings"] == {"gates": "aligned", "orderer": "myopic_trap"}
    assert rep["part_b"] == non["part_b"] and rep["underpowered"] == non["underpowered"]
    assert rep["horizon_matters"] == non["horizon_matters"]
    # the flat case D8 is about: an underpowered flat, and a flat with a failed side-effect clause
    rep_seeds, non_seeds = _seeds(signal=6.0), _seeds(signal=0.0)
    for flat in (_synth(noise=200.0),
                 _synth(effects={("gates", "g0.8"): 20.0, ("orderer", "g0.5"): 20.0},
                        deaths={"gates:g0.8:+0.3": 1, "orderer:g0.5:+0.1": 2})):
        r1 = ch.analyse(flat[1], flat[2], flat[0], rep_seeds, [], False)
        r2 = ch.analyse(flat[1], flat[2], flat[0], non_seeds, [], False)
        assert r1["readings"] == r2["readings"] == {"gates": "flat", "orderer": "flat"}
        assert r1["part_b"] == r2["part_b"] and r1["underpowered"] == r2["underpowered"]
        assert r1["horizon_matters"] == r2["horizon_matters"]
        assert "is real (reproducible)" in r1["interpretation"]["gates"]
        assert "did not replicate" in r2["interpretation"]["gates"]
    assert r1["part_b"]["gates"]["failed_clauses"] and r1["part_b"]["orderer"]["failed_clauses"]
    r1 = ch.analyse(*_synth(noise=200.0)[1:3], _synth(noise=200.0)[0], rep_seeds, [], False)
    assert r1["underpowered"] == {"gates": True, "orderer": True}


def test_reading_json_and_result_md() -> None:
    cfg, rows, steps = _synth(effects={("gates", "g0.8"): 20.0})
    doc = ch.analyse(rows, steps, cfg, _seeds(signal=6.0), [], False)
    assert doc["status"] == "valid" and doc["not_a_reading"] is False and doc["thresholds"] == ch.thresholds()
    assert set(doc["readings"]) == set(ch.ROLES) and doc["readings"]["gates"] == "aligned"
    assert all(v in ("reproducible", "not_reproducible") for r in ch.ROLES for v in doc["reproducibility"][r].values())
    md = ch.result_md(doc, {})
    assert "## In plain language" in md and "short-horizon E3 pilot of the gates" in md
    assert "RL of this role from this policy at 12 producers stays closed" in md  # the orderer's flat
    assert "Not a reading" not in md and "INVALID" not in md
    terms = md.index("Terms used below:")
    assert terms < md.index("- **gates**")  # defined before the first use
    for t in ("`aligned`", "`myopic_trap`", "`flat`", "`reproducible`", "`not_reproducible`", "`underpowered`",
              "`horizon_matters`", "slope", "`void`", "`cut`", "differing share", "zero step", "tempered subsample",
              "null"):
        assert t in md[terms:md.index("- **gates**")], t
    assert "aligned: a step raised consumer units" in md
    dry = ch.analyse(rows, steps, cfg, _seeds(signal=6.0), [], True)
    assert dry["not_a_reading"] and dry["note"] == "not a reading (dry run)"
    assert "**Not a reading (dry run).**" in ch.result_md(dry, {})
    bad = ch.analyse(rows, steps, cfg, _seeds(signal=6.0), ["1 planned rows are missing"], False)
    assert bad["status"] == "invalid" and bad["readings"] == {"gates": None, "orderer": None}
    assert bad["reproducibility"] == {"gates": None, "orderer": None} and "INVALID run" in ch.result_md(bad, {})


def _synth_dir(out: Path, seeds: list[dict[str, Any]], **kw: Any) -> Path:
    """A run directory as `run` leaves it, from synthetic rows and gradients (no episode played)."""
    cfg, rows, steps = _synth(**kw)
    ev = sorted({(r["world"], r["episode"]) for r in rows}, key=lambda k: k[1])
    grad = [[s["world"], s["episode"]] for s in seeds]
    (out / "grad").mkdir(parents=True)
    for s in seeds:
        (out / "grad" / f"{ch._safe(s['world'] + '|' + str(s['episode']))}.json").write_text(json.dumps({"seed": 1}))
        np.savez(out / "grad" / f"grad_{s['world']}_{s['episode']}.npz", format=np.asarray(ch.NPZ_FORMAT),
                 world=np.asarray(s["world"]), episode=np.asarray(s["episode"]), gammas=np.asarray(ch.GAMMAS),
                 roles=np.asarray(ch.ROLES), **{f"{r}_grad": s["grads"][r] for r in ch.ROLES},
                 rewards=np.zeros((4, 3)), cycles=np.full(4, 3, np.int32), units=np.zeros(4),
                 dead=np.zeros(4, bool), decisions=np.zeros((4, 2), np.int32))
    (out / "plan.json").write_text(json.dumps({"config": ch.asdict(cfg), "dry_run": False,
                                               "lists": {"grad": grad, "eval": [list(k) for k in ev]}}))
    for a, s in steps.items():
        p = out / "calibration" / f"{ch._safe(a)}.json"
        p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps(s))
    (out / "eval_plan.json").write_text(json.dumps({"plan": ch.eval_plan(cfg, ev, steps)}))
    (out / "segments").mkdir()
    for w, e in ev:
        (out / "segments" / f"{ch._safe(f'{w}|{e}')}__all.json").write_text(
            json.dumps({"rows": [r for r in rows if (r["world"], r["episode"]) == (w, e)]}))
    return out


def test_recompute_matches_mismatches_and_keeps_invalid_at_exit_2(tmp_path: Path) -> None:
    out = _synth_dir(tmp_path / "run", _seeds(signal=6.0), effects={("gates", "g0.8"): 20.0})
    assert ch.finalize(out, {"dry_run": False}) == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["readings"] == {"gates": "aligned", "orderer": "flat"} and doc["gradient_seeds"] == 48
    assert json.loads((out / "spec.json").read_text())["readings"] == doc["readings"]
    assert (out / "RESULT.md").exists()
    assert ch.main(["--mode", "recompute", "--out-dir", str(out)]) == 0
    # a row changed after the reading → MISMATCH
    seg = sorted((out / "segments").glob("*.json"))[0]
    keep = seg.read_text()
    d = json.loads(keep)
    d["rows"][1]["units"] += 500.0
    seg.write_text(json.dumps(d))
    assert ch.recompute(out) == 2
    seg.write_text(keep)
    # a changed gradient (Part A) → MISMATCH
    npz = sorted((out / "grad").glob("*.npz"))[0]
    z = dict(np.load(npz))
    z["gates_grad"] = z["gates_grad"] * -1.0 + 3.0
    np.savez(npz, **z)
    assert ch.recompute(out) == 2
    # an invalid run: finalize and recompute both exit 2, recompute still says MATCH on the invalid document
    out2 = _synth_dir(tmp_path / "bad", _seeds(signal=6.0))
    sorted((out2 / "grad").glob("*.npz"))[0].unlink()
    assert ch.finalize(out2, {"dry_run": False}) == 2
    bad = json.loads((out2 / "reading.json").read_text())
    assert bad["status"] == "invalid" and any("has no npz" in x for x in bad["problems"])
    assert ch.recompute(out2) == 2
    assert ch._close(ch.readings_doc(out2)[0], bad)


def test_close_tolerates_last_bit_float_noise_only() -> None:
    a = {"x": [1.0, {"y": 0.3}], "r": "flat"}
    assert ch._close(a, {"x": [1.0 + 1e-13, {"y": 0.3 * (1 + 1e-12)}], "r": "flat"})
    assert not ch._close(a, {"x": [1.0 + 1e-6, {"y": 0.3}], "r": "flat"})
    assert not ch._close(a, {"x": [1.0, {"y": 0.3}], "r": "aligned"})
    assert not ch._close({"n": None}, {"n": 0.0}) and not ch._close({"b": True}, {"b": 1.0})


@needs_inputs
def test_dry_run_writes_a_marked_reading_and_recompute_matches(tiny_run: dict[str, Any]) -> None:
    out = tiny_run["out"]
    doc = json.loads((out / "reading.json").read_text())
    assert doc["not_a_reading"] and doc["status"] == "valid" and doc["gradient_seeds"] == 1
    assert doc["part_a"]["gates"]["g0.5"]["reading"] is None  # one seed: no split
    assert "**Not a reading (dry run).**" in (out / "RESULT.md").read_text()
    assert ch.recompute(out) == 0


def test_bounds_are_inclusive_and_counts_use_the_same_episodes() -> None:
    def dirs(p5: float, p8: float, se: float = 1.0) -> dict[str, Any]:
        return {d: {"p_units": {"n": 40, "mean": p, "se": se}, "p_arms": []} for d, p in (("g0.5", p5), ("g0.8", p8))}

    assert ch.role_reading(dirs(3.0, 0.0), {})["reading"] == "aligned"  # P = 3 SE exactly
    assert ch.role_reading(dirs(-3.0, -0.1), {})["reading"] == "myopic_trap"  # P = −3 SE exactly
    assert ch.role_reading(dirs(-2.999, -0.1), {})["reading"] == "flat"
    # a contrast of 0 with SE 0 (nothing moved) does not set horizon_matters
    cfg, rows, steps = _synth(noise=0.0, exact=True)
    c = _b(cfg, rows, steps)["contrasts"]["g0.8"]
    assert c["units"]["mean"] == 0.0 and c["units"]["se"] == 0.0 and c["horizon_matters"] is False
    # deaths and run-down are counted on the episodes the arm and the base share
    cfg, rows, steps = _synth()
    first = min(r["episode"] for r in rows)
    for r in rows:
        if r["episode"] == first and r["arm"] == "base":
            r["dead"], r["rundown"] = True, True
    rows = [r for r in rows if not (r["episode"] == first and r["arm"] == "gates:g0.8:+0.3")]
    s = ch.arm_stats(ch._index(rows), "gates:g0.8:+0.3")
    assert s["n"] == 39 and s["base_deaths"] == 0 and s["base_rundown_share"] == 0.0
    assert ch.arm_stats(ch._index(rows), "gates:g0.8:+0.1")["base_deaths"] == 1


# --- task 1.5: the pre-registration v24 ---


@needs_inputs
def test_freeze_reproduces_the_pinned_v24(inputs: Any, tmp_path: Path) -> None:
    """--mode freeze on the registered inputs writes the pinned file byte for byte; its lists are 1.3's
    (notes/preflight.md), its config the design's defaults."""
    out = tmp_path / "v24.json"
    assert ch.freeze(inputs, out) == ch.PREREG_V24_SHA256
    assert out.read_bytes() == ch.PREREG_V24_PATH.read_bytes()
    doc = json.loads(out.read_text())
    lists = ch.fresh_lists(inputs.train_worlds, ch.CHConfig())
    assert doc["lists"]["grad"] == lists["grad"] and doc["lists"]["eval"] == lists["eval"]
    assert len(doc["lists"]["grad"]) == 48 and len(doc["lists"]["eval"]) == 192 and len(doc["lists"]["timing"]) == 5
    assert doc["config"] == json.loads(json.dumps(dataclasses_asdict(ch.CHConfig())))
    assert doc["readings"]["thresholds"] == json.loads(json.dumps(ch.thresholds()))
    assert doc["gradient"]["discounts"] == [0.5, 0.8, 0.99] and doc["gradient"]["rng_tag"] == 24
    assert doc["steps"]["steps"] == [[1, 0.1], [1, 0.3], [-1, 0.3]] and doc["steps"]["kl_tolerance"] == 0.05
    assert doc["directions"]["random_k"] == {"gates": 0, "orderer": 0}
    assert doc["readings"]["part_a"]["power_fingerprint"] == ch.power_fingerprint()
    assert len(doc["supervisor_decisions_2026_11_27"]) == 4
    # freeze refuses on another input
    bad = copy.copy(inputs)
    bad.turn_models = str(START)
    with pytest.raises(ch.Refused):
        ch.freeze(bad, tmp_path / "x.json")


def dataclasses_asdict(x: Any) -> dict[str, Any]:
    from dataclasses import asdict

    return asdict(x)


@pytest.mark.parametrize("name,value,section", [
    ("ALIGNED_SE", 2.0, "readings"), ("TRAP_SE", 2.5, "readings"), ("UNDERPOWERED_SE", 9.0, "readings"),
    ("PART_A_SEED", 1, "readings"), ("KL_TOLERANCE", 0.1, "steps"), ("RNG_TAG", 44, "gradient"),
    ("EPS_SEARCH", {"gates": (1e-5, 1e4, 26), "orderer": (1e-5, 1e3, 24)}, "steps"), ("RANDOM_K", 1, "directions"),
    ("TEMPERED_RNG_TAG", 26, "evaluation"), ("CALIBRATION_SHA256", "0" * 64, "inputs_sha256"),
    ("GAMMAS", (0.5, 0.9, 0.99), "gradient"), ("EARLIER_DEPTH", 8, "world_episodes")])
def test_real_run_refuses_code_constants_that_differ_from_v24(monkeypatch: pytest.MonkeyPatch, name: str,
                                                              value: Any, section: str) -> None:
    """Task 1.5 (ii): a threshold, step, stream or hash the code would use that differs from v24's refuses."""
    monkeypatch.setattr(ch, name, value)
    p = ch.prereg_problems()
    assert len(p) == 1 and p[0].startswith("the v24 pre-registration differs from the code") and section in p[0]
    with pytest.raises(SystemExit) as e:
        ch.registered_config(dry_run=False)
    assert e.value.code == 2


def test_real_run_refuses_a_config_default_or_m6_power_null_that_differs(monkeypatch: pytest.MonkeyPatch,
                                                                        tmp_path: Path) -> None:
    """Task 1.5 (ii): the size rule's numbers (CHConfig defaults) and m6_power's null are frozen too; a re-pinned
    file whose rule differs from the code is refused as well."""
    from tokenomics.eval.provenance import sha256_file
    from tokenomics.train import m6_power as pw

    monkeypatch.setattr(pw, "DRAWS", 1000)
    assert "readings" in ch.prereg_problems()[0]
    monkeypatch.undo()

    def detection(x: np.ndarray, mu_norm: float, n: int, rng: np.random.Generator, draws: int = 2000
                  ) -> tuple[float, float]:
        return 0.0, float(np.quantile(rng.normal(size=draws), 0.9))

    monkeypatch.setattr(pw, "detection", detection)
    assert ch.prereg_problems() == ["the v24 pre-registration differs from the code in ['readings']"]
    monkeypatch.undo()
    from dataclasses import dataclass

    @dataclass
    class Lower(ch.CHConfig):
        eval_floor: int = 100

    monkeypatch.setattr(ch, "CHConfig", Lower)
    assert ch.prereg_problems() == [
        "the v24 pre-registration differs from the code in ['config', 'config_sha256', 'size_rule']"]
    monkeypatch.undo()
    doc = json.loads(ch.PREREG_V24_PATH.read_text())
    doc["config"]["eval_floor"] = 100
    doc["readings"]["part_b"]["edge_rules"] = doc["readings"]["part_b"]["edge_rules"][1:]
    f = tmp_path / "m6_prereg_v24.json"
    f.write_text(json.dumps(doc))
    p = ch.prereg_problems(f, sha256_file(str(f)))
    assert p == ["the v24 pre-registration differs from the code in ['config', 'readings']"]


@needs_inputs
def test_real_run_refuses_lists_or_inputs_that_differ_from_v24(inputs: Any, tmp_path: Path) -> None:
    """Task 1.5 (iii) and (iv): the rebuilt lists must be v24's (the evaluation set a prefix of it), the timing seed
    and its scale exactly; every input hash is checked."""
    frozen = json.loads(ch.PREREG_V24_PATH.read_text())["lists"]
    lists = ch.fresh_lists(inputs.train_worlds, ch.CHConfig())
    ok = ch.real_run_problems(prereg=[], inp=inputs, source_commit="a" * 40, lists=lists)
    assert ok == []
    cut = {"grad": lists["grad"], "eval": lists["eval"][:128]}
    assert ch.real_run_problems(prereg=[], inp=inputs, source_commit="a" * 40, lists=cut) == []
    assert ch.frozen_list_problems(frozen, {"grad": lists["grad"][1:] + lists["grad"][:1]}) == [
        "the grad list differs from v24's frozen grad list"]
    assert ch.frozen_list_problems(frozen, {"eval": lists["eval"][1:129]}) == [
        "the eval list differs from v24's frozen eval list"]
    assert ch.frozen_list_problems(frozen, {"eval": lists["eval"] + [lists["grad"][0]]}) == [
        "the eval list differs from v24's frozen eval list"]
    # a list rebuilt from another sample seed (the code's lists changed) is refused in a real run
    other = ch.fresh_lists(inputs.train_worlds, ch.CHConfig(sample_seed=1))
    p = ch.real_run_problems(prereg=[], inp=inputs, source_commit="a" * 40, lists=other)
    assert "the grad list differs from v24's frozen grad list" in p and "the eval list differs from v24's frozen " \
        "eval list" in p
    picks, scale = ch.timing_list(inputs.ts.costs, inputs.train_worlds)
    assert ch.real_run_problems(prereg=[], inp=inputs, source_commit="a" * 40, lists={"timing": picks},
                                timing_scale=scale) == []
    assert ch.frozen_list_problems(frozen, {"timing": picks}, scale * 1.01) == [
        "the timing seed's cost scale differs from v24's"]
    assert ch.frozen_list_problems(frozen, {"timing": picks[::-1]}, scale) == [
        "the timing list differs from v24's frozen timing list"]
    # without the file the lists cannot be checked
    assert ch.real_run_problems(prereg=[], inp=inputs, source_commit="a" * 40, lists=lists,
                                prereg_path=tmp_path / "none.json") == ["no none.json to compare the lists with"]
    # (iv) every input hash
    bad = copy.copy(inputs)
    bad.start_models, bad.calibration_path, bad.atlas_hash = str(TURNS), str(EXP0130_CAL), "x"
    bad.ts = copy.copy(inputs.ts)
    bad.ts.training = {**inputs.ts.training, "content_hash": "y"}
    bad.ts.schedule = {**inputs.ts.schedule, "content_hash": "z"}
    assert ch.input_problems(bad) == ["--start-models is not EXP-0110's start_models.pt",
                                      "--exp0110's calibration.json is not EXP-0110's",
                                      "--training-dir is not EXP-0058 bar's training set",
                                      "--training-dir's schedule.json is not EXP-0058 bar's",
                                      "not the registered atlas v2"]


def test_e3_with_fewer_siblings_is_stage0s_formula() -> None:
    """The dry run's --siblings: at G = 4 the generic leave-one-out equals m6_stage0.advantages; at G = 2 it is the
    difference of the two returns-to-go; G < 2 is refused."""
    rng = np.random.default_rng(5)
    rewards = [rng.normal(size=n).tolist() for n in (6, 4, 6, 5)]
    for gm in ch.GAMMAS:
        ref = s0.advantages({"s": [{"rewards": r} for r in rewards]}, "E3", gm)["s"]
        got = ch._e3_any_g(rewards, gm)
        assert all(np.allclose(a, b, rtol=0, atol=1e-12) for a, b in zip(got, ref))
    two = ch.seed_advantages([{"rewards": r} for r in rewards[:2]], (0.5,))[0]
    rtg = [s0._returns_to_go(r, 0.5)[:4] for r in rewards[:2]]
    assert np.allclose(two[0][:4], rtg[0] - rtg[1]) and np.allclose(two[1][:4], rtg[1] - rtg[0])
    assert not two[0][4:].any()
    with pytest.raises(ValueError):
        ch._e3_any_g(rewards[:1], 0.5)


# --- task 4.1: the random-direction check (design.md D12; pre-registration v25) ---

EXP0134 = E / "EXP-0134-m6-credit-horizon/artifacts"
needs_exp0134 = pytest.mark.skipif(not all((EXP0134 / "run" / f).exists() and _lfs(EXP0134 / "run" / f)
                                           for f in ch.REF_FILES), reason="EXP-0134 records absent")
_TURNS0 = {"fund": [0, 5], "accept": [0, 9]}


def _check_synth(effects: dict[str, float], n: int = 40, noise: float = 10.0, seed: int = 3,
                 void: set[str] = frozenset(), exact: bool = False
                 ) -> tuple[Any, Any, list[dict[str, Any]], dict[str, Any], list[list[Any]]]:
    """(check config, Reference, check rows, check steps, eval list): base units ~ 3000 ± 60; every + arm of
    direction d = base + effects[d] + noise (`exact`: ± noise alternating by episode, so P = effect exactly); the
    check's rows carry flip counts summing to their differing bits; its re-played base equals the reference's."""
    rng = np.random.default_rng(seed)
    ccfg = replace_cfg(ch.check_config(), eval_episodes=n, eval_floor=n, zero_episodes=2)
    steps = {c["arm"]: {**c, "step": 0.01, "void": c["arm"] in void, "kl": c["target"], "calibration_digest": "D"}
             for c in ch.calibrations(ccfg)}
    ref_steps = {a: {"arm": a, "role": "gates", "direction": a.split(":")[1], "sign": 1, "target": float(a[-3:]),
                     "step": 0.01, "void": a in void, "kl": float(a[-3:]), "calibration_digest": "D"}
                 for a in ch.ref_arms()}
    ref_rows, rows, ev = [], [], []
    for i in range(n):
        w, e = f"ws-test-12-{i % 8:04d}", 100 + i
        ev.append([w, e])
        base = {"world": w, "episode": e, "arm": "base", "kind": "base", "role": None, "units": 3000 + rng.normal(0, 60),
                "reward": 40.0, "dead": False, "rundown": False, "starved": False, "differ": None,
                "differ_turns": None}
        ref_rows.append(base)
        rows.append(dict(base))

        def arm(a: str, dn: str) -> dict[str, Any]:
            nz = (noise if i % 2 == 0 else -noise) if exact else rng.normal(0, noise)
            return {**base, "arm": a, "kind": "stepped", "role": "gates", "direction": dn,
                    "units": base["units"] + effects.get(dn, 0.0) + nz, "reward": 40.0 + 0.1 * effects.get(dn, 0.0),
                    "differ": [3, 30], "differ_turns": {"fund": [1, 5], "accept": [0, 9]}}

        ref_rows += [arm(a, a.split(":")[1]) for a in ch.ref_arms() if a not in void]
        for a in ch.check_arms(ccfg, i, steps)[1:]:
            if a["kind"] == "zero":
                rows.append({**base, "arm": a["arm"], "kind": "zero", "role": "gates", "differ": [0, 30],
                             "differ_turns": _TURNS0, "flips": {"on": [0, 0, 0], "off": [0, 0, 0]}})
            else:
                rows.append({**arm(a["arm"], a["direction"]), "flips": {"on": [1, 1, 0], "off": [0, 0, 1]}})
    ref = ch.Reference({"config": ch.asdict(ccfg), "lists": {"eval": ev, "grad": []}, "dry_run": False}, ref_steps,
                       ref_rows, {}, None)
    return ccfg, ref, rows, steps, ev


def _check_doc(effects: dict[str, float], **kw: Any) -> dict[str, Any]:
    ccfg, ref, rows, steps, ev = _check_synth(effects, **kw)
    return ch.analyse_check(rows, ref, steps, ccfg, ev, None, [], False)


RANDOMS = {d: 40.0 for d in ch.RANDOM_SET}


def test_check_reading_perturbation_gain() -> None:
    doc = _check_doc({**RANDOMS, "g0.5": 40.0, "g0.8": 20.0})
    assert doc["reading"] == {"gain": "perturbation_gain"}
    assert doc["gain"]["failed_clauses"] == [] and doc["gain"]["positive"] == list(ch.CHECK_DIRECTIONS)
    assert doc["R"]["over"] == list(ch.CHECK_DIRECTIONS) and doc["gain"]["defined"] == list(ch.CHECK_DIRECTIONS)
    assert doc["R"]["units"]["n"] == 40 and abs(doc["R"]["units"]["mean"] - 40.0) < 5
    assert "property of perturbing" in doc["leads"] and "DIAGNOSTICS 40" in doc["leads"]
    assert "fresh evaluation episodes" in doc["leads"]
    # the contrasts are reported with no label
    rep = doc["reported"]
    assert set(rep["D"]) >= {"mean", "se", "se_world", "t", "sensitivity"} and "reading" not in rep["D"]
    assert rep["R5"]["over"] == list(ch.RANDOM_SET) and "contrast" not in doc


def test_check_reading_no_general_gain_names_both_clauses() -> None:
    doc = _check_doc({d: -1.0 for d in ch.RANDOM_SET} | {"g0.5": 60.0}, exact=True)
    assert doc["reading"] == {"gain": "no_general_gain"}
    f = doc["gain"]["failed_clauses"]
    assert len(f) == 2 and f[0].startswith("R: mean") and f[1] == "positive new random directions: 0 of 4 < 3"
    assert "one draw" in doc["leads"] and "DIAGNOSTICS" not in doc["leads"]
    assert doc["reported"]["D"]["mean"] == pytest.approx(61.0)  # a large contrast, still never a label


def test_check_reading_ignores_k0_and_the_gradient() -> None:
    """Fresh only (supervisor 4.1, option b): changing EXP-0134's k = 0 or g0.5 rows cannot change the reading;
    they move only the reported numbers."""
    new = {d: 1.0 for d in ch.CHECK_DIRECTIONS}
    docs = [_check_doc({**new, "random": k0, "g0.5": g}, noise=30.0, exact=True)
            for k0, g in ((0.0, 0.0), (1000.0, 0.0), (-1000.0, 500.0), (1000.0, -500.0))]
    assert all(d["reading"] == docs[0]["reading"] == {"gain": "no_general_gain"} for d in docs)
    assert all(d["R"] == docs[0]["R"] and d["gain"] == docs[0]["gain"] for d in docs)
    assert len({round(d["reported"]["R5"]["mean"], 6) for d in docs}) == 3
    assert len({round(d["reported"]["D"]["mean"], 6) for d in docs}) == 3
    gain = {d: 40.0 for d in ch.CHECK_DIRECTIONS}
    docs = [_check_doc({**gain, "random": k0}) for k0 in (-2000.0, 0.0, 2000.0)]
    assert all(d["reading"] == {"gain": "perturbation_gain"} and d["R"] == docs[0]["R"] for d in docs)


def test_check_reading_three_of_four_clause_alone() -> None:
    """R far above 3 SE but only 2 of the 4 new directions positive (k = 0 positive too, not counted) →
    `no_general_gain` on the count clause only; 3 of 4 passes (bound inclusive)."""
    two = {"random": 200.0, "random1": 200.0, "random2": 200.0, "random3": -5.0, "random4": -5.0}
    doc = _check_doc(two, noise=1.0, exact=True)
    assert doc["reading"]["gain"] == "no_general_gain" and doc["gain"]["positive"] == ["random1", "random2"]
    assert doc["gain"]["failed_clauses"] == ["positive new random directions: 2 of 4 < 3"]
    doc = _check_doc({**two, "random3": 5.0}, noise=1.0, exact=True)
    assert doc["reading"]["gain"] == "perturbation_gain" and len(doc["gain"]["positive"]) == 3


def test_check_reading_r_clause_alone() -> None:
    """Every new random direction slightly positive but R below 3 SE → only the R clause fails."""
    doc = _check_doc({d: 2.0 for d in ch.RANDOM_SET}, noise=30.0, exact=True)
    assert doc["reading"]["gain"] == "no_general_gain" and len(doc["gain"]["positive"]) == 4
    assert len(doc["gain"]["failed_clauses"]) == 1 and doc["gain"]["failed_clauses"][0].startswith("R: mean +2.00")


def test_check_reading_void_direction_and_undefined_contrast() -> None:
    """A new direction with both + arms void is not positive and leaves R; a void g0.5 leaves D empty."""
    void = {a for a in ch.ref_arms() if ":g0.5:" in a} | {f"gates:random3:+{t:g}" for t in (0.1, 0.3)}
    doc = _check_doc(RANDOMS, void=void)
    assert doc["gain"]["defined"] == ["random1", "random2", "random4"]
    assert "random3" not in doc["gain"]["positive"] and doc["reading"]["gain"] == "perturbation_gain"
    assert doc["reported"]["D"]["n"] == 0 and doc["reported"]["D"]["t"] is None
    # two void new directions → 2 of 4 positive → no_general_gain
    void2 = {f"gates:random{k}:+{t:g}" for k in (3, 4) for t in (0.1, 0.3)}
    assert _check_doc(RANDOMS, void=void2)["gain"]["failed_clauses"] == [
        "positive new random directions: 2 of 4 < 3"]
    # a void + 0.1 arm drops out of its direction's P (v24's rule): P rests on + 0.3
    doc = _check_doc(RANDOMS, void={"gates:random2:+0.1"})
    assert doc["directions"]["random2"]["p_arms"] == ["gates:random2:+0.3"]
    # an invalid run keeps the statistics and gives no reading
    ccfg, ref, rows, steps, ev = _check_synth(RANDOMS)
    bad = ch.analyse_check(rows, ref, steps, ccfg, ev, None, ["x"], False)
    assert bad["status"] == "invalid" and bad["reading"] is None and bad["leads"] is None
    assert bad["R"]["units"]["mean"] is not None


def test_check_reported_numbers_spread_cluster_sensitivity_and_flips() -> None:
    doc = _check_doc({**RANDOMS, "random4": 100.0})
    sp = doc["random_spread"]
    assert len(sp["means"]) == 5 and sp["sd"] > 10 and sp["sd_new"] > sp["sd"]
    assert doc["R"]["units"]["se_world"] is not None and doc["reported"]["D"]["se_world"] is not None
    assert doc["reported"]["D5"]["sensitivity"]["drop_1"]["n"] == 39
    assert doc["reported"]["k0"]["p_units"]["mean"] == pytest.approx(40.0, abs=5)
    s1, s2 = doc["R"]["sensitivity"]["drop_1"], doc["R"]["sensitivity"]["drop_2"]
    assert s1["n"] == 39 and s2["n"] == 38 and s2["dropped"][0] == s1["dropped"][0]
    f = doc["flips"]["random1"]["deployed"]
    assert f["on"] == [80, 80, 0] and f["off"] == [0, 0, 80] and f["on_share"] == pytest.approx(2 / 3)
    assert f["on_share_by_type"] == {"restore": 1.0, "upgrade": 1.0, "expand": 0.0}
    assert doc["flips"]["g0.5"]["deployed"] is None and doc["flips"]["g0.5"]["static"] is None
    assert set(doc["flips"]) == set(ch.FLIP_DIRECTIONS) and len(ch.FLIP_DIRECTIONS) == 8


def test_clustered_se_is_cr1_by_world() -> None:
    vals = {("a", 1): 1.0, ("a", 2): 3.0, ("b", 1): 5.0, ("b", 2): 7.0, ("c", 1): 2.0}
    m = 18.0 / 5
    sg = {"a": 4.0 - 2 * m, "b": 12.0 - 2 * m, "c": 2.0 - m}
    assert ch.clustered_se(vals) == pytest.approx(np.sqrt(3 / 2 * sum(v * v for v in sg.values())) / 5)
    assert ch.clustered_se({("a", 1): 1.0, ("a", 2): 2.0}) is None


def test_flip_observer_counts_on_and_off_per_gate_type() -> None:
    from types import SimpleNamespace

    env = SimpleNamespace(spec_=SimpleNamespace(num_inputs=1))
    arm_a = np.array([0.5, 1.0, -1.0, 1.0], np.float32)  # restore on, upgrade off, expand on
    base_a = np.array([0.1, -1.0, 1.0, 1.0], np.float32)  # restore off, upgrade on, expand on
    c, fl = [0, 0], {"on": [0, 0, 0], "off": [0, 0, 0]}
    w = ch._role_differ({"producing": lambda e, ag: arm_a}, {"producing": lambda e, ag: base_a}, "gates", c, None, fl)
    w["producing"](env, "p")
    w["producing"](env, "p")
    assert c == [4, 6] and fl == {"on": [2, 0, 0], "off": [0, 2, 0]}
    assert sum(fl["on"]) + sum(fl["off"]) == c[0]
    # without a flips dict the observer is v24's
    c2 = [0, 0]
    ch._role_differ({"producing": lambda e, ag: arm_a}, {"producing": lambda e, ag: base_a}, "gates", c2)["producing"](
        env, "p")
    assert c2 == [2, 3]


def test_check_random_directions_are_m6_powers_at_k_1_to_4() -> None:
    from tokenomics.train import m6_power as pw

    assert ch.CHECK_DIRECTIONS == ("random1", "random2", "random3", "random4")
    assert [ch.check_k(d) for d in ch.RANDOM_SET] == [0, 1, 2, 3, 4]
    n = 1000
    for k in ch.RANDOM_CHECK_K:
        d = ch.random_direction(n, "gates", k)
        u = pw.direction(n, "producer", k).double().numpy()
        gen = torch.Generator().manual_seed(7000 + 100 * pw.ROLES.index("producer") + k)
        raw = torch.randn(n, generator=gen, dtype=torch.float32).double().numpy()
        assert np.allclose(d, u / np.linalg.norm(u), rtol=0, atol=1e-12)
        assert np.allclose(d, raw / np.linalg.norm(raw), rtol=0, atol=1e-7)
    assert not np.allclose(ch.random_direction(n, "gates", 1), ch.random_direction(n, "gates", 0))
    with pytest.raises(ValueError):
        ch.check_k("g0.5")


def test_check_v25_pin_refusal_and_v24_still_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.eval.provenance import sha256_file

    assert ch.PREREG_V25_SHA256 == sha256_file(str(ch.PREREG_V25_PATH))
    assert ch.prereg_v25_problems() == [] and ch.check_registered_config(dry_run=False) == ch.check_config()
    # v24's real path still accepts its own pin, unchanged by v25
    assert ch.prereg_problems() == [] and ch.registered_config(dry_run=False) == ch.CHConfig()
    doc = json.loads(ch.PREREG_V25_PATH.read_text())
    assert doc["extends"]["sha256"] == ch.PREREG_V24_SHA256 and doc["reference"]["files_sha256"] == ch.EXP0134_SHA256
    monkeypatch.setattr(ch, "PREREG_V25_SHA256", None)
    assert ch.prereg_v25_problems() == ["no pinned m6_prereg_v25.json (task 4.1)"]
    with pytest.raises(SystemExit) as e:
        ch.check_registered_config(dry_run=False)
    assert e.value.code == 2
    monkeypatch.setattr(ch, "PREREG_V25_SHA256", "0" * 64)
    assert ch.prereg_v25_problems() == ["m6_prereg_v25.json does not match its pinned SHA-256"]
    monkeypatch.undo()
    # a constant the reading depends on differs from v25 → refused
    monkeypatch.setattr(ch, "MIN_POSITIVE", 2)
    assert ch.prereg_v25_problems() == ["the v25 pre-registration differs from the code in ['readings']"]
    monkeypatch.undo()
    monkeypatch.setattr(ch, "EXP0134_SHA256", {**ch.EXP0134_SHA256, "steps.json": "0" * 64})
    assert "reference" in ch.prereg_v25_problems()[0]
    monkeypatch.undo()
    # v24 unpinned also refuses the check
    monkeypatch.setattr(ch, "PREREG_V24_SHA256", None)
    with pytest.raises(SystemExit) as e:
        ch.check_registered_config(dry_run=False)
    assert e.value.code == 2
    monkeypatch.undo()
    # a v24 filter the check does not take is refused
    with pytest.raises(SystemExit) as e:
        ch.main(["--mode", "random-check", "--dry-run", "--horizon", "3"])
    assert e.value.code == 2


@needs_exp0134
def test_check_freeze_reproduces_the_pinned_v25(tmp_path: Path) -> None:
    out = tmp_path / "v25.json"
    assert ch.freeze_v25(EXP0134 / "run", EXP0134 / "timing/timing.json", out) == ch.PREREG_V25_SHA256
    assert out.read_bytes() == ch.PREREG_V25_PATH.read_bytes()
    with pytest.raises(ch.Refused):
        ch.freeze_v25(EXP0134 / "run", EXP0134 / "run/steps.json", tmp_path / "x.json")


@needs_exp0134
def test_check_analysis_reproduces_exp0134_and_sizes_the_check(tmp_path: Path) -> None:
    """On EXP-0134's own rows (no check row yet) the analysis gives its recorded P (and the post-hoc world SE and
    D); the size rule on its timing.json fits the tranche left."""
    ref = ch.load_reference(EXP0134 / "run")
    ccfg = ch.check_config()
    assert ch.reference_problems(ref, ccfg, dry_run=False) == []
    doc = ch.analyse_check([], ref, {}, ccfg, ch.check_lists(ref, ccfg)["eval"], None, [], False)
    d = doc["directions"]
    assert d["g0.5"]["p_units"]["mean"] == pytest.approx(33.229, abs=1e-3)
    assert d["g0.5"]["p_units"]["se"] == pytest.approx(10.953, abs=1e-3)
    assert d["g0.5"]["p_units"]["se_world"] == pytest.approx(13.41, abs=0.01)
    assert d["random"]["p_units"]["mean"] == pytest.approx(40.39, abs=0.01)
    assert doc["reported"]["D5"]["mean"] == pytest.approx(-7.16, abs=0.01)  # R5 = k = 0 alone here
    assert doc["reported"]["k0"]["p_units"]["mean"] == pytest.approx(40.39, abs=0.01)
    assert doc["gain"]["defined"] == [] and doc["reading"] == {"gain": "no_general_gain"}
    assert doc["reported"]["D"]["n"] == 0
    timing = json.loads((EXP0134 / "timing/timing.json").read_text())
    s = ch.check_size(timing, ccfg, ch.CHECK_BILLED_SO_FAR)
    assert s["run"] and s["estimate"]["episodes"] == {"gradient": 0, "eval_base": 192, "eval_arms": 1536, "zero": 8,
                                                       "tempered": 0}
    assert s["estimate"]["calibrations"] == 8 and s["limit_vcpu_h"] == pytest.approx(14.54 / 1.5)
    assert s["estimate"]["billed_vcpu_h"] == pytest.approx(9.526, abs=1e-3)
    assert s["stop_vcpu_h"] == pytest.approx(min(1.5 * s["estimate"]["billed_vcpu_h"], 14.54))
    assert not ch.check_size(timing, ccfg, 25.0)["run"] and not ch.check_size({**timing, "zero_exact": False}, ccfg,
                                                                              ch.CHECK_BILLED_SO_FAR)["run"]
    assert ch.main(["--mode", "random-check-size", "--timing", str(EXP0134 / "timing/timing.json"), "--billed-vcpu-h",
                    "15.46", "--out-dir", str(tmp_path)]) == 0
    sizes = json.loads((tmp_path / "sizes.json").read_text())
    assert ch.check_sizes_problems(sizes, ccfg) == []
    assert ch.check_sizes_problems({**sizes, "dry_run": True}, ccfg) == [
        "sizes.json comes from a dry --mode random-check-size"]
    assert ch.main(["--mode", "random-check-size", "--timing", str(EXP0134 / "timing/timing.json"), "--billed-vcpu-h",
                    "25", "--out-dir", str(tmp_path / "over")]) == 3
    # a dry reference is refused for a real check
    bad = ch.Reference({**ref.plan, "dry_run": True}, ref.steps, ref.rows, {**ref.sha256, "plan.json": "0"}, None)
    p = ch.reference_problems(bad, ccfg, dry_run=False)
    assert "--reference plan.json is not EXP-0134's (SHA-256)" in p and "the reference is a dry run" in p
    assert any(x.startswith("config horizon") for x in ch.reference_problems(ref, replace_cfg(ccfg, horizon=12), True))


REF_TINY = dict(horizon=3, grad_episodes=1, calibration_seeds=1, eval_episodes=2, zero_episodes=1, tempered=False,
                tempered_episodes=0, roles=["gates"], directions=["g0.5", "random"], steps=[[1, 0.3]], kl_decisions=20)


def _check_rows(out: Path) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if k != "seconds"} for r in ch.collect_check(out)[0]]


@pytest.fixture(scope="module")
def check_run(inputs: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A tiny dry v24 run as the reference, then a tiny dry check on it (random1 at + 0.3, 2 episodes)."""
    cfg = ch.CHConfig(**REF_TINY)
    ref_dir = tmp_path_factory.mktemp("ref")
    ch.run(inputs, cfg, ch.fresh_lists(inputs.train_worlds, cfg, dry_run=True), ref_dir, 1, True)
    assert ch.finalize(ref_dir, {"dry_run": True}) == 0
    ref = ch.load_reference(ref_dir)
    ccfg = replace_cfg(ch.check_config(), eval_episodes=2, eval_floor=2, zero_episodes=1, directions=["random1"],
                       steps=[[1, 0.3]], **{k: getattr(cfg, k) for k in ch.CHECK_REF_KEYS})
    assert ch.reference_problems(ref, ccfg, dry_run=True) == []
    out = tmp_path_factory.mktemp("check")
    ch.run_check(inputs, ccfg, ref, ref_dir, out, 1, True)
    code = ch.finalize_check(out, {"dry_run": True})
    return {"ccfg": ccfg, "ref": ref, "ref_dir": ref_dir, "out": out, "code": code}


@needs_inputs
def test_check_dry_run_is_valid_reproduces_the_base_and_counts_flips(check_run: dict[str, Any]) -> None:
    out = check_run["out"]
    assert check_run["code"] == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["status"] == "valid" and doc["not_a_reading"] and doc["check"] == "random"
    assert json.loads((out / "spec.json").read_text())["reading"] == "not a reading (dry run)"
    rows = ch.collect_check(out)[0]
    assert sorted(r["arm"] for r in rows) == ["base", "base", "gates:random1:+0.3", "gates:random1:+0.3",
                                              "zero:gates"]
    ref_base = {(r["world"], r["episode"]): r for r in check_run["ref"].rows if r["arm"] == "base"}
    for r in rows:
        if r["arm"] == "base":
            assert ch.signature(r) == ch.signature(ref_base[(r["world"], r["episode"])]) and "flips" not in r
        else:
            assert sum(r["flips"]["on"]) + sum(r["flips"]["off"]) == r["differ"][0]
    assert any(r["differ"][0] > 0 for r in rows if r["kind"] == "stepped")
    assert all("flips" not in r for r in check_run["ref"].rows)  # v24 rows keep their columns
    d1 = ch.load_directions(out / "directions.npz")["gates"]
    assert set(d1) == {"random1"} and np.array_equal(d1["random1"], ch.random_direction(len(d1["random1"]), "gates", 1))
    static = json.loads((out / "static_flips.json").read_text())
    assert set(static["arms"]) == {"gates:g0.5:+0.3", "gates:random:+0.3", "gates:random1:+0.3"}
    assert static["calibration_digest"] == check_run["ref"].steps["gates:g0.5:+0.3"]["calibration_digest"]
    assert doc["flips"]["g0.5"]["static"] is not None and doc["flips"]["random1"]["deployed"] is not None
    assert ch.main(["--mode", "recompute", "--out-dir", str(out)]) == 0


@needs_inputs
def test_check_guard_fires_on_a_1_unit_base_change(check_run: dict[str, Any], tmp_path: Path) -> None:
    import shutil

    out = tmp_path / "check"
    shutil.copytree(check_run["out"], out)
    seg = next(q for q in sorted((out / "segments").glob("*.json")) if "zero:gates" in q.read_text())
    keep = seg.read_text()
    d = json.loads(keep)
    next(r for r in d["rows"] if r["arm"] == "base")["units"] += 1.0
    seg.write_text(json.dumps(d))
    assert ch.finalize_check(out, {"dry_run": True}) == 2
    doc = json.loads((out / "reading.json").read_text())
    assert doc["reading"] is None and any("re-played base differs from the reference's" in x for x in doc["problems"])
    assert ch.recompute(out) == 2
    # the zero step off the base, flips not summing to the differing bits, a tampered reference copy
    d = json.loads(keep)
    next(r for r in d["rows"] if r["arm"] == "zero:gates")["differ_turns"]["fund"][0] = 1
    st = next(r for r in d["rows"] if r["kind"] == "stepped")
    st["flips"]["on"][0] += 1
    seg.write_text(json.dumps(d))
    p = ch.collect_check(out)[3]
    assert any("flip counts do not sum" in x for x in p)
    assert any("zero-step arm zero:gates differs" in x for x in p)
    seg.write_text(keep)
    (out / "reference" / "eval_rows.jsonl").write_text("")
    assert any("reference/eval_rows.jsonl is missing or differs" in x for x in ch.collect_check(out)[3])


@needs_inputs
def test_check_resume_completes_to_identical_rows(check_run: dict[str, Any], inputs: Any, tmp_path: Path) -> None:
    import shutil

    out = tmp_path / "check"
    shutil.copytree(check_run["out"], out)
    before = _check_rows(out)
    sorted((out / "segments").glob("*.json"))[0].unlink()
    (out / "static_flips.json").unlink()
    next((out / "calibration").glob("*.json")).unlink()
    assert ch.collect_check(out)[3]
    ch.run_check(inputs, check_run["ccfg"], check_run["ref"], check_run["ref_dir"], out, 1, True)
    assert ch.finalize_check(out, {"dry_run": True}) == 0 and _check_rows(out) == before
    with pytest.raises(ch.Refused):  # another config
        ch.run_check(inputs, replace_cfg(check_run["ccfg"], zero_episodes=2), check_run["ref"], check_run["ref_dir"],
                     out, 1, True)
    (out / "reference" / "steps.json").write_text("{}")
    with pytest.raises(ch.Refused):  # a reference copy that changed
        ch.run_check(inputs, check_run["ccfg"], check_run["ref"], check_run["ref_dir"], out, 1, True)


def test_preflight_and_reference_guard_ignore_actions_digest_only() -> None:
    """Review round 1: EXP-0134's base rows were recorded on another host; `actions_digest` (raw float32 action
    bytes) may differ on an identical episode, every other field may not."""
    assert ch.REF_SIGNATURE == tuple(k for k in ch.ZERO_SIGNATURE if k != "actions_digest")
    rb = {"world": "w", "episode": 1, "arm": "base", **{k: f"v_{k}" for k in ch.ZERO_SIGNATURE}}
    ref = ch.Reference({}, {}, [rb], {}, None)
    assert ch.preflight_problems({**rb, "actions_digest": "other host"}, ref) == []
    p = ch.preflight_problems({**rb, "units": "v_units+1"}, ref)
    assert len(p) == 1 and p[0].endswith("in ['units']")
    assert "no base row" in ch.preflight_problems({**rb, "episode": 2}, ref)[0]


@needs_inputs
def test_check_reference_guard_ignores_actions_digest_but_the_zero_step_does_not(check_run: dict[str, Any],
                                                                                 tmp_path: Path) -> None:
    import shutil

    out = tmp_path / "check"
    shutil.copytree(check_run["out"], out)
    seg = next(q for q in sorted((out / "segments").glob("*.json")) if "zero:gates" in q.read_text())
    d = json.loads(seg.read_text())
    next(r for r in d["rows"] if r["arm"] == "base")["actions_digest"] = "another host's bytes"
    seg.write_text(json.dumps(d))
    p = ch.collect_check(out)[3]
    assert not any("re-played base differs" in x for x in p)
    assert any("zero-step arm zero:gates differs" in x for x in p)  # same machine: the full signature


@needs_inputs
def test_check_preflight_refuses_before_any_evaluation_episode(check_run: dict[str, Any], inputs: Any,
                                                               tmp_path: Path) -> None:
    ref = copy.deepcopy(check_run["ref"])
    w0, e0 = ref.plan["lists"]["eval"][0]
    next(r for r in ref.rows if r["arm"] == "base" and (r["world"], r["episode"]) == (w0, e0))["units"] += 1.0
    out = tmp_path / "check"
    with pytest.raises(ch.Refused, match="preflight: the re-played base differs"):
        ch.run_check(inputs, check_run["ccfg"], ref, check_run["ref_dir"], out, 1, True)
    assert (out / "preflight").exists() and not (out / "segments").exists()
    assert not (out / "static_flips.json").exists()
    # the fixture's own run wrote its preflight row, equal to the reference on REF_SIGNATURE
    row = json.loads(next((check_run["out"] / "preflight").glob("*.json")).read_text())["rows"][0]
    assert ch.preflight_problems(row, check_run["ref"]) == []


# --- 5.1: the fresh contrast (design.md D13, pre-registration v26) ---

EXP0135 = E / "EXP-0135-m6-random-direction-check/artifacts"
needs_refs = pytest.mark.skipif(not all((d / "run" / f).exists() and _lfs(d / "run" / f)
                                        for d in (EXP0134, EXP0135) for f in (*ch.CONTRAST_REF_FILES, ch.COST_FILE)),
                                reason="EXP-0134 / EXP-0135 records absent")


def _real_refs(rows: bool = True) -> dict[str, Any]:
    return {"exp0134": ch.load_contrast_ref(EXP0134 / "run", "exp0134", rows=rows),
            "exp0135": ch.load_contrast_ref(EXP0135 / "run", "exp0135", rows=rows)}


def _contrast_synth(effects: dict[str, float], n: int = 40, noise: float = 10.0, seed: int = 5,
                    void: set[str] = frozenset(), exact: bool = False,
                    marks: dict[str, dict[str, int]] | None = None) -> tuple[Any, list[dict[str, Any]], dict]:
    """(contrast config, rows, steps): base units ~ 3000 ± 60; every + arm of direction d = base + effects[d] +
    noise (`exact`: only g0.5's arms carry noise, + / − alternating by episode, so every P equals its effect and
    D's SE = noise / sqrt(n − 1)); `marks[arm]` = {"dead": k, "rundown": k}: the arm's first k episodes dead / run
    down (the base never)."""
    rng = np.random.default_rng(seed)
    ccfg = replace_cfg(ch.contrast_config(), eval_episodes=n, eval_floor=n, zero_episodes=2)
    steps = {a["arm"]: {**{k: a[k] for k in ("arm", "role", "direction", "sign", "target")}, "step": 0.01,
                        "void": a["arm"] in void, "kl": a["target"], "calibration_digest": "D",
                        "source": ch.CONTRAST_SOURCE[a["direction"]]} for a in ch.stepped_arms(ccfg)}
    rows = []
    for i in range(n):
        w, e = f"ws-test-12-{i % 8:04d}", 100 + i
        base = {"world": w, "episode": e, "arm": "base", "kind": "base", "role": None, "units": 3000 + rng.normal(0, 60),
                "reward": 40.0, "dead": False, "rundown": False, "starved": False, "differ": None,
                "differ_turns": None}
        rows.append(base)
        for a in ch.contrast_arms(ccfg, i, steps)[1:]:
            if a["kind"] == "zero":
                rows.append({**base, "arm": a["arm"], "kind": "zero", "role": "gates", "differ": [0, 30],
                             "differ_turns": _TURNS0, "flips": {"on": [0, 0, 0], "off": [0, 0, 0]}})
                continue
            dn = a["direction"]
            nz = ((noise if i % 2 == 0 else -noise) if dn == "g0.5" else 0.0) if exact else rng.normal(0, noise)
            mk = (marks or {}).get(a["arm"], {})
            rows.append({**base, "arm": a["arm"], "kind": "stepped", "role": "gates", "direction": dn,
                         "units": base["units"] + effects.get(dn, 0.0) + nz, "reward": 40.0 + 0.1 * effects.get(dn, 0.0),
                         "dead": i < mk.get("dead", 0), "rundown": i < mk.get("rundown", 0),
                         "differ": [3, 30], "differ_turns": {"fund": [1, 5], "accept": [0, 9]},
                         "flips": {"on": [1, 1, 0], "off": [0, 0, 1]}})
    return ccfg, rows, steps


def _contrast_doc(effects: dict[str, float], problems: Sequence[str] = (), **kw: Any) -> dict[str, Any]:
    ccfg, rows, steps = _contrast_synth(effects, **kw)
    return ch.analyse_contrast(rows, steps, ccfg, list(problems), False)


ZERO_R = {d: 0.0 for d in ch.RANDOM_SET}


def test_contrast_reading_gradient_beats_random() -> None:
    doc = _contrast_doc({**ZERO_R, "g0.5": 60.0})
    assert doc["reading"] == {"contrast": "gradient_beats_random"} and doc["contrast"]["failed_clauses"] == []
    assert doc["contrast"]["random_defined"] == list(ch.RANDOM_SET) and doc["episodes"] == 40
    assert doc["D"]["mean"] == pytest.approx(60.0, abs=5) and doc["D"]["against"] == "R5 (k = 0..4)"
    assert "pilot may be proposed" in doc["leads"] and "42 producers" in doc["leads"]
    rep = doc["reported"]
    assert rep["R5"]["over"] == list(ch.RANDOM_SET) and rep["R5"]["sensitivity"]["drop_1"]["n"] == 39
    assert doc["D"]["sensitivity"]["drop_2"]["n"] == 38 and doc["D"]["se_world"] is not None
    assert rep["P_g0.5"]["p_units"]["se_world"] is not None and rep["P_g0.5"]["sensitivity"]["drop_1"]["n"] == 39
    assert len(rep["random_spread"]["means"]) == 5 and rep["base"]["n"] == 40 and doc["zero"]["n"] == 2
    f = doc["flips"]["random1"]["deployed"]
    assert f["on"] == [80, 80, 0] and f["off"] == [0, 0, 80] and f["gate_bits"] == 80 * 30
    assert set(doc["arms"]) == {a["arm"] for a in ch.stepped_arms(ch.contrast_config())}


def test_contrast_reading_d_clause_alone() -> None:
    """D = +10 exactly, SE = 30 / sqrt(39) = 4.80 → D < 3 SE; P(g0.5) = 10 > every random P = 0 → only D fails."""
    doc = _contrast_doc({**ZERO_R, "g0.5": 10.0}, noise=30.0, exact=True)
    assert doc["reading"] == {"contrast": "gradient_equals_random"}
    assert doc["D"]["mean"] == pytest.approx(10.0) and doc["D"]["se"] == pytest.approx(30.0 / np.sqrt(39))
    assert doc["contrast"]["failed_clauses"] == [f"D: mean +10.00 is not > 0 and >= 3 SE ({30.0 / np.sqrt(39):.2f})"]
    assert "no unit edge over random" in doc["leads"] and "No gates pilot at 12 producers" in doc["leads"]
    # D exactly at 3 SE passes (bound inclusive)
    se = 30.0 / np.sqrt(39)
    doc = _contrast_doc({**ZERO_R, "g0.5": 3 * se + 1e-9}, noise=30.0, exact=True)
    assert doc["reading"]["contrast"] == "gradient_beats_random"


def test_contrast_reading_rank_clause_alone() -> None:
    """D far above 3 SE, but one random direction's P is above (and one equal to) P(g0.5) → equals, naming them."""
    doc = _contrast_doc({**ZERO_R, "g0.5": 60.0, "random3": 80.0}, noise=1.0, exact=True)
    assert doc["D"]["mean"] == pytest.approx(60.0 - 16.0) and doc["reading"]["contrast"] == "gradient_equals_random"
    assert doc["contrast"]["failed_clauses"] == ["rank: P(g0.5) +60.00 does not exceed random3 (+80.00)"]
    doc = _contrast_doc({**ZERO_R, "g0.5": 60.0, "random": 60.0}, noise=1.0, exact=True)  # a tie is not above
    assert doc["contrast"]["failed_clauses"] == ["rank: P(g0.5) +60.00 does not exceed random (+60.00)"]


def test_contrast_reading_side_effect_clauses() -> None:
    eff = {**ZERO_R, "g0.5": 60.0}
    doc = _contrast_doc(eff, noise=1.0, exact=True, marks={"gates:g0.5:+0.3": {"rundown": 3}})
    assert doc["reading"]["contrast"] == "gradient_equals_random"
    assert doc["contrast"]["failed_clauses"] == ["side effect: gates:g0.5:+0.3: run-down share 0.0750 > base 0.0000"]
    doc = _contrast_doc(eff, noise=1.0, exact=True, marks={"gates:g0.5:+0.1": {"dead": 1}})
    assert doc["contrast"]["failed_clauses"] == ["side effect: gates:g0.5:+0.1: deaths 1 > base 0 (of 40)"]
    # a random arm's side effects are reported, never a clause
    doc = _contrast_doc(eff, noise=1.0, exact=True, marks={"gates:random2:+0.3": {"dead": 5, "rundown": 9}})
    assert doc["reading"]["contrast"] == "gradient_beats_random" and doc["arms"]["gates:random2:+0.3"]["deaths"] == 5


def test_contrast_reading_gradient_below_random() -> None:
    doc = _contrast_doc({**ZERO_R, "g0.5": -60.0})
    assert doc["reading"] == {"contrast": "gradient_below_random"} and doc["contrast"]["failed_clauses"] == []
    assert "gains fewer units than random" in doc["leads"]
    # below 0 but above −3 SE → equals, naming the D clause
    doc = _contrast_doc({**ZERO_R, "g0.5": -10.0}, noise=30.0, exact=True)
    assert doc["reading"]["contrast"] == "gradient_equals_random"
    assert doc["contrast"]["failed_clauses"][0].startswith("D: mean -10.00")


def test_contrast_reading_void_directions_and_invalid() -> None:
    g = {f"gates:g0.5:+{t:g}" for t in (0.1, 0.3)}
    doc = _contrast_doc({**ZERO_R, "g0.5": 60.0}, void=g)
    assert doc["reading"]["contrast"] == "gradient_equals_random" and doc["D"]["n"] == 0
    assert doc["contrast"]["failed_clauses"] == ["D: undefined (no played g0.5 or random + arm, or < 2 episodes)"]
    r3 = {f"gates:random3:+{t:g}" for t in (0.1, 0.3)}
    doc = _contrast_doc({**ZERO_R, "g0.5": 60.0, "random3": 500.0}, void=r3)
    assert "random3" not in doc["contrast"]["random_defined"] and doc["reading"]["contrast"] == "gradient_beats_random"
    assert doc["reported"]["R5"]["over"] == ["random", "random1", "random2", "random4"]
    doc = _contrast_doc({**ZERO_R, "g0.5": 60.0}, void={"gates:g0.5:+0.1"})
    assert doc["directions"]["g0.5"]["p_arms"] == ["gates:g0.5:+0.3"]
    bad = _contrast_doc({**ZERO_R, "g0.5": 60.0}, problems=["x"])
    assert bad["status"] == "invalid" and bad["reading"] is None and bad["leads"] is None
    assert bad["D"]["mean"] is not None and bad["contrast"]["reading"] is None


def test_contrast_list_is_fresh_and_its_stage_is_new() -> None:
    cfg = ch.contrast_config()
    assert ch.CONTRAST_STAGE not in ch.earlier_stages() and ch.CONTRAST_STAGE not in ch.stage_names(False).values()
    st = ch.contrast_earlier_stages(False)
    assert set(ch.earlier_stages()) <= set(st) and ch.contrast_stage(True) in st
    assert {s for d in (False, True) for s in ch.stage_names(d).values()} <= set(st)
    a, b = ch.contrast_list(WORLDS, cfg), ch.contrast_list(list(reversed(WORLDS)), cfg)
    assert a == b and len(a) == 192 and len({w for w, _ in a[:10]}) == 10
    assert set(map(tuple, a)).isdisjoint(map(tuple, ch.contrast_list(WORLDS, cfg, dry_run=True)))


@needs_inputs
def test_contrast_list_disjoint_from_every_earlier_list_and_overlap_refused(inputs: Any,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ch.contrast_config()
    ev = ch.contrast_list(inputs.train_worlds, cfg)
    assert len(ev) == 192 and len({w for w, _ in ev}) == 64
    assert ch.contrast_list_problems(inputs, ev, dry_run=False) == []
    v24 = json.loads(ch.PREREG_V24_PATH.read_text())["lists"]
    mine = set(map(tuple, ev))
    for k in ("grad", "eval", "timing"):
        assert mine.isdisjoint(map(tuple, v24[k]))
    # a v24 evaluation (= D12 check) episode, a timing episode, a dry contrast episode: each refused
    for name, x in (("eval", v24["eval"][5]), ("timing", v24["timing"][0])):
        p = ch.contrast_list_problems(inputs, [*ev[:-1], x], dry_run=False)
        assert any(f"overlaps v24's {name} list" in q for q in p) and any("was played by stage" in q for q in p)
    dry = ch.contrast_list(inputs.train_worlds, cfg, dry_run=True)[0]
    p = ch.contrast_list_problems(inputs, [*ev[:-1], dry], dry_run=False)
    assert any("m6-credit-horizon-contrast-dry" in q for q in p)
    assert any("duplicate" in q for q in ch.contrast_list_problems(inputs, [*ev[:-1], ev[0]], dry_run=False))
    p = ch.contrast_list_problems(inputs, [*ev[:-1], ["ws-not-a-world", 1]], dry_run=False)
    assert any("ws-not-a-world is not a training world" in q for q in p)
    # the contrast salt set to an earlier stage's → the whole list collides
    monkeypatch.setattr(ch, "CONTRAST_STAGE", ch.EVAL_STAGE)
    p = ch.contrast_list_problems(inputs, ch.contrast_list(inputs.train_worlds, cfg), dry_run=False)
    assert sum("was played by stage 'm6-credit-horizon-eval'" in q for q in p) == 192


@needs_refs
@needs_inputs
def test_contrast_stepped_parameters_equal_the_references_bit_for_bit(inputs: Any, tmp_path: Path) -> None:
    """The run's own directions.npz and steps.json (written by run_contrast, no episode) give, per arm, stepped
    parameters whose digest equals the params_digest EXP-0134 / EXP-0135 recorded for that arm; no re-estimation,
    no re-calibration."""
    refs = _real_refs()
    ccfg = replace_cfg(ch.contrast_config(), eval_episodes=0)
    assert ch.contrast_ref_problems(refs, ch.contrast_config(), dry_run=False) == []
    ch.run_contrast(inputs, ccfg, refs, [], tmp_path, 1, False)
    dirs = ch.load_directions(tmp_path / "directions.npz")
    steps = json.loads((tmp_path / "steps.json").read_text())["steps"]
    model, om = ch._models({"turn_models": inputs.turn_models, "replenish_models": inputs.start_models})
    rec: dict[str, set[str]] = {}
    for r in refs["exp0134"].rows + refs["exp0135"].rows:
        rec.setdefault(r["arm"], set()).add(r["params_digest"])
    assert len(steps) == 12
    for a in ch.stepped_arms(ch.contrast_config()):
        src = refs[ch.CONTRAST_SOURCE[a["direction"]]]
        assert np.array_equal(dirs["gates"][a["direction"]], src.directions["gates"][a["direction"]])
        assert steps[a["arm"]]["step"] == src.steps[a["arm"]]["step"] and not steps[a["arm"]]["void"]
        m1, o1 = ch.stepped(model, om, "gates", dirs["gates"][a["direction"]], steps[a["arm"]]["step"])
        assert rec[a["arm"]] == {ch.params_digest(m1, o1)}, a["arm"]
    assert {ch.params_digest(model, om)} == rec["base"]


@needs_refs
def test_contrast_reference_guards_and_size() -> None:
    refs = _real_refs()
    ccfg = ch.contrast_config()
    assert ch.contrast_ref_problems(refs, ccfg, dry_run=False) == []
    bad = copy.deepcopy(refs)
    bad["exp0135"].sha256["steps.json"] = "0" * 64
    bad["exp0134"].plan["dry_run"] = True
    p = ch.contrast_ref_problems(bad, ccfg, dry_run=False)
    assert "exp0135 steps.json is not EXP-0135's (SHA-256)" in p and "the exp0134 reference is a dry run" in p
    bad = copy.deepcopy(refs)
    bad["exp0135"].directions["gates"]["random1"] = bad["exp0135"].directions["gates"]["random2"]
    bad["exp0135"].steps["gates:random4:+0.3"]["calibration_digest"] = "other"
    del bad["exp0134"].steps["gates:g0.5:+0.1"]
    p = ch.contrast_ref_problems(bad, ccfg, dry_run=True)
    assert "exp0135's gates random1 is not random_direction(k = 1)" in p
    assert "exp0134 has no step for gates:g0.5:+0.1" in p
    assert "the contrast's steps were calibrated on 2 calibration sets" in p
    swapped = {"exp0134": refs["exp0135"], "exp0135": refs["exp0134"]}
    assert any("is not a D12 check" in x for x in ch.contrast_ref_problems(swapped, ccfg, dry_run=True))
    assert any(x.startswith("config horizon") for x in ch.contrast_ref_problems(refs, replace_cfg(ccfg, horizon=12),
                                                                                 True))
    costs = ch.contrast_costs(refs)
    assert costs["base_seconds"] == pytest.approx(9.1215, abs=1e-4)  # EXP-0134's (the slower pod)
    assert costs["stepped_seconds"] == pytest.approx(13.8128, abs=1e-4)
    assert costs["measured"]["exp0135"]["base_seconds"] == pytest.approx(8.11, abs=0.01)
    s = ch.contrast_size(costs, ccfg, ch.CONTRAST_BILLED_SO_FAR)
    assert s["run"] and s["estimate"]["episodes"] == {"eval_base": 192, "eval_arms": 2304, "zero": 8}
    assert s["limit_vcpu_h"] == pytest.approx((40 - 22.42) / 1.5)
    assert s["estimate"]["billed_vcpu_h"] == pytest.approx(11.491, abs=1e-3)
    assert s["stop_vcpu_h"] == pytest.approx(min(1.5 * s["estimate"]["billed_vcpu_h"], 40 - 22.42))
    assert not ch.contrast_size(costs, ccfg, 25.0)["run"]
    assert ch.contrast_sizes_problems({**s, "dry_run": False, "prereg_v26_sha256": "x"}, ccfg, costs, pinned="x") == []
    p = ch.contrast_sizes_problems({**s, "dry_run": True, "prereg_v26_sha256": "x"}, ccfg,
                                   {**costs, "base_seconds": 1.0}, pinned="x")
    assert p == ["sizes.json comes from a dry --mode fresh-contrast-size", "its costs are not v26's frozen costs"]


def test_contrast_v26_pin_refusal_and_v24_v25_still_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.eval.provenance import sha256_file

    assert ch.PREREG_V26_SHA256 == sha256_file(str(ch.PREREG_V26_PATH))
    assert ch.prereg_v26_problems() == [] and ch.contrast_registered_config(dry_run=False) == ch.contrast_config()
    assert ch.prereg_problems() == [] and ch.prereg_v25_problems() == []  # v24 / v25 unchanged
    doc = json.loads(ch.PREREG_V26_PATH.read_text())
    assert doc["extends"]["v24"]["sha256"] == ch.PREREG_V24_SHA256
    assert doc["extends"]["v25"]["sha256"] == ch.PREREG_V25_SHA256
    assert doc["references"]["exp0135"]["files_sha256"] == ch.EXP0135_SHA256
    assert len(doc["world_episodes"]["list"]) == 192 and len(doc["steps"]["frozen"]) == 12
    assert doc["size_rule"]["at_registration"]["run"] is True
    monkeypatch.setattr(ch, "PREREG_V26_SHA256", None)
    assert ch.prereg_v26_problems() == ["no pinned m6_prereg_v26.json (task 5.1)"]
    with pytest.raises(SystemExit) as e:
        ch.contrast_registered_config(dry_run=False)
    assert e.value.code == 2
    monkeypatch.setattr(ch, "PREREG_V26_SHA256", "0" * 64)
    assert ch.prereg_v26_problems() == ["m6_prereg_v26.json does not match its pinned SHA-256"]
    monkeypatch.undo()
    monkeypatch.setattr(ch, "BEATS_SE", 2.0)
    assert ch.prereg_v26_problems() == ["the v26 pre-registration differs from the code in ['readings']"]
    monkeypatch.undo()
    monkeypatch.setattr(ch, "EXP0135_SHA256", {**ch.EXP0135_SHA256, "steps.json": "0" * 64})
    assert "references" in ch.prereg_v26_problems()[0]
    monkeypatch.undo()
    monkeypatch.setattr(ch, "PREREG_V25_SHA256", None)  # v25 unpinned also refuses the contrast
    with pytest.raises(SystemExit) as e:
        ch.contrast_registered_config(dry_run=False)
    assert e.value.code == 2
    monkeypatch.undo()
    with pytest.raises(SystemExit) as e:  # a v24 filter the contrast does not take
        ch.main(["--mode", "fresh-contrast", "--dry-run", "--horizon", "3"])
    assert e.value.code == 2


@needs_refs
@needs_inputs
def test_contrast_freeze_reproduces_the_pinned_v26_and_real_problems(inputs: Any, tmp_path: Path) -> None:
    out = tmp_path / "v26.json"
    assert ch.freeze_v26(inputs, EXP0134 / "run", EXP0135 / "run", out) == ch.PREREG_V26_SHA256
    assert out.read_bytes() == ch.PREREG_V26_PATH.read_bytes()
    with pytest.raises(ch.Refused):
        ch.freeze_v26(inputs, EXP0135 / "run", EXP0134 / "run", tmp_path / "x.json")
    refs = _real_refs(rows=False)
    ccfg = ch.contrast_config()
    ev = ch.contrast_list(inputs.train_worlds, ccfg)
    assert ch.contrast_real_problems(inputs, refs, ccfg, ev, "a" * 40) == []
    p = ch.contrast_real_problems(inputs, refs, ccfg, ev[::-1], "abc")
    assert "--source-commit is not a 40-hex commit" in p and "the contrast list differs from v26's frozen list" in p
    bad = copy.deepcopy(refs)
    bad["exp0134"].steps["gates:g0.5:+0.3"]["step"] += 1e-9
    assert ch.contrast_real_problems(inputs, bad, ccfg, ev, "a" * 40) == [
        "the references' steps differ from v26's frozen steps"]
    # the real size mode on the pinned references, and over the limit
    args = ["--mode", "fresh-contrast-size", "--exp0134-run", str(EXP0134 / "run"), "--exp0135-run",
            str(EXP0135 / "run"), "--billed-vcpu-h", "22.42"]
    assert ch.main([*args, "--out-dir", str(tmp_path / "s")]) == 0
    sizes = json.loads((tmp_path / "s" / "sizes.json").read_text())
    fz = ch.v26_frozen(json.loads(ch.PREREG_V26_PATH.read_text()))
    assert ch.contrast_sizes_problems(sizes, ccfg, fz["costs"]) == []
    assert sizes["costs_sha256"] == {"exp0134": ch.EXP0134_SHA256["eval_rows.jsonl"],
                                     "exp0135": ch.EXP0135_SHA256["eval_rows.jsonl"]}
    args[-1] = "30"
    assert ch.main([*args, "--out-dir", str(tmp_path / "over")]) == 3


def _contrast_rows(out: Path) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if k != "seconds"} for r in ch.collect_contrast(out)[0]]


@pytest.fixture(scope="module")
def contrast_run(check_run: dict[str, Any], inputs: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A tiny dry contrast on the check fixture's two dry references (g0.5 / random from the dry v24 run, random1
    from the dry check), + 0.3 only, 2 fresh episodes, the zero step on 1."""
    refs = {"exp0134": ch.load_contrast_ref(check_run["ref_dir"], "exp0134"),
            "exp0135": ch.load_contrast_ref(check_run["out"], "exp0135")}
    rc = refs["exp0134"].plan["config"]
    ccfg = replace_cfg(ch.contrast_config(), eval_episodes=2, eval_floor=2, zero_episodes=1,
                       directions=["g0.5", "random", "random1"], steps=[[1, 0.3]],
                       **{k: rc[k] for k in ch.CONTRAST_REF_KEYS})
    assert ch.contrast_ref_problems(refs, ccfg, dry_run=True) == []
    ev = ch.contrast_list(inputs.train_worlds, ccfg, dry_run=True)
    assert ch.contrast_list_problems(inputs, ev, dry_run=True) == []
    out = tmp_path_factory.mktemp("contrast")
    ch.run_contrast(inputs, ccfg, refs, ev, out, 1, True)
    code = ch.finalize_contrast(out, {"dry_run": True})
    return {"ccfg": ccfg, "refs": refs, "ev": ev, "out": out, "code": code}


@needs_inputs
def test_contrast_dry_run_is_valid_plays_the_references_steps_and_counts_flips(contrast_run: dict[str, Any],
                                                                              check_run: dict[str, Any]) -> None:
    out = contrast_run["out"]
    assert contrast_run["code"] == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["status"] == "valid" and doc["not_a_reading"] and doc["check"] == "contrast"
    assert json.loads((out / "spec.json").read_text())["reading"] == "not a reading (dry run)"
    rows = ch.collect_contrast(out)[0]
    assert sorted(r["arm"] for r in rows) == sorted(["base", "gates:g0.5:+0.3", "gates:random:+0.3",
                                                     "gates:random1:+0.3"] * 2 + ["zero:gates"])
    assert {(r["world"], r["episode"]) for r in rows} == set(map(tuple, contrast_run["ev"]))
    # every stepped arm plays the parameters its reference played (same machine, dry references)
    ref_rows = ch.load_reference(check_run["ref_dir"]).rows + ch.collect_check(check_run["out"])[0]
    rec = {r["arm"]: r["params_digest"] for r in ref_rows if r["kind"] == "stepped"}
    for r in rows:
        if r["kind"] == "stepped":
            assert r["params_digest"] == rec[r["arm"]]
            assert sum(r["flips"]["on"]) + sum(r["flips"]["off"]) == r["differ"][0]
    z = next(r for r in rows if r["kind"] == "zero")
    b = next(r for r in rows if r["arm"] == "base" and r["episode"] == z["episode"])
    assert ch.signature(z) == ch.signature(b) and z["direction"] == "g0.5"
    assert ch.main(["--mode", "recompute", "--out-dir", str(out)]) == 0


@needs_inputs
def test_contrast_zero_step_guard_can_fail(contrast_run: dict[str, Any], tmp_path: Path) -> None:
    import shutil

    out = tmp_path / "c"
    shutil.copytree(contrast_run["out"], out)
    seg = next(q for q in sorted((out / "segments").glob("*.json")) if "zero:gates" in q.read_text())
    keep = seg.read_text()
    for edit in ("units", "actions", "turn", "flip"):
        d = json.loads(keep)
        z = next(r for r in d["rows"] if r["arm"] == "zero:gates")
        if edit == "units":
            z["units"] += 1e-7
        elif edit == "actions":
            z["actions_digest"] = "x"
        elif edit == "turn":
            z["differ_turns"]["fund"][0] = 1
        else:
            next(r for r in d["rows"] if r["kind"] == "stepped")["flips"]["off"][2] += 1
        seg.write_text(json.dumps(d))
        assert ch.finalize_contrast(out, {"dry_run": True}) == 2, edit
        doc = json.loads((out / "reading.json").read_text())
        assert doc["reading"] is None and doc["status"] == "invalid"
        assert ch.recompute(out) == 2
    seg.write_text(keep)
    assert ch.finalize_contrast(out, {"dry_run": True}) == 0
    seg.unlink()
    assert any("planned rows are missing" in x for x in ch.collect_contrast(out)[2])


@needs_inputs
def test_contrast_resume_completes_to_identical_rows(contrast_run: dict[str, Any], inputs: Any,
                                                     tmp_path: Path) -> None:
    import shutil

    out = tmp_path / "c"
    shutil.copytree(contrast_run["out"], out)
    before = _contrast_rows(out)
    sorted((out / "segments").glob("*.json"))[0].unlink()
    args = (inputs, contrast_run["ccfg"], contrast_run["refs"], contrast_run["ev"], out, 1, True)
    ch.run_contrast(*args)
    assert ch.finalize_contrast(out, {"dry_run": True}) == 0 and _contrast_rows(out) == before
    with pytest.raises(ch.Refused):  # another config
        ch.run_contrast(inputs, replace_cfg(contrast_run["ccfg"], zero_episodes=2), *args[2:])
    refs = copy.deepcopy(contrast_run["refs"])
    refs["exp0135"].sha256["steps.json"] = "0" * 64
    with pytest.raises(ch.Refused):  # another reference
        ch.run_contrast(inputs, contrast_run["ccfg"], refs, *args[3:])
    (out / "steps.json").write_text(json.dumps({"steps": {}}))
    with pytest.raises(ch.Refused):  # a steps.json that changed
        ch.run_contrast(*args)


@needs_inputs
def test_contrast_cli_dry_run(check_run: dict[str, Any], tmp_path: Path) -> None:
    """The documented dry-run path: filters, the references' horizon, only the arms the dry references hold."""
    base = ["--training-dir", str(TRAINING), "--atlas", str(ATLAS), "--exp0110", str(CAL.parent), "--turn-models",
            str(TURNS), "--start-models", str(START), "--exp0134-run", str(check_run["ref_dir"]), "--exp0135-run",
            str(check_run["out"]), "--dry-run"]
    assert ch.main(["--mode", "fresh-contrast", *base, "--eval-episodes", "1", "--zero-episodes", "1",
                    "--directions", "g0.5,random1,random4", "--out-dir", str(tmp_path / "c")]) == 0
    plan = json.loads((tmp_path / "c" / "plan.json").read_text())
    assert plan["config"]["directions"] == ["g0.5", "random1"] and plan["config"]["steps"] == [[1, 0.3]]
    assert plan["stage"] == "m6-credit-horizon-contrast-dry" and plan["config"]["horizon"] == 3
    rows = ch.collect_contrast(tmp_path / "c")[0]
    assert sorted(r["arm"] for r in rows) == ["base", "gates:g0.5:+0.3", "gates:random1:+0.3", "zero:gates"]
    assert ch.main(["--mode", "recompute", "--out-dir", str(tmp_path / "c")]) == 0
    with pytest.raises(SystemExit) as e:
        ch.main(["--mode", "fresh-contrast", *base, "--steps", "-0.3", "--out-dir", str(tmp_path / "d")])
    assert e.value.code == 2
