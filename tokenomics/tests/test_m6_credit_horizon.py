"""add-credit-horizon-test 1.1 (m6_credit_horizon, the gradient set): E3's advantages are m6_stage0's, the gates'
gradient is the PPO surrogate's (clip and KL off), the orderer's matches a finite difference on a tiny model, the
three discounts come from one rollout set, the job is deterministic, and the recorded routing plays EXP-0130's
episode. Horizon <= 6."""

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
