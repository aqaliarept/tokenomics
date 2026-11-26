from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from tokenomics.train import m6_e5 as e5  # noqa: E402
from tokenomics.train import m6_power as pw  # noqa: E402
from tokenomics.train import m6_stage0 as s0  # noqa: E402

K = s0.PROJ_K


def _seeds(n_seeds: int = 24, t_n: int = 30, n_agents: int = 3, emb_dim: int = 6, beta: float = 5.0,
           kappa: float = 0.3, sigma: float = 0.2, gamma: float = 0.99, rng_seed: int = 0) -> tuple[dict, np.ndarray]:
    """Synthetic `m6_stage0b._load`-shaped rows. Per sibling a latent state m_t (a random walk, independent between
    siblings) sits in each agent's embedding; the return-to-go is G_t = beta m_t + kappa Σ_d a_d + noise, with a_d = ±1
    the decision's action and its score s_d = a_d u + noise (true gradient along u, independent of the state)."""
    rng = np.random.default_rng(rng_seed)
    u = rng.normal(size=K)
    u /= np.linalg.norm(u)
    seeds: dict[str, list[dict]] = {}
    for si in range(n_seeds):
        key = f"w{si}|{si}"
        sibs = []
        for i in range(e5.G):
            m = np.cumsum(rng.normal(size=t_n))
            cyc = np.repeat(np.arange(t_n), n_agents).astype(np.int32)
            agent = np.tile(np.array([f"p{j}" for j in range(n_agents)]), t_n)
            a = rng.choice([-1.0, 1.0], size=len(cyc))
            emb = rng.normal(scale=0.1, size=(len(cyc), emb_dim)).astype(np.float32)
            emb[:, 0] += m[cyc].astype(np.float32)
            score = (a[:, None] * u[None, :] + rng.normal(scale=1.0, size=(len(cyc), K))).astype(np.float32)
            g_t = beta * m + kappa * np.bincount(cyc, weights=a, minlength=t_n) + sigma * rng.normal(size=t_n)
            rewards = [float(g_t[t] - (gamma * g_t[t + 1] if t + 1 < t_n else 0.0)) for t in range(t_n)]
            agg = np.zeros((t_n, K), np.float32)
            np.add.at(agg, cyc, score)
            sibs.append({"seed": key, "sibling": i, "size": 12, "horizon": t_n, "rewards": rewards,
                         "dec": {"producer": {"cycle": cyc, "emb": emb, "score": score, "agent": agent}},
                         "scores": {"producer": agg, "orderer": np.zeros((t_n, K), np.float32)}})
        seeds[key] = sibs
    return seeds, u


def _blocks(seeds: dict) -> dict:
    return e5.seed_blocks(seeds, 0.99, e5.resolve_inputs(e5.INPUTS))


def test_e5_equals_e3_when_the_fitted_value_is_zero() -> None:
    seeds, _u = _seeds(n_seeds=4, t_n=8)
    blocks = _blocks(seeds)
    keys = sorted(seeds)
    x3 = pw.per_seed_estimates(seeds, "E3", 0.99)["producer"]
    zero = {k: [np.zeros(len(y)) for y in b["y"]] for k, b in blocks.items()}
    assert np.array_equal(e5.e5_per_seed(x3, keys, e5.correction(blocks, zero)), x3)
    # a zero target fits a zero value exactly (ridge on b = 0)
    flat = {k: {**b, "y": [np.zeros_like(y) for y in b["y"]]} for k, b in blocks.items()}
    cf = e5.crossfit(flat, "ridge")
    assert all(np.array_equal(c, np.zeros_like(c)) for v in cf["c"].values() for c in v)
    # the per-decision E3 matches m6_power's per-cycle E3 (the alignment the driver checks)
    x3b = np.stack([v for _k, v in sorted(e5.e3_from_blocks(blocks).items())])
    assert np.allclose(x3, x3b, rtol=1e-5, atol=1e-4)


def test_value_is_never_applied_to_a_seed_it_was_fitted_on() -> None:
    seeds, _u = _seeds(n_seeds=8, t_n=10)
    blocks = _blocks(seeds)
    for kind in e5.MODELS:
        cf = e5.crossfit(blocks, kind)
        assert set(cf["fitted_on"]) == set(blocks)
        assert all(k not in fit for k, fit in cf["fitted_on"].items())
        h0, h1 = e5.crossfit_halves(sorted(blocks))
        assert {tuple(h["applied_seeds"]) for h in cf["halves"]} == {tuple(h0), tuple(h1)}
        # changing half 0's targets leaves half 0's control variates unchanged (they come from half 1's fit)
        rng = np.random.default_rng(1)
        changed = {k: ({**b, "y": [y * 5 + rng.normal(size=len(y)) for y in b["y"]]} if k in h0 else b)
                   for k, b in blocks.items()}
        cf2 = e5.crossfit(changed, kind)
        for k in h0:
            assert all(np.array_equal(a, b) for a, b in zip(cf["c"][k], cf2["c"][k]))
        assert any(not np.array_equal(a, b) for k in h1 for a, b in zip(cf["c"][k], cf2["c"][k]))


def test_an_input_that_changes_with_the_decisions_own_action_is_rejected() -> None:
    assert [n for n, _f in e5.resolve_inputs(e5.INPUTS)] == list(e5.INPUTS)
    with pytest.raises(ValueError, match="pool_cur_mean"):
        e5.resolve_inputs(["own_emb", "pool_cur_mean"])
    probe = e5._probe_arrays()
    with pytest.raises(ValueError, match="own action"):
        e5.assert_pre_action("score_in", lambda a, h: np.asarray(a["score"], np.float64), probe, 4)
    with pytest.raises(ValueError, match="own action"):  # the next decision's embedding is post-action
        e5.assert_pre_action("next_emb", lambda a, h: np.roll(np.asarray(a["emb"], np.float64), -1, 0), probe, 4)
    with pytest.raises(ValueError, match="unknown"):
        e5.resolve_inputs(["return_to_go"])
    for name in e5.INPUTS:
        e5.assert_pre_action(name, e5.INPUT_FNS[name], probe, 4, probes=range(len(probe["cycle"])))


def test_state_signal_cuts_noise_and_keeps_the_mean_gradient() -> None:
    seeds, u = _seeds()
    blocks = _blocks(seeds)
    keys = sorted(seeds)
    x3 = pw.per_seed_estimates(seeds, "E3", 0.99)["producer"]
    for kind in e5.MODELS:
        cf = e5.crossfit(blocks, kind)
        x5 = e5.e5_per_seed(x3, keys, e5.correction(blocks, cf["c"]))
        assert cf["explained_variance_heldout"] > 0.5
        assert pw.noise_rms(x5) < 0.5 * pw.noise_rms(x3)
        diff = x5 - x3
        se = np.sqrt(np.trace(np.cov(diff.T)) / len(keys))
        assert np.linalg.norm(diff.mean(0)) < 3 * se
        # both estimate the planted gradient along u (mean projection ≈ T · agents · kappa)
        proj3, proj5 = float(x3.mean(0) @ u), float(x5.mean(0) @ u)
        se5 = float(np.std(x5 @ u, ddof=1) / np.sqrt(len(keys)))
        assert abs(proj5 - proj3) < 3 * float(np.std(diff @ u, ddof=1) / np.sqrt(len(keys))) + 1e-9
        assert abs(proj5 - 30 * 3 * 0.3) < 4 * se5
        mom = e5.advantage_moments(blocks, cf["c"])
        assert mom["E_A2"] < e5.advantage_moments(blocks, None)["E_A2"]


def test_reading_thresholds() -> None:
    assert e5.reading({"ridge": 96, "nonlinear": None}) == "helps"
    assert e5.reading({"ridge": 384, "nonlinear": 48}) == "helps"
    assert e5.reading({"ridge": 192, "nonlinear": 384}) == "no_help"
    assert e5.reading({"ridge": None, "nonlinear": None}) == "no_help"
    assert e5.reading({"ridge": 128, "nonlinear": None}) == "partial"


def test_reproduction_check() -> None:
    reg = e5.EXPERIMENTS["exp0130"]
    rec = {"seeds_needed": {"12/producer": {"E3": {"n80": 384, "noise_rms": 1.0}}},
           "gradient": {"12/producer": {"grad_norm_sq": reg["grad_norm_sq"], "grad_norm": 1.0}}}
    assert e5.reproduction(rec, reg)["match"]
    rec["seeds_needed"]["12/producer"]["E3"]["n80"] = 192
    assert not e5.reproduction(rec, reg)["match"]
    rec["seeds_needed"]["12/producer"]["E3"]["n80"] = 384
    rec["gradient"]["12/producer"]["grad_norm_sq"] = reg["grad_norm_sq"] * (1 + 1e-5)
    assert not e5.reproduction(rec, reg)["match"]


# --- the driver on synthetic npz files ---


def _write_experiment(root: Path, seeds: dict, prows: list[dict]) -> tuple[Path, Path]:
    exp, npz = root / "exp", root / "exp" / "local" / "npz"
    npz.mkdir(parents=True)
    rows, lines = [], []
    for key, sibs in seeds.items():
        for r in sibs:
            name = f"12_{key.replace('|', '_')}_{r['sibling']}.npz"
            d = r["dec"]["producer"]
            np.savez(npz / name, producer_cycle=d["cycle"], producer_agent=d["agent"], producer_emb=d["emb"],
                     producer_score=d["score"], orderer_cycle=np.zeros(0, np.int32), orderer_agent=np.zeros(0, "<U1"),
                     orderer_emb=np.zeros((0, 1), np.float32), orderer_score=np.zeros((0, K), np.float32))
            lines.append(f"{hashlib.sha256((npz / name).read_bytes()).hexdigest()}  {name}")
            rows.append({"seed": key, "size": 12, "sibling": r["sibling"], "rewards": r["rewards"], "units": 1.0,
                         "dead": False, "seconds": 1.0, "npz": f"/workspace/x/{name}", "horizon": r["horizon"],
                         "flips": {g: [0, 1] for g in ("restore", "upgrade", "expand")}})
    with open(exp / "episode_rows.jsonl", "w") as fh:
        for r in rows + prows:
            fh.write(json.dumps(r) + "\n")
    (exp / "npz_sha256.txt").write_text("\n".join(lines) + "\n")
    (exp / "reading.json").write_text("{}\n")
    return exp, npz


def _prows(seeds: dict, rng_seed: int = 3) -> list[dict]:
    rng = np.random.default_rng(rng_seed)
    out = []
    for key in seeds:
        w, ep = key.split("|")
        for k in range(2):
            for sign in (1, -1):
                out.append({"size": 12, "role": "producer", "k": k, "sign": sign, "world": w, "episode": int(ep),
                            "eps": 0.5, "ret": float(rng.normal() + 2.0 * sign), "type": "perturb", "norep": False})
    return out


def test_driver_reproduces_then_reads_and_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.train import m6_stage0b as sb

    seeds, _u = _seeds(n_seeds=6, t_n=8, emb_dim=4)
    exp, npz = _write_experiment(tmp_path, seeds, _prows(seeds))
    meta, prows = e5.load_rows(exp, npz)
    assert len(meta) == 24 and len(prows) == 24 and all(Path(r["npz"]).parent == npz for r in meta)
    rec = sb.analyse(meta, prows, {"producer": 10, "orderer": 0})
    reg = {**e5.EXPERIMENTS["exp0130"], "params": 10,
           "n80_E3": rec["seeds_needed"]["12/producer"]["E3"]["n80"],
           "grad_norm_sq": rec["gradient"]["12/producer"]["grad_norm_sq"]}
    monkeypatch.setitem(e5.EXPERIMENTS, "exp0130", reg)
    doc = e5.analyse_experiment("exp0130", meta, prows)
    assert doc["status"] == "ok" and doc["reproduction"]["match"]
    assert set(doc["n80_E5"]) == set(e5.MODELS) and doc["e3_alignment_rel"] < 1e-5
    assert {"E3", "E5_ridge", "E5_nonlinear"} <= set(doc["moments"])
    monkeypatch.setitem(e5.EXPERIMENTS, "exp0130", {**reg, "n80_E3": 7})
    bad = e5.analyse_experiment("exp0130", meta, prows)
    assert bad["status"] == "invalid" and "E5" not in bad
    # real-run refusals: no pin, input hashes, commit, both experiments
    monkeypatch.setitem(e5.EXPERIMENTS, "exp0130", reg)
    assert any("SHA-256" in p for p in e5.input_problems("exp0130", exp, npz, meta))
    monkeypatch.setattr(e5, "PREREG_V22_SHA256", None)
    assert e5.run({"exp0130": str(exp)}, {}, str(tmp_path / "o"), dry_run=False, source_commit="a" * 40) == 2
    assert not (tmp_path / "o").exists()
    shas = {"npz_list_sha256": hashlib.sha256((exp / "npz_sha256.txt").read_bytes()).hexdigest(),
            "episode_rows_sha256": hashlib.sha256((exp / "episode_rows.jsonl").read_bytes()).hexdigest(),
            "reading_sha256": hashlib.sha256((exp / "reading.json").read_bytes()).hexdigest()}
    monkeypatch.setitem(e5.EXPERIMENTS, "exp0130", {**reg, **shas})
    assert e5.input_problems("exp0130", exp, npz, meta) == []
    first = Path(meta[0]["npz"])
    first.write_bytes(first.read_bytes() + b"x")
    assert any("hash mismatch" in p for p in e5.input_problems("exp0130", exp, npz, meta))


def test_dry_run_is_not_a_reading(tmp_path: Path) -> None:
    seeds, _u = _seeds(n_seeds=2, t_n=6, emb_dim=4)
    exp, _npz = _write_experiment(tmp_path, seeds, _prows(seeds))
    out = tmp_path / "out"
    assert e5.run({"exp0130": str(exp)}, {}, str(out), dry_run=True, source_commit="") == 0
    doc = json.loads((out / "reading.json").read_text())
    assert doc["reading"] == "not a reading" and doc["status"] == "not a reading"
    ex = doc["experiments"]["exp0130"]
    assert ex["seeds"] == 1 and all(v["in_sample"] for v in ex["E5"].values())
    assert json.loads((out / "advantage_moments.json").read_text())["status"] == "not a reading"


def test_registered_prereg_carries_the_d3_rule() -> None:
    doc = e5.registered_prereg_v22()
    assert doc["rule"]["helps"] == "<= 96" and doc["rule"]["no_help"].startswith(">= 192")
    assert doc["inputs"]["names"] == list(e5.INPUTS)
    assert doc["reproduction"] == {"exp0130": {"n80_E3": 384, "grad_norm_sq": 39904.08384558472},
                                   "exp0129": {"n80_E3": 96, "grad_norm_sq": 208774.70290166748}}


def test_live_pre_registration_is_frozen_and_pinned() -> None:
    assert e5.PREREG_V22_SHA256 is not None
    assert e5.prereg_problems() == []


def test_both_reproductions_run_before_any_e5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review ruling 5 (2026-11-26): EXP-0130's and EXP-0129's E3 reproductions both run before any E5; if either
    fails, reading.json is `invalid` with no E5 number, even when the other one held."""
    from tokenomics.train import m6_stage0b as sb

    seeds, _u = _seeds(n_seeds=6, t_n=8, emb_dim=4)
    exp, npz = _write_experiment(tmp_path, seeds, _prows(seeds))
    meta, prows = e5.load_rows(exp, npz)
    rec = sb.analyse(meta, prows, {"producer": 10, "orderer": 0})
    good = {"params": 10, "n80_E3": rec["seeds_needed"]["12/producer"]["E3"]["n80"],
            "grad_norm_sq": rec["gradient"]["12/producer"]["grad_norm_sq"]}
    calls: list[str] = []
    orig_e5 = e5.e5_experiment
    monkeypatch.setattr(e5, "e5_experiment", lambda *a, **k: calls.append(a[0]) or orig_e5(*a, **k))
    monkeypatch.setattr(e5, "input_problems", lambda *a: [])
    monkeypatch.setattr(e5, "prereg_problems", lambda: [])
    for bad in ("exp0130", "exp0129"):  # the first or the second experiment fails its reproduction
        for n in ("exp0130", "exp0129"):
            monkeypatch.setitem(e5.EXPERIMENTS, n, {**e5.EXPERIMENTS[n], **good,
                                                    **({"n80_E3": 7} if n == bad else {})})
        out = tmp_path / f"o_{bad}"
        rc = e5.run({"exp0130": str(exp), "exp0129": str(exp)}, {}, str(out), dry_run=False, source_commit="a" * 40)
        doc = json.loads((out / "reading.json").read_text())
        assert rc == 2 and doc["status"] == "invalid" and doc["reading"] is None and doc["failed_reproduction"] == [bad]
        assert calls == [] and not (out / "advantage_moments.json").exists()
        assert all("E5" not in d and "n80_E5" not in d for d in doc["experiments"].values())
        assert set(doc["experiments"]) == {"exp0130", "exp0129"}  # both reproductions ran
    for n in ("exp0130", "exp0129"):
        monkeypatch.setitem(e5.EXPERIMENTS, n, {**e5.EXPERIMENTS[n], **good})
    assert e5.run({"exp0130": str(exp), "exp0129": str(exp)}, {}, str(tmp_path / "ok"), dry_run=False,
                  source_commit="a" * 40) == 0
    assert calls == ["exp0130", "exp0129"]
