"""EXP-0164's offline measurement (rebuild ruling 59 as amended): the verdict rule, the counts from rollout rows, the
statistics on a synthetic cell, the AUC, the jobs, a tiny dry run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tokenomics.train import rb_dagger_offline as of


def _t(**tracks: bool) -> dict:
    return {k.replace("__", "/"): {"as_run": {"tracks": v}} for k, v in tracks.items()}


def test_the_verdict_rule() -> None:
    every = dict(ws_loaded__base=True, ws_loaded__teacher=True, ws_loaded__r1=True, ws_loaded__r2=True, V__v_s2=True)
    assert of.verdict(_t(**every))["verdict"] == "none"
    assert of.verdict(_t(**(every | {"ws_loaded__teacher": False})))["verdict"] == "family"
    assert of.verdict(_t(**(every | {"ws_loaded__r2": False, "V__v_s2": False})))["verdict"] == "driver"
    assert of.verdict(_t(**(every | {"V__v_s2": False})))["verdict"] == "split"
    assert of.verdict(_t(**{k: v for k, v in every.items() if k != "ws_loaded__r1"}))["verdict"] == "undefined"
    thin = _t(**every)
    thin["ws_loaded/r1"]["as_run"]["tracks"] = None  # a thin cell
    assert of.verdict(thin)["verdict"] == "undefined"


def test_counts_from_rows_follow_aggregate() -> None:
    files = [(f"w{i}", Path(f"/x/{i}")) for i in range(12)]
    n_of = {str(p): {"producer": 10, "orderer": 20} for _, p in files}
    c = of.counts_from_rows(files, n_of)
    assert c["held"] == {"producer": 20, "orderer": 40}  # w0 and w10 held out (every 10th, sorted ids)
    assert c["train"] == {"producer": 100, "orderer": 200} and c["sampled"] == c["train"]


def test_auc_and_cell_stats_on_a_synthetic_cell() -> None:
    assert of._auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([False, False, True, True])) == 1.0
    assert of._auc(np.array([1.0, 1.0]), np.array([False, True])) == 0.5
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 3)).astype(np.float32)
    y = np.where(x[:, 0] > 0.5, np.exp(x[:, 1] * 0.3), 0.0).astype(np.float32)
    e = {"x": x, "y": y, "maxr": np.full(len(y), 10.0, np.float32), "u_run": np.full(len(y), float(np.log1p(y).mean()))}
    m1 = of.fit_m1(x, y)
    pos = y > 0
    models = {"m1": m1, "m2_logit": of.fit_logit(x, pos.astype(np.float32)), "m2_size": of.fit_m1(x[pos], y[pos])}
    c = of.cell_stats(e, models)
    assert c["m2"]["auc_ask"] > 0.95 and c["m2"]["tracks"] and not c["as_run"]["tracks"]  # a constant does not track
    assert c["m1"]["asked_over_labels"] == pytest.approx(1.0, abs=0.05)  # mean-seeking: totals match
    assert c["ask_decisions"] == 4000 and not c["thin"] and c["m2"]["loss_ratio"] < 0.7
    small = {k: v[:500] for k, v in e.items()}
    t = of.cell_stats(small, models)
    assert t["thin"] and t["m2"]["tracks"] is None  # fewer than 1,000 ask decisions: decides no branch


def test_the_jobs_are_exp0164s() -> None:
    js = of.regen_jobs()
    assert len(js) == 4 * 83 and {(j["round"], j["beta"]) for j in js} == {(0, 0.0), (0, 1.0), (1, 0.5), (2, 0.0)}
    assert all(j["models"] is None for j in js if j["round"] == 0)
    assert len(of.v_jobs()) == 3


def test_a_tiny_dry_run(tmp_path: Path) -> None:
    assert of.main(["--mode", "run", "--dry-run", "--worlds", "2", "--horizon", "4", "--out-dir", str(tmp_path)]) == 0
    d = json.loads((tmp_path / "offline.json").read_text())
    assert d["status"] == "valid" and "ws_loaded/base" in d["table"] and d["verdict"]["verdict"]
    man = json.loads((tmp_path / "records_manifest.json").read_text())
    assert len(man["files"]) == 2 * (4 * 2 + 3)  # a records file and its max_replenish side per rollout
    assert all(r["exact"] for r in d["checks"]["replays"]) and len(d["checks"]["replays"]) == 5  # one per driver
    assert (tmp_path / "manifest.json").exists() and (tmp_path / "dataset" / "episodes").is_dir()
    before = (tmp_path / "manifest.json").read_bytes()
    n_rows = len((tmp_path / "rollouts.jsonl").read_text().splitlines())
    assert of.main(["--mode", "run", "--dry-run", "--worlds", "2", "--horizon", "4", "--out-dir", str(tmp_path),
                    "--source-commit", "1" * 40, "--resume"]) == 0  # a resume: inputs verified, nothing played
    d2 = json.loads((tmp_path / "offline.json").read_text())
    assert d2["resume"] == {"resumed": True, "played": 0} and d2["checks"]["peak_rss_bytes"]["s0_aggregate_and_refit"] > 0
    victim = next((tmp_path / "records").rglob("*.maxr.npy"))  # a changed records file: the resume refuses
    victim.write_bytes(victim.read_bytes() + b"x")
    assert of.main(["--mode", "run", "--dry-run", "--worlds", "2", "--horizon", "4", "--out-dir", str(tmp_path),
                    "--resume"]) == 4
    assert "records differ" in json.loads((tmp_path / "offline.json").read_text())["checks"]["problems"][0]
    assert (tmp_path / "manifest.json").read_bytes() == before
    assert len((tmp_path / "rollouts.jsonl").read_text().splitlines()) == n_rows

