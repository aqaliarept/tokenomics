"""add-gate-v4 9.4 (ruling 20; `eval/report_v4.py`): the report's play counts on set v4 (every member at its
replicates, the candidate once per world-episode, its twin on shocked worlds; every 12-producer play and the candidate's
plays at 42 record), the price and the line (65), the timing worlds, and a small dry run with the event record (twins
included) and recompute MATCH."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tokenomics.eval import report_v4 as V
from tokenomics.eval.gate import CANDIDATE, TWIN
from tokenomics.eval.registry import REGISTRY_V3, REGISTRY_V4, load_registry


def test_the_play_counts_on_set_v4() -> None:
    reg, ros, _params, _payload = V.inputs()
    counts = V.play_counts(reg, ros, "rebuilt")
    reps = sum(ros.replicates_for(m) for m in ros.members)
    by = {(f, s, sub): (p, r) for f, s, sub, p, r in counts}
    for fam in ("ws_heavy", "sparse_wide"):
        for size in (12, 42):
            n = sum(len(e.episode_seeds) for e in reg.played_worlds("development") if (e.family, e.size) == (fam, size))
            assert by[(fam, size, CANDIDATE)] == (n, n)  # the candidate records at both sizes
            members = sum(p for f, s, sub, p, _r in counts if (f, s) == (fam, size) and sub not in (CANDIDATE, TWIN))
            assert members == n * reps
            rec = sum(r for f, s, sub, _p, r in counts if (f, s) == (fam, size) and sub not in (CANDIDATE, TWIN))
            assert rec == (members if size == 12 else 0)  # members record at 12 only
            shocked = sum(len(e.episode_seeds) for e in reg.played_worlds("development")
                          if (e.family, e.size, e.regime) == (fam, size, "shocked"))
            assert by[(fam, size, TWIN)] == (shocked, shocked)
    assert len(V.timing_entries(reg)) == 8 and all(len(e.episode_seeds) == 1 for e in V.timing_entries(reg))


def test_the_price_counts_exactly_the_reports_job_grid_and_no_reserve() -> None:
    """The superviser (9.4): a development report plays the set's gate and guard worlds only, never a reserve; the
    price's play counts equal `run_report`'s job grid."""
    from tokenomics.eval import gate_cli as g
    from tokenomics.eval.registry import RESERVE

    reg, ros, _params, _payload = V.inputs()
    worlds = g.select_worlds(reg, "development")
    assert worlds and not any(e.status == RESERVE for e in worlds)
    jobs = g.build_jobs(worlds, ros, g.REBUILT, twin_worlds={e.id for e in worlds if g.twin_params(e) is not None})
    assert sum(c[3] for c in V.play_counts(reg, ros, g.REBUILT)) == len(jobs) == 16288


def test_a_real_run_with_a_bad_pin_refuses_before_the_timing_step(tmp_path: Path) -> None:
    """The 9.4 review: the source commit, the candidate pair's pins and the set's admission are checked before any
    play, so a bad pin costs nothing (exit 2, no timing directory)."""
    out = tmp_path / "rv4"
    models = tmp_path / "m.pt"
    models.write_bytes(b"not the pinned pair")
    code = V.main(["--mode", "run", "--out-dir", str(out), "--source-commit", "abc", "--rebuilt-models", str(models),
                   "--rebuilt-head", str(models)])
    assert code == 2 and not (out / V.TIMING).exists()
    err = json.loads((out / "run.exit").read_text())["error"]
    assert "40-hex" in err and "rebuilt_models" in err


def test_the_price_and_the_line() -> None:
    counts = [("ws_heavy", 12, "a/b", 640, 640), ("ws_heavy", 42, CANDIDATE, 64, 64)]
    secs = {("ws_heavy", 12, "a/b"): 5.0, ("ws_heavy", 42, CANDIDATE): 60.0}
    sp = V.price(counts, secs, "ccx53", convert_s=0.2, done_cpu=100.0)
    assert sp["cpu_s"] == round(100 + 640 * 5 + 64 * 60, 1) and sp["recorded_episodes"] == 704
    assert sp["conversion_s"] == round(704 * 0.2, 1) and sp["longest_s"] == round(60 * 2.6, 1)
    wall = max(sp["cpu_s"] / 32, 60 * 2.6) * V.MARGIN + 704 * 0.2 + V.SETUP_S + V.TAIL_S
    assert abs(sp["estimate_vcpu_h"] - wall * 32 / 3600) < 2e-3 and sp["run"] and V.LINE == 65.0 == sp["line"]
    assert abs(sp["stop_vcpu_h"] - 1.5 * sp["estimate_vcpu_h"]) < 2e-3
    at = 65.0 * 3600 / 32 - V.SETUP_S - V.TAIL_S
    over = V.price([("ws_heavy", 12, "a/b", 6400, 0)], {("ws_heavy", 12, "a/b"): (at / V.MARGIN * 32 + 100) / 6400},
                   "ccx53", 0.0)
    under = V.price([("ws_heavy", 12, "a/b", 6400, 0)], {("ws_heavy", 12, "a/b"): (at / V.MARGIN * 32 - 100) / 6400},
                    "ccx53", 0.0)
    assert not over["run"] and over["estimate_vcpu_h"] > 65 and under["run"]
    assert not V.price(counts, {}, "ccx53", 0.0)["run"]  # a subject without seconds: no run


def test_a_small_dry_run_report_with_twins_and_recompute(tmp_path: Path) -> None:
    out = tmp_path / "rv4"
    code = V.run(out, workers=1, type_="ccx33", source_commit="", dataset="rv4-test", dry_run=True, horizon=35,
                 filters={"sizes": [12], "families": ["ws_heavy"], "regimes": ["shocked"], "max_worlds": 1,
                          "episodes_per_world": 1},
                 subject="baseline:entity_planner/even_split", log=lambda s: None)
    assert code == 0, json.loads((out / "run_report.json").read_text())
    assert json.loads((out / "run_report.json").read_text())["status"] == "complete"
    sizes = json.loads((out / "sizes.json").read_text())
    assert sizes["line"] == 65.0 and sizes["recorded_episodes"] > 0 and sizes["timing_cpu_s"] > 0
    spec = json.loads((out / V.REPORT / "spec.json").read_text())
    assert spec["pins"]["events"] == {"dataset": "rv4-test", "sizes": [12], "candidate_sizes": [42]}
    assert V.recompute(out) == []


def test_a_v4_report_of_rebuilt_pins_no_overlap_world_and_the_fact(monkeypatch: pytest.MonkeyPatch) -> None:
    """9.4 (the superviser's decision): on set v4 the overlap list is empty; the pin records the check it rests on,
    no world seed of `rb_worlds.train_list` among the set's worlds (108 training worlds, 192 entries), and a shared
    seed refuses the report. v3 keeps its five `ws_loaded` worlds."""
    from dataclasses import replace

    from tokenomics.eval import gate_cli as g
    from tokenomics.eval.gate_rebuilt import OVERLAP_WORLDS
    from tokenomics.train import rb_worlds as rb

    v4 = load_registry(REGISTRY_V4)
    pin = g.overlap_pin(g.REBUILT, g.DEVELOPMENT, v4)
    assert pin == {"overlap_worlds": [], "overlap_check": {"train_worlds": 108, "registry_worlds": 192,
                                                          "shared_world_seeds": 0}}
    v3 = load_registry(REGISTRY_V3)
    assert g.overlap_pin(g.REBUILT, g.DEVELOPMENT, v3) == {"overlap_worlds": list(OVERLAP_WORLDS)}
    assert g.overlap_pin(g.REBUILT, g.SEALED, v4) == {} and g.overlap_pin("portable", g.DEVELOPMENT, v4) == {}
    real = rb.train_list()
    monkeypatch.setattr(rb, "train_list", lambda: [*real, replace(real[0], world_seed=v4.entries[0].world_seed)])
    with pytest.raises(ValueError, match="world seed"):
        g.overlap_pin(g.REBUILT, g.DEVELOPMENT, v4)
