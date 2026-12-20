"""add-gate-v4 ruling 18, task 9.2 (`eval/screen_v4.py`, the hooks of `gate_cli.run_screen_v3`): form (b)'s marking
(12-producer replicate 0 only), the price and the line (65, ruling 19), the re-size before wave 2 against the line and the stop,
the play counts (wave 2 = W2), and a small dry-run screen with the event record and recompute MATCH."""

from __future__ import annotations

import json
from pathlib import Path

from tokenomics.eval import screen_v4 as S


def _job(size: int, rep: int, subject: str = "a/b") -> dict:
    return {"world": "w", "episode": 1, "subject": subject, "replicate": rep, "size": size}


def test_form_b_records_12_producer_replicate_0_only(tmp_path: Path) -> None:
    js = S.mark([_job(12, 0), _job(12, 1), _job(42, 0)], tmp_path, "t")
    assert ["es_episode_id" in j for j in js] == [True, False, False]
    assert S.recorded(_job(12, 0)) and not S.recorded(_job(12, 3)) and not S.recorded(_job(42, 0))


def _counts() -> list[tuple]:
    return [("ws_heavy", 12, "a/b", 64, 64), ("ws_heavy", 12, "r/s", 320, 64), ("ws_heavy", 42, "a/b", 64, 0)]


def test_the_price_and_the_line() -> None:
    secs = {("ws_heavy", 12, "a/b"): 5.0, ("ws_heavy", 12, "r/s"): 5.0, ("ws_heavy", 42, "a/b"): 25.0}
    sp = S.price(_counts(), secs, "ccx53")
    cpu = 64 * 5 * S.REC12 + (320 - 64) * 5 + 64 * 5 * S.REC12 + 64 * 25
    assert sp["cpu_s"] == round(cpu, 1) and sp["run"] and abs(sp["stop_vcpu_h"] - 1.5 * sp["estimate_vcpu_h"]) < 2e-3
    big = {k: v * 2000 for k, v in secs.items()}
    assert not S.price(_counts(), big, "ccx53")["run"]  # over the line: no run
    assert S.LINE == 65.0 and sp["line"] == 65.0  # ruling 19, before wave 1 and at the re-size (one constant)
    at = 65.0 * 3600 / 32 - S.SETUP_S - S.TAIL_S  # the wall that bills exactly the line on a ccx53, no conversion
    near = S.price([("ws_heavy", 12, "a/b", 64, 0)], {("ws_heavy", 12, "a/b"): (at / S.MARGIN * 32 + 100) / 64}, "ccx53")
    assert near["estimate_vcpu_h"] > 65.0 and not near["run"]  # just over 65: no run
    under = S.price([("ws_heavy", 12, "a/b", 64, 0)], {("ws_heavy", 12, "a/b"): (at / S.MARGIN * 32 - 100) / 64}, "ccx53")
    assert under["estimate_vcpu_h"] <= 65.0 and under["run"]
    assert not S.resize([("ws_heavy", 42, "a/b", 640, 0)], {("ws_heavy", 42, "a/b"): (at / S.MARGIN * 32 + 100) / 640},
                        "ccx53", 0.0, stop=1e9)["run"]  # the re-size reads the same line (wave 2 at 42)
    assert S.resize([("ws_heavy", 42, "a/b", 640, 0)], {("ws_heavy", 42, "a/b"): (at / S.MARGIN * 32 - 100) / 640},
                    "ccx53", 0.0, stop=1e9)["run"]
    assert not S.price(_counts(), {}, "ccx53")["run"]  # a member without seconds: no run
    assert sp["margin"] == S.MARGIN == 1.2 and sp["longest_ratio"] == {"12": 1.8, "42": 2.6}
    assert sp["longest_s"] == round(25.0 * 2.6, 1)  # the measured ratio at 42 (the 9.1 review)


def test_the_resize_before_wave_2() -> None:
    secs = {("ws_heavy", 42, "a/b"): 25.0}
    two = [c for c in _counts() if c[1] == 42]
    ok = S.resize(two, secs, "ccx53", wave1_cpu=3000.0, stop=20.0)
    assert ok["run"] and ok["cpu_s"] == round(3000 + 64 * 25, 1)
    assert not S.resize(two, secs, "ccx53", wave1_cpu=3000.0, stop=ok["estimate_vcpu_h"] - 0.01)["run"]
    assert not S.resize(two, secs, "ccx53", wave1_cpu=2_000_000.0, stop=1e9)["run"]  # over the line


def test_wave_2_counts_w2_only() -> None:
    from tokenomics.eval.registry import REGISTRY_V4_DRAFT, load_registry
    from tokenomics.eval.roster import build_roster_v4

    reg, ros = load_registry(REGISTRY_V4_DRAFT), build_roster_v4()
    full = S.play_counts(reg, ros, None)
    w2 = [f"{m.producing}/{m.ordering}" for m in ros.members[:3]]
    part = S.play_counts(reg, ros, w2)
    assert {c[2] for c in part if c[1] == 42} == set(w2)
    assert [c for c in part if c[1] == 12] == [c for c in full if c[1] == 12]
    assert sum(c[3] for c in full if c[1] == 12 and c[0] == "ws_heavy") == 64 * sum(
        ros.replicates_for(m) for m in ros.members)  # 64 world-episodes at 12
    res = S.reserve_counts(reg, ros)  # the reserves' upper term: every development reserve x the whole roster
    eps = {(e.family, e.size): 0 for e in reg.entries}
    for e in reg.entries:
        if e.split == "development" and e.status == "reserve":
            eps[(e.family, e.size)] += len(e.episode_seeds)
    assert sum(c[3] for c in res) == sum(eps.values()) * sum(ros.replicates_for(m) for m in ros.members) > 0
    assert S.RESERVES_PRICED == {}  # option A after EXP-0189 attempt 1: the reserves are reported only
    priced = S.reserve_counts(reg, ros, None, {42: 2}, w2)  # two per 42-producer cell, by W2
    cells = {(e.family, e.regime) for e in reg.entries if e.size == 42 and e.status == "reserve"
             and e.split == "development"}
    n42 = sum(len(e.episode_seeds) for e in reg.entries if e.size == 42 and e.status == "reserve"
              and e.split == "development" and e.reserve_position < 2)
    assert len(cells) == 4 and {c[1] for c in priced} == {42} and {c[2] for c in priced} == set(w2)
    assert sum(c[3] for c in priced) == n42 * sum(ros.replicates_for(m) for m in ros.members[:3])


def test_a_small_dry_run_screen_and_recompute(tmp_path: Path) -> None:
    out = tmp_path / "sc"
    code = S.run(out, workers=1, type_="ccx33", source_commit="", dry_run=True, horizon=35,
                 filters={"sizes": [12], "families": ["ws_heavy"], "regimes": ["calm"], "max_worlds": 1,
                          "episodes_per_world": 1}, log=lambda s: None)
    assert code == 0
    report = json.loads((out / "run_report.json").read_text())
    assert report["dataset_problems"] == [] and report["screen_exit"] == 0
    assert json.loads((out / "sizes.json").read_text())["run"]
    assert S.recompute(out) == []
