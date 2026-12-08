"""The teachers' read on V under the receipts signal (rebuild ruling 57, EXP-0166): jobs, the tripwire, the probe's
first cycle and the signal check, the size rule, a tiny dry run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tokenomics.eval import rb_receipts_v_read as rv
from tokenomics.eval import rb_teacher_read as tr


def _row(world: str, ep: int, arm: str, units: float, dead: bool = False, size: int = 12, part: str = "V",
         regime: str = "calm") -> dict:
    return {"job_id": f"{arm}|{world}|{ep}", "arm": arm, "world": world, "episode": ep, "size": size, "part": part,
            "regime": regime, "units": units, "dead": dead}


def _plan(keys: list[tuple[str, int, int, str, str]]) -> list[dict]:
    return [{"job_id": f"{rv.PRESENT}|{w}|{e}", "kind": "teacher", "arm": rv.PRESENT, "world": w, "episode": e,
             "size": z, "part": p, "regime": g, "signal": rv.RECEIPTS} for w, e, z, p, g in keys]


def _stacks(units: dict[str, list[float]], dead: dict[str, list[bool]] | None = None) -> dict:
    out = {}
    for s, us in units.items():
        out[s] = {f"w{i}|1": _row(f"w{i}", 1, s, u, (dead or {}).get(s, [False] * len(us))[i])
                  for i, u in enumerate(us)}
    return out


@pytest.fixture(scope="module")
def sample() -> list[dict]:
    return tr.sample()


def test_jobs_carry_the_signal_and_the_cutoff_sample(sample: list[dict]) -> None:
    js = rv.jobs_for(sample, tr.HORIZON, tr.combination())
    rec = [j for j in js if j["signal"] == rv.prereg_signal()]  # the frozen form (asked since ruling 61)
    cut = [j for j in js if j["signal"] == rv.RECORDED]
    for j in rec:
        for f in ("entry", "member"):
            if f in j:
                assert j[f]["fund_mechanism"] == rv.RECEIPTS
    for j in cut:
        assert j["job_id"].startswith(rv.CUTOFF_PREFIX) and int(j["size"]) == 12
        for f in ("entry", "member"):
            if f in j:
                assert j[f]["fund_mechanism"] == rv.RECORDED
    assert {(j["part"], rv._key(j)) for j in cut} == {("V", rv._key(sample[0])),
                                                       next(("panel", rv._key(x)) for x in sample if x["part"] == "panel")}
    twins = [j for j in rec if j["kind"] in ("twin", "twin_b")]
    assert len(twins) == 4 and all(int(j["size"]) == 12 for j in twins)
    teachers = {(j["arm"], int(j["size"])) for j in rec if j["kind"] in ("teacher", "teacher_b")}
    assert teachers == {(rv.PRESENT, 12), (rv.PRESENT, 42), (rv.STAGE_B, 12)}  # stage B at 42 cut (option (a))
    assert {int(j["size"]) for j in rec if j["arm"].startswith("ref:")} == {12, 42}
    assert len({j["job_id"] for j in js}) == len(js)


def test_a_job_not_under_the_recorded_signal_is_refused() -> None:
    with pytest.raises(ValueError, match="fund_mechanism"):
        rv._with_signal({"job_id": "x", "entry": {"fund_mechanism": "spend_receipts"}}, rv.RECEIPTS)


def test_the_tripwire_fires_on_r_or_the_present_teacher_losing_at_12() -> None:
    plan = _plan([(f"w{i}", 1, 12, "V", "calm") for i in range(4)])
    cut = _stacks({s: [1000.0, 1100.0, 900.0, 1050.0] for s in rv.STACKS})
    level = _stacks({s: [1001.0, 1099.0, 901.0, 1049.0] for s in rv.STACKS})
    w = rv.tripwire(level, cut, plan)
    assert not w["fires"] and w["cells"]["12/calm"]["present"]["label"] == "level"
    lose_b = _stacks({"R": [1001.0, 1099.0, 901.0, 1049.0], "present": [1001.0, 1099.0, 901.0, 1049.0],
                      "stage_b": [900.0, 1001.0, 799.0, 951.0]})
    w = rv.tripwire(lose_b, cut, plan)
    assert w["cells"]["12/calm"]["stage_b"]["label"] == "loses" and not w["fires"]  # stage B alone does not fire
    lose_r = _stacks({"R": [900.0, 1001.0, 799.0, 951.0], "present": [1001.0, 1099.0, 901.0, 1049.0],
                      "stage_b": [1001.0, 1099.0, 901.0, 1049.0]})
    w = rv.tripwire(lose_r, cut, plan)
    assert w["fires"] and w["because"] == ["12/calm R"]


def test_the_tripwire_fires_on_a_death_of_r_or_the_present_teacher_only() -> None:
    plan = [j | {"arm": rv.PRESENT, "kind": "teacher"} for j in _plan([(f"w{i}", 1, 42, "V", "calm") for i in range(2)])]
    cut = _stacks({s: [1000.0, 1000.0] for s in rv.STACKS}, {"stage_b": [False, True]})
    rec = _stacks({s: [1000.0, 1000.0] for s in rv.STACKS}, {"stage_b": [True, True]})
    w = rv.tripwire(rec, cut, plan)
    assert not w["fires"] and w["dead_under_receipts_only"]["stage_b"] == ["w0|1"]  # reported; w1 died under both
    rec = _stacks({s: [1000.0, 1000.0] for s in rv.STACKS}, {"present": [True, False]})
    w = rv.tripwire(rec, cut, plan)
    assert w["fires"] and w["because"] == ["death: present w0|1"]


def test_the_signal_is_a_parameter_of_the_preregistration(sample: list[dict]) -> None:
    s = tr.select(sample, {"V-12": 1}, 1)
    js = rv.jobs_for(s, 3, tr.combination(), "asked")
    rec = [j for j in js if j["signal"] != rv.RECORDED]
    assert {j["signal"] for j in rec} == {"asked"}
    assert all(j[f]["fund_mechanism"] == rv.RECEIPTS for j in rec for f in ("entry", "member") if f in j)
    r = rv.play(next(j for j in rec if j["kind"] == "member"))
    assert r["mechanism_in_force"] == "asked"
    with pytest.raises(ValueError, match="signal must be"):
        rv.jobs_for(s, 3, tr.combination(), "other")
    assert rv.main(["--mode", "freeze"]) == 2  # no default form is frozen


def test_a_panel_world_is_the_mean_of_its_episodes() -> None:
    rec = {f"p0|{e}": _row("p0", e, "x", 1000 + 10 * e) for e in (1, 2, 3)} | {f"p1|{e}": _row("p1", e, "x", 1000)
                                                                               for e in (1, 2, 3)}
    cut = {k: dict(v, units=1000.0) for k, v in rec.items()}
    p = rv.paired(rec, cut, sorted(rec))
    assert p["worlds"] == 2 and p["world_episodes"] == 6 and p["d"] == pytest.approx(10.0)


def test_play_checks_the_signal_and_probes_from_the_first_cycle(sample: list[dict]) -> None:
    s = tr.select(sample, {"V-12": 1}, 1)
    js = rv.jobs_for(s, 3, tr.combination())
    mem = next(j for j in js if j["kind"] == "member" and j["signal"] == rv.prereg_signal())
    r = rv.play(mem)
    assert r["mechanism_in_force"] == rv.prereg_signal()
    q0 = r["fund"]["quarters"][0]
    assert sum(q0[t] for t in ("raw", "intermediate", "final")) == pytest.approx(1.0, abs=1e-3)  # cycle 1 probed
    bad = dict(mem, signal=rv.RECORDED)  # the world runs receipts, the job claims cutoff
    with pytest.raises(RuntimeError, match="the system runs"):
        rv.play(bad)


def test_the_size_rule_refuses_above_the_allowance() -> None:
    js = [{"size": 12, "part": "V", "arm": rv.PRESENT}] * 10 + [{"size": 42, "part": "V", "arm": rv.STAGE_B}] * 2
    pr = {"12/V/rb_teacher": 20.0, "42/V/invest:utilg": 3000.0}
    small = rv.size_plan(js[:10], 0.0, "ccx23", pr)
    assert small["run"] and small["phases"]["12"]["work_s"] == pytest.approx(50.0)
    big = rv.size_plan(js + [{"size": 42, "part": "V", "arm": rv.STAGE_B}] * 30, 0.0, "ccx23", pr)
    assert not big["run"] and "allowance" in big["reason"]
    assert not rv.size_plan([{"size": 42, "part": "panel", "arm": "ref:x"}], 0.0, "ccx23", pr)["run"]


def test_a_tiny_dry_run_reads_valid(tmp_path: Path) -> None:
    out, ev = tmp_path / "read", tmp_path / "events"
    code = rv.main(["--mode", "run", "--dry-run", "--worlds", "V-12:1", "--episodes", "1", "--horizon", "3",
                    "--signal", "asked", "--out-dir", str(out), "--events", str(ev)])
    assert code == 0
    rd = json.loads((out / "reading.json").read_text())
    assert rd["status"] == "valid" and rd["cutoff_sample"]["references"].startswith("local")
    assert set(rd["tripwire"]["cells"]) == {"12/calm"} and "12/present/asked" in rd["fund_tables"]
    assert rv.main(["--mode", "recompute", "--out-dir", str(out)]) == 0
    from tokenomics.eval.events import store

    man = json.loads((ev / "manifest.json").read_text())
    assert store.verify(store.connect(), ev / "dataset", man) == [] and man["dataset"] == rv.DATASET
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert all(("es_work" in r) == rv.is_recorded(r) for r in rows)  # every 12-producer job but the twins


def test_a_use_factor_form_is_a_world_value_and_recordable(sample: list[dict]) -> None:
    from tokenomics.eval.events import rb_record as rr

    s = tr.select(sample, {"V-12": 1}, 1)
    js = [j for j in rv.jobs_for(s, 3, tr.combination(), "burnt") if j["signal"] == "burnt"]
    for kind in ("member", "teacher"):
        job = next(j for j in js if j["kind"] == kind)
        envs: list = []
        with rr.recorded(envs):
            r = rv.play(job)
        assert r["mechanism_in_force"] == "burnt" and envs[-1].config.fund_use == "burnt"
        t = rr.job_tables(envs[-1], dataset="d", job_key=job["job_id"], arm=job["arm"], world=job["world"],
                          world_seed=1, seed=int(job["episode"]), horizon=3, seconds=0.0)
        assert t["episodes"][0]["replayable"] and '"fundUse":"burnt"' in t["world_config"][0]["config"]


def test_the_references_load_by_their_own_name() -> None:
    """`recorded()` loads EXP-0160 / EXP-0163's cut-off rows (no other function shadows it)."""
    refs = rv.recorded()
    assert refs and all(isinstance(k, tuple) and len(k) == 2 for k in list(refs)[:5])
