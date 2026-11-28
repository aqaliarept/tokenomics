"""add-ttl-price-read task 1.1: the TTL read's jobs on `m6_indep_read`'s machinery (design.md D1 to D3): the bar screen
at TTL 2 and its lock, both arms at TTL 2 / 3 / 4 on the same world-episodes and draw keys, validity, the blind
resume, the size rule and the real-run refusals. Fake episodes (no play) except the job-config check."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from tokenomics.train import m6_indep_read as ir  # noqa: E402
from tokenomics.train import m6_ttl_read as m  # noqa: E402

POOLS = {12: 16, 42: 6}
TARGETS = {12: 2, 42: 1}
FLOORS = {12: 1, 42: 1}
H = {12: 6, 42: 6}
NO_RESERVED: dict[str, set[int]] = {"none": set()}
TURN = "/srv/research/tokenomics/experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt"
START = "/srv/research/tokenomics/experiments/EXP-0110-m6-stage0/artifacts/start_models.pt"


class Crash(BaseException):
    """A pod dying mid-run: escapes the job's failure handling."""


def _row(job: Mapping[str, Any], units: float) -> dict[str, str]:
    row = {"arm": job["arm"], "subject": (ir.bar_subject(job["horizon"]) if job["arm"] == m.BAR
                                          else f"{job['arm']}@h{job['horizon']}"),
           "horizon": str(job["horizon"]), "world": str(job["world"]), "episode": str(job["episode"]),
           "replicate": str(job["replicate"]), "units": repr(units), "dead": "false", "ordered_units": "100",
           "fulfilled_units": repr(units), "demand_digest": "d", "shock_digest": "s", "r_start": "1.0",
           "r_end": "0.9", "consumer_fill_rate": json.dumps({"c0": units / 100}), "holding_units_per_cycle": "2.0",
           "flag_dead": "false", "flag_rundown": "false", "flag_starved": "false", "seconds": "0.1"}
    row.update({f: "1.0" for f in m.LOSS_FIELDS})
    if job["arm"] == m.DECIDING:
        row["beyond_k"] = "0"
    return row


def _fake(*, crash_after: int | None = None, calls: list | None = None, digest: Mapping[tuple, str] | None = None,
          fail: set | None = None, drop_field: str | None = None) -> m.JobFn:
    """A deterministic fake episode: the bar fills 0.8, f40_v15 0.9; `digest` overrides a (world, arm, ttl)'s demand
    digest; `fail` makes a (world, arm, ttl) job a failure row (an action outside its space)."""
    n = [0]

    def fake(job: Mapping[str, Any]) -> dict[str, str]:
        n[0] += 1
        if crash_after is not None and n[0] > crash_after:
            raise Crash()
        if calls is not None:
            calls.append(job)
        k = (job["world"], job["arm"], job.get(m.TTL_FIELD))
        if fail and k in fail:
            from tokenomics.eval.contract import ContractViolation, job_failure

            return job_failure(job, ContractViolation("action_space", "NaN")).to_dict()
        row = _row(job, 80.0 if job["arm"] == m.BAR else 90.0)
        if digest and k in digest:
            row["demand_digest"] = digest[k]
        if drop_field:
            row.pop(drop_field)
        return row

    fake.__name__ = "fake"
    return fake


def _run(out: Path, job_fn: m.JobFn, **kw: Any) -> int:
    args = dict(turn_models=TURN, start_models=START, dry_run=True, pools=POOLS, targets=TARGETS, floors=FLOORS,
                horizons=H, reserved=NO_RESERVED, job_fn=job_fn, segment_rows=4, log=lambda s: None)
    args.update(kw)
    return m.run(out, **args)


def _pools(reserved: Mapping[str, set[int]] = NO_RESERVED) -> dict[int, list[ir.Draw]]:
    return m.build_pools(dry_run=True, pools=POOLS, reserved=reserved)


def _rows(d: Path) -> list[dict[str, Any]]:
    return [{k: v for k, v in json.loads(x).items() if k != ir.FINISHED_AT}
            for x in (d / m.ROWS_FILE).read_text().splitlines()]


def _reading(d: Path) -> dict[str, Any]:
    return json.loads((d / m.READING_FILE).read_text())


# --- the screen at TTL 2 and the lock ---


def test_selection_uses_ttl2_screening_rows_only_and_is_locked_first(tmp_path: Path) -> None:
    calls: list = []
    assert _run(tmp_path, _fake(calls=calls)) == 0
    sel = json.loads((tmp_path / m.SELECTION_FILE).read_text())
    assert sel["format"] == m.SELECTION_FORMAT and sel["inputs"]["screen_ttl"] == 2
    assert sel["inputs"]["atlas_name"] == "m6-ttl-v1" and sel["inputs"]["screen_stage"] == "m6-ttl-screen-dry"
    screen_eps = {w["world"]: set(w["screen_episodes"]) for sd in sel["sizes"].values() for w in sd["worlds"]}
    is_screen = [c["episode"] in screen_eps.get(c["world"], ()) for c in calls]
    first = is_screen.index(False)
    assert all(is_screen[:first]) and not any(is_screen[first:])  # every screening job before the first reading one
    assert {(c["arm"], c[m.TTL_FIELD], c["stage"]) for c in calls[:first]} == {(m.BAR, 2, "m6-ttl-screen-dry")}
    assert {c[m.TTL_FIELD] for c in calls[first:]} == {2, 3, 4} and {c["arm"] for c in calls[first:]} == set(m.ARMS)
    lock = json.loads((tmp_path / m.LOCK_FILE).read_text())
    rows = [json.loads(x) for x in (tmp_path / m.ROWS_FILE).read_text().splitlines()]
    assert lock["locked"] < min(float(r[ir.FINISHED_AT]) for r in rows)  # locked before any reading row
    # reading jobs are built only from the hashed selection
    plan = m.default_plan()
    with pytest.raises(ValueError, match="no recorded selection"):
        m.read_jobs(tmp_path / m.SELECTION_FILE, "", plan, H, TURN, START)
    with pytest.raises(ValueError, match="SHA-256"):
        m.read_jobs(tmp_path / m.SELECTION_FILE, "0" * 64, plan, H, TURN, START)
    # an indep-read selection file is not this read's
    doc = json.loads((tmp_path / m.SELECTION_FILE).read_text())
    doc["format"] = ir.SELECTION_FORMAT
    doc["content_hash"] = ir.content_hash(doc)
    (tmp_path / "x.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="not a verified"):
        m.load_selection(tmp_path / "x.json")


def test_screening_row_of_another_ttl_invalidates(tmp_path: Path) -> None:
    def play(jobs: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
        return [{**_row(j, 80.0), m.TTL_FIELD: "3"} for j in jobs]  # a player that ignores the screen's TTL

    doc, _, _ = m.run_screen(tmp_path, play, dry_run=True, pools=POOLS, horizons=H, targets=TARGETS, floors=FLOORS,
                             reserved=NO_RESERVED)
    assert doc["exit_status"] == m.INVALID_EXIT and "not at TTL 2" in doc["sizes"]["12"]["reason"]
    one = _row({"arm": m.BAR, "horizon": 6, "world": "w", "episode": 1, "replicate": 0}, 80.0)
    assert m.screen_ttl_problems([{**one, m.TTL_FIELD: "2"}]) == []
    assert m.screen_ttl_problems([one])  # a screening row without its TTL is not a TTL-2 row


def test_reserved_world_is_skipped() -> None:
    base = _pools()
    first = base[12][0]
    hit = _pools({"exp0137": {int(first.point.seed)}, "signal": {int(base[12][1].screen_episodes[0])}})
    assert hit[12][0].screened == ir.SKIPPED_RESERVED and hit[12][0].detail["hits"][0]["source"] == "exp0137"
    assert hit[12][1].screened == ir.SKIPPED_RESERVED and hit[12][1].detail["hits"][0]["kind"] == "screen_episode"
    assert [d.world for d in hit[12]] == [d.world for d in base[12]]  # the draw order is the pool's


def test_reserved_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    """order_es_worlds' sources (EXP-0137's `m6_indep` included; this set's own excluded), the M4 draws, and every
    stage played up to and since EXP-0137 on the earlier worlds."""
    from tokenomics.eval.world_space import episode_seeds, world_id
    from tokenomics.train import order_es_worlds as oew
    from tokenomics.train.m6_credit_horizon import EARLIER_DEPTH

    stages = m.earlier_stages()
    for s in ("m6-signal-terms", "m6-signal-terms-timing", "m6-signal-terms-dry", ir.STAGE, ir.SCREEN_STAGE,
              ir.TIMING_STAGE, *ir.earlier_stages()):
        assert s in stages
    assert not {m.STAGE, m.SCREEN_STAGE, m.TIMING_STAGE} & set(stages)
    w = world_id(oew.FRESH_ATLAS, 12, 7)
    monkeypatch.setattr(ir, "earlier_worlds", lambda: [w])
    monkeypatch.setattr(oew, "reserved_seeds", lambda: {ir.RESERVED_SOURCE: {1}, m.RESERVED_SOURCE: {2}})
    m.reserved_seeds.cache_clear()
    try:
        r = m.reserved_seeds()
    finally:
        m.reserved_seeds.cache_clear()
    assert r["order_es:m6_indep"] == {1} and not any(m.RESERVED_SOURCE in k for k in r)
    assert set(episode_seeds(w, EARLIER_DEPTH, "m6-signal-terms")) <= r["stage_episode"]
    assert set(episode_seeds(w, EARLIER_DEPTH, "m6-signal-terms-timing")) <= r["stage_episode"]
    # this read's own seeds (task 1.3's source): the pools with both stages and the timing LHS
    from tokenomics.eval.world_space import sample_worlds

    seeds = m.ttl_read_seeds()
    for atlas, size, n, stages, k in ((m.ATLAS_NAME, 42, m.POOL[42], (m.STAGE, m.SCREEN_STAGE), 2),
                                      (m.TIMING_ATLAS, 12, m.TIMING_POOL, (m.TIMING_STAGE,), 1)):
        p = sample_worlds(atlas, size, n)[-1]
        assert {int(p.seed), *(int(e) for st in stages for e in episode_seeds(p.world_id, k, st))} <= seeds


# --- the reading jobs ---


def test_same_world_episodes_and_keys_at_every_ttl(tmp_path: Path) -> None:
    calls: list = []
    assert _run(tmp_path, _fake(calls=calls)) == 0
    reading = [c for c in calls if c["stage"] == m.stage_name(True)]
    by_ttl: dict[int, set] = {}
    for c in reading:
        by_ttl.setdefault(c[m.TTL_FIELD], set()).add((c["world"], c["episode"], c["replicate"], c["arm"]))
    assert sorted(by_ttl) == [2, 3, 4] and by_ttl[2] == by_ttl[3] == by_ttl[4]
    assert {k[2] for k in by_ttl[2]} == {0, 1} and {k[3] for k in by_ttl[2]} == set(m.ARMS)
    # every other job field is equal across TTLs (so the draw key, DrawKey(world, episode, replicate), is too)
    strip = [{k: v for k, v in c.items() if k != m.TTL_FIELD} for c in reading]
    for t in (3, 4):
        assert [s for s, c in zip(strip, reading) if c[m.TTL_FIELD] == t] == \
            [s for s, c in zip(strip, reading) if c[m.TTL_FIELD] == 2]
    rows = _rows(tmp_path)
    assert len(rows) == (2 + 1) * 2 * 2 * 2 * 3  # worlds x episodes x replicates x arms x TTLs
    assert {r[m.TTL_FIELD] for r in rows} == {"2", "3", "4"}


def test_job_world_carries_its_ttl() -> None:
    from tokenomics.eval.routing_audit import job_config

    e = ir.entry_dict(_pools()[12][0])
    for t in m.TTLS:
        j = m.ttl_jobs(e, [t], 6, TURN, START, "s")[0]
        assert job_config(j).ttl == t
    bad = {**m.ttl_jobs(e, [2], 6, TURN, START, "s")[0], m.TTL_FIELD: 5}  # beyond the domain's limit
    assert ir.is_failure(m.play_ttl_job(bad))


def test_job_on_a_world_of_another_ttl_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from tokenomics.eval import routing_audit as ra

    monkeypatch.setattr(ra, "job_config", lambda job: SimpleNamespace(ttl=2))  # a path that ignored order_ttl
    e = ir.entry_dict(_pools()[12][0])
    row = m.play_ttl_job(m.ttl_jobs(e, [3], 6, TURN, START, "s")[0])
    assert ir.is_failure(row) and "TTL 2" in row["message"]


# --- validity ---


def test_digest_difference_across_ttls_invalidates(tmp_path: Path) -> None:
    w = [d.world for d in _pools()[12] if d.screened is None][0]
    # both arms agree at TTL 4, but TTL 4's schedule differs from TTL 2's
    assert _run(tmp_path, _fake(digest={(w, m.DECIDING, 4): "other", (w, m.BAR, 4): "other"})) == m.INVALID_EXIT
    r = _reading(tmp_path)
    assert r["reading"] == m.INVALID and any("TTLs" in p for p in r["invalid"])
    # across the arms at one TTL too, and across replicates
    rows = [{**_row({"arm": a, "horizon": 6, "world": "w", "episode": 1, "replicate": rep}, 80.0),
             m.TTL_FIELD: "2"} for a in m.ARMS for rep in (0, 1)]
    assert m.digest_problems(rows) == []
    assert m.digest_problems([*rows[:-1], {**rows[-1], "shock_digest": "x"}])


@pytest.mark.parametrize("what", ["fail", "missing", "field"])
def test_failed_job_missing_row_or_field_invalidates(tmp_path: Path, what: str) -> None:
    w = [d.world for d in _pools()[12] if d.screened is None][1]
    fn = (_fake(fail={(w, m.DECIDING, 3)}) if what == "fail" else
          _fake(drop_field="trace_ttl_lost_units_consumer_inputs_short") if what == "field" else _fake())
    if what == "missing":
        assert _run(tmp_path, fn) == 0
        rows = [json.loads(x) for x in (tmp_path / m.ROWS_FILE).read_text().splitlines()]
        doc = json.loads((tmp_path / m.SELECTION_FILE).read_text())
        p = m.read_problems(rows[1:], doc, m.Plan({12: [2, 3, 4], 42: [2, 3, 4]}, {12: 48, 42: 24}),
                            json.loads((tmp_path / m.LOCK_FILE).read_text()))
        assert any("no row" in x for x in p)
        return
    assert _run(tmp_path, fn) == m.INVALID_EXIT
    inv = _reading(tmp_path)["invalid"]
    assert any(("failed jobs" if what == "fail" else "lack registered fields") in p for p in inv)


# --- resume ---


@pytest.mark.parametrize("crash_after", [3, 20, 50])  # in the screen; early in the reading; late in it
def test_resumed_run_completes_to_identical_rows(tmp_path: Path, crash_after: int) -> None:
    assert _run(tmp_path / "a", _fake()) == 0
    with pytest.raises(Crash):
        _run(tmp_path / "b", _fake(crash_after=crash_after))
    saved = {m.key(r) for kind in (m.SCREEN_SEGMENT, m.READ_SEGMENT)
             for r in ir.load_segments(tmp_path / "b", kind)}
    calls: list = []
    assert _run(tmp_path / "b", _fake(calls=calls)) == 0
    assert _rows(tmp_path / "a") == _rows(tmp_path / "b")
    assert (tmp_path / "a" / m.SELECTION_FILE).read_bytes() == (tmp_path / "b" / m.SELECTION_FILE).read_bytes()
    assert not saved & {m.key({**c, m.TTL_FIELD: str(c[m.TTL_FIELD])}) for c in calls}  # nothing saved replayed
    again: list = []
    assert _run(tmp_path / "b", _fake(calls=again)) == 0 and again == []
    with pytest.raises(ValueError, match="plan"):
        _run(tmp_path / "b", _fake(), ttls=[2, 4])  # a resume is blind: another plan refuses


# --- the size rule (sizing.md) ---

LOADED = {12: 130, 42: 60}
SEC = {12: {2: {m.DECIDING: 9.0, m.BAR: 1.2}, 4: {m.DECIDING: 11.0, m.BAR: 1.4}},
       42: {2: {m.DECIDING: 96.0, m.BAR: 20.0}, 4: {m.DECIDING: 110.0, m.BAR: 24.0}}}


def _timing(sec: Mapping[int, Mapping[int, Mapping[str, float]]] = SEC, **kw: Any) -> dict[str, Any]:
    return {"format": m.TIMING_FORMAT, "dry_run": False, "invalid": [], "prereg": m.PREREG_V29_SHA256,
            "seconds": {str(s): {str(t): dict(a) for t, a in tv.items()} for s, tv in sec.items()},
            "load_filter": {str(s): {"pass_rho": n} for s, n in LOADED.items()}, **kw}


def _bill(cfg: m.SizeConfig) -> float:
    return m.estimate(_timing(), cfg)["billed_vcpu_h"]


def _cfg(w12: int = 48, w42: int = 24, ttl42: Sequence[int] = (2, 3, 4)) -> m.SizeConfig:
    return m.SizeConfig(worlds={12: w12, 42: w42}, screen_draws=dict(LOADED), ttls={12: [2, 3, 4], 42: list(ttl42)})


def test_size_rule_estimate_and_ttl3_mean() -> None:
    d = m.size_rule(_timing(), 0.0)
    est = d["default_estimate"]  # the default sizes (the rule may cut after)
    assert d["screen_draws_upper_bound"] == {"12": 130, "42": 60}
    assert est["cpu_seconds"]["screen"] == {"12": 130 * 4 * 1.2, "42": 60 * 4 * 20.0}  # the bar at TTL 2
    # TTL 3 = the mean of TTL 2 and 4
    assert est["cpu_seconds"]["read"]["12"]["3"] == pytest.approx(48 * 4 * (10.0 + 1.3))
    assert est["cpu_seconds"]["read"]["42"]["4"] == pytest.approx(24 * 4 * 134.0)
    assert est["episodes"]["read"] == {"12": 48 * 4 * 2 * 3, "42": 24 * 4 * 2 * 3}
    assert d["limit_vcpu_h"] == pytest.approx(20.0 / 1.5)
    assert (d["cuts"] == []) == (est["billed_vcpu_h"] <= 20.0 / 1.5)


def test_size_rule_cuts_in_registered_order_and_refuses_below_floors() -> None:
    def at(bill: float) -> dict[str, Any]:  # billed so far such that a plan costing `bill` fits exactly
        return m.size_rule(_timing(), 20.0 - 1.5 * bill - 1e-9)

    d = at(_bill(_cfg()))
    assert d["run"] and d["cuts"] == []
    # 1. the worlds at 42, one at a time, down to the floor
    d = at(_bill(_cfg(w42=20)))
    assert d["run"] and d["cuts"] == ["worlds@42:24->20"] and d["plan"]["ttls"]["42"] == [2, 3, 4]
    # 2. TTL 3 at 42 (the worlds at 42 held at the floor)
    d = at(_bill(_cfg(w42=16, ttl42=(2, 4))))
    assert d["run"] and d["cuts"] == ["worlds@42:24->16", "ttl3@42"]
    assert d["plan"]["ttls"] == {"12": [2, 3, 4], "42": [2, 4]} and d["plan"]["worlds"] == {"12": 48, "42": 16}
    # 3. the worlds at 12 down to 36
    d = at(_bill(_cfg(w12=40, w42=16, ttl42=(2, 4))))
    assert d["run"] and d["cuts"] == ["worlds@42:24->16", "ttl3@42", "worlds@12:48->40"]
    # nothing more to cut: below the floors the read does not run; the shortfall and the default cost are named
    floor_bill = _bill(_cfg(w12=36, w42=16, ttl42=(2, 4)))
    d = m.size_rule(_timing(), 20.0 - 1.5 * floor_bill + 0.01)
    assert not d["run"] and d["plan"]["worlds"] == {"12": 36, "42": 16} and "does not fit" in d["reason"]
    assert d["shortfall"]["default_vcpu_h"] == pytest.approx(d["default_estimate"]["billed_vcpu_h"])
    assert d["plan"]["ttls"]["12"] == [2, 3, 4]  # never TTL 2 / 4, never TTL 3 at 12, never an arm
    # an invalid timing never runs
    assert not m.size_rule(_timing(invalid=["x"]), 0.0)["run"]


def test_run_size_exit_and_refusals(tmp_path: Path) -> None:
    t = tmp_path / "timing.json"
    t.write_text(json.dumps(_timing(SEC, dry_run=True)))
    assert m.run_size(t, 0.0, tmp_path, dry_run=True, log=lambda s: None) in (0, m.SIZE_EXIT)
    assert json.loads((tmp_path / "sizes.json").read_text())["format"] == m.SIZES_FORMAT
    with pytest.raises(ValueError, match="real timing"):
        m.run_size(t, 0.0, tmp_path, log=lambda s: None)
    t.write_text(json.dumps(_timing(SEC)))
    with pytest.raises(ValueError, match="v29"):
        m.run_size(t, 0.0, tmp_path, log=lambda s: None)  # no pinned v29 yet (task 1.3)
    slow = {s: {tt: {a: v * 50 for a, v in av.items()} for tt, av in tv.items()} for s, tv in SEC.items()}
    t.write_text(json.dumps(_timing(slow, dry_run=True)))
    assert m.run_size(t, 0.0, tmp_path, dry_run=True, log=lambda s: None) == m.SIZE_EXIT
    sizes = tmp_path / "sizes.json"
    assert _run(tmp_path / "r", _fake(), sizes_path=sizes) == m.SIZE_EXIT  # sizes.json says no run


# --- real-run refusals ---


def test_real_run_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(match: str, **kw: Any) -> None:
        with pytest.raises(ValueError, match=match):
            _run(tmp_path / "out", _fake(), dry_run=False, **{"pools": None, "targets": None, "floors": None,
                                                              "horizons": None, "source_commit": "a" * 40, **kw})
        assert not (tmp_path / "out" / m.RUN_FILE).exists()  # refused before anything is written

    refused("no pinned m6_prereg_v29")
    monkeypatch.setattr(m, "prereg_problems", lambda: [])
    refused("40-hex", source_commit="abc")
    refused("--turn-models SHA-256", turn_models=START)
    refused("filter", pools=POOLS)
    refused("filter", ttls=[2, 4])
    refused("--sizes")
    s = tmp_path / "sizes.json"
    s.write_text(json.dumps({"format": m.SIZES_FORMAT, "dry_run": True, "run": True}))
    refused("not a real sizes.json", sizes_path=s)
    s.write_text(json.dumps({"format": m.SIZES_FORMAT, "dry_run": False, "run": True, "prereg": "x"}))
    refused("sized under the pinned v29", sizes_path=s)
    with pytest.raises(ValueError, match="no pinned m6_prereg_v29"):
        monkeypatch.undo()
        m.run_timing(tmp_path / "t", turn_models=TURN, start_models=START, source_commit="a" * 40,
                     reserved=NO_RESERVED, job_fn=_fake(), log=lambda s: None)
    # a real plan never drops TTL 2 or 4
    assert m.plan_problems(m.Plan({12: [2, 3]}, {12: 48}), (12,))
    assert m.plan_problems(m.Plan({12: [2, 3]}, {12: 48}), (12,), dry_run=True) == []


# --- timing ---


def test_timing_both_arms_at_ttl2_and_4(tmp_path: Path) -> None:
    assert m.run_timing(tmp_path, turn_models=TURN, start_models=START, workers=1, dry_run=True, horizons=H,
                        pools={12: 4, 42: 3}, reserved=NO_RESERVED, job_fn=_fake(), log=lambda s: None) == 0
    t = json.loads((tmp_path / "timing.json").read_text())
    assert t["atlas"] == "m6-ttl-v1-timing" and t["stage"] == "m6-ttl-timing-dry" and t["invalid"] == []
    assert set(t["seconds"]) == {"12", "42"} and all(set(v) == {"2", "4"} for v in t["seconds"].values())
    assert all(set(a) == set(m.ARMS) for v in t["seconds"].values() for a in v.values())
    assert set(t["load_filter"]) == {"12", "42"}
    pool_worlds = {d.world for ds in m.build_pools(dry_run=True, pools={12: 4, 42: 3},
                                                   reserved=NO_RESERVED).values() for d in ds}
    assert not {w["world"] for w in t["worlds"].values()} & pool_worlds
    # a digest difference across the TTLs invalidates the timing
    w12 = t["worlds"]["12"]["world"]
    assert m.run_timing(tmp_path, turn_models=TURN, start_models=START, dry_run=True, horizons=H,
                        pools={12: 4, 42: 3}, reserved=NO_RESERVED, job_fn=_fake(digest={(w12, m.BAR, 4): "o"}),
                        log=lambda s: None) == m.INVALID_EXIT


# --- review round 1: each validity check where it is wired in ---


def _good_run(tmp_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], m.Plan]:
    assert _run(tmp_path, _fake()) == 0
    rows = [json.loads(x) for x in (tmp_path / m.ROWS_FILE).read_text().splitlines()]
    doc = json.loads((tmp_path / m.SELECTION_FILE).read_text())
    lock = json.loads((tmp_path / m.LOCK_FILE).read_text())
    plan = m.Plan.from_dict(json.loads((tmp_path / m.RUN_FILE).read_text())["plan"])
    assert m.read_problems(rows, doc, plan, lock) == []
    return rows, doc, lock, plan


def test_read_problems_each_check(tmp_path: Path) -> None:
    rows, doc, lock, plan = _good_run(tmp_path)

    def bad(new: list[dict[str, Any]], match: str) -> None:
        p = m.read_problems(new, doc, plan, lock)
        assert any(match in x for x in p), p

    r0 = rows[0]
    bad([{**r0, ir.FINISHED_AT: repr(float(lock["locked"]) - 1.0)}, *rows[1:]], "later than the first reading row")
    bad([{k: v for k, v in r0.items() if k != ir.FINISHED_AT}, *rows[1:]], "carry no finished_at")
    scr = next(w for sd in doc["sizes"].values() for w in sd["worlds"] if w["world"] == r0["world"])
    bad([{**r0, "episode": str(scr["screen_episodes"][0])}, *rows[1:]], "on a screening episode")
    bad([{**r0, "stage": m.screen_stage_name(True)}, *rows[1:]], "not of the stage")
    bad([*rows, rows[0]], "duplicate rows")
    bad([{**r0, "horizon": "7"}, *rows[1:]], "another horizon")
    bad(rows[1:], "no row")


def test_resume_refuses_a_foreign_saved_reading_row(tmp_path: Path) -> None:
    with pytest.raises(Crash):
        _run(tmp_path, _fake(crash_after=30))
    foreign = {**_row({"arm": m.DECIDING, "horizon": 6, "world": "ws-x", "episode": 1, "replicate": 0}, 90.0),
               m.TTL_FIELD: "3"}
    (tmp_path / ir.SEGMENTS / f"{m.READ_SEGMENT}_0099.jsonl").write_text(json.dumps(foreign) + "\n")
    with pytest.raises(ValueError, match="not jobs of this read"):
        _run(tmp_path, _fake())


def test_read_jobs_refuse_a_selection_that_stopped(tmp_path: Path) -> None:
    _good_run(tmp_path)
    doc = json.loads((tmp_path / m.SELECTION_FILE).read_text())
    doc["exit_status"] = m.NO_ELIGIBLE_EXIT
    doc["content_hash"] = ir.content_hash(doc)
    sha = ir.write_selection(tmp_path / "stopped", doc)
    with pytest.raises(ValueError, match="exit 3"):
        m.read_jobs(tmp_path / "stopped" / m.SELECTION_FILE, sha, m.default_plan(), H, TURN, START)


def test_real_plan_must_be_one_the_size_rule_gives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # sizing.md items 3-5: TTL 3 cut only at 42, worlds within floor .. target
    assert m.plan_problems(m.default_plan()) == []
    assert m.plan_problems(m.Plan({12: [2, 3, 4], 42: [2, 4]}, {12: 36, 42: 16})) == []
    for plan, match in ((m.Plan({12: [2, 4], 42: [2, 4]}, {12: 48, 42: 24}), "drops TTL [3] at 12"),
                        (m.Plan({12: [2, 3, 4], 42: [2, 3, 4]}, {12: 10, 42: 24}), "outside floor 36"),
                        (m.Plan({12: [2, 3, 4], 42: [2, 3, 4]}, {12: 48, 42: 5}), "outside floor 16"),
                        (m.Plan({12: [2, 3, 4], 42: [2, 3, 4]}, {12: 49, 42: 24}), "target 48")):
        assert any(match in x for x in m.plan_problems(plan)), (plan, m.plan_problems(plan))
    # a real run re-derives sizes.json from the timing it embeds
    monkeypatch.setattr(m, "prereg_problems", lambda: [])
    monkeypatch.setattr(m, "PREREG_V29_SHA256", "p" * 64)
    t = tmp_path / "timing.json"
    t.write_text(json.dumps(_timing(SEC, prereg="p" * 64)))
    m.run_size(t, 0.0, tmp_path, log=lambda s: None)
    sizes = tmp_path / "sizes.json"
    good = json.loads(sizes.read_text())
    assert good["timing"]["seconds"] == _timing(SEC)["seconds"] and m.sizes_problems(good) == []

    def refused(doc: Mapping[str, Any], match: str) -> None:
        sizes.write_text(json.dumps(doc))
        with pytest.raises(ValueError, match=match):
            _run(tmp_path / "out", _fake(), dry_run=False, pools=None, targets=None, floors=None, horizons=None,
                 source_commit="a" * 40, sizes_path=sizes)

    small = m.Plan({12: [2, 4], 42: [2, 4]}, {12: 10, 42: 5}).to_dict()  # the reviewer's example
    refused({**good, "plan": small}, "differs from the size rule")
    refused({**good, "plan": small}, "drops TTL")
    refused({k: v for k, v in good.items() if k != "timing"}, "embeds no timing")
    refused({**good, "billed_so_far": 13.0}, "differs from the size rule")  # another budget gives another plan


def test_timing_records_beyond_k_per_ttl(tmp_path: Path) -> None:
    assert m.run_timing(tmp_path, turn_models=TURN, start_models=START, dry_run=True, horizons=H,
                        pools={12: 4, 42: 3}, reserved=NO_RESERVED, job_fn=_fake(), log=lambda s: None) == 0
    t = json.loads((tmp_path / "timing.json").read_text())
    assert t["beyond_k"] == {"12": {"2": 0, "4": 0}, "42": {"2": 0, "4": 0}}
    assert "beyond_k" in m.LEARNED_ROW_FIELDS
