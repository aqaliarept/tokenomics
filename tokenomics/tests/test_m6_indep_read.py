"""add-m6-independent-read task 1.1: fresh draws disjoint from reserved seeds, the bar screen in waves, the hashed
selection file (design.md D2, D3). Task 1.2: arms, jobs, segments, resume, timing, size, refusals (D1, D4, D7, D8).
Task 1.3: the reading, the maps and `--mode recompute` on synthetic rows (D5, D6). Rework R1: the screen plays
`m6-indep-screen` episodes, every arm (the bar included) the `m6-indep-read` episodes; no screening row is a reading
row."""

from __future__ import annotations

import collections
import hashlib
import json
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from tokenomics.train import m6_indep_read as m  # noqa: E402

POOLS = {12: 16, 42: 6}  # small pools: the LHS of a smaller n, same generator and rule
NO_RESERVED: dict[str, set[int]] = {"none": set()}
H = {12: 6, 42: 6}


def _row(job: Mapping[str, Any], *, dead: bool = False, fill: float = 0.8) -> dict[str, str]:
    return {"arm": m.BAR, "subject": m.bar_subject(job["horizon"]), "horizon": str(job["horizon"]),
            "world": str(job["world"]), "episode": str(job["episode"]),
            "replicate": str(job["replicate"]), "units": repr(100.0 * fill), "dead": "true" if dead else "false",
            "ordered_units": "100", "fulfilled_units": repr(100.0 * fill), "demand_digest": "d", "shock_digest": "s",
            "r_start": "1.0", "r_end": "0.9", "consumer_fill_rate": json.dumps({"c0": fill}),
            "holding_units_per_cycle": "2.0", "term_units": repr(100.0 * fill), "term_rundown": "0.0",
            "term_starving": "0.0", "term_death": "0.0"}


def _player(dead: set[str] = frozenset(), saturated: set[str] = frozenset(), log: list | None = None,
            fills: Mapping[str, float] | None = None, keys: list | None = None) -> m.Player:
    """A deterministic fake bar: by world id (index suffix), dead on replicate 1 of the second episode."""

    def play(jobs: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
        if log is not None:
            log.append([j["world"] for j in jobs])
        if keys is not None:
            keys.extend((j["world"], j["episode"], j["replicate"]) for j in jobs)
        out = []
        for j in jobs:
            w = str(j["world"])
            is_dead = w in dead and j["replicate"] == 1
            fill = (fills or {}).get(w, 0.97 if w in saturated else 0.8)
            out.append(_row(j, dead=is_dead, fill=fill))
        return out

    return play


def _pools(reserved: Mapping[str, set[int]] = NO_RESERVED) -> dict[int, list[m.Draw]]:
    return m.build_pools(dry_run=True, pools=POOLS, reserved=reserved)


def _playable(pools: Mapping[int, Sequence[m.Draw]], size: int) -> list[str]:
    return [d.world for d in pools[size] if d.screened is None]


def test_reserved_seed_draw_is_skipped_and_recorded() -> None:
    base = _pools()
    first = base[12][0]
    hit = _pools({"atlas": {int(first.point.seed)}, "stage": {int(base[12][1].episodes[1])}})
    a, b = hit[12][0], hit[12][1]
    assert a.screened == m.SKIPPED_RESERVED and a.rho is None
    # a screening episode's seed is reserved too
    c = _pools({"screen": {int(base[12][2].screen_episodes[0])}})[12][2]
    assert c.screened == m.SKIPPED_RESERVED and c.detail["hits"] == [
        {"seed": int(base[12][2].screen_episodes[0]), "kind": "screen_episode", "source": "screen"}]
    assert a.detail["hits"] == [{"seed": int(first.point.seed), "kind": "world", "source": "atlas"}]
    assert b.screened == m.SKIPPED_RESERVED and b.detail["hits"][0]["kind"] == "episode"
    assert b.detail["hits"][0]["source"] == "stage"
    # the next draws take their place: the selection walks on to the first playable ones
    targets, floors = {12: 2, 42: 1}, {12: 1, 42: 1}
    sels, _ = m.screen(hit, _player(), horizons=H, targets=targets, floors=floors)
    assert [d.world for d in sels[12].kept] == _playable(hit, 12)[:2]
    assert first.world not in [d.world for d in sels[12].kept]
    doc = m.selection_doc(sels, hit, [], m.selection_inputs(dry_run=True, pools=POOLS, horizons=H, targets=targets,
                                                            floors=floors, reserved=NO_RESERVED, shock_window=None))
    rec = {w["world"]: w for w in doc["sizes"]["12"]["worlds"]}
    assert rec[a.world]["status"] == m.SKIPPED_RESERVED and rec[a.world]["hits"][0]["seed"] == first.point.seed


def test_rho_filter_offline_and_stage_salt() -> None:
    from tokenomics.eval.world_space import episode_seeds

    pools = _pools()
    for d in pools[12] + pools[42]:
        assert (d.screened == m.DROPPED_RHO) == (not d.rho > m.RHO_LOADED)
        assert len(d.episodes) == len(d.screen_episodes) == m.EPISODES_PER_WORLD
        assert set(d.episodes).isdisjoint(d.screen_episodes)  # the two stages share no seed
        assert list(d.screen_episodes) == list(episode_seeds(d.world, 2, m.screen_stage_name(True)))
        assert list(d.episodes) == list(episode_seeds(d.world, 2, m.stage_name(True)))
    real = m.build_pools(dry_run=False, pools={12: 2}, reserved=NO_RESERVED)
    assert set(real[12][0].episodes).isdisjoint(pools[12][0].episodes)  # dry runs never play the registered stage
    assert set(real[12][0].screen_episodes).isdisjoint(pools[12][0].screen_episodes)
    assert list(real[12][0].screen_episodes) == list(episode_seeds(real[12][0].world, 2, m.SCREEN_STAGE))
    # the screen's jobs are on the screening episodes only, never a reading episode
    d = next(x for x in pools[12] if x.screened is None)
    assert {j["episode"] for j in m.bar_jobs(d, 6)} == set(d.screen_episodes)
    assert pools[12][0].world.startswith(f"ws-{m.ATLAS_NAME}-12-")


def test_same_inputs_same_selection(tmp_path: Path) -> None:
    kw = dict(dry_run=True, pools=POOLS, horizons=H, targets={12: 3, 42: 2}, floors={12: 2, 42: 1},
              reserved=NO_RESERVED)
    ws = _playable(_pools(), 12)
    play = _player(dead={ws[0]}, saturated={ws[2]})
    d1, h1, _ = m.run_screen(tmp_path / "a", play, **kw)
    d2, h2, _ = m.run_screen(tmp_path / "b", play, **kw)
    assert h1 == h2 and d1 == d2
    assert h1 == hashlib.sha256((tmp_path / "a" / m.SELECTION_FILE).read_bytes()).hexdigest()
    assert m.load_selection(tmp_path / "a" / m.SELECTION_FILE, h1)["content_hash"] == d1["content_hash"]
    st = {w["world"]: w["status"] for w in d1["sizes"]["12"]["worlds"]}
    assert st[ws[0]] == m.DROPPED_BAR_DEAD and st[ws[2]] == m.DROPPED_SATURATED
    assert d1["sizes"]["12"]["kept"] == [ws[1], ws[3], ws[4]]
    assert [e["id"] for e in m.kept_entries(d1, 12)] == [ws[1], ws[3], ws[4]]
    # a tampered file is refused
    p = tmp_path / "a" / m.SELECTION_FILE
    doc = json.loads(p.read_text())
    doc["sizes"]["12"]["kept"] = ws[:3]
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        m.load_selection(p)


def test_waves_equal_playing_the_whole_pool() -> None:
    pools = _pools()
    ws = _playable(pools, 12)
    targets, floors = {12: 3, 42: 2}, {12: 1, 42: 1}
    log: list = []
    play = _player(dead={ws[1]}, saturated={ws[3]}, log=log)
    sels, rows = m.screen(pools, play, horizons=H, targets=targets, floors=floors)
    assert len(log) >= 2  # dropped worlds were replaced in a later wave
    whole = play([j for s in pools for d in pools[s] if d.screened is None for j in m.bar_jobs(d, H[s])])
    full = {s: m.select(pools[s], whole, target=targets[s], floor=floors[s], horizon=H[s]) for s in pools}
    assert {s: [d.world for d in sels[s].kept] for s in pools} == {s: [d.world for d in full[s].kept] for s in pools}
    # extra draws for idle workers never change the selection, and no job is played twice
    keys: list = []
    padded, _ = m.screen(pools, _player(dead={ws[1]}, saturated={ws[3]}, keys=keys), horizons=H, targets=targets,
                         floors=floors, wave_min=6)
    assert len(keys) == len(set(keys)) > 0
    assert {s: [d.world for d in padded[s].kept] for s in pools} == {s: [d.world for d in sels[s].kept]
                                                                    for s in pools}
    # a resume from the recorded rows plays nothing
    log.clear()
    again, _ = m.screen(pools, play, rows=rows, horizons=H, targets=targets, floors=floors)
    assert log == [] and [d.world for d in again[12].kept] == [d.world for d in sels[12].kept]


def test_selection_depends_on_bar_rows_only() -> None:
    pools = _pools()
    targets, floors = {12: 3, 42: 2}, {12: 1, 42: 1}
    sels, rows = m.screen(pools, _player(), horizons=H, targets=targets, floors=floors)
    inp = m.selection_inputs(dry_run=True, pools=POOLS, horizons=H, targets=targets, floors=floors,
                             reserved=NO_RESERVED, shock_window=None)
    doc = m.selection_doc(sels, pools, rows, inp)
    # candidate rows (any other arm) that die on every kept world change nothing
    other = [{**r, "arm": "f40_v15", "subject": "f40_v15", "dead": "true", "fulfilled_units": "0"} for r in rows]
    resel = {s: m.select(pools[s], rows + other, target=targets[s], floor=floors[s], horizon=H[s]) for s in pools}
    assert m.selection_doc(resel, pools, rows + other, inp) == doc
    # a bar row does change it
    k0 = sels[12].kept[0].world
    bar_dead = [{**r, "dead": "true"} if r["world"] == k0 else r for r in rows]
    changed = {s: m.select(pools[s], bar_dead, target=targets[s], floor=floors[s], horizon=H[s]) for s in pools}
    assert k0 not in [d.world for d in changed[12].kept]


def test_fewer_eligible_than_floor_exits_3(tmp_path: Path) -> None:
    ws12 = set(_playable(_pools(), 12))
    doc, _, _ = m.run_screen(tmp_path, _player(dead=ws12), dry_run=True, pools=POOLS, horizons=H,
                             targets={12: 3, 42: 2}, floors={12: 2, 42: 1}, reserved=NO_RESERVED)
    assert doc["sizes"]["12"]["status"] == m.NO_ELIGIBLE and doc["exit_status"] == m.NO_ELIGIBLE_EXIT == 3
    assert doc["sizes"]["42"]["status"] == m.COMPLETE
    assert all(w["status"] != m.KEPT for w in doc["sizes"]["12"]["worlds"])
    # between the floor and the target: the read runs on the kept worlds
    some = set(sorted(ws12)[:-2])
    doc2, _, _ = m.run_screen(tmp_path / "b", _player(dead=some), dry_run=True, pools=POOLS, horizons=H,
                              targets={12: 3, 42: 2}, floors={12: 2, 42: 1}, reserved=NO_RESERVED)
    assert doc2["sizes"]["12"]["status"] == m.SHORT_OF_TARGET and doc2["exit_status"] == 0


def test_failed_bar_job_invalidates() -> None:
    pools = _pools()

    def play(jobs: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
        return [{"scope": "job", "check": "exception", "world": str(j["world"]), "episode": str(j["episode"]),
                 "subject": m.BAR, "replicate": str(j["replicate"])} for j in jobs]

    sels, _ = m.screen(pools, play, horizons=H, targets={12: 2, 42: 1}, floors={12: 1, 42: 1})
    assert m.exit_status(sels) == m.INVALID_EXIT


def test_bar_plays_exp0131_path() -> None:
    """One real bar episode pair (horizon 6): EXP-0131's base path, keyed per replicate, equal demand digests."""
    pools = m.build_pools(dry_run=True, pools={12: 3}, reserved=NO_RESERVED)
    d = next(x for x in pools[12] if x.screened is None)
    jobs = [j for j in m.bar_jobs(d, 6) if j["episode"] == d.screen_episodes[0]]
    rows = m.serial_player(jobs)
    assert [r["arm"] for r in rows] == [m.BAR, m.BAR] and not any(m.is_failure(r) for r in rows)
    assert rows[0]["demand_digest"] == rows[1]["demand_digest"]
    assert all(r["subject"] == "monitor_base@h6" for r in rows)


def test_reserved_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    """order_es_worlds' sources (minus this set's own, task 1.4's), the M4 draws, every earlier stage's episodes."""
    from tokenomics.eval.world_space import episode_seeds, world_id, world_seed
    from tokenomics.train import order_es_worlds as oew
    from tokenomics.train.m6_credit_horizon import CONTRAST_STAGE, EARLIER_DEPTH
    from tokenomics.train.m6_final_read import FINAL_STAGE

    stages = m.earlier_stages()
    assert CONTRAST_STAGE in stages and FINAL_STAGE in stages and oew.TRAIN_STAGE in stages
    assert m.STAGE not in stages and m.stage_name(True) not in stages
    assert world_id(oew.FRESH_ATLAS, 12, oew.FRESH_POOL - 1) in m.earlier_worlds()
    w = world_id(oew.FRESH_ATLAS, 12, 7)
    monkeypatch.setattr(m, "earlier_worlds", lambda: [w])
    monkeypatch.setattr(oew, "reserved_seeds", lambda: {"atlas_world": {1}, m.RESERVED_SOURCE: {2}})
    m.reserved_seeds.cache_clear()
    try:
        r = m.reserved_seeds()
    finally:
        m.reserved_seeds.cache_clear()
    assert r["order_es:atlas_world"] == {1} and not any(m.RESERVED_SOURCE in k for k in r)
    assert world_seed(oew.FRESH_ATLAS, 42, 4095) in r["m4_train_world"]
    assert set(episode_seeds(w, EARLIER_DEPTH, CONTRAST_STAGE)) <= r["stage_episode"]


def test_wave_without_rows_invalidates() -> None:
    """A wave whose jobs return no row at all (a lost worker) is invalid, never replayed."""
    calls = []

    def play(jobs: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
        calls.append(len(jobs))
        if len(calls) > 2:
            raise AssertionError("the same wave was replayed")
        return []

    sels, _ = m.screen(_pools(), play, horizons=H, targets={12: 2, 42: 1}, floors={12: 1, 42: 1})
    assert m.exit_status(sels) == m.INVALID_EXIT and len(calls) == 1


def test_saturation_boundary() -> None:
    """D3: the bar's fill must be below 0.95; exactly 0.95 (95 of 100 units) is saturated."""
    pools = _pools()
    ws = _playable(pools, 12)
    sels, _ = m.screen(pools, _player(fills={ws[0]: 0.95, ws[1]: 0.9499}), horizons=H, targets={12: 3, 42: 1},
                       floors={12: 1, 42: 1})
    assert sels[12].statuses[ws[0]] == m.DROPPED_SATURATED and sels[12].statuses[ws[1]] == m.KEPT


def test_failed_lookahead_job_invalidates(tmp_path: Path) -> None:
    """A failed bar job invalidates the screen even on a world the selection never counts (a lookahead draw)."""
    ws = _playable(_pools(), 12)
    good = _player()

    def play(jobs: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
        return [{"scope": "job", "check": "exception", "error_type": "RuntimeError", "world": str(j["world"]),
                 "episode": str(j["episode"]), "subject": m.BAR, "replicate": str(j["replicate"])}
                if j["world"] in ws[3:] else good([j])[0] for j in jobs]

    doc, _, _ = m.run_screen(tmp_path, play, dry_run=True, pools=POOLS, horizons=H, targets={12: 2, 42: 1},
                             floors={12: 1, 42: 1}, reserved=NO_RESERVED, wave_min=8)
    assert doc["exit_status"] == m.INVALID_EXIT and doc["sizes"]["12"]["status"] == m.INVALID
    assert doc["failed_jobs"] and {f["world"] for f in doc["failed_jobs"]} <= set(ws[3:])
    assert "failed" in doc["sizes"]["12"]["reason"]


def test_rows_of_another_horizon_or_duplicates_invalidate() -> None:
    pools = _pools()
    targets, floors = {12: 2, 42: 1}, {12: 1, 42: 1}
    sels, rows = m.screen(pools, _player(), horizons=H, targets=targets, floors=floors)
    assert m.exit_status(sels) == 0
    other_h = [{**r, "horizon": "100", "subject": m.bar_subject(100)} for r in rows]
    assert m.bar_rows_sha256(other_h) != m.bar_rows_sha256(rows)
    for bad in (other_h, [{**r, "subject": m.bar_subject(100)} for r in rows], rows + rows[:1]):
        sel = m.select(pools[12], bad, target=2, floor=1, horizon=H[12])
        assert sel.status == m.INVALID and ("horizon" in sel.reason or "duplicate" in sel.reason)
    assert rows[0]["world"] in {d.world for d in pools[12]}
    stray = str(max(int(e) for d in pools[12] for e in d.episodes) + 1)
    w0 = next(d for d in pools[12] if d.world == rows[0]["world"])
    reading_ep = str(w0.episodes[0])  # a bar row of a reading episode handed to the screen
    for bad in (rows + [{**rows[0], "replicate": "2"}], rows + [{**rows[0], "episode": stray}],
                rows + [{**rows[0], "episode": reading_ep}]):
        sel = m.select(pools[12], bad, target=2, floor=1, horizon=H[12])
        assert sel.status == m.INVALID and "not a screening job" in sel.reason
    foreign = rows + [{**rows[0], "world": "ws-elsewhere-12-0000"}]
    resumed, _ = m.screen(pools, _player(), rows=foreign, horizons=H, targets=targets, floors=floors)
    assert m.exit_status(resumed) == m.INVALID_EXIT


def test_resume_with_gap_never_replays_a_played_world() -> None:
    """Rows that hold a later world but not the ones before it (a resume from per-job saves): with lookahead the
    played world waits for the queue and is counted in order, never queued again."""
    pools = _pools()
    ws = _playable(pools, 12)
    play = _player(dead={ws[1]})
    rows = play([j for d in pools[12] if d.world in (ws[0], ws[5]) for j in m.bar_jobs(d, H[12])])
    keys: list = []
    sels, all_rows = m.screen(pools, _player(dead={ws[1]}, keys=keys), rows=rows, horizons=H,
                              targets={12: 5, 42: 1}, floors={12: 1, 42: 1}, wave_min=6)
    assert m.exit_status(sels) == 0
    assert not any(k[0] in (ws[0], ws[5]) for k in keys) and len(keys) == len(set(keys))
    assert [d.world for d in sels[12].kept] == [ws[0], ws[2], ws[3], ws[4], ws[5]]


# --- task 1.2: arms, jobs, segments, blind resume, timing, size, refusals ---

TARGETS = {12: 2, 42: 1}
FLOORS = {12: 1, 42: 1}
TURN = "/srv/research/tokenomics/experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt"
START = "/srv/research/tokenomics/experiments/EXP-0110-m6-stage0/artifacts/start_models.pt"


class Crash(BaseException):
    """A pod dying mid-run: escapes the job's failure handling."""


def _reading(job: Mapping[str, Any]) -> bool:
    return str(job.get("stage", "")).startswith(m.STAGE)


def _fake(*, crash_after: int | None = None, calls: list | None = None, digest: Mapping[tuple, str] | None = None,
          fail: set | None = None, dead: set | None = None, read_dead: set | None = None,
          read_fill: float = 0.8) -> m.JobFn:
    """A deterministic fake episode for every arm (bar rows as `_row`); `digest` overrides a (world, arm)'s demand
    digest, `fail` makes a (world, arm) job a failure row; `dead` kills the bar on replicate 1 of its **screening**
    episodes, `read_dead` on replicate 1 of its **reading** episodes; `read_fill` = the bar's reading fill."""
    n = [0]

    def fake(job: Mapping[str, Any]) -> dict[str, str]:
        n[0] += 1
        if crash_after is not None and n[0] > crash_after:
            raise Crash()
        if calls is not None:
            calls.append(m.job_key(job))
        if fail and (job["world"], job["arm"]) in fail:
            from tokenomics.eval.contract import ContractViolation, job_failure

            return job_failure(job, ContractViolation("action_space", "NaN")).to_dict()
        if job["arm"] == m.BAR:
            killed = (read_dead if _reading(job) else dead) or set()
            row = _row(job, fill=read_fill if _reading(job) else 0.8,
                       dead=job["world"] in killed and job["replicate"] == 1)
        else:
            row = {**_row(job, fill=0.9), "arm": job["arm"], "subject": f"{job['arm']}@h{job['horizon']}"}
        if digest and (job["world"], job["arm"]) in digest:
            row["demand_digest"] = digest[(job["world"], job["arm"])]
        row["seconds"] = "0.1"
        return row

    fake.__name__ = "fake"
    return fake


def _run(out: Path, job_fn: m.JobFn, **kw: Any) -> int:
    args = dict(turn_models=TURN, start_models=START, ledger=out / "no_ledger.json", dry_run=True, pools=POOLS,
                targets=TARGETS, floors=FLOORS, horizons=H, reserved=NO_RESERVED, job_fn=job_fn, segment_rows=2,
                log=lambda s: None)
    args.update(kw)
    return m.run(out, **args)


def test_registered_checkpoints_match_exp0131() -> None:
    from tokenomics.train import m6_final_read as fr

    assert m.TURN_MODELS_SHA256 == fr.TURN_MODELS_SHA256 and m.START_MODELS_SHA256 == fr.REPLENISH_MODELS_SHA256
    assert m.arm_models(m.IMIT, "T", "S") == {"turn_models": "S", "replenish_models": "S", "models": "S"}
    assert m.arm_models(m.F40_DEF, "T", "S")["turn_models"] == "T"


def test_read_jobs_need_the_selection_hash(tmp_path: Path) -> None:
    plan = m.Plan({12: [m.DECIDING, m.IMIT], 42: [m.DECIDING]}, {12: 1, 42: 1})
    sel = tmp_path / m.SELECTION_FILE
    with pytest.raises(ValueError, match="no recorded selection"):
        m.read_jobs(sel, "", plan, H, TURN, START)
    with pytest.raises(FileNotFoundError):
        m.read_jobs(sel, "0" * 64, plan, H, TURN, START)  # no selection file yet
    doc, sha, _ = m.run_screen(tmp_path, _player(), dry_run=True, pools=POOLS, horizons=H, targets=TARGETS,
                               floors=FLOORS, reserved=NO_RESERVED)
    with pytest.raises(ValueError, match="SHA-256"):
        m.read_jobs(sel, "0" * 64, plan, H, TURN, START)
    jobs = m.read_jobs(sel, sha, plan, H, TURN, START)
    kept12 = doc["sizes"]["12"]["kept"]
    assert {j["world"] for j in jobs} == {kept12[0], doc["sizes"]["42"]["kept"][0]}  # the first n kept only
    assert [j["size"] for j in jobs] == sorted((j["size"] for j in jobs), reverse=True)  # longest first
    assert len(jobs) == 2 * 2 * 3 + 2 * 2 * 2  # the bar is an arm of the reading at both sizes
    keys = {a: {(j["world"], j["episode"], j["replicate"]) for j in jobs if j["arm"] == a} for a in m.ARMS}
    assert keys[m.IMIT] == {k for k in keys[m.DECIDING] if k[0] == kept12[0]} and keys[m.BAR] == keys[m.DECIDING]
    # every reading job is on a reading episode of the selection, never a screening one, and carries the stage
    ws = {w["world"]: w for sd in doc["sizes"].values() for w in sd["worlds"]}
    for j in jobs:
        assert j["episode"] in ws[j["world"]]["episodes"] and j["episode"] not in ws[j["world"]]["screen_episodes"]
        assert j["stage"] == m.stage_name(True)
    bar = next(j for j in jobs if j["arm"] == m.BAR)
    assert bar["kind"] == "monitor_base" and bar["models"] == ""
    # a screen that stops (below the floor) yields no candidate job
    doc3, sha3, _ = m.run_screen(tmp_path / "x", _player(dead=set(_playable(_pools(), 12))), dry_run=True,
                                 pools=POOLS, horizons=H, targets=TARGETS, floors=FLOORS, reserved=NO_RESERVED)
    assert doc3["exit_status"] == m.NO_ELIGIBLE_EXIT
    with pytest.raises(ValueError, match="exit 3"):
        m.read_jobs(tmp_path / "x" / m.SELECTION_FILE, sha3, plan, H, TURN, START)


def _screen_eps(d: Path) -> dict[str, set[str]]:
    sel = json.loads((d / m.SELECTION_FILE).read_text())
    return {w["world"]: {str(e) for e in w["screen_episodes"]} for sd in sel["sizes"].values() for w in sd["worlds"]}


def test_run_lock_precedes_reading_rows(tmp_path: Path) -> None:
    calls: list = []
    assert _run(tmp_path, _fake(calls=calls)) == 0
    lock = json.loads((tmp_path / m.LOCK_FILE).read_text())
    sel = (tmp_path / m.SELECTION_FILE).read_bytes()
    assert lock["selection_sha256"] == hashlib.sha256(sel).hexdigest()
    scr = _screen_eps(tmp_path)
    is_screen = [str(k[1]) in scr.get(str(k[0]), ()) for k in calls]
    first_read = is_screen.index(False)
    assert all(is_screen[:first_read]) and not any(is_screen[first_read:])  # no screening job after the first reading one
    assert all(k[3] == m.BAR for k, sc in zip(calls, is_screen) if sc)  # the screen is the bar's alone
    assert {k[3] for k in calls[first_read:]} == set(m.ARMS)  # the bar is an arm of the reading wave
    rows = [json.loads(x) for x in (tmp_path / m.ROWS_FILE).read_text().splitlines()]
    assert {r["arm"] for r in rows} == set(m.ARMS)
    assert len(rows) == (2 + 1) * 2 * 2 * 4  # read worlds × episodes × replicates × arms
    reading = json.loads((tmp_path / m.READING_FILE).read_text())
    assert reading["invalid"] == [] and reading["not_a_reading"] is True
    # reading segments without the lock: invalid
    (tmp_path / m.LOCK_FILE).unlink()
    assert _run(tmp_path, _fake()) == m.INVALID_EXIT
    assert json.loads((tmp_path / m.READING_FILE).read_text())["invalid"] == [
        "reading rows exist without a selection lock"]


def test_digest_difference_invalidates(tmp_path: Path) -> None:
    w = _playable(_pools(), 12)[0]
    assert _run(tmp_path, _fake(digest={(w, m.F40_DEF): "other"})) == m.INVALID_EXIT
    reading = json.loads((tmp_path / m.READING_FILE).read_text())
    assert reading["reading"] == m.INVALID and "digests differ" in reading["invalid"][0]


def test_failed_job_invalidates(tmp_path: Path) -> None:
    w = _playable(_pools(), 12)[1]
    assert _run(tmp_path, _fake(fail={(w, m.DECIDING)})) == m.INVALID_EXIT
    reading = json.loads((tmp_path / m.READING_FILE).read_text())
    assert any("failed jobs" in p for p in reading["invalid"])


def test_rows_problems_missing_foreign_horizon() -> None:
    job = {"world": "w", "episode": 1, "replicate": 0, "arm": m.DECIDING, "horizon": 6}
    row = {**_row(job), "arm": m.DECIDING}
    exp = {m.job_key(job): 6}
    assert m.rows_problems([row], exp) == []
    assert any("no row" in p for p in m.rows_problems([], exp))
    assert any("not jobs" in p for p in m.rows_problems([row, {**row, "world": "v"}], exp))
    assert any("duplicate" in p for p in m.rows_problems([row, row], exp))
    assert any("horizon" in p for p in m.rows_problems([{**row, "horizon": "7"}], exp))


def _rows(d: Path, drop: tuple[str, ...] = (m.FINISHED_AT,)) -> list[dict[str, Any]]:
    return [{k: v for k, v in json.loads(x).items() if k not in drop} for x in (d / m.ROWS_FILE).read_text().splitlines()]


def _cmp_dirs(a: Path, b: Path) -> None:
    assert _rows(a) == _rows(b)  # identical but for the learned rows' wall-clock stamps
    for name in (m.SELECTION_FILE, m.LOCK_FILE):
        if name == m.LOCK_FILE:
            assert json.loads((a / name).read_text())["selection_sha256"] == \
                json.loads((b / name).read_text())["selection_sha256"]
        else:
            assert (a / name).read_bytes() == (b / name).read_bytes(), name


@pytest.mark.parametrize("crash_after", [3, 14, 40])  # first wave; second wave; inside the learned arms
def test_resumed_run_completes_to_identical_rows(tmp_path: Path, crash_after: int) -> None:
    dead = {_playable(_pools(), 12)[0]}  # one dropped world: the screen takes a second wave (12 + 4 bar jobs)
    assert _run(tmp_path / "a", _fake(dead=dead)) == 0
    with pytest.raises(Crash):
        _run(tmp_path / "b", _fake(crash_after=crash_after, dead=dead))
    saved = {m.job_key(r) for kind in (m.SCREEN_SEGMENT, m.READ_SEGMENT) for r in m.load_segments(tmp_path / "b", kind)}
    calls: list = []
    assert _run(tmp_path / "b", _fake(calls=calls, dead=dead)) == 0
    _cmp_dirs(tmp_path / "a", tmp_path / "b")
    assert bool(saved) == (crash_after > 12) and not saved & set(calls)  # nothing saved is played again
    if crash_after > 16:
        assert m.load_segments(tmp_path / "b", m.READ_SEGMENT)  # reading segments were saved before the crash
    again: list = []
    before = (tmp_path / "b" / m.ROWS_FILE).read_bytes()
    assert _run(tmp_path / "b", _fake(calls=again, dead=dead)) == 0 and again == []  # complete: plays nothing
    assert (tmp_path / "b" / m.ROWS_FILE).read_bytes() == before  # a resume reuses the saved rows byte for byte


def test_resume_refuses_other_pins(tmp_path: Path) -> None:
    with pytest.raises(Crash):
        _run(tmp_path, _fake(crash_after=30))
    with pytest.raises(ValueError, match="reserved_sha256"):
        _run(tmp_path, _fake(), reserved={"other": {123}})  # another reserved-seed digest
    with pytest.raises(ValueError, match="source_commit"):
        _run(tmp_path, _fake(), source_commit="b" * 40)
    with pytest.raises(ValueError, match="plan"):
        _run(tmp_path, _fake(), arms=[m.DECIDING])
    with pytest.raises(ValueError, match="job_fingerprint"):
        other = _fake()
        other.__name__ = "other"
        _run(tmp_path, other)
    # learned rows that are not jobs of this read
    seg = tmp_path / m.SEGMENTS / f"{m.READ_SEGMENT}_0099.jsonl"
    seg.write_text(json.dumps({**_row({"world": "ws-x", "episode": 1, "replicate": 0, "horizon": 6}),
                               "arm": m.DECIDING}) + "\n")
    with pytest.raises(ValueError, match="not jobs of this read"):
        _run(tmp_path, _fake())


def test_partial_bar_wave_on_resume_is_invalid(tmp_path: Path) -> None:
    with pytest.raises(Crash):
        _run(tmp_path, _fake(crash_after=30))
    seg = sorted((tmp_path / m.SEGMENTS).glob(f"{m.SCREEN_SEGMENT}_*.jsonl"))[0]
    lines = seg.read_text().splitlines()
    seg.write_text("\n".join(lines[:-1]) + "\n")  # a world with only some of its bar rows
    assert _run(tmp_path, _fake()) == m.INVALID_EXIT
    assert json.loads((tmp_path / m.READING_FILE).read_text())["reading"] == m.INVALID


def _real_refusal_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str) -> dict[str, Any]:
    from tokenomics.eval.provenance import sha256_file

    t, s = tmp_path / "t.pt", tmp_path / "s.pt"
    t.write_bytes(b"t")
    s.write_bytes(b"s")
    monkeypatch.setattr(m, "TURN_MODELS_SHA256", sha256_file(str(t)))
    monkeypatch.setattr(m, "START_MODELS_SHA256", sha256_file(str(s)))
    pre = tmp_path / "prereg.json"  # a v27 the code rebuilds on NO_RESERVED (the refusals below are the others')
    monkeypatch.setattr(m, "PREREG_V27_PATH", pre)
    monkeypatch.setattr(m, "PREREG_V27_SHA256", m.freeze(str(t), str(s), pre, reserved=NO_RESERVED))
    ledger = tmp_path / "ledger.json"
    entry = {"key": m.LEDGER_KEY, "status": status, "prereg": m.PREREG_V27_SHA256,
             "turn_models_sha256": m.TURN_MODELS_SHA256, "replenish_models_sha256": m.START_MODELS_SHA256}
    ledger.write_text(json.dumps({"entries": [entry]}))
    sizes = tmp_path / "sizes.json"
    sizes.write_text(json.dumps({"format": m.SIZES_FORMAT, "dry_run": False, "run": True,
                                 "prereg": m.PREREG_V27_SHA256, "plan": m.default_plan().to_dict()}))
    return {"turn_models": str(t), "start_models": str(s), "ledger": ledger, "sizes_path": sizes,
            "source_commit": "a" * 40}


def test_closed_ledger_entry_refuses_a_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kw = _real_refusal_setup(tmp_path, monkeypatch, "done")
    assert m.ledger_problems(kw["ledger"])
    with pytest.raises(ValueError, match="ledger"):
        m.run(tmp_path / "out", **kw, reserved=NO_RESERVED, job_fn=_fake(), log=lambda s: None)
    assert not (tmp_path / "out" / m.RUN_FILE).exists()  # refused before anything is written
    kw = _real_refusal_setup(tmp_path, monkeypatch, "pending")
    assert m.ledger_problems(kw["ledger"]) == []
    led = json.loads(kw["ledger"].read_text())
    led["entries"].append({**led["entries"][0], "status": "done"})  # a closed entry beside the pending one
    kw["ledger"].write_text(json.dumps(led))
    assert m.ledger_problems(kw["ledger"])


def test_real_run_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kw = _real_refusal_setup(tmp_path, monkeypatch, "pending")

    def refused(match: str, **over: Any) -> None:
        with pytest.raises(ValueError, match=match):
            m.run(tmp_path / "out", **{**kw, **over}, reserved=NO_RESERVED, job_fn=_fake(), log=lambda s: None)

    refused("40-hex", source_commit="abc")
    refused("--turn-models SHA-256", turn_models=kw["start_models"])
    refused("filter", pools=POOLS)
    refused("--sizes", sizes_path=None)
    monkeypatch.setattr(m, "PREREG_V27_SHA256", "0" * 64)
    refused("pinned SHA-256")
    monkeypatch.setattr(m, "PREREG_V27_SHA256", None)
    refused("no pinned")
    # a collision with a reserved seed names the seed (the screen's skip keeps it from happening by construction)
    e = {"id": "w", "world_seed": 5, "episode_seeds": [6, 7]}
    assert m.collision_problems([e], {"src": {7}}) == ["w: episode seed 7 is reserved (src)"]


LOADED = {12: 137, 42: 63}  # 1.1's offline load-filter counts


def _timing(seconds: Mapping[int, Mapping[str, float]], **kw: Any) -> dict[str, Any]:
    return {"format": m.TIMING_FORMAT, "dry_run": False, "invalid": [], "prereg": m.PREREG_V27_SHA256,
            "seconds": {str(s): dict(a) for s, a in seconds.items()},
            "screen_seconds": {str(s): a[m.BAR] for s, a in seconds.items()},
            "load_filter": {str(s): {"pass_rho": n} for s, n in LOADED.items()}, **kw}


SEC = {12: {m.BAR: 1.0, m.DECIDING: 8.0, m.F40_DEF: 8.0, m.IMIT: 8.0},
       42: {m.BAR: 15.0, m.DECIDING: 47.0, m.F40_DEF: 47.0, m.IMIT: 47.0}}


def test_size_rule_default_fits_sizing_md() -> None:
    d = m.size_rule(_timing(SEC), 0.0)
    assert d["run"] and d["cuts"] == [] and d["plan"] == m.default_plan().to_dict()
    # the screen at its upper bound (every loaded draw), sizing.md's 80 / 40 reported beside it
    assert d["screen_draws_upper_bound"] == {"12": 137, "42": 63}
    # sizing.md's table (R1): the bar on the reading episodes, 48 x 4 x 1 + 24 x 4 x 15 = 1,632 CPU-s
    assert d["estimate"]["cpu_seconds"]["bar_read"] == {"12": 192.0, "42": 1440.0}
    assert d["estimate"]["episodes"]["bar_read"] == {"12": 192, "42": 96}
    assert d["estimate"]["cpu_seconds_total"] == pytest.approx(137 * 4 * 1 + 63 * 4 * 15 + 1632 + 4608 + 13536)
    assert d["estimate_sizing_md_screen"]["cpu_seconds_total"] == pytest.approx(320 + 2400 + 1632 + 4608 + 13536)
    assert d["estimate_sizing_md_screen"]["cpu_seconds_total"] == pytest.approx(22_500, abs=10)  # sizing.md's total
    assert d["estimate"]["wall_seconds"]["read"] == pytest.approx((1632 + 4608 + 13536) / 16)
    with pytest.raises(ValueError, match="load-filter"):
        m.size_rule({**_timing(SEC), "load_filter": {}}, 0.0)
    with pytest.raises(ValueError, match="screen_seconds"):
        m.size_rule({**_timing(SEC), "screen_seconds": {}}, 0.0)
    # the screen is priced at the screening-episode timing, the reading bar at the reading-episode timing
    t2 = _timing(SEC)
    t2["screen_seconds"] = {"12": 2.0, "42": 30.0}
    e2 = m.size_rule(t2, 0.0)["estimate"]["cpu_seconds"]
    assert e2["screen"] == {"12": 137 * 4 * 2.0, "42": 63 * 4 * 30.0} and e2["bar_read"] == {"12": 192.0, "42": 1440.0}
    assert d["stop_vcpu_h"] == pytest.approx(1.5 * d["estimate"]["billed_vcpu_h"])


def test_size_rule_cuts_in_registered_order_and_refuses_below_floors() -> None:
    t = _timing(SEC)
    est = m.estimate

    def cfg_after(cuts: list[str], w42: int = 24) -> m.SizeConfig:
        c = m.SizeConfig(worlds={12: 48, 42: w42}, screen_draws=dict(LOADED))
        for name in cuts:
            m._cut(c, name)
        return c

    seen = []
    for cuts in (["imit@42"], ["imit@42", "f40_def@42"]):
        # a budget that fits exactly after these cuts
        bill = est(t, cfg_after(cuts))["billed_vcpu_h"]
        d = m.size_rule(t, 15.0 - 1.5 * bill - 1e-9)
        assert d["run"] and d["cuts"] == cuts
        seen.append(d["plan"])
    assert seen[1]["arms"]["42"] == [m.DECIDING] and seen[1]["arms"]["12"] == list(m.LEARNED_ARMS)
    # then the worlds at 42, one at a time
    bill = est(t, cfg_after(["imit@42", "f40_def@42"], 20))["billed_vcpu_h"]
    d = m.size_rule(t, 15.0 - 1.5 * bill - 1e-9)
    assert d["run"] and d["cuts"] == ["imit@42", "f40_def@42", "worlds@42:24->20"] and d["plan"]["worlds"]["42"] == 20
    # then imit at 12, the worlds at 42 held at the floor
    bill = est(t, cfg_after(["imit@42", "f40_def@42", "imit@12"], 16))["billed_vcpu_h"]
    d = m.size_rule(t, 15.0 - 1.5 * bill - 1e-9)
    assert d["run"] and d["cuts"] == ["imit@42", "f40_def@42", "worlds@42:24->16", "imit@12"]
    assert d["plan"]["arms"]["12"] == [m.DECIDING, m.F40_DEF] and d["plan"]["worlds"] == {"12": 48, "42": 16}
    # nothing more to cut: the read does not run, with the shortfall and the default sizes' cost
    d = m.size_rule(t, 15.0 - 1.5 * bill + 0.01)
    assert not d["run"] and d["reason"].startswith("the estimate after every cut")
    assert d["shortfall"]["default_vcpu_h"] == pytest.approx(d["default_estimate"]["billed_vcpu_h"])
    assert d["plan"]["arms"]["42"] == [m.DECIDING] and m.BAR not in str(d["cuts"])  # never the deciding arm / bar
    # below the floors (a configuration holding fewer worlds than the floor)
    d = m.size_rule(t, 0.0, m.SizeConfig(worlds={12: 30, 42: 24}))
    assert not d["run"] and d["reason"].startswith("below the floors")
    # an invalid timing never sizes a run
    assert not m.size_rule(_timing(SEC, invalid=["x"]), 0.0)["run"]


def test_run_size_refuses_dry_timing_and_exits_3(tmp_path: Path) -> None:
    p = tmp_path / "timing.json"
    p.write_text(json.dumps(_timing(SEC, dry_run=True)))
    with pytest.raises(ValueError, match="real timing"):
        m.run_size(p, 0.0, tmp_path, log=lambda s: None)
    assert m.run_size(p, 0.0, tmp_path, dry_run=True, log=lambda s: None) == 0
    p.write_text(json.dumps(_timing(SEC)))
    assert m.run_size(p, 14.9, tmp_path, log=lambda s: None) == m.SIZE_EXIT
    sizes = json.loads((tmp_path / "sizes.json").read_text())
    assert sizes["run"] is False and sizes["dry_run"] is False
    assert _run(tmp_path / "r", _fake(), sizes_path=tmp_path / "sizes.json") == m.SIZE_EXIT  # never plays


def test_play_job_arms_and_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every arm on one real world-episode (horizon 6): equal digests, the reward's terms, `imit` without turns; an
    action outside its space or untracked reward terms -> a failure row."""
    pools = m.build_pools(dry_run=True, pools={12: 3}, reserved=NO_RESERVED)
    d = next(x for x in pools[12] if x.screened is None)
    e = d.entry()
    ent = {"id": e.id, "size": e.size, "regime": e.regime, "world_seed": e.world_seed,
           "episode_seeds": [d.episodes[0]], "generator": e.generator}
    jobs = [j for j in m.learned_jobs(ent, m.LEARNED_ARMS, 6, TURN, START) if j["replicate"] == 0]
    rows = [m.play_job(j) for j in [*jobs, m.bar_jobs(d, 6)[0]]]
    assert not any(m.is_failure(r) for r in rows), rows
    assert [r["arm"] for r in rows] == [*m.LEARNED_ARMS, m.BAR]
    assert len({(r["demand_digest"], r["shock_digest"]) for r in rows}) == 1
    for r in rows:
        assert float(r["term_units"]) == float(r["units"]) and r["flag_dead"] == r["dead"]
        assert {"term_rundown", "term_starving", "term_death", "flag_rundown", "flag_starved",
                "holding_units_per_cycle"} <= set(r)
    assert m.digest_problems(rows) == []
    # an action outside its space: the contract monitor's failure row
    from tokenomics.train import m6_onpolicy as op

    import numpy as np

    real = op.deployed_policies

    def nan_action(env: Any, agent: str) -> Any:
        return np.full(env.spec_.producing_action_dim, np.nan, dtype=np.float32)

    def bad(model: Any, om: Any) -> dict[str, Any]:
        return {**real(model, om), "producing": nan_action}

    monkeypatch.setattr(op, "deployed_policies", bad)
    r = m.play_job(jobs[0])
    assert m.is_failure(r) and r["subject"] == m.DECIDING and r["check"] != "exception", r
    monkeypatch.setattr(op, "deployed_policies", real)
    # reward terms that are not tracked
    monkeypatch.setattr(m, "_reward_terms", lambda tracker: __import__("contextlib").nullcontext())
    r = m.play_job(jobs[1])
    assert m.is_failure(r) and "reward terms" in r["message"]


def test_timing_dry_run(tmp_path: Path) -> None:
    """--mode timing at horizon 6 on tiny pools: every arm per size, the timing worlds outside the pool, the
    load-filter counts computed."""
    assert m.run_timing(tmp_path, turn_models=TURN, start_models=START, workers=1, dry_run=True,
                        horizons={12: 6, 42: 6}, pools={12: 6, 42: 4}, reserved=NO_RESERVED,
                        log=lambda s: None) == 0
    t = json.loads((tmp_path / "timing.json").read_text())
    assert t["invalid"] == [] and set(t["seconds"]) == {"12", "42"}
    assert all(set(t["seconds"][s]) == set(m.ARMS) for s in ("12", "42"))  # the reading, the bar included
    assert set(t["screen_seconds"]) == {"12", "42"}  # the bar on a screening episode
    for s in ("12", "42"):
        assert t["worlds"][s]["screen_episode"] != t["worlds"][s]["read_episode"]
        assert len(t["samples"][s][m.TIMING_SCREEN]) == len(t["samples"][s][m.BAR]) >= 1
    pools = m.build_pools(dry_run=True, pools={12: 6, 42: 4}, reserved=NO_RESERVED)
    assert t["load_filter"]["12"] == m.pool_summary(pools[12])
    pool_worlds = {d.world for ds in pools.values() for d in ds}
    for s in ("12", "42"):
        assert t["worlds"][s]["world"].startswith(f"ws-{m.TIMING_ATLAS}-{s}-")
        assert t["worlds"][s]["world"] not in pool_worlds and t["worlds"][s]["rho"] > m.RHO_LOADED
    assert int(t["worlds"]["12"]["world_seed"]) not in m.pool_seeds(pools)
    sizes = m.size_rule(t, 0.0)
    assert sizes["dry_run"] is True


def test_confirmation_seeds_cover_the_set() -> None:
    from tokenomics.eval.world_space import episode_seeds, sample_worlds

    seeds = m.confirmation_seeds()
    p = sample_worlds(m.ATLAS_NAME, 42, m.POOL[42])[-1]
    assert int(p.seed) in seeds and set(episode_seeds(p.world_id, 2, m.STAGE)) <= seeds
    assert set(episode_seeds(p.world_id, 2, m.SCREEN_STAGE)) <= seeds  # the screening stage too (R1)
    t = sample_worlds(m.TIMING_ATLAS, 12, m.TIMING_POOL)[0]
    assert int(t.seed) in seeds and set(episode_seeds(t.world_id, 2, m.TIMING_STAGE)) <= seeds
    # every pool draw (kept, dropped or skipped): world + 2 screening + 2 reading; every timing draw: world + 2
    assert len(seeds) == (192 + 96) * 5 + 2 * m.TIMING_POOL * 3


def test_dry_filters_one_size_one_episode(tmp_path: Path) -> None:
    """Task 1.5's dry shape: 12 producers only, one episode per world, the bar and f40_v15."""
    assert _run(tmp_path, _fake(), pools={12: 6}, episodes=1, arms=[m.DECIDING]) == 0
    rows = [json.loads(x) for x in (tmp_path / m.ROWS_FILE).read_text().splitlines()]
    assert len(rows) == 2 * 1 * 2 * 2 and {r["arm"] for r in rows} == {m.BAR, m.DECIDING}
    sel = json.loads((tmp_path / m.SELECTION_FILE).read_text())
    assert set(sel["sizes"]) == {"12"} and sel["inputs"]["episodes_per_world"] == 1
    assert json.loads((tmp_path / m.RUN_FILE).read_text())["plan"] == {"arms": {"12": [m.DECIDING]},
                                                                       "worlds": {"12": 48}}


def test_resume_with_another_selection_is_invalid(tmp_path: Path) -> None:
    """After the lock, a resumed screen must rebuild the locked selection: an edited bar row is invalid."""
    with pytest.raises(Crash):
        _run(tmp_path, _fake(crash_after=30))
    assert (tmp_path / m.LOCK_FILE).exists()
    seg = sorted((tmp_path / m.SEGMENTS).glob(f"{m.SCREEN_SEGMENT}_*.jsonl"))[0]
    rows = [json.loads(x) for x in seg.read_text().splitlines()]
    rows[0]["units"] = "1.0"  # same keys, another value
    seg.write_text("".join(json.dumps(r) + "\n" for r in rows))
    locked = (tmp_path / m.SELECTION_FILE).read_bytes()
    assert _run(tmp_path, _fake()) == m.INVALID_EXIT
    assert "the lock holds" in json.loads((tmp_path / m.READING_FILE).read_text())["invalid"][0]
    assert (tmp_path / m.SELECTION_FILE).read_bytes() == locked  # the locked selection is never overwritten


def test_lock_predates_every_reading_row(tmp_path: Path) -> None:
    assert _run(tmp_path, _fake()) == 0
    lock = json.loads((tmp_path / m.LOCK_FILE).read_text())
    rows = _rows(tmp_path, ())
    assert rows and all(m.FINISHED_AT in r for r in rows)  # the bar's reading rows are stamped like the others
    assert lock["locked"] <= min(float(r[m.FINISHED_AT]) for r in rows)
    screen = [json.loads(x) for x in (tmp_path / m.SCREEN_ROWS_FILE).read_text().splitlines()]
    assert screen and all(m.FINISHED_AT not in r for r in screen)  # screening rows: played before the lock
    assert m.lock_order_problems(lock, rows) == []
    assert m.lock_order_problems({"locked": 1e12}, rows)  # a lock after the rows
    bar = next(r for r in rows if r["arm"] == m.BAR)
    assert m.lock_order_problems(lock, [{k: v for k, v in bar.items() if k != m.FINISHED_AT}])  # an unstamped bar row
    first_bar = min(float(r[m.FINISHED_AT]) for r in rows if r["arm"] == m.BAR)
    assert m.lock_order_problems({"locked": first_bar + 1e-6}, [r for r in rows if r["arm"] == m.BAR])


def test_run_plays_the_sizes_plan(tmp_path: Path) -> None:
    """A sizes.json with cuts (imit@42, fewer worlds at 42) is what the run plays."""
    plan = {"arms": {"12": list(m.LEARNED_ARMS), "42": [m.DECIDING, m.F40_DEF]}, "worlds": {"12": 2, "42": 1}}
    sizes = tmp_path / "sizes.json"
    sizes.write_text(json.dumps({"format": m.SIZES_FORMAT, "dry_run": True, "run": True, "plan": plan}))
    assert _run(tmp_path / "r", _fake(), sizes_path=sizes, targets={12: 2, 42: 2}) == 0
    sel = json.loads((tmp_path / "r" / m.SELECTION_FILE).read_text())
    assert len(sel["sizes"]["42"]["kept"]) == 2  # the screen still keeps its target (never cut)
    rows = _rows(tmp_path / "r")
    r42 = [r for r in rows if r["world"] in sel["sizes"]["42"]["kept"]]
    assert {r["world"] for r in r42} == {sel["sizes"]["42"]["kept"][0]}
    assert {r["arm"] for r in r42} == {m.BAR, m.DECIDING, m.F40_DEF}
    assert {r["arm"] for r in rows if r["world"] in sel["sizes"]["12"]["kept"]} == set(m.ARMS)
    assert json.loads((tmp_path / "r" / m.RUN_FILE).read_text())["plan"] == plan


def test_collision_refuses_before_any_learned_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "collision_problems", lambda entries, reserved: ["w: world seed 5 is reserved (src)"])
    calls: list = []
    with pytest.raises(ValueError, match="world seed 5"):
        _run(tmp_path, _fake(calls=calls))
    assert not (tmp_path / m.LOCK_FILE).exists() and not m.load_segments(tmp_path, m.READ_SEGMENT)
    assert all(k[3] == m.BAR for k in calls)


def test_invalid_screen_writes_invalid_reading(tmp_path: Path) -> None:
    w = _playable(_pools(), 12)[0]
    calls: list = []
    assert _run(tmp_path, _fake(calls=calls, fail={(w, m.BAR)})) == m.INVALID_EXIT
    reading = json.loads((tmp_path / m.READING_FILE).read_text())
    assert reading["reading"] == m.INVALID and reading["invalid"] == ["the bar screen is invalid"]
    assert all(k[3] == m.BAR for k in calls) and not (tmp_path / m.LOCK_FILE).exists()


def test_run_invalid_when_lock_is_later_than_a_learned_row(tmp_path: Path) -> None:
    """`run` wires the lock-order check: a lock stamped after the first learned row makes the re-run invalid."""
    assert _run(tmp_path, _fake()) == 0
    lock_path = tmp_path / m.LOCK_FILE
    lock = json.loads(lock_path.read_text())
    first = min(float(r[m.FINISHED_AT]) for r in _rows(tmp_path, ()) if r["arm"] != m.BAR)
    lock_path.write_text(json.dumps({**lock, "locked": first + 1.0}))  # selection_sha256 unchanged
    calls: list = []
    assert _run(tmp_path, _fake(calls=calls)) == m.INVALID_EXIT and calls == []
    reading = json.loads((tmp_path / m.READING_FILE).read_text())
    assert reading["reading"] == m.INVALID and "selection lock" in reading["invalid"][0]
    assert "later than the first reading row" in reading["invalid"][0]


# --- rework R1: selection rows are never reading rows (design.md D3; spec "Selection rows are not reading rows") ---


def test_selection_rows_never_enter_a_reading(tmp_path: Path) -> None:
    """The bar's screening rows decide the selection and nothing else; its reading rows are played after the lock on
    other episodes, and what it does there never drops a world: a world whose bar dies on a screening episode is
    dropped, one whose bar dies (or saturates) on every reading episode stays, and the reading counts those deaths."""
    ws = _playable(_pools(), 12)
    clean = tmp_path / "clean"
    assert _run(clean, _fake(dead={ws[0]})) == 0
    kept = json.loads((clean / m.SELECTION_FILE).read_text())["sizes"]
    every = {w for sd in kept.values() for w in sd["kept"]}
    assert ws[0] not in every  # dead on a screening episode: dropped
    out = tmp_path / "r"
    assert _run(out, _fake(dead={ws[0]}, read_dead=every, read_fill=0.99)) == 0
    sel = json.loads((out / m.SELECTION_FILE).read_text())
    assert {s: sd["kept"] for s, sd in sel["sizes"].items()} == {s: sd["kept"] for s, sd in kept.items()}
    assert (out / m.SELECTION_FILE).read_bytes() == (clean / m.SELECTION_FILE).read_bytes()
    scr = _screen_eps(out)
    rows = _rows(out, ())
    assert rows and not any(r["episode"] in scr[r["world"]] for r in rows)  # no reading row on a screening episode
    assert {r["stage"] for r in rows} == {m.stage_name(True)}
    screen = [json.loads(x) for x in (out / m.SCREEN_ROWS_FILE).read_text().splitlines()]
    assert screen and all(r["episode"] in scr[r["world"]] and r["stage"] == m.screen_stage_name(True) for r in screen)
    assert {r["arm"] for r in screen} == {m.BAR}
    reading = json.loads((out / m.READING_FILE).read_text())
    for s in ("12", "42"):
        n = len(reading["per_size"][s]["worlds"])
        assert reading["per_size"][s]["bar"]["deaths"] == 2 * n  # replicate 1 of both reading episodes
        assert reading["per_size"][s]["arms"][m.DECIDING]["bar_deaths"] == 2 * n
    assert m.recompute(out, log=lambda x: None) == 0


def test_a_screening_row_in_the_reading_is_invalid(tmp_path: Path) -> None:
    """A screening row slipped into the reading rows (or a reading row of another stage) makes recompute invalid,
    even when it replaces the bar's reading row key for key."""
    assert _run(tmp_path, _fake()) == 0
    scr = _screen_eps(tmp_path)
    orig = (tmp_path / m.ROWS_FILE).read_text()
    rows = [json.loads(x) for x in orig.splitlines()]
    screen = [json.loads(x) for x in (tmp_path / m.SCREEN_ROWS_FILE).read_text().splitlines()]
    sel = m.load_selection(tmp_path / m.SELECTION_FILE)
    assert m.stage_problems(rows, sel) == [] and m.stage_problems(screen, sel)
    for bad in (rows + screen[:1],  # one screening row added
                [{**r, "stage": m.screen_stage_name(True)} if r["arm"] == m.BAR else r for r in rows]):
        (tmp_path / m.ROWS_FILE).write_text(m._jsonl(bad))
        out: list[str] = []
        assert m.recompute(tmp_path, log=out.append) == m.INVALID_EXIT
        assert "screening episode" in out[0] or "not of the stage" in out[0]
    # a selection whose reading episodes were the screening ones (the old design): every row is caught
    doc = json.loads((tmp_path / m.SELECTION_FILE).read_text())
    for sd in doc["sizes"].values():
        for w in sd["worlds"]:
            w["screen_episodes"] = list(w["episodes"])
    probs = m.stage_problems(rows, doc)
    assert probs and str(len(rows)) in probs[0]
    (tmp_path / m.ROWS_FILE).write_text(orig)
    assert m.recompute(tmp_path, log=lambda x: None) == 0


def _patch_seeds(monkeypatch: pytest.MonkeyPatch, fn: Callable[[str, list[int], str], list[int]]) -> None:
    """Rewrite `world_space.episode_seeds(world, n, stage)` through `fn(world, real seeds, stage)`."""
    from tokenomics.eval import world_space as wsp

    real = wsp.episode_seeds
    monkeypatch.setattr(wsp, "episode_seeds", lambda w, n, stage="": fn(w, list(real(w, n, stage)), stage))


def test_screening_seed_equal_to_a_reading_seed_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """The two stages share no seed inside a draw: a screening seed equal to one of the draw's reading seeds skips the
    draw, both occurrences recorded with their kinds."""
    base = _pools()
    w0, read0 = base[12][0].world, base[12][0].episodes[0]
    _patch_seeds(monkeypatch, lambda w, eps, st: [read0, *eps[1:]]
                 if w == w0 and st == m.screen_stage_name(True) else eps)
    d = _pools()[12][0]
    assert d.screened == m.SKIPPED_DUPLICATE and d.rho is None
    assert {"seed": int(read0), "kind": "screen_episode"} in d.detail["hits"]
    assert {"seed": int(read0), "kind": "episode"} in d.detail["hits"]
    assert _pools()[12][1].world == base[12][1].world and _pools()[12][1].screened == base[12][1].screened


def test_screening_seed_held_by_an_earlier_draw_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """A screening seed equal to an earlier draw's seed (its world seed here) skips the later draw."""
    base = _pools()
    first, w1 = base[12][0], base[12][1].world
    _patch_seeds(monkeypatch, lambda w, eps, st: [int(first.point.seed), *eps[1:]]
                 if w == w1 and st == m.screen_stage_name(True) else eps)
    pd = _pools()
    assert pd[12][0].screened == first.screened
    assert pd[12][1].screened == m.SKIPPED_DUPLICATE
    assert pd[12][1].detail["hits"] == [{"seed": int(first.point.seed), "kind": "screen_episode"}]


def test_run_wires_stage_problems(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`run` (not only recompute) makes the read invalid on a stage problem, and names it in reading.json."""
    monkeypatch.setattr(m, "stage_problems", lambda rows, doc: ["SENTINEL: a screening row in the reading"])
    assert _run(tmp_path, _fake()) == m.INVALID_EXIT
    reading = json.loads((tmp_path / m.READING_FILE).read_text())
    assert reading["reading"] == m.INVALID and "SENTINEL: a screening row in the reading" in reading["invalid"]


def test_run_moves_a_reading_row_onto_a_screening_episode_is_invalid(tmp_path: Path) -> None:
    """A job_fn whose bar row comes back on a screening episode (same world, another episode): invalid in `run`."""
    sel_eps: dict[str, list[str]] = {}
    inner = _fake()

    def moved(job: Mapping[str, Any]) -> dict[str, str]:
        row = inner(job)
        if _reading(job) and job["arm"] == m.BAR and not sel_eps:
            sel = json.loads((tmp_path / m.SELECTION_FILE).read_text())
            w = next(x for sd in sel["sizes"].values() for x in sd["worlds"] if x["world"] == job["world"])
            sel_eps[job["world"]] = [str(e) for e in w["screen_episodes"]]
            row["episode"] = sel_eps[job["world"]][0]
        return row

    moved.__name__ = "moved"
    assert _run(tmp_path, moved) == m.INVALID_EXIT
    invalid = json.loads((tmp_path / m.READING_FILE).read_text())["invalid"]
    assert any("on a screening episode" in p for p in invalid)


def test_old_formats_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Directories and files from before R1 (v1 formats) are refused: a run.json, a timing.json, a real sizes.json."""
    with pytest.raises(Crash):
        _run(tmp_path / "r", _fake(crash_after=30))
    rp = tmp_path / "r" / m.RUN_FILE
    rp.write_text(json.dumps({**json.loads(rp.read_text()), "format": "m6-indep-run-v1"}))
    with pytest.raises(ValueError, match="resume: format differs"):
        _run(tmp_path / "r", _fake())
    t = tmp_path / "timing.json"
    t.write_text(json.dumps({**_timing(SEC), "format": "m6-indep-timing-v1"}))
    with pytest.raises(ValueError, match="m6-indep-timing-v2"):
        m.run_size(t, 0.0, tmp_path, log=lambda s: None)
    kw = _real_refusal_setup(tmp_path, monkeypatch, "pending")
    sz = json.loads(kw["sizes_path"].read_text())
    kw["sizes_path"].write_text(json.dumps({**sz, "format": "m6-indep-sizes-v1"}))
    with pytest.raises(ValueError, match="--sizes is not a real sizes.json"):
        m.run(tmp_path / "out", **kw, reserved=NO_RESERVED, job_fn=_fake(), log=lambda s: None)
    assert not (tmp_path / "out" / m.RUN_FILE).exists()


# --- task 1.5: the pre-registration v27 and the held-out ledger ---


def test_prereg_v27_is_pinned_and_holds_the_registered_values() -> None:
    """The pinned file equals the code's document on the real reserved set, and holds design.md's / sizing.md's /
    the decision notes' values."""
    from tokenomics.eval.provenance import sha256_file
    from tokenomics.train import m6_final_read as fr

    assert m.PREREG_V27_SHA256 and sha256_file(str(m.PREREG_V27_PATH)) == m.PREREG_V27_SHA256
    assert m.prereg_problems() == []
    d = json.loads(m.PREREG_V27_PATH.read_text())
    assert d["format"] == "m6-prereg-v27"
    w = d["worlds"]
    assert (w["atlas_name"], w["pool"], w["target"], w["floor"]) == (
        "m6-indep-v1", {"12": 192, "42": 96}, {"12": 48, "42": 24}, {"12": 36, "42": 16})
    assert (d["stages"]["screen"]["name"], d["stages"]["read"]["name"], d["stages"]["episodes_per_world"]) == (
        "m6-indep-screen", "m6-indep-read", 2)
    assert d["play"]["horizons"] == {"12": 100, "42": 200} and d["play"]["replicates"] == [0, 1]
    assert (d["eligibility"]["rho_loaded"], d["eligibility"]["saturation_fill"]) == (0.28, 0.95)
    assert all("screening episodes" in f for f in d["eligibility"]["filters"][1:])
    assert d["arms"]["arms"] == ["f40_v15", "f40_def", "imit", "k5_rf5"] and d["arms"]["deciding"] == "f40_v15"
    cfg = d["size_rule"]["config"]
    assert (cfg["tranche_vcpu_h"], cfg["stop_factor"], cfg["screen_draws"], cfg["worlds"], cfg["floors"]) == (
        15.0, 1.5, None, {"12": 48, "42": 24}, {"12": 36, "42": 16})
    assert d["size_rule"]["cuts"] == ["imit@42", "f40_def@42", "worlds@42", "imit@12"]
    assert d["reading"]["floor_se"] == 3.0 and d["reading"]["clauses"] == ["units", "deaths", "rundown_share",
                                                                           "starvation_share"]
    assert d["maps"]["deficit_min_worlds"] == 4 and d["maps"]["axes"] == list(m.AXES)
    assert d["outcomes"]["leads_to"] == m.D10 and len(d["reading"]["edge_rules"]) == 12
    assert d["planning_assumptions"] == list(m.USER_PLANNING_ASSUMPTIONS) and len(d["planning_assumptions"]) == 4
    assert set(d["checkpoints_sha256"].values()) == {fr.TURN_MODELS_SHA256, fr.REPLENISH_MODELS_SHA256}
    assert d["reserved"]["sha256"] == m.reserved_digest(m.reserved_seeds())
    assert d["reserved"]["confirmation_set"]["seeds"] == len(m.confirmation_seeds()) == 1488
    assert (d["timing"]["atlas"], d["timing"]["stage"]) == ("m6-indep-v1-timing", "m6-indep-timing")


def test_prereg_v27_refusals_name_the_section(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A code change in a registered rule, another reserved set, another checkpoint or input hash, an edited file
    (re-pinned or not) each refuse, naming the section."""
    _real_refusal_setup(tmp_path, monkeypatch, "pending")
    assert m.prereg_problems(NO_RESERVED) == []

    def other_arm_reading(stats: Any, flags: Any, bar_flags: Any) -> dict[str, Any]:  # a changed implementation
        return {}

    params = tmp_path / "params.json"
    from tokenomics.eval import gate

    params.write_text(Path(gate.DEFAULT_PARAMS).read_text() + " ")
    cases = [(m, "READ_FLOOR_SE", 2.0, "reading.floor_se"), (m, "POOL", {12: 191, 42: 96}, "worlds.pool"),
             (m, "SATURATION_FILL", 0.9, "eligibility.saturation_fill"),
             (m, "SIZE_CUTS", ("f40_def@42", "imit@42", "worlds@42", "imit@12"), "size_rule.cuts"),
             (m, "SCREEN_STAGE", "m6-indep-other", "stages.screen"), (m, "DEFICIT_MIN_WORLDS", 3, "maps"),
             (m, "arm_reading", other_arm_reading, "code_fingerprints.reading"),
             (m, "TURN_MODELS_SHA256", "f" * 64, "checkpoints_sha256"),
             (gate, "DEFAULT_PARAMS", params, "inputs_sha256")]
    for mod, attr, val, section in cases:
        with monkeypatch.context() as mp:
            mp.setattr(mod, attr, val)
            p = m.prereg_problems(NO_RESERVED)
            assert len(p) == 1 and "differs from the code" in p[0] and section in p[0], (attr, p)
    p = m.prereg_problems({"other": {1, 2}})
    assert "reserved.sha256" in p[0] and "reserved.sources" in p[0]
    # the load filter's rho (D3's first filter) and the lever sampling / seed derivation are fingerprinted (review
    # round 1): an edited implementation refuses, naming its fingerprint
    from tokenomics.eval import families, routing_audit, world_space
    from tokenomics.train import order_es_worlds

    def edited(orig: Callable[..., Any]) -> Callable[..., Any]:
        def changed(*a: Any, **k: Any) -> Any:  # another source, same values (the reserved set still builds)
            return orig(*a, **k)

        return changed

    for mod, attr, section in ((order_es_worlds, "_rho", "code_fingerprints.load_filter"),
                               (families, "demand_units_per_cycle", "code_fingerprints.load_filter"),
                               (families, "top_layer_throughput", "code_fingerprints.load_filter"),
                               (world_space, "sample_worlds", "code_fingerprints.sampling_and_seeds"),
                               (world_space, "lhs_columns", "code_fingerprints.sampling_and_seeds"),
                               (world_space, "episode_seeds", "code_fingerprints.sampling_and_seeds"),
                               (routing_audit, "grid_seed", "code_fingerprints.sampling_and_seeds")):
        with monkeypatch.context() as mp:
            mp.setattr(mod, attr, edited(getattr(mod, attr)))
            p = m.prereg_problems(NO_RESERVED)
            assert p and section in p[0], (attr, p)
    # an edited file: unpinned -> the pin; re-pinned -> the section
    pre = m.PREREG_V27_PATH
    doc = json.loads(pre.read_text())
    pre.write_text(json.dumps({**doc, "reading": {**doc["reading"], "floor_se": 2.0}}, indent=1, sort_keys=True))
    assert m.prereg_problems(NO_RESERVED) == ["m6_prereg_v27.json does not match its pinned SHA-256"]
    from tokenomics.eval.provenance import sha256_file

    monkeypatch.setattr(m, "PREREG_V27_SHA256", sha256_file(str(pre)))
    assert m.prereg_problems(NO_RESERVED) == ["the v27 pre-registration differs from the code in ['reading.floor_se']"]
    pre.write_text(json.dumps({**doc, "format": "m6-prereg-v26"}))
    monkeypatch.setattr(m, "PREREG_V27_SHA256", sha256_file(str(pre)))
    assert "not a m6-prereg-v27" in m.prereg_problems(NO_RESERVED)[0]


def test_real_run_timing_and_size_refuse_a_v27_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kw = _real_refusal_setup(tmp_path, monkeypatch, "pending")
    monkeypatch.setattr(m, "READ_FLOOR_SE", 2.0)  # the code no longer matches the frozen v27
    with pytest.raises(ValueError, match=r"differs from the code in \['reading.floor_se'\]"):
        m.run(tmp_path / "out", **kw, reserved=NO_RESERVED, job_fn=_fake(), log=lambda s: None)
    assert not (tmp_path / "out" / m.RUN_FILE).exists()
    with pytest.raises(ValueError, match=r"reading.floor_se"):
        m.run_timing(tmp_path / "t", turn_models=kw["turn_models"], start_models=kw["start_models"],
                     source_commit="a" * 40, reserved=NO_RESERVED, job_fn=_fake(), log=lambda s: None)
    monkeypatch.setattr(m, "READ_FLOOR_SE", 3.0)
    # a sizes.json not sized under the pinned v27
    sz = json.loads(kw["sizes_path"].read_text())
    kw["sizes_path"].write_text(json.dumps({**sz, "prereg": "0" * 64}))
    with pytest.raises(ValueError, match="not sized under the pinned v27"):
        m.run(tmp_path / "out", **kw, reserved=NO_RESERVED, job_fn=_fake(), log=lambda s: None)
    # a real size refuses a timing not timed under the pinned v27, and records the pin
    t = tmp_path / "timing.json"
    t.write_text(json.dumps({**_timing(SEC), "prereg": "0" * 64}))
    monkeypatch.setattr(m, "prereg_problems", lambda reserved=None: [])  # the file check is tested above
    with pytest.raises(ValueError, match="not timed under the pinned v27"):
        m.run_size(t, 0.0, tmp_path, log=lambda s: None)
    t.write_text(json.dumps(_timing(SEC)))
    assert m.run_size(t, 0.0, tmp_path, log=lambda s: None) == 0
    assert json.loads((tmp_path / "sizes.json").read_text())["prereg"] == m.PREREG_V27_SHA256


@pytest.mark.parametrize("change", ["missing", "closed", "prereg", "turn_models_sha256", "replenish_models_sha256",
                                    "two_pending"])
def test_ledger_entry_missing_closed_or_other_hashes_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                             change: str) -> None:
    kw = _real_refusal_setup(tmp_path, monkeypatch, "pending")
    assert m.ledger_problems(kw["ledger"]) == []
    led = json.loads(kw["ledger"].read_text())
    e = led["entries"][0]
    led["entries"] = {"missing": [{**e, "key": "held-out/m6-f40-v15"}], "closed": [{**e, "status": "done"}],
                      "two_pending": [e, e]}.get(change, [{**e, change: "0" * 64}])
    kw["ledger"].write_text(json.dumps(led))
    assert m.ledger_problems(kw["ledger"])
    with pytest.raises(ValueError, match="ledger"):
        m.run(tmp_path / "out", **kw, reserved=NO_RESERVED, job_fn=_fake(), log=lambda s: None)
    assert not (tmp_path / "out" / m.RUN_FILE).exists()


def test_repo_ledger_holds_the_closed_entry_and_refuses_a_second_shot() -> None:
    """After EXP-0137 (task 3.1): experiments/m6_heldout_ledger.json holds exactly one held-out/m6-indep-v1 entry,
    closed (`done`) with EXP-0137's reading (`confirmed`), v27 and both checkpoint SHAs, in the closed entries'
    format; the real-run ledger check now refuses a launch against it (one shot spent, D7), as EXP-0131's key."""
    from tokenomics.train import m6_final_read as fr
    from tokenomics.train import m6_imitation as im

    if not im.HELDOUT_LEDGER.exists():
        pytest.skip("no experiments/ tree")
    led = json.loads(im.HELDOUT_LEDGER.read_text())
    assert led["format"] == "m6-heldout-ledger-v1"
    (e,) = [x for x in led["entries"] if x["key"] == m.LEDGER_KEY]
    prev = next(x for x in led["entries"] if x["key"] == fr.LEDGER_KEY)
    assert set(e) == set(prev)
    assert (e["status"], e["exp"], e["prereg"], e["turn_models_sha256"], e["replenish_models_sha256"]) == (
        "done", "EXP-0137", m.PREREG_V27_SHA256, m.TURN_MODELS_SHA256, m.START_MODELS_SHA256)
    assert (m.TURN_MODELS_SHA256, m.START_MODELS_SHA256) == (fr.TURN_MODELS_SHA256, fr.REPLENISH_MODELS_SHA256)
    assert e["reading"].startswith("confirmed:") and e["closed"] >= e["opened"]
    # EXP-0137's own reading.json (git-lfs; checked only when pulled) says the same
    rd = im.HELDOUT_LEDGER.parent / "EXP-0137-m6-independent-read" / "artifacts" / "run" / "reading.json"
    if rd.exists() and not rd.read_text().startswith("version https://git-lfs"):
        doc = json.loads(rd.read_text())
        assert (doc["reading"], doc["prereg"], doc["dry_run"]) == ("confirmed", m.PREREG_V27_SHA256, False)
    # one shot spent: the launch check refuses the repo ledger, and so does the real run's refusal list
    assert m.ledger_problems(im.HELDOUT_LEDGER) == [
        f"the held-out ledger does not hold exactly one pending entry (and none closed) for {m.LEDGER_KEY}"]
    assert fr.ledger_problems(im.HELDOUT_LEDGER)  # EXP-0131's entry is closed: its own launch stays refused


# --- task 1.3: the reading (D5), the maps (D6), recompute ---

CHOICES = ("sparse_f2", "sparse_f4", "dense")


def _syn_doc(n: Mapping[int, int], *, choice: Callable[[int, int], str] | None = None,
             regime: Callable[[int, int], str] | None = None, rho: Callable[[int, int], float] | None = None,
             status: str = m.COMPLETE) -> dict[str, Any]:
    """A verified-shape selection doc with `n[size]` kept worlds (synthetic: no draws), plus three pool draws that
    are not read: two dropped by the bar with rho below and above every kept world, and one skipped (rho None)."""
    sizes = {}
    for s, k in n.items():
        ws = []
        for i in range(k):
            wid = f"ws-syn-{s}-{i:04d}"
            lv = {"choice": (choice or (lambda s_, i_: CHOICES[i_ % 3]))(s, i), "pattern": ("cyclic", "burst")[i % 2]}
            ws.append({"world": wid, "status": m.KEPT, "rho": (rho or (lambda s_, i_: 0.3 + 0.1 * i_))(s, i),
                       "entry": {"id": wid, "size": s,
                                 "regime": (regime or (lambda s_, i_: ("calm", "shocked")[i_ % 2]))(s, i),
                                 "world_seed": 1000 * s + i, "episode_seeds": [11, 22],
                                 "generator": {"generator": "world_space", "params": {"levers": lv}}}})
        kept = [w["world"] for w in ws]
        ws += [{"world": f"ws-syn-{s}-{k + j:04d}", "status": st, "rho": r}
               for j, (st, r) in enumerate([(m.DROPPED_BAR_DEAD, 0.01), (m.DROPPED_SATURATED, 99.0),
                                            (m.SKIPPED_RESERVED, None)])]
        sizes[str(s)] = {"status": status, "reason": "", "kept": kept, "worlds": ws,
                         "counts": {m.KEPT: k, m.DROPPED_BAR_DEAD: 1, m.DROPPED_SATURATED: 1,
                                    m.SKIPPED_RESERVED: 1}}
    return {"format": m.SELECTION_FORMAT, "inputs": {"target": {str(s): k for s, k in n.items()},
                                                     "horizon": {str(s): 6 for s in n}},
            "sizes": sizes, "exit_status": 0}


def _syn_rows(doc: Mapping[str, Any], gaps: Mapping[int, Mapping[str, Sequence[float]]],
              bad: Mapping[tuple[int, str], str] | None = None) -> list[dict[str, str]]:
    """Rows of every arm on every (world, episode, replicate): bar = 100 + i, arm = bar + gaps[size][arm][i] ± 1
    (the ±1 cancels in the world mean). `bad[(size, arm)]` flags the arm's first row: dead / rundown / starved."""
    rows = []
    for s, sd in doc["sizes"].items():
        s = int(s)
        for i, w in enumerate(sd["kept"]):
            for ep in (11, 22):
                for rep in m.REPLICATES:
                    noise = (1.0 if (ep, rep) in ((11, 0), (22, 1)) else -1.0)
                    for arm in (m.BAR, *gaps[s]):
                        u = 100.0 + i + (0.0 if arm == m.BAR else gaps[s][arm][i] + noise)
                        r = {"world": w, "episode": str(ep), "replicate": str(rep), "arm": arm, "units": repr(u),
                             "dead": "false", "r_start": "1.0", "r_end": "0.95",
                             "consumer_fill_rate": json.dumps({"c0": 0.9}), "holding_units_per_cycle": "2.0",
                             "term_units": repr(u), "term_rundown": "0.5", "term_starving": "0.0",
                             "term_death": "0.0", "demand_digest": "d", "shock_digest": "s", "horizon": "6"}
                        kind = (bad or {}).get((s, arm))
                        if kind and i == 0 and ep == 11 and rep == 0:
                            r.update({"dead": {"dead": "true"}, "rundown": {"r_end": "0.5"},
                                      "starved": {"consumer_fill_rate": json.dumps({"c0": 0.5})}}[kind])
                        rows.append(r)
    return rows


UP = [10.0, 12.0, 8.0, 11.0, 9.0, 10.5, 9.5, 10.0]  # g = 10, SE ~0.45 -> better
FLAT = [-5.0, 5.0, -4.0, 4.0, -6.0, 6.0, -3.0, 3.0]  # g = 0, floor ~5.7 -> parity
DOWN = [-v for v in UP]  # g = -10 -> short by units


def _read(gaps: Mapping[int, Mapping[str, Sequence[float]]], plan: m.Plan | None = None, **kw: Any) -> dict[str, Any]:
    n = {s: len(next(iter(g.values()))) for s, g in gaps.items()}
    doc = _syn_doc(n)
    plan = plan or m.Plan({s: list(g) for s, g in gaps.items()}, n)
    return m.build_reading(_syn_rows(doc, gaps, kw.get("bad")), doc, plan)


def test_reading_better_parity_short_by_units() -> None:
    r = _read({12: {m.DECIDING: UP, m.F40_DEF: FLAT, m.IMIT: DOWN}, 42: {m.DECIDING: FLAT}})
    a = r["per_size"]["12"]["arms"]
    assert a[m.DECIDING]["reading"] == m.BETTER and a[m.DECIDING]["g"] == pytest.approx(10.0)
    assert a[m.DECIDING]["floor"] == pytest.approx(3 * statistics.stdev(UP) / math.sqrt(8))
    assert a[m.F40_DEF]["reading"] == m.PARITY and a[m.F40_DEF]["failed"] == []  # the reference arms: same rule
    assert a[m.IMIT]["reading"] == m.SHORT and a[m.IMIT]["failed"] == ["units"]
    assert r["readings"]["42"] == {m.DECIDING: m.PARITY, m.F40_DEF: m.CUT, m.IMIT: m.CUT}
    assert r["reading"] == m.CONFIRMED and r["leads_to"] == m.D10[m.CONFIRMED]
    eff = r["per_size"]["12"]["effects"]
    assert eff["turn_heads"]["g"] == pytest.approx(10.0) and eff["rl"]["g"] == pytest.approx(10.0)
    assert r["per_size"]["42"]["effects"]["turn_heads"]["g"] is None  # f40_def cut at 42
    # the boundaries: g exactly at -floor is parity, exactly at +floor is parity (not better)
    st = {"g": -3.0, "se": 1.0, "floor": 3.0, "worlds": 8}
    fl = {"deaths": 0, "rundown_share": 0.0, "starvation_share": 0.0}
    assert m.arm_reading(st, fl, fl)["reading"] == m.PARITY
    assert m.arm_reading({**st, "g": 3.0}, fl, fl)["reading"] == m.PARITY
    assert m.arm_reading({**st, "g": 3.0001}, fl, fl)["reading"] == m.BETTER
    assert m.arm_reading({**st, "g": -3.0001}, fl, fl)["failed"] == ["units"]


@pytest.mark.parametrize("kind,clause", [("dead", "deaths"), ("rundown", "rundown_share"),
                                         ("starved", "starvation_share")])
def test_reading_short_by_each_guard(kind: str, clause: str) -> None:
    r = _read({12: {m.DECIDING: UP}, 42: {m.DECIDING: UP}}, bad={(42, m.DECIDING): kind})
    assert r["readings"]["12"][m.DECIDING] == m.BETTER
    a = r["per_size"]["42"]["arms"][m.DECIDING]
    assert a["reading"] == m.SHORT and a["failed"] == [clause] and a["g"] > a["floor"]  # units alone would be better
    assert r["reading"] == m.CONFIRMED_12 and r["failed_clauses"]["42"] == [clause]
    # the same flag on the bar's row: the arm is no longer above the bar
    r2 = _read({12: {m.DECIDING: UP}, 42: {m.DECIDING: UP}}, bad={(42, m.DECIDING): kind, (42, m.BAR): kind})
    assert r2["readings"]["42"][m.DECIDING] == m.BETTER


def test_overall_readings() -> None:
    r = _read({12: {m.DECIDING: UP}, 42: {m.DECIDING: DOWN}})
    assert r["reading"] == m.CONFIRMED_12 and r["failed_clauses"]["42"] == ["units"]
    assert r["leads_to"] == m.D10[m.CONFIRMED_12]
    r42 = _read({12: {m.DECIDING: DOWN}, 42: {m.DECIDING: FLAT}})
    assert r42["reading"] == m.CONFIRMED_42 and r42["leads_to"].startswith("Not expected, since 12 producers")
    assert "before anything is concluded from 42" in r42["leads_to"]  # design.md D10's wording
    assert _read({12: {m.DECIDING: DOWN}, 42: {m.DECIDING: DOWN}})["reading"] == m.NOT_CONFIRMED
    one = _read({12: {m.DECIDING: UP}})  # a dry run at 12 only: 42 not played, never confirmed
    assert one["readings"]["42"][m.DECIDING] == m.NOT_PLAYED and one["reading"] == m.CONFIRMED_12
    both = _read({12: {m.DECIDING: UP}, 42: {m.DECIDING: DOWN}}, bad={(42, m.DECIDING): "rundown"})
    assert both["failed_clauses"]["42"] == ["units", "rundown_share"]  # every failed clause, in order
    three = _read({12: {m.DECIDING: DOWN}, 42: {m.DECIDING: UP}}, bad={(12, m.DECIDING): "starved"})
    assert three["per_size"]["12"]["arms"][m.DECIDING]["failed"] == ["units", "starvation_share"]
    single = _read({12: {m.DECIDING: UP[:1]}, 42: {m.DECIDING: UP[:1]}})  # one world: no SE
    assert single["readings"]["12"][m.DECIDING] == m.UNDEFINED and single["reading"] == m.NOT_CONFIRMED


DEFICIT_GAPS = [30.0, 31.0, 29.0, 30.5, 29.5, 30.0, 31.0, 29.0, 30.0, 30.0, 30.5, 29.5,  # 12 sparse worlds
                -4.5, -5.5, -4.8, -5.2]  # 4 dense worlds


def _deficit_doc() -> dict[str, Any]:
    return _syn_doc({12: 16, 42: 8}, choice=lambda s, i: "dense" if s == 12 and i >= 12 else "sparse_f2")


def test_deficit_cell_is_flagged_and_never_decides() -> None:
    doc = _deficit_doc()
    gaps = {12: {m.DECIDING: DEFICIT_GAPS}, 42: {m.DECIDING: UP}}
    r = m.build_reading(_syn_rows(doc, gaps), doc, m.Plan({12: [m.DECIDING], 42: [m.DECIDING]}, {12: 16, 42: 8}))
    ps = r["per_size"]["12"]
    assert ps["arms"][m.DECIDING]["reading"] == m.BETTER
    cell = ps["maps"]["cells"]["makers_per_product"]["dense"]
    assert cell["deficit"] and cell["n"] == 4 and cell["share_negative"] == 1.0
    assert cell["mean_gap"] == pytest.approx(-5.0) and cell["worst_world"] == "ws-syn-12-0013"
    assert [(c["axis"], c["cell"]) for c in ps["deficit_cells"]] == [("makers_per_product", "dense")]
    assert r["deficit_cells_at_passing_sizes"] == [{"size": 12, "axis": "makers_per_product", "cell": "dense"}]
    assert not ps["maps"]["cells"]["makers_per_product"]["sparse_f2"]["deficit"]
    assert r["reading"] == m.CONFIRMED
    # the same deficit cell at a size that reads short (a death at 42): listed there, not among the passing sizes
    doc2 = _syn_doc({12: 16, 42: 16}, choice=lambda s, i: "dense" if i >= 12 else "sparse_f2")
    gaps2 = {12: {m.DECIDING: DEFICIT_GAPS}, 42: {m.DECIDING: DEFICIT_GAPS}}
    r2 = m.build_reading(_syn_rows(doc2, gaps2, {(42, m.DECIDING): "dead"}), doc2,
                         m.Plan({12: [m.DECIDING], 42: [m.DECIDING]}, {12: 16, 42: 16}))
    assert r2["readings"]["42"][m.DECIDING] == m.SHORT and r2["reading"] == m.CONFIRMED_12
    assert [(c["axis"], c["cell"]) for c in r2["per_size"]["42"]["deficit_cells"]] == [("makers_per_product", "dense")]
    assert r2["deficit_cells_at_passing_sizes"] == [{"size": 12, "axis": "makers_per_product", "cell": "dense"}]
    # a cell of 3 negative worlds is never a deficit (fewer than 4)
    cells = m.axis_cells({"a": -5.0, "b": -5.1, "c": -4.9, "d": 9.0},
                         {w: {"makers_per_product": "x" if w != "d" else "y", "rho_tercile": "t1", "regime": "calm",
                              "demand_pattern": "cyclic"} for w in "abcd"})
    assert not cells["makers_per_product"]["x"]["deficit"]
    # a negative cell of 4 worlds within 3 SE is not a deficit either
    cells = m.axis_cells({"a": -1.0, "b": 1.0, "c": -2.0, "d": 1.5},
                         {w: {"makers_per_product": "x", "rho_tercile": "t1", "regime": "calm",
                              "demand_pattern": "cyclic"} for w in "abcd"})
    assert cells["makers_per_product"]["x"]["mean_gap"] < 0 and not cells["makers_per_product"]["x"]["deficit"]
    # the cell SE is the sample SE (stdev / sqrt(k)); a mean between -3 x population SE and -3 x sample SE (here
    # -1.6 against -1.5 and -1.73) is not a deficit; a gap of 0 is not negative
    four = {"a": -2.6, "b": -0.6, "c": -2.6, "d": -0.6}
    ax = {w: {"makers_per_product": "x", "rho_tercile": "t1", "regime": "calm", "demand_pattern": "cyclic"}
          for w in [*four, "z"]}
    x = m.axis_cells(four, ax)["makers_per_product"]["x"]
    assert x["se"] == pytest.approx(statistics.stdev(four.values()) / 2.0) and x["mean_gap"] == pytest.approx(-1.6)
    assert -3 * statistics.pstdev(four.values()) / 2.0 > x["mean_gap"] >= -3 * x["se"] and not x["deficit"]
    z = m.axis_cells({"a": -1.0, "b": 0.0, "c": 2.0, "z": 3.0}, ax)["makers_per_product"]["x"]
    assert z["share_negative"] == 0.25


def test_rho_terciles_and_concentration() -> None:
    cells, bounds = m.rho_terciles({f"w{i}": 0.37 - 0.01 * i for i in range(8)})  # by rho, not by id
    assert [cells[f"w{i}"] for i in range(7, -1, -1)] == ["t1"] * 3 + ["t2"] * 3 + ["t3"] * 2
    assert bounds == pytest.approx([0.32, 0.35])
    assert sorted(collections.Counter(m.rho_terciles({f"w{i}": float(i) for i in range(48)})[0].values()).values()) \
        == [16, 16, 16]
    # in a read, the terciles are over the read worlds only: the pool's dropped (rho 0.01, 99) and skipped (None)
    # draws in selection.json never move a boundary
    doc = _syn_doc({12: 6, 42: 6})
    r = m.build_reading(_syn_rows(doc, {12: {m.DECIDING: UP[:6]}, 42: {m.DECIDING: UP[:6]}}), doc,
                        m.Plan({12: [m.DECIDING], 42: [m.DECIDING]}, {12: 6, 42: 6}))
    ps = r["per_size"]["12"]
    assert [w["rho_tercile"] for w in ps["per_world"]] == ["t1", "t1", "t2", "t2", "t3", "t3"]
    assert ps["maps"]["rho_tercile_upper"] == pytest.approx([0.4, 0.6])
    assert ps["maps"]["cells"]["rho_tercile"]["t1"]["worlds"] == ["ws-syn-12-0000", "ws-syn-12-0001"]
    c = m.concentration({"a": 10.0, "b": 1.0, "c": 1.0, "d": -2.0, "e": 0.0})  # top quarter = ceil(5 / 4) = 2
    assert c["top_quarter"] == ["a", "b"] and c["share"] == pytest.approx(11.0 / 10.0)
    assert m.concentration({"a": -1.0, "b": 0.5})["share"] is None  # no gain to concentrate


def test_no_map_or_reference_arm_changes_a_size_reading() -> None:
    gaps = {12: {m.DECIDING: DEFICIT_GAPS, m.F40_DEF: DEFICIT_GAPS, m.IMIT: DEFICIT_GAPS},
            42: {m.DECIDING: FLAT, m.F40_DEF: FLAT, m.IMIT: FLAT}}
    plan = m.Plan({12: list(m.LEARNED_ARMS), 42: list(m.LEARNED_ARMS)}, {12: 16, 42: 8})
    doc = _deficit_doc()
    rows = _syn_rows(doc, gaps)

    def deciding(r: Mapping[str, Any]) -> list[Any]:
        return [r["reading"], r["failed_clauses"]] + [
            {k: r["per_size"][s]["arms"][m.DECIDING][k] for k in ("reading", "g", "se", "floor", "failed", "clauses")}
            for s in ("12", "42")]

    base = deciding(m.build_reading(rows, doc, plan))
    # reference arms: far worse, dead, run down, starved
    worse = [{**r, "units": repr(float(r["units"]) - 500), "dead": "true", "r_end": "0.1",
              "consumer_fill_rate": json.dumps({"c0": 0.1})} if r["arm"] in (m.F40_DEF, m.IMIT) else r for r in rows]
    alt = m.build_reading(worse, doc, plan)
    assert deciding(alt) == base and alt["readings"]["12"][m.IMIT] == m.SHORT
    # reference arms cut by the size rule
    cut = m.Plan({12: [m.DECIDING], 42: [m.DECIDING]}, {12: 16, 42: 8})
    assert deciding(m.build_reading([r for r in rows if r["arm"] in (m.DECIDING, m.BAR)], doc, cut)) == base
    # every axis value moved: other cells, other deficits, the same readings
    moved = _syn_doc({12: 16, 42: 8}, choice=lambda s, i: CHOICES[(i * 7) % 3], regime=lambda s, i: "shocked",
                     rho=lambda s, i: 5.0 - 0.1 * i)
    for s in ("12", "42"):
        for w, w2 in zip(doc["sizes"][s]["worlds"], moved["sizes"][s]["worlds"]):
            w2["world"] = w["world"]
            if "entry" in w:
                w2["entry"]["id"] = w["entry"]["id"]
        moved["sizes"][s]["kept"] = doc["sizes"][s]["kept"]
    alt = m.build_reading(rows, moved, plan)
    assert alt["per_size"]["12"]["deficit_cells"] != m.build_reading(rows, doc, plan)["per_size"]["12"]["deficit_cells"]
    assert deciding(alt) == base


def test_reward_terms_per_world_table_and_reduced_count() -> None:
    doc = _syn_doc({12: 8, 42: 8}, status=m.SHORT_OF_TARGET)
    doc["inputs"]["target"] = {"12": 10, "42": 8}
    gaps = {12: {m.DECIDING: UP, m.F40_DEF: FLAT}, 42: {m.DECIDING: UP}}
    r = m.build_reading(_syn_rows(doc, gaps, {(12, m.F40_DEF): "dead"}), doc,
                        m.Plan({12: [m.DECIDING, m.F40_DEF], 42: [m.DECIDING]}, {12: 10, 42: 6}))
    ps = r["per_size"]["12"]
    assert ps["n_worlds"] == 8 and ps["target"] == 10 and ps["planned"] == 10 and len(ps["reduced"]) == 1
    assert r["per_size"]["42"]["n_worlds"] == 6 and "size rule" in r["per_size"]["42"]["reduced"][0]
    t = ps["reward_terms"]
    assert set(t) == {m.DECIDING, m.F40_DEF, m.BAR} and t[m.F40_DEF]["deaths"] == 1 and t[m.BAR]["deaths"] == 0
    assert t[m.DECIDING]["rows"] == 8 * 4 and t[m.DECIDING]["term_rundown"] == pytest.approx(0.5)
    assert t[m.DECIDING]["term_units"] == pytest.approx(t[m.BAR]["term_units"] + 10.0)
    pw = {w["world"]: w for w in ps["per_world"]}
    w0 = pw["ws-syn-12-0000"]
    assert w0["gap"][m.DECIDING] == pytest.approx(UP[0]) and w0["deaths"][m.F40_DEF] == 1
    assert w0["units"][m.BAR] == pytest.approx(100.0) and w0["makers_per_product"] == "sparse_f2"
    assert ps["arms"][m.F40_DEF]["failed"] == ["deaths"]
    # the maps and the concentration are the deciding arm's gap
    calm = ps["maps"]["cells"]["regime"]["calm"]
    assert ps["maps"]["arm"] == m.DECIDING and calm["mean_gap"] == pytest.approx(statistics.fmean(UP[0::2]))
    assert ps["concentration"]["total_gap"] == pytest.approx(sum(UP))


def test_recompute_checks_lock_order_and_selection(tmp_path: Path) -> None:
    assert _run(tmp_path, _fake()) == 0
    lock_path = tmp_path / m.LOCK_FILE
    lock = json.loads(lock_path.read_text())
    first = min(float(json.loads(x)[m.FINISHED_AT]) for x in (tmp_path / m.ROWS_FILE).read_text().splitlines()
                if json.loads(x)["arm"] != m.BAR)
    lock_path.write_text(json.dumps({**lock, "locked": first + 1.0}))
    out: list[str] = []
    assert m.recompute(tmp_path, log=out.append) == m.INVALID_EXIT and "lock" in out[0]
    lock_path.write_text(json.dumps(lock))
    assert m.recompute(tmp_path, log=lambda s: None) == 0
    sel = tmp_path / m.SELECTION_FILE
    sel.write_text(sel.read_text().replace('"exit_status": 0', '"exit_status": 0 '))  # other bytes, same content
    out = []
    assert m.recompute(tmp_path, log=out.append) == m.INVALID_EXIT and "SHA-256" in out[0]


def test_recompute_match_mismatch_invalid(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(tmp_path, _fake()) == 0
    reading = json.loads((tmp_path / m.READING_FILE).read_text())
    assert reading["note"] == "dry run: not a reading" and reading["reading"] in (
        m.CONFIRMED, m.CONFIRMED_12, m.CONFIRMED_42, m.NOT_CONFIRMED)
    assert reading["readings"]["12"][m.DECIDING] in (m.BETTER, m.PARITY, m.SHORT, m.UNDEFINED)
    res = (tmp_path / "RESULT.md").read_text()
    assert res.startswith(m.RESULT_MARKER) and "Dry run: not a reading" in res
    assert m.main(["--mode", "recompute", "--out-dir", str(tmp_path)]) == 0
    assert "MATCH" in capsys.readouterr().out
    rows_path = tmp_path / m.ROWS_FILE
    orig = rows_path.read_text()
    rows = [json.loads(x) for x in orig.splitlines()]
    i = next(k for k, r in enumerate(rows) if r["arm"] == m.DECIDING)
    rows[i]["units"] = repr(float(rows[i]["units"]) + 7.0)
    rows_path.write_text(m._jsonl(rows))
    assert m.recompute(tmp_path, log=lambda s: None) == m.INVALID_EXIT  # MISMATCH
    rows_path.write_text(m._jsonl(rows[1:]))  # a missing row: invalid
    out: list[str] = []
    assert m.recompute(tmp_path, log=out.append) == m.INVALID_EXIT and "invalid" in out[0]
    rows_path.write_text(orig)
    assert m.recompute(tmp_path, log=lambda s: None) == 0
    doc = json.loads((tmp_path / m.READING_FILE).read_text())
    (tmp_path / m.READING_FILE).write_text(json.dumps({**doc, "reading": m.CONFIRMED_42 if doc["reading"] !=
                                                       m.CONFIRMED_42 else m.CONFIRMED}))
    assert m.recompute(tmp_path, log=lambda s: None) == m.INVALID_EXIT  # MISMATCH on the recorded reading
    # an edited RESULT.md is never overwritten
    (tmp_path / "RESULT.md").write_text("# mine\n")
    assert _run(tmp_path, _fake()) == 0 and (tmp_path / "RESULT.md").read_text() == "# mine\n"


def test_recompute_of_an_invalid_run_exits_2(tmp_path: Path) -> None:
    w = _playable(_pools(), 12)[0]
    assert _run(tmp_path, _fake(digest={(w, m.F40_DEF): "other"})) == m.INVALID_EXIT
    assert "invalid" in (tmp_path / "RESULT.md").read_text()
    assert m.recompute(tmp_path, log=lambda s: None) == m.INVALID_EXIT
