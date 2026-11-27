"""add-m6-independent-read task 1.1: fresh draws disjoint from reserved seeds, the bar screen in waves, the hashed
selection file (design.md D2, D3)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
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
            "ordered_units": "100", "fulfilled_units": repr(100.0 * fill), "demand_digest": "d", "shock_digest": "s"}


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
    pools = _pools()
    for d in pools[12] + pools[42]:
        assert (d.screened == m.DROPPED_RHO) == (not d.rho > m.RHO_LOADED)
        assert len(d.episodes) == m.EPISODES_PER_WORLD
    real = m.build_pools(dry_run=False, pools={12: 2}, reserved=NO_RESERVED)
    assert set(real[12][0].episodes).isdisjoint(pools[12][0].episodes)  # dry runs never play the registered stage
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
    jobs = [j for j in m.bar_jobs(d, 6) if j["episode"] == d.episodes[0]]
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
    for bad in (rows + [{**rows[0], "replicate": "2"}], rows + [{**rows[0], "episode": stray}]):
        sel = m.select(pools[12], bad, target=2, floor=1, horizon=H[12])
        assert sel.status == m.INVALID and "not a job" in sel.reason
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
