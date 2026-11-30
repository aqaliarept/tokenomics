"""Replay from recorded decisions (add-event-store task 1.2, design.md D3.2): an episode is rebuilt from the stored
`world_config` JSON, the demand and shock schedules and the decision tables, with no policy and no network; the
replayed record and episode row equal the recorded ones on the plain auction and the producer-turn path, TTL 2 and 4,
shocks on, with and without a fund rule. The configuration round-trips to an equal digest."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tokenomics.domain import events as ev
from tokenomics.eval.events import record, replay, store, world
from tokenomics.eval.events.slice import Case

pytest.importorskip("duckdb")
from tokenomics.eval.events.slice import run_slice  # noqa: E402


# --- the configuration round trip (ruling 5) ---


@pytest.mark.parametrize("kw", [dict(), dict(regime="shocked"), dict(ttl=4), dict(fund_rule="cutoff_spill"),
                                dict(regime="shocked", ttl=4, fund_rule="all_asks")])
def test_configuration_round_trips_to_an_equal_digest(kw: dict) -> None:
    cfg = record.world_config(3, **kw)
    back = world.config_from_json(world.config_json(cfg))
    assert world.config_digest(back) == world.config_digest(cfg)
    assert back == cfg
    assert world.config_json(back) == world.config_json(cfg)  # canonical: the same text again


def test_the_digest_keys_the_json_and_changes_with_the_world() -> None:
    a, b = record.world_config(3), record.world_config(4)
    assert world.config_digest(a) != world.config_digest(b)
    assert world.config_digest(replace(a, order_ttl=4)) != world.config_digest(a)


def eid0(report: dict) -> int:
    return report["episodes"][0]["episode_id"]


# --- replay ---


@pytest.fixture(scope="module")
def slice_report(tmp_path_factory: pytest.TempPathFactory) -> dict:
    cases = (Case(3, "calm", 1, False), Case(4, "shocked", 1, True),
             Case(3, "calm", 2, True, 4), Case(4, "shocked", 2, False, 4))
    out = tmp_path_factory.mktemp("replay")
    rep = run_slice(out, cases, horizon=30, repeats=1, log=lambda *_: None)
    rep["out"] = out
    return rep


@pytest.fixture(scope="module")
def fund_rule_report(tmp_path_factory: pytest.TempPathFactory) -> dict:
    cases = (Case(3, "calm", 1, False, None, "cutoff_spill"), Case(4, "shocked", 1, True, None, "cutoff_spill"),
             Case(3, "calm", 2, True, 4, "all_asks"), Case(4, "shocked", 2, False, None, "all_asks"))
    out = tmp_path_factory.mktemp("replay-rule")
    rep = run_slice(out, cases, horizon=30, repeats=1, log=lambda *_: None)
    rep["out"] = out
    return rep


@pytest.mark.parametrize("fixture", ["slice_report", "fund_rule_report"])
def test_replay_from_world_config_is_exact(fixture: str, request: pytest.FixtureRequest) -> None:
    rep = request.getfixturevalue(fixture)
    assert len(rep["replay"]) == 4
    for r in rep["replay"]:
        assert r["exact"], r
    assert {r["case"].rsplit("-", 1)[1] for r in rep["replay"]} == {"auction", "turns"}


def test_replay_reads_the_configuration_from_the_store(slice_report: dict) -> None:
    con = store.connect()
    store.attach_views(con, slice_report["out"] / "parquet")
    tables = replay.load_tables(con, eid0(slice_report))
    assert world.config_digest(world.config_from_json(tables["world_config"][0]["config"])) == \
        tables["episodes"][0]["config_digest"]
    n_cfg, n_ep = con.execute("SELECT (SELECT count(*) FROM world_config), (SELECT count(*) FROM episodes)").fetchone()
    assert n_cfg == 4 and n_ep == 4  # four distinct worlds here; a digest is stored once


def test_replay_refuses_a_stored_config_that_does_not_match_the_digest(slice_report: dict) -> None:
    con = store.connect()
    store.attach_views(con, slice_report["out"] / "parquet")
    tables = replay.load_tables(con, eid0(slice_report))
    other = world.config_json(record.world_config(9))
    with pytest.raises(ValueError, match="digest"):
        replay.replay_episode(dict(tables, world_config=[{"config_digest": "x", "config": other}]))


def test_replay_refuses_an_episode_that_is_not_replayable(slice_report: dict) -> None:
    con = store.connect()
    store.attach_views(con, slice_report["out"] / "parquet")
    tables = replay.load_tables(con, eid0(slice_report))
    flagged = dict(tables, episodes=[dict(tables["episodes"][0], replayable=False)])
    with pytest.raises(replay.NotReplayable):
        replay.replay_episode(flagged)


def test_replay_would_notice_a_change(slice_report: dict) -> None:
    """The comparison is not vacuous: a changed recorded decision either breaks the replay or shows as a difference."""
    con = store.connect()
    store.attach_views(con, slice_report["out"] / "parquet")
    tables = replay.load_tables(con, eid0(slice_report))
    good, _ = replay.replay_episode(tables)
    recorded = {t: store.read_table(con, t, eid0(slice_report)) for t in ev.TABLES}
    assert replay.compare_rows(recorded, good) == {}
    first = tables["ordering_command"][0]
    other = next(r["producer"] for r in tables["producer_command"] if r["producer"] != first["producer"])
    bad_tables = dict(tables, ordering_command=[dict(first, producer=other)] + tables["ordering_command"][1:])
    try:
        bad, _ = replay.replay_episode(bad_tables)
    except Exception:  # the domain refuses an ineligible producer: also a detection
        return
    assert replay.compare_rows(good, bad) != {}


def test_replay_is_exact_in_another_process_with_another_hash_seed(slice_report: dict) -> None:
    """The telemetry series are built from sets, so their dict order follows the hash seed; the snapshot sorts them, and
    a replay in a process with a different seed equals the record (found by `--mode recompute` on a worker)."""
    import os
    import subprocess
    import sys

    code = ("import sys\nfrom pathlib import Path\n"
            "from tokenomics.eval.events import replay, store\n"
            "con = store.connect(); store.attach_views(con, Path(sys.argv[1]))\n"
            "eid = int(sys.argv[2])\nt = replay.load_tables(con, eid)\n"
            "r, row = replay.replay_episode(t)\n"
            "bad = replay.compare_rows({k: store.read_table(con, k, eid) for k in replay.ev.TABLES}, r)\n"
            "print('EXACT' if not bad and not replay.compare_episode_row(t['episodes'][0]['row'], row) else bad)\n")
    env = {**os.environ, "PYTHONHASHSEED": "12345", "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    res = subprocess.run([sys.executable, "-c", code, str(slice_report["out"] / "parquet"), str(eid0(slice_report))], env=env,
                         capture_output=True, text=True, timeout=120)
    assert res.stdout.strip() == "EXACT", (res.stdout, res.stderr[-500:])


# --- the acting order (DIAGNOSTICS 44) ---


def _record_one(cfg: object, turns: bool, tmp_path: Path, horizon: int = 12) -> tuple[object, int]:
    played = record.play(cfg, 1, horizon=horizon, record=True, producer_turns=turns)
    w = store.SegmentWriter(tmp_path / "seg")
    eid = record.episode_id("acting-order", "x")
    record.write_episode(w, eid, record.episode_tables(cfg, played, arm="a", world="w", world_seed=3, seed=1,
                                                       horizon=horizon, producer_turns=turns, job_key="x",
                                                       dataset="acting-order"))
    w.close()
    con = store.connect()
    store.convert(tmp_path / "seg", tmp_path / "pq", con)
    store.attach_views(con, tmp_path / "pq")
    return con, eid


@pytest.mark.parametrize("turns", [False, True])
def test_replay_acts_in_the_recorded_order_not_the_configuration_order(turns: bool, tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """The env acts in its own agent order (sorted ids); a world whose producers are configured in another order used
    to replay in the configuration's order and diverge (other order ids). Replay now follows the recorded rows."""
    cfg = record.world_config(3)
    cfg = replace(cfg, producer_configs=list(reversed(cfg.producer_configs)))
    cfg.validate()
    ids = [p.id for p in cfg.producer_configs]
    assert ids != sorted(ids)
    con, eid = _record_one(cfg, turns, tmp_path)
    recorded = {k: store.read_table(con, k, eid) for k in ev.TABLES}
    first = [r["producer"] for r in recorded["producer_command"] if r["cycle"] == 1]
    assert first == sorted(ids) and first != ids  # the env's order, not the configuration's
    tables = replay.load_tables(con, eid)
    replayed, _row = replay.replay_episode(tables)
    assert replay.compare_rows(recorded, replayed) == {}
    # the configuration order (the old replay) does not reproduce the record
    monkeypatch.setattr(replay, "_acting_order", lambda rows, key, everyone: list(everyone))
    try:
        old, _ = replay.replay_episode(tables)
    except Exception:  # noqa: BLE001 - diverging order ids end the replay with an unknown order
        return
    assert replay.compare_rows(recorded, old) != {}


def test_a_42_producer_family_world_replays_only_in_the_recorded_order(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """At 42 producers the family ids have two-digit indices: the configuration lists p0_0, p0_1, p0_2, ... while the
    env acts in sorted order p0_0, p0_1, p0_10, p0_11, ... (DIAGNOSTICS 44). The configuration order (the old event
    replay) diverges; the recorded order is exact."""
    cfg = record.world_config(3, producers=42)
    ids = [p.id for p in cfg.producer_configs]
    assert ids != sorted(ids)
    con, eid = _record_one(cfg, False, tmp_path, horizon=3)
    recorded = {k: store.read_table(con, k, eid) for k in ev.TABLES}
    first = [r["producer"] for r in recorded["producer_command"] if r["cycle"] == 1]
    assert first == sorted(ids) and first != ids
    tables = replay.load_tables(con, eid)
    replayed, _row = replay.replay_episode(tables)
    assert replay.compare_rows(recorded, replayed) == {}
    monkeypatch.setattr(replay, "_acting_order", lambda rows, key, everyone: list(everyone))
    try:
        old, _ = replay.replay_episode(tables)
    except Exception:  # noqa: BLE001 - diverging order ids end the old event replay with an unknown order
        return
    assert replay.compare_rows(recorded, old) != {}
