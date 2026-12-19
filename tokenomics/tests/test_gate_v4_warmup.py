"""add-gate-v4 D9 (task 6.1; ADR-0078): a set with a warm-up W reads every unit measure on the consumer orders placed
after cycle W. The observer's counts equal the env's whole-episode statistics (W = 0), on both delivery rules; a job
of a set with W carries the cells; the report reads them (two candidates equal after W and different before read the
same verdict, the start reported); a mixed set is refused; sets without W are unchanged (EXP-0181's recompute
MATCH)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tokenomics.eval import gate as G
from tokenomics.eval import gate_cli as g
from tokenomics.eval import registry as R
from tokenomics.eval import warmup as WU
from tokenomics.eval.roster import Roster, RosterMember

REPO = Path(__file__).resolve().parents[2]
# inputs named literally (the suite selector ships their LFS content to a worker)
REP12 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts/rep12"
REP12_EPISODES = REP12 / "episodes.csv"
REP12_SPEC = REP12 / "spec.json"
REP12_VERDICT = REP12 / "verdict.json"
S6 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt"
S6_HEAD = REPO / "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt"

ONE = Roster(name="t-roster", replicates=1, members=(
    RosterMember("entity_planner_buyahead_k5_rf5_ex", "makeable_split", "joint_stack", False),))
MEMBER = ONE.member_ids[0]
SCREENED = "0" * 64


def _params(w: int | None) -> G.SideEffectParams:
    return G.SideEffectParams(x=None, y=None, version="t", name="side-effect-params-v4", screened_on=SCREENED,
                              families=(("ws_loaded", 0.5, 0.5),), full_orders_margin=0.95,
                              run_down_margin=0.95, worst_fill_margin=0.95, run_down_measure=G.WORKING_CAPACITY,
                              warmup_cycles=w)


def _row(world: str, regime: str, subject: str, after: int, start: int, w: int | None = 30) -> G.EpisodeRow:
    """A row of 100 ordered units after W and 40 in the start; `after` / `start` delivered."""
    cells = {} if w is None else dict(
        warmup_cycles=w, aw_ordered_units=100, aw_units=after, aw_orders_placed=10, aw_orders_full=after // 10,
        aw_orders_partial=0, aw_partial_units=0, aw_fill_rate={"c0": after / 100}, start_ordered_units=40,
        start_units=start, pre_ordered_units=20, pre_units=min(start, 20))
    return G.EpisodeRow(world=world, size=12, regime=regime, episode=0, subject=subject, replicate=0,
                        units=float(after + start), dead=False, demand_digest="d", r_start=1.0, r_end=1.0,
                        consumer_fill_rate={"c0": (after + start) / 140}, ordered_units=140.0,
                        fulfilled_units=float(after + start), orders_placed=14, orders_full=(after + start) // 10,
                        orders_partial=0, partial_units=0, working_end=1000, working_projected=1000, **cells)


def _rows(cand_start: int) -> list[G.EpisodeRow]:
    out = []
    for world, regime in (("w-calm", "calm"), ("w-shocked", "shocked")):
        out += [_row(world, regime, G.CANDIDATE, 100, cand_start), _row(world, regime, MEMBER, 90, 40)]
    return out


def _report(rows: list[G.EpisodeRow], w: int | None) -> G.GateReport:
    return G.compute_report(rows, ONE, _params(w), "t-registry", gate_sizes=(12,),
                            world_family={"w-calm": "ws_loaded", "w-shocked": "ws_loaded"})


def test_the_start_does_not_decide() -> None:
    a, b = _report(_rows(cand_start=0), 30), _report(_rows(cand_start=40), 30)
    da, db = a.to_dict(), b.to_dict()
    sa, sb = da.pop("start"), db.pop("start")
    assert da == db  # every clause and the verdict equal: 100 / 90 after W on both
    assert a.overall == G.ACCEPT
    assert sa["cells"]["12:calm"]["subjects"][G.CANDIDATE]["start_fill"] == 0.0  # the starts reported, apart
    assert sb["cells"]["12:calm"]["subjects"][G.CANDIDATE]["start_fill"] == 1.0
    assert sa["cells"]["12:calm"]["best_member_start_fill"] == 1.0
    whole = _report(_rows(cand_start=0), None)  # without W the start counts: 100 against the member's 130
    assert whole.overall == G.REJECT and "start" not in whole.to_dict()


def test_the_rising_flag() -> None:
    rows = [replace(r, aw_units=97, aw_fill_rate={"c0": 0.97}, pre_units=15) if r.subject == G.CANDIDATE else r
            for r in _rows(cand_start=40)]
    start = _report(rows, 30).start
    assert start["rising"] == ["12:calm|candidate", "12:shocked|candidate"]  # 0.97 after W, 0.75 before
    assert start["pre_block"] == [16, 30]


def test_rows_without_the_cells_are_refused_under_w() -> None:
    rows = [_row("w-calm", "calm", G.CANDIDATE, 100, 0, w=None), _row("w-calm", "calm", MEMBER, 90, 40)]
    with pytest.raises(ValueError, match="no after-warm-up cells|no such cells"):
        _report(rows, 30)
    with pytest.raises(ValueError, match="counted after cycle 20"):
        G.after_warmup(_row("w", "calm", MEMBER, 90, 40, w=20), 30)


def test_csv_round_trip_and_rows_without_w_unchanged() -> None:
    rows = _rows(cand_start=0)
    assert G.rows_from_csv(G.rows_to_csv(rows)) == rows
    plain = _row("w", "calm", MEMBER, 90, 40, w=None)
    assert not set(G.AFTER_COLUMNS) & set(G.row_to_dict(plain))
    assert "aw_units" not in G.rows_to_csv([plain]).splitlines()[0]
    with pytest.raises(ValueError, match="after-warm-up cells"):
        replace(rows[0], aw_units=None)


def test_files_record_w_and_a_mixed_set_is_refused() -> None:
    v3p = G.load_side_effect_params(R.REGISTRY_V3.parent / "side_effect_params_v3.json")
    assert v3p.warmup_cycles is None
    d = json.loads((R.REGISTRY_V3.parent / "side_effect_params_v3.json").read_text())
    d.pop("content_hash")
    d[G.WARMUP_FIELD] = 30
    d["content_hash"] = G.content_hash(d)
    assert G.params_from_dict(d).warmup_cycles == 30
    v3 = R.load_registry(R.REGISTRY_V3)
    assert v3.warmup_cycles is None and "warmup_cycles" not in v3.payload()
    w = replace(v3, warmup_cycles=30)
    assert w.payload()["warmup_cycles"] == 30 and w.version != v3.version
    assert all(e.warmup_cycles == 30 for e in w.entries)
    assert R.registry_from_dict(json.loads(w.to_json())).warmup_cycles == 30
    assert g.warmup_problem(v3, v3p) is None
    msg = g.warmup_problem(w, v3p)
    assert msg is not None and "registry 'worlds-v3'" in msg and "parameters" in msg
    with pytest.raises(ValueError, match="int >= 1"):
        _params(0)


@pytest.fixture(scope="module")
def v3() -> R.Registry:
    return R.load_registry(R.REGISTRY_V3)


def _first(reg: R.Registry, family: str = "ws_loaded") -> R.WorldEntry:
    e = next(x for x in reg.entries if x.size == 12 and x.family == family and x.status == "gate")
    return replace(e, episode_seeds=e.episode_seeds[:1])


@pytest.mark.parametrize("which", ["by_part", "all_or_nothing", "shocked", "s6"])
def test_the_observer_equals_the_env_statistics(which: str, v3: R.Registry, monkeypatch: pytest.MonkeyPatch) -> None:
    """With W = 0 the counts equal the env's whole-episode statistics, delivered parts counting (v4 rules), on an
    all-or-nothing world (registry v2), on a shocked v4 world and on `s6`'s rebuilt path (producer turns, its accept
    head, the joint stack); a job of a set with W carries the cells, start + after = the whole."""
    pair = None
    if which == "all_or_nothing":
        entry = _first(R.load_registry(R.DEFAULT_REGISTRY), "sparse_wide")
    elif which == "shocked":
        entry = next(replace(x, episode_seeds=x.episode_seeds[:1]) for x in R.draft_worlds_v4(v3).entries
                     if x.size == 12 and x.regime == "shocked" and x.status == "gate")
    else:
        entry = _first(R.draft_worlds_v4(v3))
    if which == "s6":
        for f in (S6, S6_HEAD):
            if f.read_bytes()[:40].startswith(b"version https://git-lfs"):
                pytest.skip(f"{f.name} is an LFS pointer here")
        pair = (str(S6), str(S6_HEAD))
        (job,) = [j for j in g.build_jobs([entry], ONE, g.REBUILT) if j["subject"] == G.CANDIDATE]
    else:
        (job,) = g.build_jobs([entry], ONE, None)
    seen: list[WU.WarmupObserver] = []
    orig = WU.WarmupObserver.attach.__func__  # type: ignore[attr-defined]
    monkeypatch.setattr(WU.WarmupObserver, "attach", classmethod(lambda cls, env: seen.append(orig(cls, env))
                                                                 or seen[-1]))
    g._init_worker(14, None, None, pair) if pair else g._worker_init(14, None, None)
    d = g.run_job(job | {G.WARMUP_FIELD: 5})
    assert "check" not in d, d
    row = G.row_from_dict(d)
    c0 = seen[0].cells(0)
    assert c0["aw_ordered_units"] == row.ordered_units and c0["aw_units"] == row.fulfilled_units == row.units
    assert {k: v for k, v in c0["aw_fill_rate"].items()} == dict(row.consumer_fill_rate)
    if which != "all_or_nothing":  # every v4 world is by_part
        assert (c0["aw_orders_placed"], c0["aw_orders_full"], c0["aw_orders_partial"], c0["aw_partial_units"]) == (
            row.orders_placed, row.orders_full, row.orders_partial, row.partial_units)
    else:
        assert row.orders_placed is None and c0["aw_orders_partial"] == 0
    assert row.warmup_cycles == 5 and row.aw_units + row.start_units == row.fulfilled_units
    assert row.aw_ordered_units + row.start_ordered_units == row.ordered_units
    assert row.pre_ordered_units == row.start_ordered_units  # W = 5: cycles W - 14 .. W are the whole start
    end = seen[0].cells(14)
    assert end["aw_ordered_units"] == 0 and end["start_units"] == row.fulfilled_units


def test_jobs_of_a_set_with_w_carry_it(v3: R.Registry) -> None:
    w = replace(R.draft_worlds_v4(v3), warmup_cycles=30)
    (job,) = g.build_jobs([_first(w)], ONE, None)
    assert job[G.WARMUP_FIELD] == 30
    (plain,) = g.build_jobs([_first(R.draft_worlds_v4(v3))], ONE, None)
    assert G.WARMUP_FIELD not in plain


def test_a_recorded_v4_era_report_recomputes_unchanged(tmp_path: Path) -> None:
    for p in (REP12_EPISODES, REP12_SPEC, REP12_VERDICT):
        if p.read_bytes()[:40].startswith(b"version https://git-lfs"):
            pytest.skip(f"{p.name} is an LFS pointer here")
    out = tmp_path / "rep12"
    out.mkdir()
    for p in REP12.iterdir():
        if p.is_file():
            (out / p.name).write_bytes(p.read_bytes())
    assert g.main(["--mode", "recompute", "--out-dir", str(out)]) == 0


def test_a_deep_copy_of_an_observed_system_is_refused(v3: R.Registry) -> None:
    import copy

    from tokenomics.eval.joint_stack import joint_stack_env

    env = joint_stack_env(_first(R.draft_worlds_v4(v3)).config(), 4)
    WU.WarmupObserver.attach(env)
    env.reset(seed=1)
    fork = copy.deepcopy(env.system)
    with pytest.raises(RuntimeError, match="deep copy of a system the warm-up observer counts"):
        fork.complete_cycle()


def test_the_block_cells(tmp_path: Path) -> None:
    """add-gate-v4 ruling 17: a row of a set with W carries the units ordered and delivered of the orders placed in
    cycles 31-50, 51-75 and 76-100; at horizon 100 with W = 30 they add up to the after-W cells; they equal the event
    query (`fill_by_placement_v2.sql` through `gate_events.unit_problems`); a row without them reads and writes as
    before; the rising flag reads from them."""
    from tokenomics.eval import gate_events as ge
    from tokenomics.eval import gate_v4_labeller as LB
    from tokenomics.eval import gate_v4_probe as PR
    from tokenomics.eval.events import store

    reg = R.load_registry(R.REGISTRY_V4_DRAFT)
    assert reg.version == R.REGISTRY_V4_DRAFT_VERSION and reg.warmup_cycles == 30
    entry = next(replace(e, episode_seeds=e.episode_seeds[:1]) for e in reg.entries
                 if e.family == "ws_heavy" and e.size == 12 and e.regime == "calm" and e.status == "gate")
    member = next(m for m in ONE.members)
    (job,) = g.build_jobs([entry], ONE, None)
    job = job | {"arm": member.producing, "key": LB.key_of(job)}
    out = tmp_path / "rec"
    (out / "events").mkdir(parents=True)
    g._worker_init(100, None, None)
    r = PR.play((job, str(out), "t-blocks"))
    assert "row" in r, r
    row = G.row_from_dict(r["row"])
    assert G.has_blocks(row) and G.has_after_warmup(row)
    assert row.b31_50_units + row.b51_75_units + row.b76_100_units == row.aw_units
    assert row.b31_50_ordered + row.b51_75_ordered + row.b76_100_ordered == row.aw_ordered_units
    assert G.row_from_dict(G.row_to_dict(row)) == row and list(G.row_to_dict(row))[-6:] == list(G.BLOCK_COLUMNS)
    con = store.connect(memory="1GB")
    LB._close(out, con, [r["es_episode_id"]], lambda s: None)
    ge.finish(out, con, "", "t-blocks")
    assert ge.unit_problems(out, con, [row], "t-blocks", (12,)) == []
    bad = replace(row, b51_75_units=row.b51_75_units - 1 if row.b51_75_units else 0, b51_75_ordered=row.b51_75_ordered + 1)
    assert ge.unit_problems(out, con, [bad], "t-blocks", (12,))
    assert G.block_sum_problem(row, 100) is None and G.block_sum_problem(bad, 99) is None  # only W 30 at 100
    assert G.block_sum_problem(replace(row, b51_75_units=(row.b51_75_units or 0) + 1), 100)  # the 9.1 review
    fills = G.block_fills(row)
    assert fills is not None and len(fills) == 3
    plain = replace(row, **{c: None for c in G.BLOCK_COLUMNS})
    assert not G.has_blocks(plain) and G.block_fills(plain) is None and G.is_rising([plain]) is None
    assert not any(c in G.row_to_dict(plain) for c in G.BLOCK_COLUMNS)
    with pytest.raises(ValueError, match="block cells"):
        replace(plain, b31_50_ordered=3)
