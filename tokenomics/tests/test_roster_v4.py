"""Roster v4's draft (add-gate-v4 D3, task 1.3): gate v3's frozen roster (H36) plus the 11 uncapped members (U11);
wave 2 = the wave-1 winners at 12, H36 and U4 (`never-argmax-two-wave-v4`); the keyed router `mww_keyed` plays through
`eval/gate_v4.py` with the job's draw key. Roster v3 and its draft are unchanged."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tokenomics.eval import gate_cli as g
from tokenomics.eval import registry as R
from tokenomics.eval import roster as ro
from tokenomics.eval.roster import DevRow

V4_DRAFT_HASH = "80c838b73bb707f1046df68d4d24c4536d8fc29b128bf577c5935b76916c0b6c"
V4_DRAFT = Path(__file__).resolve().parents[2] / "experiments/EXP-0180-gate-v4-rejudge/artifacts/worlds_v4_draft.json"
V3_DRAFT_HASH = "142f6375aca54534fda14425c14ce1a308e3a67e48f28876dbe0611216278435"


@pytest.fixture(scope="module")
def v4() -> ro.Roster:
    return ro.build_roster_v4()


def test_the_draft_is_h36_plus_u11(v4: ro.Roster) -> None:
    h36 = ro.load_roster(ro.ROSTER_V3)
    assert v4.version == V4_DRAFT_HASH and v4.name == "roster-v4" and not v4.frozen and v4.pruning is None
    assert len(v4.members) == 47 and set(v4.member_ids) == set(h36.member_ids) | set(ro.U11)
    assert {m.id for m in v4.members if m.random} == {m.id for m in h36.members if m.random} | {
        f"{ro.K5X_NOCAP}/random", f"{ro.K5X_NOCAP}/mww_keyed", f"{ro.K5X}/mww_keyed"}
    assert set(ro.U4) <= set(v4.member_ids)
    assert ro.roster_from_dict(json.loads(v4.to_json())).version == V4_DRAFT_HASH


def test_roster_v3_is_unchanged() -> None:
    assert ro.build_roster_v3().version == V3_DRAFT_HASH
    v3 = ro.load_roster(ro.ROSTER_V3)
    assert ro.ROSTER_V3.read_text() == v3.to_json()
    assert not any(m.ordering in ro.KEYED_ORDERING for m in v3.members)


def _rows(roster: ro.Roster, winners: dict[tuple[str, int], str]) -> list[DevRow]:
    """One 12-producer development episode per key; its winner scores 2, every other member 1."""
    return [DevRow(w, "development", 12, ep, mid, 2.0 if mid == win else 1.0)
            for (w, ep), win in winners.items() for mid in roster.member_ids]


def test_wave2_is_winners_h36_and_u4(v4: ro.Roster) -> None:
    h36 = set(ro.load_roster(ro.ROSTER_V3).member_ids)
    winner_u = f"{ro.K5X_NOCAP}/even_split"  # an uncapped member outside U4 that sets a baseline at 12
    rows = _rows(v4, {("w12-a", 1): winner_u, ("w12-b", 2): f"{ro.K5X}/makeable_split"})
    always = ro.wave2_always_v4(v4)
    w2 = ro.wave2_members(v4, rows, always, planner_always=False)
    assert set(w2) == h36 | set(ro.U4) | {winner_u}
    assert not set(w2) & (set(ro.U11) - set(ro.U4) - {winner_u})  # the other uncapped members stop at 12
    w2_rows = [DevRow("w42", "development", 42, 3, mid, 2.0 if mid == ro.U4[0] else 1.0) for mid in w2]
    pruned = ro.prune_two_wave(v4, rows, w2_rows, w2, always, planner_always=False)
    assert pruned.pruning.rule == ro.NEVER_ARGMAX_TWO_WAVE_V4_RULE  # type: ignore[union-attr]
    assert set(pruned.member_ids) == {winner_u, f"{ro.K5X}/makeable_split", ro.U4[0]}


def test_wave2_refuses_a_roster_without_its_always_members(v4: ro.Roster) -> None:
    cut = replace(v4, members=tuple(m for m in v4.members if m.id != ro.U4[-1]))
    with pytest.raises(ValueError, match="lacks wave-2 members"):
        ro.wave2_always_v4(cut)


def test_a_keyed_member_plays_with_its_draw_key() -> None:
    v3 = R.load_registry(R.REGISTRY_V3)
    e = next(x for x in R.draft_worlds_v4(v3).entries if x.size == 12 and x.family == "ws_loaded"
             and x.status == "gate")
    member = ro.Roster(name="t", replicates=2, members=(
        ro.RosterMember(ro.K5X_NOCAP, "mww_keyed", ro.JOINT_STACK, True),))
    jobs = [j for j in g.build_jobs([replace(e, episode_seeds=e.episode_seeds[:1])], member, None)
            if j["subject"] != g.CANDIDATE]
    assert [j["replicate"] for j in jobs] == [0, 1]
    g._worker_init(6, None, None)
    rows = [g.run_job(j) for j in jobs]
    assert all("check" not in r for r in rows), rows
    again = g.run_job(jobs[0])
    assert again == rows[0]  # the key, not a process RNG, decides the draws


def test_a_dry_run_cut_of_the_v4_roster_plans_wave_two(v4: ro.Roster) -> None:
    """The CLI names a roster it cuts `<name>-dry-run`; W2 then takes the always-members the cut kept. A cut that keeps
    the real name is refused (a real screen never runs a cut roster)."""
    scope = R.load_registry(V4_DRAFT)
    cut = replace(v4, name="roster-v4-dry-run", members=v4.members[:3])
    plan = g.plan_v3(scope, cut, [])
    assert set(plan.always) <= set(cut.member_ids)
    with pytest.raises(ValueError, match="lacks wave-2 members"):
        g.plan_v3(scope, replace(v4, members=v4.members[:3]), [])

