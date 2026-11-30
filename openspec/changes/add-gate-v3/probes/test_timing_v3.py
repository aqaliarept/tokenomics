"""The 14.2 timing tooling under the registry's fund rule (add-gate-v3 R1 / R4): a timing line of
another rule (5.2's untagged lines are today's rule) never prices a `spend_cutoff` estimate, the
probe writes a rule's lines to a file of their own, and every producer of the 110-member draft is
priced at a timed member of its own class. Run from `/srv/research/tokenomics/tokenomics`:

    ../.venv/bin/python -m pytest -q ../openspec/changes/add-gate-v3/probes/test_timing_v3.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extrapolate_screen_v3 as ex  # noqa: E402
import timing_screen_v3 as ts  # noqa: E402

DRAFTS = Path(__file__).resolve().parent.parent / "drafts"


def _line(world: str, member: str, seconds: float, rule: str | None = "spend_cutoff",
          **extra: object) -> dict:
    d = {"world": world, "member": member, "seconds": seconds, "horizon": 100, "tag": "",
         "failure": None, **extra}
    if rule is not None:
        d["fund_mechanism"] = rule
    return d


def _write(path: Path, lines: list[dict]) -> Path:
    path.write_text("".join(json.dumps(d) + "\n" for d in lines))
    return path


def test_an_untagged_old_line_never_prices_a_spend_cutoff_estimate(tmp_path: Path) -> None:
    old = _line("dev-ws_wide-42-calm-01", "entity_planner/round_robin", 1.0, rule=None)
    new = _line("dev-ws_wide-42-calm-01", "entity_planner/round_robin", 9.0)
    for lines in ([old, new], [new, old], [old]):
        with pytest.raises(ValueError, match="mixed-rule input"):
            ex.load_timings(_write(tmp_path / "t.jsonl", lines), "spend_cutoff")
    assert ex.load_timings(_write(tmp_path / "t.jsonl", [new]), "spend_cutoff") == {
        ("dev-ws_wide-42-calm-01", "entity_planner/round_robin"): 9.0}


def test_the_recorded_52_file_is_refused_for_spend_cutoff() -> None:
    with pytest.raises(ValueError, match="mixed-rule input"):
        ex.load_timings(ex.TIMINGS, "spend_cutoff")
    assert ex.load_timings(ex.TIMINGS, None)  # still today's rule's record


def test_the_probe_writes_a_rule_to_its_own_file() -> None:
    assert ts.out_for(None) == ts.OUT == ex.TIMINGS
    assert ts.out_for("spend_cutoff").name == "timing_screen_v3_spend_cutoff.jsonl"


def test_every_draft_producer_is_priced_at_a_timed_member_of_its_own_class() -> None:
    from tokenomics.eval.roster import load_roster

    draft = load_roster(DRAFTS / "roster_v3_draft.json")
    timed = set(ts.CLASS_MEMBERS)
    for m in draft.members:
        want = ex.class_members(m.producing, m.ordering)
        assert set(want) <= timed, m.id
        assert all(w.split("/")[0] == m.producing for w in want), m.id  # never another producer
    for p in ("entity_planner_buyahead_k4", "entity_planner_buyahead_k5_rf5"):
        assert ex.class_members(p, "round_robin") == (f"{p}/round_robin",
                                                      f"{p}/makeable_weighted_whole")
        assert ex.class_members(p, "obs_price") == (f"{p}/proportional", f"{p}/makeable_split")


def test_a_missing_class_timing_is_refused_not_priced_at_another_member() -> None:
    t = {("w", "entity_planner/round_robin"): 1.0, ("w", "entity_planner/makeable_weighted_whole"): 2.0}
    assert ex.price("w", "entity_planner", "random_whole", t, "class") == 2.0
    with pytest.raises(ValueError, match="no timing for class member"):
        ex.price("w", "entity_planner_buyahead_k5_rf5", "round_robin", t, "class")
    with pytest.raises(ValueError, match="no timings for world"):
        ex.price("v", "entity_planner", "round_robin", t, "class")


def test_a_line_of_the_other_delivery_rule_is_refused(tmp_path: Path) -> None:
    """14.3: lines record the partial-delivery rule beside the fund mechanism; an estimate for one delivery rule
    refuses a file holding a line of the other (14.2's lines carry no key: all-or-nothing)."""
    aon = _line("dev-ws_wide-42-calm-01", "entity_planner/round_robin", 1.0)
    bp = _line("dev-ws_wide-42-calm-01", "entity_planner/round_robin", 2.0, partial_delivery="by_part")
    for lines in ([aon, bp], [bp, aon]):
        with pytest.raises(ValueError, match="mixed-rule input"):
            ex.load_timings(_write(tmp_path / "t.jsonl", lines), "spend_cutoff", "by_part")
    assert ex.load_timings(_write(tmp_path / "t.jsonl", [bp]), "spend_cutoff", "by_part")
    assert ex.load_timings(_write(tmp_path / "t.jsonl", [aon]), "spend_cutoff", None)
    with pytest.raises(ValueError, match="mixed-rule input"):
        ex.load_timings(_write(tmp_path / "t.jsonl", [bp]), "spend_cutoff", None)


def test_the_probe_writes_each_delivery_rule_to_its_own_file() -> None:
    assert ts.out_for("spend_cutoff", "by_part").name == "timing_screen_v3_spend_cutoff_by_part.jsonl"
    assert ts.out_for("spend_cutoff", "all_or_nothing").name == "timing_screen_v3_spend_cutoff_all_or_nothing.jsonl"
    assert ts.out_for("spend_cutoff") == ts.out_for("spend_cutoff", None) != ts.out_for("spend_cutoff", "by_part")
