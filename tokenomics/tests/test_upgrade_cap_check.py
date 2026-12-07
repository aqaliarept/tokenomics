"""Rebuild ruling 43's check: the variant member (`k5_rf3x_nocap`, no upgrade refusal), its `ref:` arm, the pinned
decision rule (ahead = d > 3 SE over worlds, working capacity not lower, deaths not worse) and the neutrality check."""

from __future__ import annotations

from tokenomics.eval import baselines as bl
from tokenomics.eval import rb_teacher_grid as gr
from tokenomics.eval import upgrade_cap_check as uc


def test_the_variant_is_rf3_at_k5_with_the_present_wrappers() -> None:
    p, orderer = gr._ref_policy(f"{gr.RF3NOCAP}mww_keyed")
    assert p is bl.producing_policy(bl.K5_RF3X_NOCAP) and orderer == "mww_keyed"
    assert gr._ref_policy(f"{gr.NOCAP}mww_keyed")[0] is bl.producing_policy(bl.K5_RF5X_NOCAP)
    assert hasattr(bl.EXTRA_PRODUCING["entity_planner_buyahead_k5_rf5"], "upgrades_blocked")  # rf5 refuses, counted


def _rows(d: list[float], cap_v: float = 1000.0, dead_v: bool = False) -> tuple[list[dict], list[dict], dict]:
    rows, ref = [], {}
    for i, x in enumerate(d):
        w, ep = f"w{i}", i
        for a in uc.PRESENT:
            u = 1000.0 if a == "ref:nocap:makeable_split" else 900.0
            r = {"job_id": f"{a}|{w}|{ep}", "arm": a, "world": w, "episode": ep, "units": u, "dead": False,
                 "r_end": 0.9, "held": 1.0, "cap_end": 1000.0, "applied": {"upgrade": 10}, "upgrades_dropped": 3}
            rows.append(r)
            ref[r["job_id"]] = dict(r)
        for a in uc.VARIANT:
            rows.append({"job_id": f"{a}|{w}|{ep}", "arm": a, "world": w, "episode": ep,
                         "units": 1000.0 + x if a.endswith("makeable_split") else 800.0, "dead": dead_v,
                         "r_end": 0.8, "held": 1.0, "cap_end": cap_v, "applied": {"upgrade": 40}, "upgrades_dropped": 0})
        ref[f"{uc.TEACHER}|{w}|{ep}"] = {"units": 1100.0}
    return rows, [{"job_id": r["job_id"]} for r in rows], ref


def test_ahead_needs_all_three_clauses() -> None:
    rows, plan, ref = _rows([50.0, 55.0, 60.0, 52.0])
    d = uc.reading(rows, plan, ref)
    assert d["status"] == "valid" and d["reading"] == uc.AHEAD and d["upgrades_dropped_total"]["ref:mww_keyed"] == 12
    assert uc.reading(*_rows([50.0, 55.0, 60.0, 52.0], cap_v=900.0))["failing"] == ["working capacity not lower"]
    assert uc.reading(*_rows([50.0, 55.0, 60.0, 52.0], dead_v=True))["failing"] == ["deaths not worse"]
    assert uc.reading(*_rows([50.0, -55.0, 60.0, -52.0]))["reading"] == uc.NOT_AHEAD


def test_a_present_row_that_differs_from_attempt_4_is_invalid() -> None:
    rows, plan, ref = _rows([50.0, 55.0])
    rows[0] = dict(rows[0], units=rows[0]["units"] + 1)
    d = uc.reading(rows, plan, ref)
    assert d["status"] == "invalid" and "units" in d["invalid"][0]
