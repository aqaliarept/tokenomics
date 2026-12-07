"""Rebuild ruling 37 in the teacher grid (EXP-0159 attempt 4, ADR-0074): a `headroom` attempt plays four reference
members (k5_rf5x and k5_rf5x_nocap x two orderers) with the bound on every job; R is the largest of them; the K check
reads C_buy's purchases per (buyer, input, cycle) from the pinned program and finds none over K."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tokenomics.eval import rb_teacher_grid as gr


def _rows(units: dict[str, list[float]]) -> list[dict]:
    return [{"job_id": f"{a}|w{i}|1", "arm": a, "world": f"w{i}", "episode": 1, "units": u, "dead": False, "held": 1.0,
             "solve_s": 1.0, "unsolved": 0, "replenish_edge_asks": 0, "replenish_edge_units": 0}
            for a, us in units.items() for i, u in enumerate(us)]


def test_r_is_the_largest_of_the_capped_and_uncapped_members() -> None:
    base = [100.0, 200.0, 300.0]
    units = {"ref:makeable_split": base, "ref:mww_keyed": [u - 50 for u in base],
             "ref:nocap:makeable_split": [u + 40 for u in base], "ref:nocap:mww_keyed": [90.0, 260.0, 280.0]}
    for rule, h, w in gr.GRID:
        units[gr.combo_arm(rule, h, w)] = [u + 30 for u in base]
    doc = gr.choice(_rows(units))
    assert doc["R_mean"] == pytest.approx((140 + 260 + 340) / 3)
    assert doc["refs"]["ref:nocap:makeable_split"]["sets_R"] == 2 and doc["refs"]["ref:nocap:mww_keyed"]["sets_R"] == 1
    t = doc["table"][gr.combo_arm("mean", 5, 0.5)]
    assert t["vs_R"]["mean"] == pytest.approx(30 - (40 + 60 + 40) / 3) and t["edge"]["asks"] == 0
    # capped-only rows (every earlier attempt): no members table, no edge cells
    old = gr.choice([r for r in _rows(units) if not r["arm"].startswith("ref:nocap:")])
    assert "refs" not in old


def test_capped_neutrality_compares_the_capped_members_only() -> None:
    ref = _rows({"ref:makeable_split": [100.0, 200.0], "ref:mww_keyed": [90.0, 150.0]})
    mine = ref + _rows({"ref:nocap:makeable_split": [500.0, 600.0]})
    assert gr.capped_neutrality(mine, ref) == {"n": 4, "equal": 4, "differ": [], "holds": True}
    moved = [dict(r, units=r["units"] + 1) if r["arm"] == "ref:mww_keyed" and r["world"] == "w1" else r for r in mine]
    nd = gr.capped_neutrality(moved, ref)
    assert not nd["holds"] and nd["differ"] == ["ref:mww_keyed|w1|1"]


def test_a_headroom_attempt_carries_the_bound_and_plays_four_members(tmp_path: Path) -> None:
    (tmp_path / "grid").mkdir()
    (tmp_path / "grid" / "spec.json").write_text(json.dumps({"replenish_bound": gr.HEADROOM}))
    js = gr.jobs_for("grid", tmp_path, 1, 12, 0, "all", refs_only=True)
    assert sorted(j["arm"] for j in js) == ["ref:makeable_split", "ref:mww_keyed", "ref:nocap:makeable_split",
                                            "ref:nocap:mww_keyed"]
    assert all(j["bound"] == gr.HEADROOM for j in js)
    (tmp_path / "grid" / "spec.json").write_text(json.dumps({}))
    js = gr.jobs_for("grid", tmp_path, 1, 12, 0, "all", refs_only=True)
    assert sorted(j["arm"] for j in js) == ["ref:makeable_split", "ref:mww_keyed"] and not any("bound" in j for j in js)


def test_the_k_check_reads_c_buys_purchases_from_the_pinned_program() -> None:
    """`c_buy_keys.bought_by_key` solves the pinned C_buy and labels its input columns: its value equals
    `plan_ceiling.solve`'s, and the purchases it reads are at most what the program buys."""
    pytest.importorskip("scipy")
    from tokenomics.eval import plan_ceiling as pc
    from tokenomics.eval.c_buy_keys import bought_by_key, k_check
    from tokenomics.eval.baselines import producing_policy
    from tokenomics.eval.routing_audit import ordering_policy
    from tokenomics.env.producer_turns import default_accept_policy, default_fund_policy
    from tokenomics.eval.runner import run_episode
    from tokenomics.train import rb_imitation as ri
    from tokenomics.train import rb_worlds as rw

    e = next(x for x in rw.train_list() if x.size == 12)
    job = gr._job(e, 12, "kcheck:makeable_split", bound=gr.HEADROOM)
    env = gr._env_for(job)
    obs = pc.PlanObserver()
    obs.attach(env)
    run_episode(env, producing_policy(ri.TEACHER_PRODUCER), ordering_policy("makeable_split"), seed=job["episode"],
                action_seed=None, fund_policy=default_fund_policy, accept_policy=default_accept_policy)
    play = obs.play()
    value, bought = bought_by_key(obs.world, play)
    assert value == pytest.approx(pc.solve(obs.world, play, pc.C_BUY).value, rel=1e-6)
    assert bought and all(v > 0 for v in bought.values())
    kc = k_check(bought, env.spec_.max_replenish, 64)
    assert kc["keys"] == len(bought) and kc["over_k"] == 0 and kc["max_over_cap"] >= kc["p99_over_cap"]
    assert k_check({("b", 1, 1): 700.0}, {"b": 10}, 64)["over_k"] == 1


def test_each_read_derives_under_the_rule_recorded_in_its_choice(tmp_path: Path) -> None:
    """The superviser (2026-12-07): a choice.json carries its tie rule's version (absent = ruling 29's form), and the
    recompute derives it under that rule, so a superseded record still gives MATCH."""
    base = [100.0, 200.0, 300.0]
    units = {"ref:makeable_split": base, "ref:mww_keyed": base}
    for rule, h, w in gr.GRID:
        units[gr.combo_arm(rule, h, w)] = [u + 10 for u in base]
    r29, r34 = gr.choice(_rows(units), "all", gr.RULE_R29), gr.choice(_rows(units), "all", gr.RULE_R34)
    assert "rule_version" not in r29 and "ahead_of_R" not in r29["table"][gr.combo_arm("mean", 5, 0.5)]
    assert r34["rule_version"] == gr.RULE_R34 and r34["table"][gr.combo_arm("mean", 5, 0.5)]["ahead_of_R"] == 3
    assert r29["rule"] == gr.RULE_TEXT[gr.RULE_R29] and "ruling 34" in r34["rule"]
    (tmp_path / "grid").mkdir()
    (tmp_path / "grid" / "spec.json").write_text(json.dumps({"t_subset": "all"}))
    (tmp_path / "grid" / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows(units)))
    for doc in (r29, r34):
        (tmp_path / "grid" / "choice.json").write_text(json.dumps(doc))
        assert gr._derive("grid", tmp_path) == doc
