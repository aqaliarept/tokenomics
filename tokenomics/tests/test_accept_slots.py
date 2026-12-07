"""The accept turn's slot counts as a setting (rebuild ruling 41; add-sized-investments D12 as the form): unset is
today's action and every digest; set (larger counts only), a list that fits the default slots decodes the same, the
lists past today's slots are listed instead of declined or kept in default order, and the default accept policy stays
exact; an action encoded for other slots is refused."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tokenomics.domain.config import DEFAULT_ACCEPT_SLOTS, load_config, validate_accept_slots
from tokenomics.domain.producing_agent import K_BID, K_PEND, K_RES, _Reservation
from tokenomics.env import producer_turns as pt
from tokenomics.env.spaces import build_spec
from tokenomics.eval.routing_audit import config_digest

from test_producer_turns import _many_reservations, _result, bid, producer

REPO = Path(__file__).resolve().parents[2]
PHASE1 = REPO / "tokenomics" / "tokenomics" / "config" / "phase1.json"
RAISED = (128, 96, 96)


def _cfg(tmp_path: Path, slots: object = None) -> object:
    d = json.loads(PHASE1.read_text())
    if slots is not None:
        d["acceptSlots"] = slots
    p = tmp_path / "w.json"
    p.write_text(json.dumps(d))
    return load_config(p)


def test_unset_and_explicit_default_are_today(tmp_path: Path) -> None:
    base = _cfg(tmp_path)
    explicit = _cfg(tmp_path, list(DEFAULT_ACCEPT_SLOTS))
    assert base.accept_slots is None and explicit.accept_slots is None
    assert config_digest(base) == config_digest(explicit)
    spec = build_spec(base)
    assert spec.accept_slots is None and pt.accept_slots(spec) == (K_BID, K_RES, K_PEND)
    assert pt.accept_action_space(spec).shape == (pt.ACCEPT_ACTION_DIM,)
    raised = _cfg(tmp_path, list(RAISED))
    assert raised.accept_slots == RAISED and config_digest(raised) != config_digest(base)
    rs = build_spec(raised)
    assert pt.accept_action_space(rs).shape == (2 * 128 + 96 + 96,)
    assert pt.accept_obs_space(rs).shape[0] == 128 * pt.BID_DIM + 192 * pt.CLAIM_DIM + pt.ACC_GLOBAL_DIM


@pytest.mark.parametrize("bad", [(32, 48, 48), (64, 48), (128, 96, 96.5)])
def test_counts_below_the_default_or_malformed_are_refused(bad: tuple) -> None:
    from tokenomics.domain.config import Configuration

    cfg = replace(load_config(PHASE1), accept_slots=bad)
    with pytest.raises(ValueError):
        validate_accept_slots(cfg)
    assert isinstance(Configuration, type)


def test_raised_slots_list_the_bids_today_declines() -> None:
    p = producer(10_000)
    p.place_bids([bid(1, 10 + i, f"o{i}") for i in range(K_BID + 3)])
    lists = p.turn_lists()
    d0, beyond0 = pt.decode_accept(np.ones(pt.ACCEPT_ACTION_DIM, np.float32), lists)
    d1, beyond1 = pt.decode_accept(np.ones(pt.accept_action_dim(RAISED), np.float32), lists, RAISED)
    assert (beyond0, sum(d0.accept)) == (3, K_BID)
    assert (beyond1, sum(d1.accept)) == (0, K_BID + 3)
    with pytest.raises(ValueError, match="other accept slots"):
        pt.decode_accept(np.ones(pt.ACCEPT_ACTION_DIM, np.float32), lists, RAISED)


def test_a_list_that_fits_decodes_the_same_under_raised_slots() -> None:
    p = producer(10_000)
    p.place_bids([bid(1, 10 + i, f"o{i}") for i in range(7)])
    lists = p.turn_lists()
    d = p.default_turn_decision()
    a0, a1 = pt.encode_accept_action(d), pt.encode_accept_action(d, RAISED)
    assert pt.decode_accept(a0, lists)[0] == pt.decode_accept(a1, lists, RAISED)[0]


@pytest.mark.parametrize("cap", [200, 190])
def test_default_policy_stays_the_auction_with_reservations_past_todays_slots(cap: int) -> None:
    """K_RES + 1 carried reservations: under raised slots every one is listed (nothing beyond) and the default decision
    through the action is still exactly the auction, as under today's slots (test_producer_turns)."""
    plain, turned = _many_reservations(cap), _many_reservations(cap)
    ref = plain.produce()
    d, beyond = pt.decode_accept(pt.encode_accept_action(turned.default_turn_decision(), RAISED),
                                 turned.turn_lists(), RAISED)
    turned.set_turn(d)
    got = turned.produce()
    assert beyond == 0 and _result(got) == _result(ref) and not turned.pending
    assert [r.bid.order_id for r in turned.reservations] == [r.bid.order_id for r in plain.reservations]
    assert isinstance(_Reservation, type)


# --- a played world whose claim lists pass today's slots (EXP-0159 attempt 4: calm-003, turn_beyond_k 2) ---

ATT4 = REPO / "experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-4/teacher"


def test_raised_slots_play_equal_and_nothing_past_them(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("scipy")
    from tokenomics.eval import rb_teacher_grid as gr

    rows = ATT4 / "grid" / "rows.jsonl"
    if not rows.exists() or rows.read_bytes()[:40].startswith(b"version https://git-lfs"):
        pytest.skip("EXP-0159 attempt 4's rows are not present (git lfs pull)")
    world, ep, arm = "rb-t-ws_loaded-12-calm-003", 587220058, "ref:makeable_split"
    rec = next(json.loads(x) for x in rows.read_text().splitlines()
               if f'"{arm}|{world}|{ep}"' in x)
    job = next(j for j in gr.jobs_for("grid", ATT4, None, 100, 0, "all")
               if j["world"] == world and j["episode"] == ep and j["arm"] == arm)
    today = gr.play(job)
    orig = gr._env_for

    def slotted(j: dict) -> object:
        class E(gr._Bounded):
            def config(self) -> object:
                return replace(super().config(), accept_slots=RAISED)

        from tokenomics.train import rb_imitation as ri
        e = E(ri._entry(j), j["bound"])
        return ri.make_env(e, j["episode"], j["replicate"], j["horizon"])

    monkeypatch.setattr(gr, "_env_for", slotted)
    raised = gr.play(job)
    monkeypatch.setattr(gr, "_env_for", orig)
    keys = ("units", "dead", "r_end", "held")
    assert all(today[k] == rec[k] for k in keys)  # unset: attempt 4's row
    assert all(raised[k] == today[k] for k in keys)  # raised: the same play
    assert today["limits"]["turn_beyond_k"] == rec["limits"]["turn_beyond_k"] > 0
    assert raised["limits"]["turn_beyond_k"] == 0


def test_the_count_rule_and_the_summary() -> None:
    from tokenomics.eval import accept_slots_timing as ast

    assert ast.count(64, 128) == 128 and ast.count(65, 128) == 256 and ast.count(183, 128) == 512
    assert ast.count(4, 96) == 96 and ast.count(49, 96) == 128
    plan = [{"job_id": "a"}, {"job_id": "b"}]
    rows = [{"job_id": "a", "size": 12, "arm": ast.ARMS[0], "bids": 70, "reservations": 10, "pending": 1,
             "turn_beyond_k": 6},
            {"job_id": "b", "size": 42, "arm": ast.TEACHER, "bids": 183, "reservations": 49, "pending": 4,
             "turn_beyond_k": 0}]
    s = ast.summary(rows, plan)
    assert s["status"] == "valid" and s["counts"] == {"bids": 512, "reservations": 128, "pending": 96}
    assert s["largest_by_size"]["12"]["bids"] == 70 and s["past_todays_slots"] == 6
    assert ast.summary(rows[:1], plan)["status"] == "invalid"
    assert ast.summary(rows[:1] + [{"job_id": "b", "error": "x"}], plan)["errors"] == ["b"]
