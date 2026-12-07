"""Rebuild ruling 38's accept-head check (`train/rb_accept_check.py`): the line as stated before the run, the
harness's validity, and the turn-heads-only fit (trunks frozen; arm B fits the turn heads' normaliser, arm A does not)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from tokenomics.train import rb_accept_check as ac  # noqa: E402


def _fits(a_split: float, b_split: float, a_whole: float, b_whole: float, exact: bool = True) -> dict:
    return {"rb_imit_split": {"A": {"heldout_accept": a_split}, "B": {"heldout_accept": b_split},
                              "harness": {"exact": exact}},
            "rb_imit_whole": {"A": {"heldout_accept": a_whole}, "B": {"heldout_accept": b_whole},
                              "harness": {"exact": True}}}


A5 = {"rb_imit_split": {"played_epoch": 1, "heldout_curve": [{"accept": 1.14}]},
      "rb_imit_whole": {"played_epoch": 1, "heldout_curve": [{"accept": 0.54}]}}


def test_the_line_holds_only_below_069_for_split_and_20pc_below_a_in_both() -> None:
    assert ac.line_reading(_fits(1.14, 0.60, 0.54, 0.40), A5)["reading"] == "holds"
    r = ac.line_reading(_fits(1.14, 0.70, 0.54, 0.40), A5)  # split not below 0.69 although 39% below A
    assert r["reading"] == "does_not_hold" and not r["per_stack"]["rb_imit_split"]["below_ok"]
    r = ac.line_reading(_fits(1.14, 0.60, 0.54, 0.45), A5)  # whole only 17% below A
    assert r["reading"] == "does_not_hold" and not r["per_stack"]["rb_imit_whole"]["relative_ok"]


def test_the_harness_must_reproduce_attempt_5() -> None:
    assert ac.line_reading(_fits(1.14, 0.60, 0.54, 0.40, exact=False), A5)["reading"] == "invalid_harness"
    r = ac.line_reading(_fits(1.30, 0.60, 0.54, 0.40), A5)  # A 14% off attempt 5's held-out accept loss
    assert r["reading"] == "invalid_harness" and not r["harness"]["rb_imit_split"]["a_reproduces"]


def test_the_turn_heads_alone_train_and_only_arm_b_fits_their_normaliser() -> None:
    from tokenomics.train import rb_imitation as ri
    from tokenomics.train import rb_worlds as rw

    e = next(x for x in rw.train_list() if x.size == 12)
    st = ri.MemoryStore(ri.record_job(ri.jobs([e], [], 12)["record"][0]))
    pm0, om0, _ = ri.fit_store(st, epochs=1, batch=16)
    trunk0 = {k: v.clone() for k, v in pm0.state_dict().items() if not k.startswith("turn.")}
    for fit_norm in (False, True):
        pm, om = ri.rn.RbProducerNet(), ri.rn.RbOrdererNet()
        pm.add_turn_heads()
        pm.load_state_dict(pm0.state_dict())
        om.load_state_dict(om0.state_dict())
        info, state = ac.fit_heads(pm, om, st, fit_norm=fit_norm, held=st, groups={"g": st}, epochs=2, batch=16)
        assert all(torch.equal(state["producer"][k], v) for k, v in trunk0.items())  # the trunk is frozen
        identity = all(bool((getattr(pm.turn.norm, f"c_{k}") == 0).all()) and
                       bool((getattr(pm.turn.norm, f"s_{k}") == 1).all()) for k in ("bid", "claim"))
        assert identity is (not fit_norm)
        assert len(info["heldout_curve"]) == 2 and set(info["group_curve"][0]) == {"g"}
        assert 1 <= info["played_epoch"] <= 2 and info["heldout_accept"] == info["heldout_curve"][
            info["played_epoch"] - 1]["accept"]


def test_the_accept_check_pre_registration_matches_the_code() -> None:
    assert ac.prereg_problems() == []
