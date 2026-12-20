"""add-gate-v4 9.3 (ruling 20): the frozen v4 set, packaged beside v3 (`REGISTRY_V4` / `ROSTER_V4` / `PARAMS_V4`):
the screen of roster v4's candidate files (EXP-0189 attempt 2) byte for byte, by the sha256 ruling 20 names (the
EXP-0189 copies are LFS content); a consistent set screened on the draft; never a default; every seed reserved for
training (`gate_v4_registry`, the newest tier)."""

from __future__ import annotations

import hashlib

from tokenomics.eval.gate import DEFAULT_PARAMS, PARAMS_V2, PARAMS_V3, PARAMS_V4, load_side_effect_params
from tokenomics.eval.gate_cli import version_set_problem
from tokenomics.eval.registry import (DEFAULT_REGISTRY, REGISTRY_V2, REGISTRY_V3, REGISTRY_V4,
                                      REGISTRY_V4_DRAFT_VERSION, load_registry, registry_seeds)
from tokenomics.eval.roster import DEFAULT_ROSTER, ROSTER_V2, ROSTER_V3, ROSTER_V4, load_roster

FROZEN_SHA256 = {  # ruling 20: EXP-0189 `artifacts/screen/frozen/`
    "worlds_v4.json": "92d38ff18b30c8a927a57ae7b56149586882689555d1738ada93f9ed0789c98b",
    "roster_v4.json": "eabfcbae9e4b15d6c656d33d7edb8896daf61a883c911bafd2e3a9aa20bd7ed8",
    "side_effect_params_v4.json": "a2cf4a5d6890d629ab0e31a1ad44fa407db68c505fef3500c2029fdb1d554f59",
}


def test_the_packaged_v4_files_are_exp0189s_frozen_files() -> None:
    for path in (REGISTRY_V4, ROSTER_V4, PARAMS_V4):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == FROZEN_SHA256[path.name], path.name


def test_the_v4_set_is_one_screen_and_its_rules() -> None:
    reg, roster, params = load_registry(REGISTRY_V4), load_roster(ROSTER_V4), load_side_effect_params(PARAMS_V4)
    assert reg.version_tag == roster.version_tag == 4 and roster.frozen and len(roster.members) == 46
    assert reg.screened_on == roster.screened_on == params.screened_on == REGISTRY_V4_DRAFT_VERSION
    assert reg.screening is not None and len(reg.entries) == 192
    assert reg.warmup_cycles == params.warmup_cycles == 30 and params.paired
    assert (params.run_down_margin, params.worst_fill_margin, params.full_orders_margin,
            params.no_regression_margin) == (0.95, 0.95, 0.95, 0.98)
    assert params.run_down_measure == "working_capacity"
    assert version_set_problem(reg, roster, params) is None
    for other in ((reg, load_roster(ROSTER_V3), params), (reg, roster, load_side_effect_params(PARAMS_V3)),
                  (load_registry(REGISTRY_V3), roster, params)):
        assert version_set_problem(*other), [o.name for o in other]


def test_the_defaults_stay_v2() -> None:
    assert (DEFAULT_REGISTRY, DEFAULT_ROSTER, DEFAULT_PARAMS) == (REGISTRY_V2, ROSTER_V2, PARAMS_V2)


def test_every_v4_seed_is_reserved_for_training() -> None:
    from tokenomics.train import order_es_worlds as oew

    frozen = registry_seeds(REGISTRY_V4)
    tiers = oew.every_reserved_seeds()
    own = tiers[oew.GATE_V4_SOURCE]  # the frozen seeds no other source holds (empty today: every seed is held)
    assert own == frozen - set().union(*(v for k, v in tiers.items() if k != oew.GATE_V4_SOURCE))
    assert frozen <= oew.training_reserved_union()

