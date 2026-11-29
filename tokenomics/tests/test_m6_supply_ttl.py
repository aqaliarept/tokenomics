"""add-supply-cause-by-ttl task 1.1: the TTL cap at 10 (ADR-0063), the supply observer's history as a parameter,
and `eval/supply_trace.SupplyObserver` on each arm's EXP-0139 job path (`m6_ttl_read.play_ttl_job`): `k5_rf5` on
the plain auction, `f40_def` with the default turns, `f40_v15` with its learned turn heads. Checks per arm and TTL:
the observed row equals the same job played without the observer, the classes sum to the routing tracer's lost
consumer units per reason, and the observer's check counters are zero (design.md D3). One world, horizon 12 at
TTL 2 / 3 and 24 at TTL 10."""

from __future__ import annotations

import contextlib
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import pytest

from tokenomics.domain.config import DEFAULT_ORDER_TTL, MAX_ORDER_TTL, load_config
from tokenomics.eval import supply_trace as st

TESTS = Path(__file__).resolve().parent
PHASE1 = TESTS.parents[0] / "tokenomics" / "config" / "phase1.json"
REPO = TESTS.parents[1]
TURN_MODELS = REPO / "experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt"
START_MODELS = REPO / "experiments/EXP-0110-m6-stage0/artifacts/start_models.pt"
SELECTION = REPO / "experiments/EXP-0139-m6-ttl-read/artifacts/run/selection.json"
ARMS = ("k5_rf5", "f40_def", "f40_v15")


def _lfs_present(p: Path) -> bool:
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


needs_inputs = pytest.mark.skipif(
    not all(_lfs_present(p) for p in (TURN_MODELS, START_MODELS, SELECTION)),
    reason="EXP-0126 / EXP-0110 checkpoints or EXP-0139 selection absent (git lfs pull)")


# --- the cap and the history parameter (no torch) ---


def test_ttl_cap_is_10_and_the_default_stays_2() -> None:
    cfg = load_config(PHASE1)
    assert DEFAULT_ORDER_TTL == 2 and MAX_ORDER_TTL == 10 and cfg.ttl == 2
    replace(cfg, order_ttl=10).validate()
    with pytest.raises(ValueError, match=r"\[1, 10\]"):
        replace(cfg, order_ttl=11).validate()


def test_history_default_unchanged_and_kept_across_a_reset() -> None:
    assert st.HISTORY_CYCLES == 8 and st.SupplyObserver().history_cycles == 8
    assert [st.history_cycles_for(t) for t in (2, 3, 4, 6)] == [8, 8, 8, 8]
    assert st.history_cycles_for(10) == 12

    class _System:  # attach_system re-initialises the observer: the history length must survive it
        producing_agents: dict = {}

        def complete_cycle(self) -> None:
            return None

    obs = st.SupplyObserver(12)
    obs.attach_system(_System())
    assert obs.history_cycles == 12


# --- the observer on the arms' job paths (torch, checkpoints) ---


@contextlib.contextmanager
def _observed(observers: list[Any], history: int,
              factory: Callable[[int], Any] = st.SupplyObserver) -> Iterator[None]:
    """The env-builder seam of `m6_indep_read._reward_terms` (as `m6_slack_read._observed`): a fresh observer
    (`factory(history)`, default SupplyObserver) on the env either path builds (learned arms' turn env, the bar's
    `side_effect_job` env)."""
    from tokenomics.train import m6_imitation as im
    from tokenomics.train import m6_onpolicy as op

    turn_env, episode_env = op.turn_env, im._episode_env

    def wrap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def build(job: Any) -> Any:
            env = fn(job)
            o = factory(history)
            o.attach(env)
            observers.append(o)
            return env

        return build

    op.turn_env, im._episode_env = wrap(turn_env), wrap(episode_env)
    try:
        yield
    finally:
        op.turn_env, im._episode_env = turn_env, episode_env


def _job(arm: str, ttl: int, horizon: int) -> dict[str, Any]:
    """EXP-0139's reading job of `arm` on the first kept 12-producer world, first episode, replicate 0."""
    from tokenomics.train import m6_indep_read as ir
    from tokenomics.train import m6_ttl_read as tr

    doc = tr.load_selection(SELECTION)
    entry = ir.kept_entries(doc, 12)[0]
    jobs = ir.learned_jobs(entry, [arm], horizon, str(TURN_MODELS), str(START_MODELS), str(doc["inputs"]["stage"]))
    return {**[j for j in jobs if j["replicate"] == 0][0], tr.TTL_FIELD: ttl}


def _play(arm: str, ttl: int, horizon: int, history: int) -> tuple[dict[str, str], dict[str, str], Mapping]:
    """(observed row with the observer's cells, unobserved row, observer counters)."""
    from tokenomics.train import m6_indep_read as ir
    from tokenomics.train import m6_ttl_read as tr

    job = _job(arm, ttl, horizon)
    plain = tr._stamped(tr.play_ttl_job, job)
    observers: list[Any] = []
    with _observed(observers, history):
        row = tr._stamped(tr.play_ttl_job, job)
    assert not ir.is_failure(plain) and not ir.is_failure(row), (plain, row)  # no contract failure
    assert len(observers) == 1
    return {**row, **observers[0].cells()}, plain, observers[0].counters


def _neutral(observed: Mapping[str, str], plain: Mapping[str, str]) -> list[str]:
    own = {k for k in observed if k.startswith("st_")}
    keys = (set(observed) | set(plain)) - own - {"seconds"}
    return sorted(k for k in keys if observed.get(k) != plain.get(k))


@needs_inputs
@pytest.mark.parametrize("ttl", [2, 3])
@pytest.mark.parametrize("arm", ARMS)
def test_observer_neutral_and_consistent_on_each_path(arm: str, ttl: int) -> None:
    pytest.importorskip("torch")
    row, plain, counters = _play(arm, ttl, 12, st.history_cycles_for(ttl))
    assert _neutral(row, plain) == []
    assert st.consistency([row]) == []
    assert all(counters[k] == 0 for k in st.CHECK_COUNTERS)


@needs_inputs
@pytest.mark.parametrize("arm", ARMS)
def test_ttl10_plays_with_the_longer_history(arm: str) -> None:
    pytest.importorskip("torch")
    row, plain, _ = _play(arm, 10, 24, st.history_cycles_for(10))
    assert row["order_ttl"] == "10"
    assert _neutral(row, plain) == []
    assert st.consistency([row]) == []
    if arm != "k5_rf5":  # the turn env counts bids / claims past the accept turn's slots (the bar has no turns)
        assert int(row["beyond_k"]) >= 0


@needs_inputs
def test_ttl10_needs_more_than_the_default_history() -> None:
    pytest.importorskip("torch")
    row, plain, counters = _play("k5_rf5", 10, 24, st.HISTORY_CYCLES)
    assert _neutral(row, plain) == []  # still read-only
    assert counters["history_missing"] > 0 and st.consistency([row]) != []


# --- task 1.2: the chain timing recorder on the arms' job paths ---


def _observed_row(job: Mapping[str, Any], history: int, factory: Callable[[int], Any]) -> tuple[dict[str, str], Any]:
    from tokenomics.train import m6_indep_read as ir
    from tokenomics.train import m6_ttl_read as tr

    observers: list[Any] = []
    with _observed(observers, history, factory):
        row = tr._stamped(tr.play_ttl_job, dict(job))
    assert not ir.is_failure(row), row
    assert len(observers) == 1
    return {**row, **observers[0].cells()}, observers[0]


def _assert_recorder_neutral(arm: str, ttl: int, horizon: int) -> dict[str, str]:
    """The same job with the supply observer alone and with the recorder (a SupplyObserver subclass): equal rows,
    `st_*` cells included, apart from timing and the recorder's own `ct_*` cells; and the recorder's checks hold."""
    from tokenomics.eval import chain_timing as ct

    job = _job(arm, ttl, horizon)
    history = st.history_cycles_for(ttl)
    plain, _ = _observed_row(job, history, st.SupplyObserver)
    timed, obs = _observed_row(job, history, ct.ChainTimingObserver)
    assert isinstance(obs, ct.ChainTimingObserver)
    own = set(ct.CT_COLUMNS)
    assert set(timed) - set(plain) == own
    keys = (set(timed) | set(plain)) - own - {"seconds"}
    assert sorted(k for k in keys if timed.get(k) != plain.get(k)) == []
    assert st.consistency([timed]) == [] and ct.timing_problems(timed) == []
    return timed


@needs_inputs
@pytest.mark.parametrize("ttl", [2, 3])
@pytest.mark.parametrize("arm", ARMS)
def test_recorder_leaves_rows_equal_on_each_path(arm: str, ttl: int) -> None:
    pytest.importorskip("torch")
    import json

    row = _assert_recorder_neutral(arm, ttl, 12)
    held = json.loads(row["ct_consumer_held"])
    resolved = json.loads(row["ct_consumer_resolved"])
    n_consumer = sum(held.values())
    assert n_consumer == sum(resolved["completed"].values()) + sum(resolved["lost"].values()) + resolved["open"]
    assert all(int(k) <= ttl for k in held if k not in ("never", "open"))  # held within the order's life


@needs_inputs
def test_recorder_at_ttl10_with_the_longer_history() -> None:
    pytest.importorskip("torch")
    _assert_recorder_neutral("k5_rf5", 10, 24)
