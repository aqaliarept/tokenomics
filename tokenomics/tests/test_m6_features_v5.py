"""Feature version v5 (add-producer-market-observations task 1.2; design.md D3, rulings 1 and 8; ADR-0067): v2-v4
producer and turn features and the learned stack's horizon-12 row equal the code before the change (with and without
the market env); v5 arrays are finite and shaped at 12 and 42 producers; the env reaches the market system through a
wrapped reset; `LATEST_FEATURES` stays v4 and no model is built on v5."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tokenomics.domain import System  # noqa: E402
from tokenomics.domain.market_system import MarketViewSystem  # noqa: E402
from tokenomics.env import TokenomicsAECEnv, aec_env  # noqa: E402
from tokenomics.eval.events import record  # noqa: E402
from tokenomics.eval.market_env import MarketReset, enable_market_view, with_market_view  # noqa: E402
from tokenomics.train import m6_gnn as g  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
E = REPO / "experiments"
TURNS = E / "EXP-0126-m6-turn-imitation-v15/artifacts/models.pt"
START = E / "EXP-0110-m6-stage0/artifacts/start_models.pt"
TRAINING = E / "EXP-0058-es-gradient-probe/bar"

# Recorded with the code before task 1.2 (b679d1b8): F40 + v15 (EXP-0126 models.pt, EXP-0110 start_models.pt) on the
# first EXP-0058 training world, horizon 12, its deployed policies; every producer decision's v2 / v3 / v4 features and
# every fund / accept turn's features (plain and linear) hashed in play order.
GOLDEN_ROW = "2969191d72a6020f5f2192d8fd32f1dca83b7bb5ac9ae47561e039e0cfb00181"
GOLDEN_FEATURES = {
    "v2": "6cd08edf3baead5133809b4a6a48e82e69b7e168668dba3543eebca1d386e191",
    "v3": "e3ce60f81dc787d34b98b1bb3d01097af7326647e35b866bc098b4682127fb9a",
    "v4": "5aacafd2143ba784e51e0d71411ac02b72d8165be803084a3a3a4737ead74b97",
    "turn": "927da7773ee36d474d6e27bad1980c9a7e2c8d362286e5b363dd4229f6f620ad",
    "n": "144/494",
}


def _lfs(p: Path) -> bool:
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


needs = pytest.mark.skipif(not (_lfs(TURNS) and _lfs(START) and (TRAINING / "training_worlds.json").exists()),
                           reason="checkpoints / training worlds absent")


def _hash(fs: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for f in fs:
        for k in sorted(f):
            v = f[k]
            h.update(k.encode())
            h.update(v.tobytes() if isinstance(v, np.ndarray) else json.dumps(v, default=str).encode())
    return h.hexdigest()


def _play_learned(market: bool) -> tuple[str, dict[str, str], Any]:
    from tokenomics.eval.runner import run_episode
    from tokenomics.train import m6_imitation as im
    from tokenomics.train import m6_onpolicy as op
    from tokenomics.train import m6_turn_imitation as ti

    torch.set_num_threads(1)
    model, om = op.load_start(str(TURNS), str(START))
    ts, train, _ = im._training(str(TRAINING))
    job = ti._jobs(ts, train[:1], "t", "x", 12)[0]
    env = (with_market_view(op.turn_env) if market else op.turn_env)(job)
    pol = op.deployed_policies(model, om)
    feats: dict[str, list[dict[str, Any]]] = {v: [] for v in ("v2", "v3", "v4")}
    turn: list[dict[str, Any]] = []
    v5: list[dict[str, Any]] = []

    def producing(env: Any, agent: str) -> np.ndarray:
        pid = env._role[agent][1]
        view = env.system.producer_entity_view(pid)
        ctx = g.producer_context(env, pid)
        for v in feats:
            feats[v].append(g.producer_features(view, ctx, v))
        if market:
            v5.append(g.producer_features_v5(view, ctx))
        return pol["producing"](env, agent)

    def fund(env: Any, agent: str) -> np.ndarray:
        pid, s = env._role[agent][1], env.system
        reqs = s.funding_requests(pid)
        if reqs:
            view = g._turn_view(env, pid)
            for lin in (False, True):
                turn.append(g.fund_features(s.producing_agents[pid], reqs, s.funding_budget(pid), view, lin))
            if market:
                t5 = g.fund_features_v5(s.producing_agents[pid], reqs, s.funding_budget(pid), view,
                                        s.market_view(pid), True)
                assert t5["fund"].shape == (len(reqs), g.turn_dims(True)["fund"] + len(g.V5_FUND_COLS))
                assert np.isfinite(t5["fund"]).all()
        return pol["fund"](env, agent)

    def accept(env: Any, agent: str) -> np.ndarray:
        pid, s = env._role[agent][1], env.system
        lists = s.producer_turn_lists(pid)
        if lists.bids or lists.reservations or lists.pending:
            view = g._turn_view(env, pid)
            for lin in (False, True):
                turn.append(dict(g.accept_features(s.producing_agents[pid], lists, view, lin, lin)))
        return pol["accept"](env, agent)

    run_episode(env, producing, pol["ordering"], seed=job["episode"], action_seed=None, fund_policy=fund,
                accept_policy=accept)
    out = {v: _hash(fs) for v, fs in feats.items()}
    out["turn"] = _hash(turn)
    out["n"] = f"{len(feats['v4'])}/{len(turn)}"
    return hashlib.sha256(record.stats_json(env.episode_stats).encode()).hexdigest(), out, (env, v5)


@needs
@pytest.mark.parametrize("market", [False, True])
def test_v2_to_v4_features_and_the_learned_row_equal_the_code_before(market: bool) -> None:
    row, feats, (env, v5) = _play_learned(market)
    assert row == GOLDEN_ROW and feats == GOLDEN_FEATURES
    assert isinstance(env.system, MarketViewSystem) is market
    if market:  # the learned stack's own world with the market view on: v5 finite at every decision
        blocks = ("global", "capacity", "product", "input", "slot", "supplier")
        assert len(v5) == 144 and all(np.isfinite(f[k]).all() for f in v5 for k in blocks)


def test_latest_features_stay_v4_and_no_model_is_built_on_v5() -> None:
    assert g.LATEST_FEATURES == g.FEATURES_V4
    with pytest.raises(NotImplementedError):
        g.ProducerGNN(features=g.FEATURES_V5)
    env = TokenomicsAECEnv(config=record.world_config(3), horizon=4)  # a plain system: no market, v5 refuses
    env.reset(seed=1)
    pid = next(iter(env.system.producing_agents))
    with pytest.raises(ValueError):
        g.producer_features_v5(env.system.producer_entity_view(pid), g.producer_context(env, pid))


def _v5_on_episode(producers: int, regime: str) -> tuple[Any, list[tuple[Any, dict[str, Any]]]]:
    from tokenomics.eval.baselines import PRODUCING_BASELINES
    from tokenomics.eval.rotation_routers import ordering_round_robin
    from tokenomics.eval.runner import run_episode

    env = enable_market_view(TokenomicsAECEnv(config=record.world_config(3, producers=producers, regime=regime),
                                              horizon=12))
    base = PRODUCING_BASELINES["entity_planner"]
    out: list[tuple[Any, dict[str, Any]]] = []

    def producing(env: Any, agent: str) -> np.ndarray:
        pid = env._role[agent][1]
        view = env.system.producer_entity_view(pid)
        out.append((view, g.features_for(view, g.producer_context(env, pid), g.FEATURES_V5)))
        return base(env, agent)

    run_episode(env, producing, ordering_round_robin, seed=1)
    return env, out


@pytest.mark.parametrize("producers,regime", [(12, "calm"), (42, "shocked")])
def test_v5_arrays_are_finite_and_shaped(producers: int, regime: str) -> None:
    env, out = _v5_on_episode(producers, regime)
    assert isinstance(env.system, MarketViewSystem) and len(env.system.producing_agents) == producers
    assert out
    for view, f in out:
        m = view.market
        f4 = g.producer_features(view, g.producer_context(env, view.producer_id), g.FEATURES_V4)
        widths = g.v5_widths(f4)
        assert widths["global"] == 13 + len(g.V5_GLOBAL_COLS) and widths["input"] == 6 + len(g.V5_ECONOMY_COLS)
        for k, d in widths.items():
            assert f[k].dtype == np.float32 and f[k].shape[1] == d and np.isfinite(f[k]).all(), k
        assert f["global"].shape[0] == 1 and f["product"].shape[0] == len(view.product_rows)
        assert f["input"].shape[0] == len(view.input_rows)
        assert f["slot"].shape[0] == len(m.slots) and f["supplier"].shape[0] == len(m.suppliers)
        assert {k for k, _ in f["sup_slot"]} == set(range(len(m.suppliers)))
        assert all(f["suppliers"][k][:2] == f["slots"][j] for k, j in f["sup_slot"])
        assert all(f["slots"][j] == ("input", f["inputs"][i]) for j, i in f["slot_in"])
        assert len(f["slot_in"]) == len(view.input_rows)  # every recipe input has its input slot
        roles = f["slot"][:, len(g.V5_ECONOMY_COLS):]
        assert (roles.sum(1) == 1).all()  # the role is one-hot (ruling 10)
        # the v4 part is the v4 features
        assert np.array_equal(f["capacity"], f4["capacity"])
        for k, w in (("global", 13), ("product", 18), ("input", 6)):
            assert np.array_equal(f[k][:, :w], f4[k]), k
    late = [f for v, f in out if v.market.slots and any(b.outcomes.delivered_any for b in v.market.slots)]
    assert late, "no delivery seen in 12 cycles"


def test_v5_columns_read_the_market_view() -> None:
    """Spot-check column positions against the view: the budget, a price range, the roles, is_self."""
    env, out = _v5_on_episode(12, "calm")
    view, f = next((v, f) for v, f in reversed(out) if any(b.accepted_price.known for b in v.market.slots))
    m = view.market
    gl = dict(zip(g.V5_GLOBAL_COLS, f["global"][0, 13:]))
    assert gl["budget_known"] == 0.0 and gl["budget"] == 0.0 and "market_fund" not in gl
    assert f["global"][0, 8] == pytest.approx(np.log1p(m.fund))  # v4's fund column (ProducerContext) holds it
    assert gl["receipts"] == pytest.approx(np.log1p(m.receipts))
    i = next(k for k, b in enumerate(m.slots) if b.accepted_price.known)
    row = dict(zip(g.V5_SLOT_COLS, f["slot"][i]))
    b = m.slots[i]
    assert row["price_high"] == pytest.approx(np.log1p(b.accepted_price.high))
    assert row["price_known"] == 1.0 and row["suppliers"] == pytest.approx(np.log1p(b.suppliers))
    assert [row[f"role_{r}"] for r in g.PRODUCT_ROLES] == [float(r == b.role) for r in g.PRODUCT_ROLES]
    assert row["entry_unknown"] == pytest.approx(np.log1p(b.entry_unknown))
    for k, s in enumerate(m.suppliers):
        assert f["supplier"][k, g.V5_SUPPLIER_COLS.index("is_self")] == float(s.supplier == view.producer_id)
        assert f["supplier"][k, g.V5_SUPPLIER_COLS.index("entry_age")] == pytest.approx(np.log1p(s.entry_age))


def test_the_market_env_swaps_the_builder_only_during_reset_and_deep_copies() -> None:
    from tokenomics.domain.fund_use import build_system  # the env's builder: `domain.build_system` unless fund_use is set

    env = enable_market_view(TokenomicsAECEnv(config=record.world_config(3), horizon=4))
    assert enable_market_view(env).reset is env.reset  # idempotent
    env.reset(seed=1)
    assert isinstance(env.system, MarketViewSystem) and aec_env.build_system is build_system
    fork = copy.deepcopy(env)
    assert isinstance(fork.reset, MarketReset) and fork.reset.env is fork
    fork.reset(seed=2)
    assert fork.system is not env.system and env.system.cycle_counter == 1
    plain = TokenomicsAECEnv(config=record.world_config(3), horizon=4)
    plain.reset(seed=1)
    assert type(plain.system) is System
