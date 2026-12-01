"""The rebuild's worlds (rebuild-learned-stack design.md D7, task 1.1): T and V on streams of their own, under the new
rules; V's keep rule by import from the pre-screen; V's seeds reserved as `rb_validation` in the newest tier; a
training draw meeting a reserved seed refused."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pytest

from tokenomics.eval import prescreen as p
from tokenomics.eval.gate import EpisodeRow, row_to_dict
from tokenomics.eval.registry import V3_FUND_MECHANISM, V3_PARTIAL_DELIVERY
from tokenomics.train import order_es_worlds as ow
from tokenomics.train import rb_worlds as rb

Fill = Callable[[int, str], tuple[float, bool]]  # (draw index, member) -> (fill, dead)


def _stub(fill: Fill) -> Callable[[dict], dict[str, str]]:
    def run(job: dict) -> dict[str, str]:
        i = int(job["world"].rsplit("-", 1)[1])
        f, dead = fill(i, job["subject"].split("/")[1])
        row = row_to_dict(EpisodeRow(
            world=job["world"], size=job["size"], regime=job["regime"], episode=job["episode"],
            subject=job["subject"], replicate=job["replicate"], units=100 * f, dead=dead,
            demand_digest=f"d-{job['world']}-{job['episode']}", r_start=1.0, r_end=0.9,
            consumer_fill_rate={"c0": f}, ordered_units=100.0, fulfilled_units=100.0 * f))
        return {**row, **{c: job[c] for c in ("fund_mechanism", "partial_delivery") if c in job}}
    return run


def _select(out: Path, fill: Fill, **kw: object) -> int:
    args = dict(workers=1, horizon=12, dry_run=True, sizes=[12], scale=8)
    args.update(kw)
    return rb.select(out, run_job_fn=_stub(fill), log=lambda s: None, **args)  # type: ignore[arg-type]


def test_t_follows_its_counts_on_streams_of_its_own_under_the_new_rules() -> None:
    t = rb.train_list()
    assert len(t) == sum(c + s for fam in rb.T_COUNTS.values() for c, s in fam.values())
    assert {(e.fund_mechanism, e.partial_delivery) for e in t} == {(V3_FUND_MECHANISM, V3_PARTIAL_DELIVERY)}
    assert all(e.id.startswith("rb-t-") and len(e.episode_seeds) == rb.EPISODES for e in t)
    assert len({e.world_seed for e in t}) == len(t)
    assert t == rb.train_list()  # a function of the streams only
    hard = [e for e in t if e.family in rb.HARD]
    assert hard[0].config().fund_mechanism == V3_FUND_MECHANISM  # builds under the new rules
    assert {e.family for e in t if e.size == 12} == {"ws_loaded", "sparse_wide"}


def test_a_training_draw_meeting_a_reserved_seed_is_refused() -> None:
    first = rb.train_list({12: {"ws_loaded": (1, 0)}})[0]
    with pytest.raises(ValueError, match="training draw .* is reserved \\(src\\)"):
        rb.train_list({12: {"ws_loaded": (1, 0)}}, reserved={first.episode_seeds[1]: "src"})


def test_v_is_reserved_in_the_newest_tier_and_t_never_touches_it() -> None:
    newest = ow.post_v29_reserved_seeds()
    assert newest[rb.RESERVED_SOURCE] == rb.valid_reserved_seeds()
    assert rb.valid_reserved_seeds() <= ow.training_reserved_union()
    assert rb.RESERVED_SOURCE not in ow.reserved_seeds() and rb.RESERVED_SOURCE not in ow.later_reserved_seeds()
    assert not rb.valid_reserved_seeds() & set(rb._older_tiers())
    t_seeds = {s for e in rb.train_list() for s in (e.world_seed, *e.episode_seeds)}
    assert not t_seeds & ow.training_reserved_union()


def test_v_draws_as_the_prescreen_on_its_own_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hard draws (ρ band, choice rule, regime half) are the pre-screen's construction on V's stream."""
    s = rb.stream(rb.VALID_ATLAS, "ws_loaded")
    monkeypatch.setattr(p, "stream_of", lambda split, family: s)
    want = p.draws("development", "ws_loaded", 12, "shocked")
    got = rb.draws(rb.VALID_ATLAS, "ws_loaded", 12, "shocked")
    assert [(d.index, d.seed, d.choice, d.rho, d.candidate) for d in got] == \
        [(d.index, d.seed, d.choice, d.rho, d.candidate) for d in want]
    monkeypatch.undo()
    assert s not in {p.stream_of(split, f) for split in ("development", "sealed") for f in rb.HARD}


def test_v_keeps_by_the_prescreen_rule_and_locks(tmp_path: Path) -> None:
    """At scale 8 the 12-producer cells want 2 calm and 1 shocked hard worlds: the rule keeps a candidate whose better
    fill is in [0.50, line) with both members alive; a rerun replays nothing and keeps the hash; the V list is built
    only from a locked selection, with 2 episodes per world and the standard draws as drawn."""
    by_i = {0: (0.95, False), 1: (0.40, False), 2: (0.80, True), 256: (0.30, False)}
    fill = lambda i, m: by_i.get(i, (0.80, False))  # noqa: E731
    out = tmp_path / "sel"
    assert _select(out, fill) == 0
    doc, sha = rb.load_selection(out / rb.SELECTION_FILE)
    calm = next(h for h in doc["hard"] if h["regime"] == "calm")
    shocked = next(h for h in doc["hard"] if h["regime"] == "shocked")
    assert calm["decided"]["line"] >= 1 and calm["decided"]["fill_floor"] >= 1 and calm["decided"]["death"] >= 1
    assert all(k["decision"] == p.KEEP and 0.5 <= k["best_fill"] < p.LINES[k_reg] and not k["dead"]
               for h, k_reg in ((calm, "calm"), (shocked, "shocked")) for k in h["kept"])
    assert len(calm["kept"]) == calm["target"] == 2 and len(shocked["kept"]) == shocked["target"] == 1
    assert doc["short"] == []
    rows = (out / "episodes.csv").read_text()
    assert _select(out, fill) == 0 and (out / "episodes.csv").read_text() == rows
    assert rb.load_selection(out / rb.SELECTION_FILE)[1] == sha
    with pytest.raises(ValueError, match="dry run's selection"):
        rb.valid_list(out / rb.SELECTION_FILE)
    v = rb.valid_list(out / rb.SELECTION_FILE, allow_dry_run=True)
    std = [e for e in v if e.family == rb.STANDARD]
    assert len(v) == 3 + len(std) and std and all(len(e.episode_seeds) == rb.EPISODES for e in v)
    assert all(e.id.startswith("rb-v-") for e in v)
    assert {s for e in v for s in (e.world_seed, *e.episode_seeds)} <= rb.valid_reserved_seeds()


def test_a_v_cell_short_at_its_budget_is_reported(tmp_path: Path) -> None:
    out = tmp_path / "s"
    assert _select(out, lambda i, m: (0.95, False)) == 0
    doc, _ = rb.load_selection(out / rb.SELECTION_FILE)
    assert doc["short"] and all(h["candidates_used"] == h["budget"] for h in doc["hard"])


def test_a_real_selection_refuses_filters_and_a_missing_commit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="filters need --dry-run"):
        rb.select(tmp_path / "x", workers=1, horizon=12, source_commit="a" * 40)
    with pytest.raises(ValueError, match="40-hex"):
        rb.select(tmp_path / "x", workers=1)
    assert rb.main(["--mode", "select", "--workers", "1", "--out-dir", str(tmp_path / "y")]) == 2
    assert json.loads((tmp_path / "y" / "select.exit").read_text())["exit_code"] == 2


def test_t_and_v_avoid_the_v3_draft_registrys_seeds(tmp_path: Path) -> None:
    """Ruling 2: until gate v3 is frozen, T and V are checked against every world and episode seed of its draft
    registry; the draft is read by its pinned sha256."""
    draft = rb.draft_registry_seeds()
    assert len(draft) == 1332 and not draft.keys() & rb.valid_reserved_seeds()
    assert not draft.keys() & {s for e in rb.train_list() for s in (e.world_seed, *e.episode_seeds)}
    assert draft.keys() <= set(rb._older_tiers())
    both = rb.draft_registries_seeds()  # EXP-0150's and R10's EXP-0153 draft, each by its sha256
    r10 = rb.draft_registry_seeds(rb.DRAFT_REGISTRY_R10, rb.DRAFT_REGISTRY_R10_SHA256)
    assert both.keys() == draft.keys() | r10.keys() and both.keys() <= set(rb._older_tiers())
    assert not both.keys() & rb.valid_reserved_seeds()
    assert not both.keys() & {s for e in rb.train_list() for s in (e.world_seed, *e.episode_seeds)}
    first = rb.train_list({12: {"ws_loaded": (1, 0)}})[0]
    fake = tmp_path / "draft.json"
    fake.write_text(json.dumps({"entries": [{"id": "dev-x", "world_seed": first.world_seed, "episode_seeds": []}]}))
    seeds = rb.draft_registry_seeds(fake, rb.sha256_bytes(fake.read_bytes()))
    with pytest.raises(ValueError, match="v3 draft registry world dev-x"):
        rb.train_list({12: {"ws_loaded": (1, 0)}}, reserved=seeds)
    with pytest.raises(ValueError, match="is not the v3 draft"):
        rb.draft_registry_seeds(fake)


def test_mode_valid_writes_its_exit_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The 1.1 review: `--mode valid` leaves `valid.exit` beside --out, 0 on success, 2 on a refusal, 1 on an
    uncaught error."""
    out = tmp_path / "sel"
    assert _select(out, lambda i, m: (0.80, False)) == 0
    args = ["--mode", "valid", "--selection", str(out / rb.SELECTION_FILE), "--out", str(tmp_path / "v" / "valid.json")]
    (tmp_path / "v").mkdir()
    assert rb.main(args) == 2  # a dry selection without --allow-dry-run-selection
    assert json.loads((tmp_path / "v" / "valid.exit").read_text())["exit_code"] == 2
    assert rb.main([*args, "--allow-dry-run-selection"]) == 0
    assert json.loads((tmp_path / "v" / "valid.exit").read_text())["exit_code"] == 0
    monkeypatch.setattr(rb, "write_valid", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        rb.main([*args, "--allow-dry-run-selection"])
    assert json.loads((tmp_path / "v" / "valid.exit").read_text())["exit_code"] == 1
