"""The offline check (a) of round B's fit (`train/rb_fit_check42.py`, rebuild ruling 76): the sources (42-producer files
only, the held worlds apart), the constant predictor's deviance, the merge of the workers' sums, the opposite pulls and
the pre-stated reading (`fit_at_42` under 0.8 of the label in the ws_wide intermediate cell or over all of round B)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

pytest.importorskip("torch")

from tokenomics.train import rb_fit_check42 as F  # noqa: E402


def _cell(rows: int, y: float, pred: float, label: float, dev: float = 1.0, ylogy: float = 0.0) -> dict:
    return {"rows": rows, "dev": dev, "y": y, "pred": pred, "label": label, "ylogy": ylogy}


def test_the_reading() -> None:
    ok = {"B|ws_wide|intermediate": _cell(10, 5, 90, 100), "B|ws_loaded|final": _cell(10, 5, 100, 100)}
    assert F.reading(ok)["reading"] == "elsewhere"
    wi = dict(ok, **{"B|ws_wide|intermediate": _cell(10, 5, 79, 100)})
    r = F.reading(wi)
    assert r["reading"] == "fit_at_42" and r["under_line"] == ["ws_wide_intermediate"]
    allb = {"B|ws_loaded|final": _cell(10, 5, 70, 100), "A:s2|ws_wide|intermediate": _cell(10, 5, 10, 100)}
    r = F.reading(allb)
    assert r["reading"] == "fit_at_42" and r["under_line"] == ["all_round_b"]  # other sources never decide


def test_the_constant_predictors_deviance() -> None:
    """Poisson deviance of the mean predictor, from the sums kept per cell, equals the direct sum."""
    ys = [0.0, 0.5, 2.0, 3.0]
    mu = sum(ys) / len(ys)
    sat = [y - y * math.log(y) if y > 0 else 0.0 for y in ys]
    direct = sum(mu - y * math.log(mu) - s for y, s in zip(ys, sat))
    c = _cell(len(ys), sum(ys), 1.0, 1.0, dev=direct, ylogy=sum(s - y for y, s in zip(ys, sat)))
    got = F.summarise({"cells": {"m": {"x": c}}, "pulls": {}})["m"]["x"]
    assert got["dev_const"] == pytest.approx(direct, abs=1e-3) and got["dev_ratio"] == pytest.approx(1.0, abs=1e-3)


def test_merge_and_pulls() -> None:
    a = {"cells": {"m": {"k": _cell(1, 1, 1, 1)}}, "pulls": {"m": {"f|t|0|B": {"rows": 40, "resid": 40.0}}}}
    b = {"cells": {"m": {"k": _cell(2, 3, 4, 5)}}, "pulls": {"m": {"f|t|0|A:s2": {"rows": 40, "resid": -40.0}}}}
    m = F.merge([a, b])
    assert m["cells"]["m"]["k"]["rows"] == 3 and m["cells"]["m"]["k"]["label"] == 6
    pulls = F.opposite_pulls(m["pulls"]["m"])
    assert pulls == [{"cell": "f|t|0", "mean_residual_by_source": {"B": 1.0, "A:s2": -1.0}}]


def test_the_sources_hold_the_held_worlds_apart(tmp_path: Path) -> None:
    """File names as rounds A and B write them (self-contained: empty files in tmp)."""
    from tokenomics.train import rb_dagger_42 as D
    from tokenomics.train import rb_dagger_42b as B

    a, b = tmp_path / "rA", tmp_path / "rB"
    a.mkdir()
    b.mkdir()
    for j in D.round_jobs(D.worlds()["round"], 8):
        (a / D._rec_path(tmp_path, j).name).write_bytes(b"")
    for j in B.round_jobs(D.worlds()["round"]):
        (b / B._rec_path(tmp_path, j).name).write_bytes(b"")
    s = F.sources(a, b)
    assert {x[0] for x in s} == {"B", "A:s2", "A:reactive", "held42"} and len(s) == 48
    held = {w for src, w, _p in s if src == "held42"}
    assert len(held) == 2 and not any(w in held for src, w, _p in s if src != "held42")
    assert sum(src == "held42" for src, _w, _p in s) == 6  # two worlds x (two round-A drivers + round B)


def test_the_pins_refuse_a_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    import json

    (tmp_path / "m.pt").write_bytes(b"model")
    (tmp_path / "fit.json").write_text(json.dumps({"models_sha256": hashlib.sha256(b"model").hexdigest()}))
    monkeypatch.setattr(F, "REPO", tmp_path)
    monkeypatch.setattr(F, "S4", "m.pt")
    monkeypatch.setattr(F, "S4_FIT", "fit.json")
    a, b = tmp_path / "rA", tmp_path / "rB"
    a.mkdir()
    b.mkdir()
    got = F.pin_problems(a, b)
    assert got == ["round A's records differ from their pinned digest",
                   "round B's records differ from their pinned digest"]
    (tmp_path / "m.pt").write_bytes(b"other")
    assert "s4.pt differs from fits/s4.json's models_sha256" in F.pin_problems(a, b)


def test_the_label_check_compares_rows_and_means() -> None:
    rec = {"roundB:s3|ws_wide|intermediate": {"rows": 4, "label": 20.0}}
    out, problems = F.label_check(rec, ())  # no dataset: the query side is missing
    assert problems and not out["roundB:s3|ws_wide|intermediate"]["equal"]
