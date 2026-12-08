"""Driver tables beside the pinned recording files (enrichments (b) `label_decision` and (d) `plan_investment`;
`eval/events/driver_tables.py`): a dataset with them verifies against its manifest, still replays exactly and reads them
through their views; a dataset without them reads, verifies and replays as before."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("duckdb")

from tokenomics.env import TokenomicsAECEnv  # noqa: E402
from tokenomics.eval import baselines as bl  # noqa: E402
from tokenomics.eval.events import driver_tables as dt  # noqa: E402
from tokenomics.eval.events import rb_record as rr  # noqa: E402
from tokenomics.eval.events import record, replay, store  # noqa: E402
from tokenomics.eval.rotation_routers import ordering_round_robin  # noqa: E402
from tokenomics.eval.runner import run_episode  # noqa: E402


def _dataset(out: Path, with_driver: bool, name: str = "dt-test", upload: str | None = None) -> tuple[dict, int, int]:
    cfg = replace(record.world_config(3, regime="calm"), fund_mechanism="spend_receipts")
    env = TokenomicsAECEnv(config=cfg, horizon=10)
    env.record_events = True
    run_episode(env, bl.producing_policy("entity_planner_buyahead_k5_rf5"), ordering_round_robin, seed=1)
    eid = record.episode_id(name, "k")
    tables = rr.job_tables(env, dataset=name, job_key="k", arm="bar", world="w", world_seed=3, seed=1, horizon=10,
                           seconds=0.0)
    driver = None
    n_label = n_plan = 0
    if with_driver:
        labels = [{"cycle": c, "agent": f"p{i}", "role": "producer", "driver_action": json.dumps([1, 0, 0, 3.0]),
                   "label_action": json.dumps([1, 1, 0, 5.0]), "acted_by": "student"}
                  for c in range(1, 11) for i in range(3)]
        plans = [{"cycle": c, "producer": "p0", "kind": "restoration", "wanted": 0.4, "placed": c % 2 == 0}
                 for c in range(1, 11)]
        n_label, n_plan = len(labels), len(plans)
        driver = {"label_decision": iter(labels), "plan_investment": plans}  # an iterator is read once (the review)
    counts = rr.write_job(out / "work" / str(eid), eid, tables, driver)
    if with_driver:
        assert counts["label_decision"] == n_label
    segs = rr.Segments(out, name, upload)
    segs.close([(eid, out / "work" / str(eid))])
    return segs.finish("0" * 40), n_label, n_plan


@pytest.mark.parametrize("with_driver", [True, False])
def test_a_dataset_with_or_without_driver_tables_verifies_and_replays(tmp_path: Path, with_driver: bool) -> None:
    man, n_label, n_plan = _dataset(tmp_path, with_driver)
    data = tmp_path / "dataset"
    con = store.connect()
    assert store.verify(con, data, man) == []
    assert ("driver_tables" in man) is with_driver
    assert any(f["path"].startswith("label_decision/") for f in man["files"]) is with_driver
    store.attach_views(con, str(data))
    eid = record.episode_id("dt-test", "k")
    tables = replay.load_tables(con, eid)
    replayed, row = replay.replay_episode(tables)
    assert not replay.compare_rows({t: store.read_table(con, t, eid) for t in replay.ev.TABLES}, replayed)
    assert not replay.compare_episode_row(tables["episodes"][0]["row"], row)
    attached = dt.attach_views(con, data)
    if with_driver:
        assert attached == ["label_decision", "plan_investment"]
        assert con.execute("SELECT count(*) FROM label_decision WHERE episode_id = ?", [eid]).fetchone()[0] == n_label
        got = con.execute("SELECT sum(CASE WHEN placed THEN 1 ELSE 0 END), avg(wanted) FROM plan_investment").fetchone()
        assert got[0] == n_plan // 2 and got[1] == pytest.approx(0.4)
        lab = con.execute("SELECT label_action FROM label_decision LIMIT 1").fetchone()[0]
        assert json.loads(lab) == [1, 1, 0, 5.0]
    else:
        assert attached == []


def test_an_unknown_driver_table_is_refused(tmp_path: Path) -> None:
    w = store.SegmentWriter(tmp_path)
    with pytest.raises(ValueError, match="not a driver table"):
        dt.write(w, 1, {"episodes": []})


def test_the_store_cli_reads_driver_tables_over_several_datasets(tmp_path: Path) -> None:
    """The CLI's `manifest` lists the driver files, its `query` sees the driver tables' views, over two datasets."""
    from tokenomics.eval.events.__main__ import main

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _dataset(tmp_path / "a", True, "dt-a")
    _dataset(tmp_path / "b", True, "dt-b")
    mans = []
    for x in ("a", "b"):
        m = tmp_path / f"{x}.manifest.json"
        assert main(["manifest", "--dataset", str(tmp_path / x / "dataset"), "--name", f"dt-{x}", "--source-commit",
                     "0" * 40, "--out", str(m)]) == 0
        assert any(f["path"].startswith("plan_investment/") for f in json.loads(m.read_text())["files"])
        mans += ["--manifest", str(m)]
    sql = tmp_path / "q.sql"
    sql.write_text("SELECT count(*) AS n, count(DISTINCT episode_id) AS eps FROM label_decision;\n")
    out = tmp_path / "out.json"
    assert main(["query", "--sql", str(sql), "--dataset", str(tmp_path / "a" / "dataset"), "--dataset",
                 str(tmp_path / "b" / "dataset"), *mans, "--out", str(out)]) == 0
    assert json.loads(out.read_text())["rows"] == [[60, 2]]


def test_the_upload_passes_the_driver_tables_and_the_manifest_is_written_once(tmp_path: Path) -> None:
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    man, _, _ = _dataset(tmp_path, True, "dt-up", str(bucket))
    con = store.connect()
    assert store.verify(con, bucket, man) == []  # the stand-in bucket holds every file the manifest names
    assert any((bucket / "label_decision").glob("seg_*.parquet"))
    assert json.loads((tmp_path / "manifest.json").read_text()) == man
    assert not list(tmp_path.glob("manifest.json.tmp"))
