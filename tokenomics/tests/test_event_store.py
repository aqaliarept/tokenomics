"""The event store (add-event-store task 2.1, design.md D5-D7): every record field has a column and the reverse; a files
round trip (write, convert, manifest, verify, query) through the CLI; the world views over `world_config`; the sql files
ship as package data. One bucket round trip when `~/.config/tokenomics/s3.env` exists."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import fields
from pathlib import Path

import pytest

from tokenomics.domain import events as ev
from tokenomics.eval.events import __main__ as cli
from tokenomics.eval.events import record, store

pytest.importorskip("duckdb")
from tokenomics.eval.events.slice import Case, run_slice  # noqa: E402


def test_schema_has_every_record_field_and_the_reverse() -> None:
    schema = store.parse_schema()
    for table, cls in ev.TABLES.items():
        cols = [n for n, _ in schema[table]]
        assert cols[:3] == list(store.KEY_COLUMNS), table
        assert cols[3:] == [f.name for f in fields(cls) if f.name != "cycle"], table
    assert set(schema) == set(ev.TABLES) | set(store.STATIC_TABLES)
    assert [n for n, _ in schema["world_config"]] == ["config_digest", "config"]
    assert not set(store.VIEW_TABLES) & set(schema)  # views, not files


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("store")
    cases = (Case(3, "calm", 1, False), Case(4, "shocked", 1, True))
    rep = run_slice(out, cases, horizon=20, repeats=1, log=lambda *_: None)
    rep["out"] = out
    return rep


def test_files_round_trip_through_the_cli(dataset: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    seg, pq = dataset["out"] / "segment", dataset["out"] / "parquet"
    assert (seg / "episodes.jsonl.gz").exists() and (pq / "episodes" / "seg_0000.parquet").exists()
    # convert (again, into a fresh directory: the same bytes, one thread)
    assert cli.main(["convert", "--segment", str(seg), "--out", str(tmp_path / "again")]) == 0
    con = store.connect()
    for table in store.parse_schema():
        a = store.file_sha256(con, pq / table / "seg_0000.parquet")
        b = store.file_sha256(con, tmp_path / "again" / table / "seg_0000.parquet")
        assert a == b, table
    # manifest + verify
    man = tmp_path / "manifest.json"
    assert cli.main(["manifest", "--dataset", str(pq), "--name", "slice", "--source-commit", "a" * 40,
                     "--out", str(man)]) == 0
    doc = json.loads(man.read_text())
    assert doc["schema_version"] == 1 and doc["engine_version"] == store.ENGINE_VERSION and doc["source_commit"] == "a" * 40
    assert {f["path"].split("/")[0] for f in doc["files"]} == set(store.parse_schema())
    assert cli.main(["verify", "--dataset", str(pq), "--manifest", str(man)]) == 0
    assert "MATCH" in capsys.readouterr().out
    # a changed file is a mismatch
    victim = tmp_path / "copy"
    victim.mkdir()
    for table in store.parse_schema():
        (victim / table).mkdir()
        (victim / table / "seg_0000.parquet").write_bytes((pq / table / "seg_0000.parquet").read_bytes())
    (victim / "episodes" / "seg_0000.parquet").write_bytes(b"x" + (pq / "episodes" / "seg_0000.parquet").read_bytes())
    assert cli.main(["verify", "--dataset", str(victim), "--manifest", str(man)]) == 2
    # query: a SQL file -> a result with its hashes
    sql = tmp_path / "q.sql"
    sql.write_text("SELECT count(*) AS n FROM episodes;")
    res = tmp_path / "result.json"
    assert cli.main(["query", "--sql", str(sql), "--dataset", str(pq), "--manifest", str(man), "--out", str(res)]) == 0
    r = json.loads(res.read_text())
    assert r["rows"] == [[2]] and r["query_sha256"] == hashlib.sha256(sql.read_bytes()).hexdigest()
    assert r["manifest_sha256"] == store.manifest_sha256(doc) and r["engine_version"] == store.ENGINE_VERSION
    assert r["host_arch"]


def test_world_views_read_the_stored_configuration(dataset: dict) -> None:
    con = store.connect()
    store.attach_views(con, dataset["out"] / "parquet")
    cfg = record.world_config(3)
    producers = con.execute(f"SELECT producer, produces FROM world_producers WHERE episode_id = {dataset['episodes'][0]['episode_id']} ORDER BY producer"
                            ).fetchall()
    assert [p for p, _ in producers] == sorted(p.id for p in cfg.producer_configs)
    assert {json.dumps(sorted(json.loads(x))) for _, x in producers} == \
        {json.dumps(sorted(p.produces)) for p in cfg.producer_configs}
    sheets = con.execute("SELECT product, kind, input_product, capacity_type, qty FROM world_sheets "
                         f"WHERE episode_id = {dataset['episodes'][0]['episode_id']}").fetchall()
    want = {(ps.product, "capacity", None, t, q) for ps in cfg.process_sheets for t, q in ps.require.items()} | \
           {(ps.product, "input", g, None, q) for ps in cfg.process_sheets for g, q in ps.inputs.items()}
    assert set(sheets) == want


def test_world_config_is_one_row_per_digest(dataset: dict) -> None:
    con = store.connect()
    store.attach_views(con, dataset["out"] / "parquet")
    assert con.execute("SELECT count(*), count(DISTINCT config_digest) FROM world_config").fetchone() == (2, 2)


def test_sql_files_ship_as_package_data() -> None:
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    data = pyproject["tool"]["setuptools"]["package-data"]["tokenomics"]
    assert "eval/events/*.sql" in data and "eval/events/analyses/*.sql" in data
    here = Path(store.__file__).parent
    assert (here / "schema.sql").exists() and (here / "views.sql").exists()
    assert list((here / "analyses").glob("*.sql"))


def test_the_bucket_round_trip_when_credentials_exist(tmp_path: Path) -> None:
    if not store.ENV_FILE.exists():
        pytest.skip(f"no {store.ENV_FILE}: the bucket path is not exercised (credentials are the user's)")
    con = store.connect()
    root = f"{store.create_secret(con, store.read_env())}/_smoke"
    seg = tmp_path / "seg"
    w = store.SegmentWriter(seg)
    w.write("order_state", 0, [{"cycle": 1, "order_id": "o1", "kind": "consumer", "product": 1, "quantity": 1,
                                "tokens": 1, "funded": True, "age": 0, "accepted_qty": 0, "completed_qty": 0,
                                "failed_qty": 0, "burnt_tokens": 0}])
    w.close()
    store.convert(seg, tmp_path / "local", con)
    assert store.upload(con, seg, tmp_path / "local", f"{root}/{tmp_path.name}", tables=["order_state"]) == []


# --- queries across datasets (ruling 10) ---

TWO_CASES = (Case(3, "calm", 1, False), Case(4, "shocked", 1, True))


@pytest.fixture(scope="module")
def two_datasets(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Two datasets of the same job keys (the same two cases), under different names."""
    out = {}
    base = tmp_path_factory.mktemp("datasets")  # alone in its directory, so a glob over `exp-*` sees these two
    for name in ("exp-a", "exp-b"):
        d = base / name
        rep = run_slice(d, TWO_CASES, horizon=15, repeats=1, log=lambda *_: None, dataset=name)
        con = store.connect()
        man = store.build_manifest(con, d / "parquet", source_commit="b" * 40, name=name)
        (d / "manifest.json").write_text(store.manifest_text(man))
        out[name] = {"dir": d, "report": rep, "manifest": man}
    return out


def test_episode_ids_hash_the_dataset_and_the_job_key() -> None:
    a = record.episode_id("exp-a", "job-1")
    assert a == record.episode_id("exp-a", "job-1")  # the same on a re-run
    assert a != record.episode_id("exp-b", "job-1") and a != record.episode_id("exp-a", "job-2")
    assert 0 <= a < 2**64
    assert record.episode_id("ab", "c") != record.episode_id("a", "bc")  # the separator keeps the pair unambiguous


def test_a_rerun_of_a_dataset_gives_the_same_ids(two_datasets: dict, tmp_path: Path) -> None:
    again = run_slice(tmp_path, TWO_CASES, horizon=15, repeats=1, log=lambda *_: None, dataset="exp-a")
    first = two_datasets["exp-a"]["report"]
    assert [e["episode_id"] for e in again["episodes"]] == [e["episode_id"] for e in first["episodes"]]


def test_one_query_over_two_datasets_with_the_same_job_keys(two_datasets: dict, tmp_path: Path) -> None:
    ids = {n: [e["episode_id"] for e in d["report"]["episodes"]] for n, d in two_datasets.items()}
    assert not set(ids["exp-a"]) & set(ids["exp-b"])  # the same job keys, no id collision
    roots = [d["dir"] / "parquet" for d in two_datasets.values()]
    con = store.connect()
    store.attach_views(con, roots)
    assert con.execute("SELECT count(*), count(DISTINCT episode_id) FROM episodes").fetchone() == (4, 4)
    assert dict(con.execute("SELECT dataset, count(*) FROM episodes GROUP BY dataset").fetchall()) == \
        {"exp-a": 2, "exp-b": 2}
    # every table's rows per dataset are right: the union is the sum of the parts, nothing doubled or lost
    for table in ("bid_outcome", "fund_grant", "order_state", "producer_state"):
        per = dict(con.execute(f"SELECT e.dataset, count(*) FROM {table} t JOIN episodes e USING (episode_id) "
                               "GROUP BY e.dataset").fetchall())
        for name, d in two_datasets.items():
            one = store.connect()
            store.attach_views(one, d["dir"] / "parquet")
            assert per[name] == one.execute(f"SELECT count(*) FROM {table}").fetchone()[0], (table, name)
    # the same worlds in both datasets: one world_config row per digest, and the world views do not double
    assert con.execute("SELECT count(*) FROM world_config").fetchone()[0] == 2
    assert con.execute("SELECT count(*) FROM world_producers").fetchone()[0] == 4 * 12
    # the fund analysis runs over both: one row set per episode, none merged across datasets
    sql = (Path(store.__file__).parent / "analyses" / "fund_accounting.sql").read_text()
    got = {r[0] for r in con.execute(sql).fetchall()}
    assert got == set(ids["exp-a"]) | set(ids["exp-b"])


def test_a_glob_over_datasets_and_the_manifests_of_a_query(two_datasets: dict, tmp_path: Path) -> None:
    parent = Path(two_datasets["exp-a"]["dir"]).parent
    con = store.connect()
    store.attach_views(con, f"{parent}/exp-*/parquet")
    assert con.execute("SELECT count(*) FROM episodes").fetchone()[0] == 4
    sql = tmp_path / "q.sql"
    sql.write_text("SELECT dataset, count(*) AS n FROM episodes GROUP BY dataset ORDER BY dataset;")
    roots = [d["dir"] / "parquet" for d in two_datasets.values()]
    mans = [d["manifest"] for d in two_datasets.values()]
    res = store.run_query(store.connect(), sql, roots, mans)
    assert res["rows"] == [["exp-a", 2], ["exp-b", 2]]
    assert res["manifests_sha256"] == {n: store.manifest_sha256(d["manifest"]) for n, d in two_datasets.items()}
    assert "manifest_sha256" not in res  # a reading pins exactly one manifest
    one = store.run_query(store.connect(), sql, roots[0], mans[0])
    assert one["manifest_sha256"] == store.manifest_sha256(mans[0]) and one["rows"] == [["exp-a", 2]]
    with pytest.raises(ValueError):
        store.run_query(store.connect(), sql, roots, mans[:1])
    # the CLI: --dataset and --manifest repeat, in the same order
    out = tmp_path / "r.json"
    args = ["query", "--sql", str(sql), "--out", str(out)]
    for d in two_datasets.values():
        args += ["--dataset", str(d["dir"] / "parquet"), "--manifest", str(d["dir"] / "manifest.json")]
    assert cli.main(args) == 0
    assert set(json.loads(out.read_text())["manifests_sha256"]) == {"exp-a", "exp-b"}


# --- review concerns 2, 3, 4, 5, 9 ---

KEY, SECRET = "AKIATESTKEY123456", "SECRETMATERIAL7890abcdef"
ENV = {"S3_BUCKET": "b", "S3_ACCESS_KEY": KEY, "S3_SECRET_KEY": SECRET, "S3_LOCATION": "hel1"}


class _Spy:
    """A connection that records every statement and can fail the secret's creation the way a parser error does."""

    def __init__(self, real: object | None, fail: bool) -> None:
        self.real, self.fail, self.sql = real, fail, []

    def execute(self, sql: str, *args: object) -> object:
        import duckdb

        self.sql.append(sql)
        if self.fail and sql.startswith("CREATE OR REPLACE SECRET"):
            raise duckdb.ParserException(f"syntax error near: {sql}; secret leaked here?")
        if self.real is None or self.fail:
            return None
        return self.real.execute(sql, *args)


def test_a_failed_secret_leaks_no_key_material(capsys: pytest.CaptureFixture[str]) -> None:
    import os
    import traceback

    spy = _Spy(None, fail=True)
    with pytest.raises(SystemExit) as info:
        store.create_secret(spy, ENV)
    text = "".join(traceback.format_exception(info.type, info.value, info.tb)) + str(info.value.code)
    assert KEY not in text and SECRET not in text and "ParserException" in text
    assert info.value.__cause__ is None and info.value.__suppress_context__
    assert all(KEY not in q and SECRET not in q for q in spy.sql)  # no statement ever held the keys
    assert "AWS_ACCESS_KEY_ID" not in os.environ or os.environ["AWS_ACCESS_KEY_ID"] != KEY


def test_the_secret_is_built_without_the_keys_in_any_statement() -> None:
    import os

    con = store.connect()
    spy = _Spy(con, fail=False)
    try:
        root = store.create_secret(spy, ENV)
    except SystemExit as exc:  # the aws extension needs the network once per machine
        pytest.skip(f"aws extension not available: {exc}")
    assert root == "s3://b/events/v1"
    assert all(KEY not in q and SECRET not in q for q in spy.sql)
    assert os.environ.get("AWS_ACCESS_KEY_ID") != KEY and os.environ.get("AWS_SECRET_ACCESS_KEY") != SECRET
    shown = con.execute("SELECT secret_string FROM duckdb_secrets()").fetchone()[0]
    assert SECRET not in shown  # DuckDB redacts it too


def test_a_query_refuses_a_glob_root_and_checks_the_names(two_datasets: dict, tmp_path: Path) -> None:
    sql = tmp_path / "q.sql"
    sql.write_text("SELECT count(*) FROM episodes;")
    a, b = two_datasets["exp-a"], two_datasets["exp-b"]
    parent = Path(a["dir"]).parent
    with pytest.raises(ValueError, match="glob"):
        store.run_query(store.connect(), sql, f"{parent}/exp-*/parquet", a["manifest"])
    # the manifests must name the datasets the episodes name
    wrong = dict(b["manifest"], dataset="exp-c")
    with pytest.raises(ValueError, match="manifests name"):
        store.run_query(store.connect(), sql, [a["dir"] / "parquet", b["dir"] / "parquet"], [a["manifest"], wrong])
    with pytest.raises(ValueError, match="dataset's name"):
        store.run_query(store.connect(), sql, [a["dir"] / "parquet"], dict(a["manifest"], dataset=""))
    # the CLI goes through the same check
    with pytest.raises(ValueError, match="glob"):
        cli.main(["query", "--sql", str(sql), "--out", str(tmp_path / "r.json"), "--dataset",
                  f"{parent}/exp-*/parquet", "--manifest", str(a["dir"] / "manifest.json")])


def test_two_datasets_of_one_name_collide_and_are_refused(tmp_path: Path) -> None:
    for d in ("one", "two"):  # two local runs both called `run`
        run_slice(tmp_path / d, TWO_CASES[:1], horizon=8, repeats=1, log=lambda *_: None, dataset="run")
    con = store.connect()
    with pytest.raises(ValueError, match="episode ids occur twice"):
        store.attach_views(con, [tmp_path / "one" / "parquet", tmp_path / "two" / "parquet"])
    with pytest.raises(ValueError, match="twice"):
        store.attach_views(store.connect(), [tmp_path / "one" / "parquet", tmp_path / "one" / "parquet"])
    sql = tmp_path / "q.sql"
    sql.write_text("SELECT 1;")
    man = store.build_manifest(store.connect(), tmp_path / "one" / "parquet", source_commit="c" * 40, name="run")
    with pytest.raises(ValueError):
        store.run_query(store.connect(), sql, [tmp_path / "one" / "parquet", tmp_path / "two" / "parquet"], [man, man])


def test_verify_flags_a_parquet_file_the_manifest_does_not_name(dataset: dict, tmp_path: Path) -> None:
    import shutil

    pq = tmp_path / "pq"
    shutil.copytree(dataset["out"] / "parquet", pq)
    con = store.connect()
    man = store.build_manifest(con, pq, source_commit="a" * 40, name="slice")
    assert store.verify(con, pq, man) == []
    shutil.copy(pq / "episodes" / "seg_0000.parquet", pq / "episodes" / "seg_0001.parquet")
    bad = store.verify(con, pq, man)
    assert bad == ["episodes/seg_0001.parquet: in the dataset but not in the manifest"]


def test_upload_resumes_over_an_identical_object_and_refuses_a_different_one(dataset: dict, tmp_path: Path) -> None:
    con = store.connect()
    seg, local, remote = dataset["out"] / "segment", dataset["out"] / "parquet", tmp_path / "bucket"
    assert store.upload(con, seg, local, str(remote), 0) == []  # first upload
    again = store.upload(con, seg, local, str(remote), 0)  # a resume: the same bytes are already there
    assert again == []
    victim = remote / "episodes" / "seg_0000.parquet"
    victim.write_bytes(b"not the same object")
    with pytest.raises(SystemExit, match="exists and differs"):
        store.upload(con, seg, local, str(remote), 0)
