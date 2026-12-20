"""add-gate-v4 9.5 (ruling 23; DIAGNOSTICS 72): the ported thin-stock queries are package files named literally by
their module, every run names a known query, and the match query reads its kind from `match_kind` (the scratch's
f-string parameter replaced)."""

from __future__ import annotations

from tokenomics.eval import thin_stock as T


def test_the_queries_are_packaged_and_every_run_names_one() -> None:
    assert set(T.QUERIES) == {"lost", "other", "rise", "match", "tier", "cap"}
    for name, path in T.QUERIES.items():
        assert path.is_file() and path.name == f"thin_stock_{name}.sql"
        assert "FROM" in path.read_text() and "ep" in path.read_text()
    assert {s["query"] for s in T.RUNS} == set(T.QUERIES)
    assert len({s["name"] for s in T.RUNS}) == len(T.RUNS)
    assert all(s["arms"] and s["worlds"].startswith("dev-") for s in T.RUNS)


def test_the_match_query_reads_its_kind_from_a_table() -> None:
    q = T.QUERIES["match"].read_text()
    assert "(SELECT kind FROM match_kind)" in q and "{kind}" not in q
