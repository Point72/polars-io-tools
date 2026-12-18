"""``scan_db(..., use_polars_scan_database=True)``, which hands the read to ``pl.scan_database`` (Polars 2.2 or newer).

The reads run against a DuckDB file that ``pl.scan_database`` opens itself with the duckdb driver, so no ODBC and no
fake reader is involved. The default reader of ``scan_db`` is tested in ``test_lazy_sql_reader.py``.
"""

from importlib.util import find_spec

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polars_io_tools as cpl
from polars_io_tools._compat import POLARS_HAS_SCAN_DATABASE
from polars_io_tools.io_sources import lazy_sql_reader
from polars_io_tools.io_sources.partitions import by_value
from polars_io_tools.tests.helpers.cases import as_params
from polars_io_tools.tests.helpers.sql_backends import FakeDatabase, bond_holidays_df, duckdb_with_tables, employee_test_scores_df
from polars_io_tools.tests.helpers.sql_query_cases import SHARED_QUERIES, QueryCase

duckdb = pytest.importorskip("duckdb")

needs_scan_database = pytest.mark.skipif(
    not POLARS_HAS_SCAN_DATABASE or find_spec("polars_database") is None,
    reason="pl.scan_database needs Polars >= 2.2 with the polars[database] extra",
)

TABLES = {"SampleA": bond_holidays_df, "EmployeeTbl": employee_test_scores_df}


@pytest.fixture(scope="module")
def database_uri(tmp_path_factory) -> str:
    """The URI of a DuckDB file that holds the tables of the shared query cases."""
    path = tmp_path_factory.mktemp("duckdb") / "tables.duckdb"
    conn = duckdb.connect(str(path))
    for name, frame in TABLES.items():
        conn.register("__frame", frame().to_arrow())
        conn.execute(f"CREATE TABLE {name} AS SELECT * FROM __frame")
        conn.unregister("__frame")
    conn.close()
    return f"duckdb:///{path}"


@pytest.fixture(scope="module")
def database():
    """The same tables in an in-memory DuckDB, to ask what the database answers to a query."""
    conn = duckdb_with_tables(**{name: frame() for name, frame in TABLES.items()})
    yield FakeDatabase(conn)
    conn.close()


@needs_scan_database
@pytest.mark.parametrize("case", as_params(SHARED_QUERIES))
def test_shared_queries_match_the_database(database_uri, database, case: QueryCase):
    """The queries scan_db and scan_clickhouse share give the database's answer put through the same Polars steps."""
    want = case.steps(database.run_directly(case.query).lazy()).collect()
    lf = case.steps(cpl.scan_db(case.query, database_uri, use_polars_scan_database=True))
    got = lf.collect()
    # pl.scan_database returns rows in no particular order
    assert_frame_equal(got, want, check_row_order=False)
    assert lf.collect_schema() == got.schema
    if case.expected_height is not None:
        assert got.height == case.expected_height


@needs_scan_database
def test_a_filter_reaches_the_sql_polars_sends(database_uri):
    lf = cpl.scan_db("SELECT item_id, year FROM SampleA", database_uri, use_polars_scan_database=True).filter(pl.col("year") > 2015)
    assert '"year" > 2015' in lf.explain()


@needs_scan_database
def test_keyword_arguments_go_to_scan_database(database_uri):
    """``schema_overrides`` and ``order_by`` are arguments of pl.scan_database, not of arrow-odbc."""
    lf = cpl.scan_db(
        "SELECT item_id, year FROM SampleA", database_uri, use_polars_scan_database=True, schema_overrides={"year": pl.Int32}, order_by="item_id"
    )
    want = bond_holidays_df().select("item_id", pl.col("year").cast(pl.Int32)).sort("item_id", maintain_order=True)
    assert lf.collect_schema()["year"] == pl.Int32
    assert lf.collect()["item_id"].to_list() == want["item_id"].to_list()
    assert_frame_equal(lf.collect(), want, check_row_order=False)


@needs_scan_database
def test_the_read_is_handed_to_scan_database_without_odbc(monkeypatch):
    """The query, the connection, ``fetch_size`` and the other keyword arguments reach pl.scan_database, and the
    connection is not opened with ODBC to find its dialect or schema."""
    calls = []
    returned = pl.LazyFrame({"a": [1]})

    def scan_database(*args, **kwargs):
        calls.append((args, kwargs))
        return returned

    def fail(*args, **kwargs):
        raise AssertionError("scan_db connected with ODBC")

    monkeypatch.setattr(pl, "scan_database", scan_database)
    monkeypatch.setattr(lazy_sql_reader, "get_sqlglot_dialect_odbc", fail)
    monkeypatch.setattr(lazy_sql_reader, "get_schema_from_query_odbc", fail)
    connection = object()
    lf = cpl.scan_db("SELECT 1 AS a", connection, fetch_size=7, description="ignored", use_polars_scan_database=True, dialect="duckdb")
    assert lf is returned
    assert calls == [(("SELECT 1 AS a", connection), {"batch_size": 7, "dialect": "duckdb"})]


@needs_scan_database
@pytest.mark.parametrize(
    ("scan_kwargs", "message"),
    [
        ({"partitions": by_value("year")}, "cannot be combined with `partitions`"),
        ({"partitions": []}, "cannot be combined with `partitions`"),
        ({"cast_map": {"year": pl.Int32}}, "cannot be combined with `cast_map`"),
        ({"max_concurrency": 2}, "cannot be combined with `max_concurrency`"),
    ],
    ids=["partitioner", "explicit_partitions", "cast_map", "max_concurrency"],
)
def test_arguments_scan_database_cannot_honour_raise(database_uri, scan_kwargs, message):
    with pytest.raises(ValueError, match=message):
        cpl.scan_db("SELECT item_id, year FROM SampleA", database_uri, use_polars_scan_database=True, **scan_kwargs)


@pytest.mark.skipif(POLARS_HAS_SCAN_DATABASE, reason="Polars >= 2.2 has pl.scan_database")
def test_use_polars_scan_database_needs_polars_2_2():
    with pytest.raises(ValueError, match="needs Polars 2.2 or newer"):
        cpl.scan_db("SELECT 1", "duckdb:///unused.duckdb", use_polars_scan_database=True)
