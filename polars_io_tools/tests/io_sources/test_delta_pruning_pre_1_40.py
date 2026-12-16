"""The file pruning ``scan_delta`` does itself before Polars 1.40 (``polars_io_tools/_legacy/delta_pruning_pre_1_40.py``).

These tests look at which files are listed. That a filter on a partitioned table gives the right rows is tested on
every Polars version in ``test_delta_io.py``. Delete this file with the module it tests.
"""

from dataclasses import KW_ONLY, dataclass
from datetime import datetime, timedelta

import polars as pl
import pytest

import polars_io_tools as cpl
from polars_io_tools._compat import POLARS_PRUNES_DELTA_FILES
from polars_io_tools.tests.helpers.cases import as_params

deltalake = pytest.importorskip("deltalake")
DeltaTable, write_deltalake = deltalake.DeltaTable, deltalake.write_deltalake

from polars_io_tools._legacy import delta_pruning_pre_1_40  # noqa: E402 -- needs deltalake

pytestmark = pytest.mark.skipif(POLARS_PRUNES_DELTA_FILES, reason="from Polars 1.40 scan_delta leaves file skipping to Polars")


@pytest.fixture(scope="module")
def partitioned(tmp_path_factory) -> str:
    """A table with p in {"A", "B", None}, partitioned by p."""
    path = str(tmp_path_factory.mktemp("delta") / "partitioned")
    write_deltalake(path, pl.DataFrame({"x": [1, 2, 10, 20, 100], "p": ["A", "A", "B", "B", None]}).to_arrow(), partition_by=["p"])
    return path


@dataclass(frozen=True)
class ListingCase:
    """A filter on the table partitioned by ``p``, and how ``scan_delta`` lists the files for it."""

    id: str
    _: KW_ONLY
    predicate: pl.Expr
    pushdown: bool = True
    # whether the partition filters are built at all
    prunes: bool = True
    # whether the files are listed with no partition filter
    lists_every_file: bool = False


@pytest.mark.parametrize(
    "case",
    as_params(
        [
            ListingCase("no_pushdown_does_not_prune", predicate=pl.col("p") == "A", pushdown=False, prunes=False),
            ListingCase("pushdown_prunes", predicate=pl.col("p") == "A"),
            # a range on a partition column cannot prune
            ListingCase("all_unsupported_ops_fallback", predicate=pl.col("p") < "B", lists_every_file=True),
            ListingCase(
                "mixed_or_clause_unsafe_prune", predicate=(pl.col("p") < "B") | (pl.col("p") == "B") | pl.col("p").is_null(), lists_every_file=True
            ),
        ]
    ),
)
def test_scan_delta_lists_the_files_of_the_matching_partitions(partitioned, monkeypatch, case: ListingCase):
    calls = {"partition_uris": 0, "file_uris_filters": []}
    get_uris, file_uris = delta_pruning_pre_1_40._get_partition_uris, DeltaTable.file_uris

    def spy_uris(*args, **kwargs):
        calls["partition_uris"] += 1
        return get_uris(*args, **kwargs)

    def spy_file_uris(self, *args, **kwargs):
        calls["file_uris_filters"].append(kwargs.get("partition_filters"))
        return file_uris(self, *args, **kwargs)

    monkeypatch.setattr(delta_pruning_pre_1_40, "_get_partition_uris", spy_uris)
    monkeypatch.setattr(DeltaTable, "file_uris", spy_file_uris)
    cpl.scan_delta(partitioned, credential_provider=None, pushdown_predicate_deltalake=case.pushdown).filter(case.predicate).collect()
    assert (calls["partition_uris"] >= 1) == case.prunes
    if case.lists_every_file:
        assert None in calls["file_uris_filters"]


def test_delta_partition_pushdown_datetime_mapped_eq_prunes_uris(tmp_path):
    """An equality on a datetime partition column lists only the matching partition's files."""
    path = str(tmp_path / "t")
    start = datetime(2025, 1, 1)
    # Delta stores timestamps in microseconds
    frame = pl.DataFrame({"ts": pl.Series([start, start + timedelta(seconds=1)]).cast(pl.Datetime("us")), "x": [1, 2]})
    write_deltalake(path, frame.to_arrow(), partition_by=["ts"])
    dt = DeltaTable(path)
    pruned = delta_pruning_pre_1_40._get_partition_uris(
        dt, pl.col("ts") == pl.lit(start + timedelta(seconds=1)).cast(pl.Datetime("ns")), mapping=None
    )
    assert 1 <= len(pruned) < len(dt.file_uris())
