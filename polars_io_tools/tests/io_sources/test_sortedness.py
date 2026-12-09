"""known_sorted and known_sortedness: the sort order Polars knows a plan has."""

import datetime as dt
import logging

import polars as pl
import pytest
from polars.exceptions import ColumnNotFoundError
from polars.io.plugins import register_io_source
from polars.testing import assert_frame_equal

import polars_io_tools
from polars_io_tools._compat import POLARS_ELIDES_SORTED_SORTS
from polars_io_tools.io_sources import sortedness
from polars_io_tools.io_sources.sortedness import Sortedness, _known_sort_order, known_sorted, known_sortedness
from polars_io_tools.io_sources.util import register_io_source_with_is_pure

reads_known_sortedness = pytest.mark.skipif(not POLARS_ELIDES_SORTED_SORTS, reason="known sortedness is read from Polars 1.40.0")

_SORTABLE = pl.DataFrame({"t": [3, 1, 2], "id": [1, 1, 0], "x": [7, 8, 9]})
_NULLABLE = pl.DataFrame({"t": [3, None, 1, 2], "id": [1, 1, 0, 0]})
_ASCENDING = Sortedness([False], [False])
_NO_KNOWN_ORDER = ([], Sortedness([], []))


@pytest.mark.parametrize(
    ("frame", "by", "options", "known"),
    [
        pytest.param(_SORTABLE.lazy().set_sorted("t"), ["t"], {}, True, id="hinted"),
        pytest.param(_SORTABLE.lazy().set_sorted("t"), "t", {}, True, id="hinted_by_a_column_name"),
        pytest.param(_SORTABLE.lazy().sort("t").filter(pl.col("x") > 7), ["t"], {}, True, id="sorted_then_filtered"),
        pytest.param(_SORTABLE.lazy().sort("id", "t"), ["id", "t"], {}, True, id="sorted_by_two_columns"),
        pytest.param(_SORTABLE.sort("t").lazy(), ["t"], {}, True, id="sorted_frame"),
        pytest.param(_SORTABLE.lazy().sort("t", "id"), ["t"], {}, True, id="sort_key_prefix"),
        pytest.param(_SORTABLE.lazy().set_sorted(["t", "id"]), ["t"], {}, True, id="hinted_key_prefix"),
        pytest.param(_SORTABLE.lazy().sort("t").head(2), ["t"], {}, True, id="sorted_then_head"),
        pytest.param(_SORTABLE.lazy().sort("id", "t"), ["t"], {}, False, id="sorted_by_another_column_first"),
        pytest.param(_SORTABLE.lazy().set_sorted("t"), ["t", "id"], {}, False, id="sorted_by_fewer_columns"),
        pytest.param(_SORTABLE.lazy().sort("t", descending=True), ["t"], {}, False, id="sorted_descending"),
        pytest.param(_SORTABLE.lazy().sort("t", descending=True), ["t"], {"descending": True}, True, id="probed_descending"),
        pytest.param(_SORTABLE.lazy().set_sorted("t", descending=True), "t", {"descending": True}, True, id="hinted_descending"),
        pytest.param(_SORTABLE.lazy().set_sorted("t"), "t", {"descending": True}, False, id="hinted_ascending_probed_descending"),
        pytest.param(
            _SORTABLE.lazy().sort("id", "t", descending=[False, True]),
            ["id", "t"],
            {"descending": [False, True]},
            True,
            id="mixed_directions",
        ),
        pytest.param(_NULLABLE.lazy().sort("t", nulls_last=True), "t", {"nulls_last": True}, True, id="nulls_last"),
        pytest.param(_NULLABLE.lazy().sort("t", nulls_last=True), "t", {}, False, id="nulls_last_probed_nulls_first"),
        pytest.param(_NULLABLE.lazy().sort("t"), "t", {"nulls_last": True}, False, id="nulls_first_probed_nulls_last"),
        pytest.param(_SORTABLE.lazy().sort("t").with_columns(pl.col("t") + 1), ["t"], {}, False, id="sort_key_overwritten"),
        pytest.param(_SORTABLE.lazy(), ["t"], {}, False, id="unsorted"),
        pytest.param(_SORTABLE.lazy().set_sorted("t"), ["missing"], {}, False, id="missing_column"),
        pytest.param(_SORTABLE.lazy().set_sorted("t"), [], {}, False, id="no_columns"),
    ],
)
def test_known_sorted(frame, by, options, known):
    assert known_sorted(frame, by, **options) == (known and POLARS_ELIDES_SORTED_SORTS)


@pytest.mark.parametrize(
    ("frame", "by", "options"),
    [
        pytest.param(_SORTABLE.lazy().sort("t").filter(pl.col("x") > 7), ["t"], {}, id="sorted_then_filtered"),
        pytest.param(_SORTABLE.lazy().sort("id", "t"), ["id", "t"], {}, id="sorted_by_two_columns"),
        pytest.param(_SORTABLE.lazy().sort("t", "id"), ["t"], {}, id="sort_key_prefix"),
        pytest.param(_SORTABLE.lazy().sort("t").head(2), ["t"], {}, id="sorted_then_head"),
        pytest.param(
            _SORTABLE.lazy().sort("id", "t", descending=[False, True]),
            ["id", "t"],
            {"descending": [False, True]},
            id="mixed_directions",
        ),
        pytest.param(_NULLABLE.lazy().sort("t", nulls_last=True), ["t"], {"nulls_last": True}, id="nulls_last"),
    ],
)
def test_known_sorted_frames_are_in_that_order(frame, by, options):
    assert known_sorted(frame, by, **options) == POLARS_ELIDES_SORTED_SORTS
    out = frame.collect()
    assert_frame_equal(out, out.sort(by, maintain_order=True, **options))


@pytest.mark.parametrize(
    "values",
    [
        [dt.date(2024, 1, 1), dt.date(2024, 1, 2)],
        [dt.datetime(2024, 1, 1), dt.datetime(2024, 1, 2)],
        ["a", "b"],
        pl.Series(["a", "b"], dtype=pl.Categorical),
        [1.5, 2.5],
        [False, True],
    ],
    ids=["Date", "Datetime", "String", "Categorical", "Float64", "Boolean"],
)
def test_known_sorted_for_key_dtypes(values):
    lf = pl.LazyFrame({"k": values, "v": [1, 2]})
    assert known_sorted(lf.set_sorted("k"), "k") == POLARS_ELIDES_SORTED_SORTS
    assert not known_sorted(lf, "k")


def test_columns_can_be_a_list_or_separate_arguments():
    lf = _SORTABLE.lazy().sort("id", "t")
    assert known_sorted(lf, "id", "t") == known_sorted(lf, ["id", "t"]) == POLARS_ELIDES_SORTED_SORTS
    assert known_sorted(lf, ["id"], "t") == POLARS_ELIDES_SORTED_SORTS
    assert not known_sorted(lf, "t", "id")


def test_known_sorted_rejects_flags_that_do_not_match_the_columns():
    with pytest.raises(ValueError, match="descending has 1 entries for 2 columns"):
        known_sorted(_SORTABLE.lazy(), ["t", "id"], descending=[True])
    with pytest.raises(ValueError, match="nulls_last has 2 entries for 1 columns"):
        known_sorted(_SORTABLE.lazy(), "t", nulls_last=[True, False])


def test_known_sorted_does_not_see_through_an_io_source():
    lf = register_io_source_with_is_pure(lambda *_: iter([_SORTABLE.sort("t")]), schema=_SORTABLE.schema)
    assert not known_sorted(lf, ["t"])
    assert known_sorted(lf.set_sorted("t"), ["t"]) == POLARS_ELIDES_SORTED_SORTS


def test_known_sorted_does_not_run_the_plan():
    def source(with_columns, predicate, n_rows, batch_size):
        raise AssertionError("the plan was run")
        yield

    lf = register_io_source(source, schema={"t": pl.Int64}).set_sorted("t")
    assert known_sorted(lf, "t") == POLARS_ELIDES_SORTED_SORTS


def test_known_sorted_for_a_plan_with_a_cache(tmp_path):
    """A subplan used twice is cached, which adds CACHE nodes to the plan."""
    _SORTABLE.write_parquet(tmp_path / "data.parquet")
    reused = pl.scan_parquet(tmp_path / "data.parquet").sort("t").with_columns(y=pl.col("x") * 2)
    lf = pl.concat([reused, reused]).sort("t")
    assert "CACHE" in lf.explain()
    assert known_sorted(lf, "t") == POLARS_ELIDES_SORTED_SORTS


@reads_known_sortedness
def test_a_merge_join_already_in_the_plan_does_not_count(tmp_path):
    """Only the join added by the check counts, or non-key columns would read as sorted."""
    _SORTABLE.sort("t").write_parquet(tmp_path / "data.parquet")
    scan = pl.scan_parquet(tmp_path / "data.parquet")
    lf = scan.set_sorted("t").join(scan.select("t", y="x").set_sorted("t"), on="t", maintain_order="left_right")
    assert 'label="merge-join' in lf.show_graph(engine="streaming", plan_stage="physical", show=False, raw_output=True)
    assert known_sortedness(lf, "x") is None
    assert not known_sorted(lf, "y")


def test_the_package_exports_the_sortedness_helpers():
    assert polars_io_tools.known_sorted is known_sorted
    assert polars_io_tools.known_sortedness is known_sortedness
    assert polars_io_tools.Sortedness is Sortedness


@reads_known_sortedness
@pytest.mark.parametrize(
    ("frame", "by", "expected"),
    [
        pytest.param(_SORTABLE.lazy().set_sorted("t"), ["t"], _ASCENDING, id="hinted"),
        pytest.param(_SORTABLE.lazy().set_sorted("t"), "t", _ASCENDING, id="hinted_by_a_column_name"),
        pytest.param(_SORTABLE.sort("t").lazy(), ["t"], _ASCENDING, id="sorted_frame"),
        pytest.param(_SORTABLE.lazy().sort("t", descending=True), ["t"], Sortedness([True], [False]), id="descending"),
        pytest.param(_NULLABLE.lazy().sort("t", nulls_last=True), ["t"], Sortedness([False], [True]), id="nulls_last"),
        pytest.param(_NULLABLE.lazy().sort("t", descending=True, nulls_last=True), ["t"], Sortedness([True], [True]), id="descending_nulls_last"),
        pytest.param(
            _SORTABLE.lazy().sort("id", "t", descending=[False, True]),
            ["id", "t"],
            Sortedness([False, True], [False, False]),
            id="mixed_directions",
        ),
        pytest.param(_SORTABLE.lazy().sort("t", "id"), ["t"], _ASCENDING, id="sort_key_prefix"),
        pytest.param(_SORTABLE.lazy().sort("id", "t"), ["t"], None, id="sorted_by_another_column_first"),
        pytest.param(_SORTABLE.lazy().set_sorted("t"), ["t", "id"], None, id="sorted_by_fewer_columns"),
        pytest.param(_SORTABLE.lazy().sort("t").with_columns(pl.col("t").shuffle(seed=1)), ["t"], None, id="order_changed_after_sort"),
        pytest.param(_SORTABLE.lazy(), ["t"], None, id="unsorted"),
    ],
)
def test_known_sortedness(frame, by, expected):
    assert known_sortedness(frame, by) == expected


@reads_known_sortedness
def test_known_sortedness_can_be_passed_to_set_sorted():
    hinted = _SORTABLE.lazy().set_sorted(["id", "t"], descending=[True, False], nulls_last=[False, True])
    known = known_sortedness(hinted, "id", "t")
    assert known == Sortedness([True, False], [False, True])
    assert known_sortedness(_SORTABLE.lazy().set_sorted(["id", "t"], **known._asdict()), ["id", "t"]) == known


def test_known_sortedness_needs_a_column():
    with pytest.raises(ValueError, match="at least one column"):
        known_sortedness(_SORTABLE.lazy(), [])


@reads_known_sortedness
def test_known_sortedness_rejects_a_column_that_is_not_in_the_frame():
    with pytest.raises(ColumnNotFoundError, match="missing"):
        known_sortedness(_SORTABLE.lazy().set_sorted("t"), "t", "missing")


@pytest.mark.skipif(POLARS_ELIDES_SORTED_SORTS, reason="known sortedness is read from Polars 1.40.0")
def test_nothing_is_known_before_polars_1_40():
    lf = _SORTABLE.lazy().set_sorted("t")
    with pytest.raises(RuntimeError, match="needs Polars 1.40.0 or later"):
        known_sortedness(lf, "t")
    assert not known_sorted(lf, "t")
    assert _known_sort_order(lf) == _NO_KNOWN_ORDER


@reads_known_sortedness
class TestSelfCheck:
    """The first use checks that the installed Polars still plans the check as expected."""

    @pytest.fixture(autouse=True)
    def _fresh_self_check(self):
        sortedness._probe_error.cache_clear()
        yield
        sortedness._probe_error.cache_clear()

    def test_a_hint_that_cannot_be_read_back(self, monkeypatch, caplog):
        monkeypatch.setattr(pl.LazyFrame, "show_graph", lambda *args, **kwargs: 'digraph polars {\n1 [label="equi-join"];\n}\n')
        lf = _SORTABLE.lazy().set_sorted("t")
        with caplog.at_level(logging.WARNING):
            with pytest.raises(RuntimeError, match="a set_sorted hint could not be read back"):
                known_sortedness(lf, "t")
            assert not known_sorted(lf, "t")
            assert _known_sort_order(lf) == _NO_KNOWN_ORDER
        assert caplog.text.count("cannot tell which frames Polars") == 1

    def test_every_frame_reading_as_sorted(self, monkeypatch):
        monkeypatch.setattr(sortedness, "_merge_join_selected", lambda *args: True)
        with pytest.raises(RuntimeError, match="a frame without a sortedness hint read as sorted"):
            known_sortedness(_SORTABLE.lazy(), "t")
        assert not known_sorted(_SORTABLE.lazy(), "t")

    def test_a_plan_that_cannot_be_read(self, monkeypatch):
        def show_graph(*args, **kwargs):
            raise TypeError("no physical plan")

        monkeypatch.setattr(pl.LazyFrame, "show_graph", show_graph)
        with pytest.raises(RuntimeError, match="failed with TypeError: no physical plan"):
            known_sortedness(_SORTABLE.lazy().set_sorted("t"), "t")
        assert not known_sorted(_SORTABLE.lazy().set_sorted("t"), "t")


@pytest.mark.parametrize(
    ("frame", "columns", "order"),
    [
        pytest.param(_SORTABLE.lazy().set_sorted("t"), ["t"], _ASCENDING, id="hinted"),
        pytest.param(
            _SORTABLE.lazy().sort("id", "t").filter(pl.col("x") > 7),
            ["id", "t"],
            Sortedness([False, False], [False, False]),
            id="sorted_by_two_columns",
        ),
        pytest.param(_SORTABLE.rename({"t": "t t", "id": "t"}).lazy().set_sorted("t t"), ["t t"], _ASCENDING, id="overlapping_names"),
        pytest.param(_SORTABLE.lazy().sort("t", descending=True), ["t"], Sortedness([True], [False]), id="sorted_descending"),
        pytest.param(_SORTABLE.lazy().set_sorted("t", descending=True), ["t"], Sortedness([True], [False]), id="hinted_descending"),
        pytest.param(_NULLABLE.lazy().sort("t", nulls_last=True), ["t"], Sortedness([False], [True]), id="sorted_nulls_last"),
        pytest.param(_SORTABLE.lazy().sort("t").with_columns(pl.col("t").shuffle(seed=1)), *_NO_KNOWN_ORDER, id="order_changed_after_sort"),
        pytest.param(_SORTABLE.lazy(), *_NO_KNOWN_ORDER, id="unsorted"),
    ],
)
def test_known_sort_order(frame, columns, order):
    assert _known_sort_order(frame) == ((columns, order) if POLARS_ELIDES_SORTED_SORTS else _NO_KNOWN_ORDER)
