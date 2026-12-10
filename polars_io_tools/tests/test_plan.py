from pathlib import Path

import polars as pl
import pytest
from polars._typing import JoinStrategy

from polars_io_tools import PlanVisitor, parse_plan, plan
from polars_io_tools.io_sources.base import AggNode, BaseExprNode, BinaryExprNode, CastNode, ColumnNode, LiteralNode, NodeTraverserParser, WindowNode


@pytest.fixture
def lf() -> pl.LazyFrame:
    return pl.LazyFrame(schema={"x": pl.Int32, "g": pl.String, "d": pl.Date})


def column(expr: BaseExprNode) -> str:
    assert isinstance(expr, ColumnNode)
    return expr.name


def test_filters_stay_separate_above_dataframe_scan(lf: pl.LazyFrame) -> None:
    root = parse_plan(lf.filter(pl.col("x") > 1).filter(pl.col("g") == "A"))
    assert isinstance(root, plan.Filter)
    inner = root.input
    assert isinstance(inner, plan.Filter)
    for expr, name, value in [(root.predicate, "g", "A"), (inner.predicate, "x", 1)]:
        assert isinstance(expr, BinaryExprNode)
        assert expr.expr is None and expr.output_name == name
        assert column(expr.left) == name
        assert isinstance(expr.right, LiteralNode) and expr.right.value == value
    assert isinstance(inner.input, plan.DataFrameScan)
    assert inner.input.schema == lf.collect_schema()


def test_file_scan_keeps_source_schema_and_read_limit(tmp_path: Path) -> None:
    path = tmp_path / "source.parquet"
    pl.DataFrame({"n": [1], "s": ["a"]}).write_parquet(path)
    root = parse_plan(pl.scan_parquet(path, n_rows=7).select("n"))
    assert isinstance(root, plan.Select) and isinstance(root.input, plan.Scan)
    scan = root.input
    assert scan.schema == pl.Schema({"n": pl.Int64, "s": pl.String})
    assert scan.format == "parquet" and scan.paths == (str(path),)
    assert scan.slice == plan.RowSlice(offset=0, length=7)


def test_projection_and_window_keep_output_names(lf: pl.LazyFrame) -> None:
    root = parse_plan(lf.with_columns(total=pl.col("x").sum().over("g")).select("total", pl.col("g").alias("key")))
    assert isinstance(root, plan.Select)
    assert [(column(e), e.output_name) for e in root.exprs] == [("total", "total"), ("g", "key")]
    assert isinstance(root.input, plan.HStack)
    (window,) = root.input.exprs
    assert isinstance(window, WindowNode) and window.output_name == "total"
    assert window.mapping == "groups_to_rows"
    assert [column(e) for e in window.partition_by] == ["g"]
    assert isinstance(window.function, AggNode) and window.function.name == "sum"
    assert column(window.function.arguments[0]) == "x"


def test_group_by_having(lf: pl.LazyFrame) -> None:
    root = parse_plan(lf.group_by("g", maintain_order=True).having(pl.col("x").sum() > 5).agg(total=pl.col("x").sum()))
    assert isinstance(root, plan.Select) and isinstance(root.input, plan.Filter)
    group = root.input.input
    assert isinstance(group, plan.GroupBy) and group.maintain_order
    assert [column(e) for e in group.keys] == ["g"]
    assert group.dynamic is group.rolling is group.slice is None
    agg, condition = group.aggs
    assert isinstance(agg, AggNode) and (agg.name, agg.output_name) == ("sum", "total")
    assert isinstance(condition, BinaryExprNode) and column(root.input.predicate) == condition.output_name


def test_dynamic_group_by_calendar_components(lf: pl.LazyFrame) -> None:
    root = parse_plan(
        lf.group_by_dynamic(
            "d",
            group_by="g",
            every="2mo3w4d5h",
            period="6y",
            offset="-7d8h",
            include_boundaries=True,
            closed="both",
            label="datapoint",
            start_by="monday",
        ).agg(total=pl.col("x").sum())
    )
    assert isinstance(root, plan.GroupBy)
    assert [column(e) for e in root.keys] == ["g"] and root.aggs[0].output_name == "total"
    opts = root.dynamic
    assert opts is not None and opts.index_column == "d"
    assert opts.every == plan.Duration(months=2, weeks=3, days=4, nanoseconds=18_000_000_000_000, parsed_int=False, negative=False)
    assert opts.period.months == 72
    assert opts.offset == plan.Duration(months=0, weeks=0, days=7, nanoseconds=28_800_000_000_000, parsed_int=False, negative=True)
    assert (opts.label, opts.closed_window, opts.include_boundaries, opts.start_by) == ("data_point", "both", True, "monday")


def test_rolling_group_by_index_units(lf: pl.LazyFrame) -> None:
    root = parse_plan(lf.rolling("x", period="4i", offset="-2i", closed="left").agg(pl.len()))
    assert isinstance(root, plan.GroupBy) and root.dynamic is None
    opts = root.rolling
    assert opts is not None and (opts.index_column, opts.closed_window) == ("x", "left")
    assert opts.period == plan.Duration(months=0, weeks=0, days=0, nanoseconds=4, parsed_int=True, negative=False)
    assert opts.offset == plan.Duration(months=0, weeks=0, days=0, nanoseconds=2, parsed_int=True, negative=True)


@pytest.mark.parametrize("how", ["inner", "left", "right", "full", "semi", "anti"])
def test_join_order_keys_and_options(lf: pl.LazyFrame, how: JoinStrategy) -> None:
    right = pl.LazyFrame(schema={"n": pl.Int64, "g": pl.String})
    left = lf.filter(pl.col("x") > 0)
    root = parse_plan(
        left.join(right, how=how, left_on="x", right_on="n", suffix="_other", coalesce=False, nulls_equal=True, maintain_order="right_left")
    )
    assert isinstance(root, plan.Join) and root.options.how == how
    assert isinstance(root.left, plan.Filter)
    assert isinstance(root.right, plan.DataFrameScan) and root.right.schema == right.collect_schema()
    for expr, name in [(root.left_on[0], "x"), (root.right_on[0], "n")]:
        assert isinstance(expr, CastNode) and expr.dtype == pl.Int64
        assert column(expr.input) == expr.output_name == name
    assert root.options.suffix == "_other" and root.options.maintain_order == "right_left"
    assert root.options.nulls_equal and not root.options.coalesce
    assert root.options.asof is root.options.slice is root.predicate is None


def test_asof_join_or_explicitly_unavailable(lf: pl.LazyFrame) -> None:
    right = pl.LazyFrame(schema={"t": pl.Date, "key": pl.String})
    frame = lf.join_asof(
        right,
        left_on="d",
        right_on="t",
        by_left="g",
        by_right="key",
        strategy="forward",
        tolerance="3d",
        allow_exact_matches=False,
        check_sortedness=True,
    )
    if lf._ldf.visit().version() < (14, 5):
        with pytest.raises(plan.UnsupportedPlanNodeError, match="asof join"):
            parse_plan(frame)
        return
    root = parse_plan(frame)
    assert isinstance(root, plan.Join) and root.options.how == "asof"
    assert root.options.coalesce and not root.options.nulls_equal
    assert (column(root.left_on[0]), column(root.right_on[0])) == ("d", "t")
    assert root.options.asof == plan.AsOfOptions(
        strategy="forward", tolerance=3, tolerance_str="3d", left_by=("g",), right_by=("key",), allow_exact_matches=False, check_sortedness=True
    )


def test_sort_slice_and_distinct(lf: pl.LazyFrame) -> None:
    root = parse_plan(
        lf.unique(["g", "x"], keep="last", maintain_order=True)
        .sort(["x", "d"], descending=[True, False], nulls_last=[False, True], maintain_order=False)
        .slice(-7, 3)
    )
    assert isinstance(root, plan.Slice) and (root.offset, root.length) == (-7, 3)
    sort = root.input
    assert isinstance(sort, plan.Sort) and sort.slice is None
    assert [column(e) for e in sort.by] == ["x", "d"]
    assert sort.options == plan.SortOptions(maintain_order=False, nulls_last=(False, True), descending=(True, False))
    distinct = sort.input
    assert isinstance(distinct, plan.Distinct)
    assert distinct.options == plan.DistinctOptions(keep="last", subset=("g", "x"), maintain_order=True, slice=None)
    all_columns = parse_plan(lf.unique())
    assert isinstance(all_columns, plan.Distinct) and all_columns.options.subset is None


def test_visitor_walks_both_branches_and_can_prune(lf: pl.LazyFrame) -> None:
    class Reads(PlanVisitor):
        def __init__(self) -> None:
            self.schemas: list[pl.Schema] = []

        def visit_dataframe_scan(self, node: plan.DataFrameScan) -> None:
            self.schemas.append(node.schema)

    class SkipFiltered(Reads):
        def visit_filter(self, node: plan.Filter) -> None:
            pass

    right = pl.LazyFrame(schema={"a": pl.Float64})
    root = parse_plan(lf.filter(pl.col("x") > 1).join(right, how="cross"))
    assert isinstance(root, plan.Join) and root.options.how == "cross" and root.left_on == root.right_on == ()
    reads = Reads()
    reads.visit(root)
    assert reads.schemas == [lf.collect_schema(), right.collect_schema()]
    pruned = SkipFiltered()
    root.accept(pruned)
    assert pruned.schemas == [right.collect_schema()]


def test_walk_plan_above_custom_source_without_reading():
    from polars.io.plugins import register_io_source

    def source(*args):
        pytest.fail("plan inspection must not request source batches")

    lf = register_io_source(source, schema={"x": pl.Int64})
    for _ in range(300):
        lf = lf.filter(pl.col("x") > 0)
    *filters, scan = parse_plan(lf).walk()
    assert len(filters) == 300 and all(isinstance(node, plan.Filter) for node in filters)
    assert isinstance(scan, plan.PythonScan) and scan.schema == {"x": pl.Int64}


def test_invalid_and_unsupported_plans(lf: pl.LazyFrame) -> None:
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        parse_plan(lf.select("missing"))
    with pytest.raises(plan.UnsupportedPlanNodeError, match="Union"):
        parse_plan(pl.concat([lf, lf]))
    with pytest.raises(plan.UnsupportedPlanNodeError, match="BytesIO"):
        parse_plan(pl.scan_csv(b"x\n1\n"))


def test_installed_traverser_layout_is_verified(lf: pl.LazyFrame) -> None:
    version = lf._ldf.visit().version()
    assert version in plan._PLAN_VERSIONS, f"Verify plan layouts for traverser {version} (Polars {pl.__version__}) before adding it to _PLAN_VERSIONS"


def test_unverified_layout_rejected_only_for_plans(monkeypatch: pytest.MonkeyPatch, lf: pl.LazyFrame) -> None:
    monkeypatch.setattr(plan, "_PLAN_VERSIONS", frozenset())
    with pytest.raises(plan.UnsupportedPlanVersionError, match="traverser version"):
        parse_plan(lf.filter(pl.col("x") > 1))
    assert column(NodeTraverserParser().parse(pl.col("x"))) == "x"
