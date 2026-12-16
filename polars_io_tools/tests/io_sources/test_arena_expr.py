import datetime as dt

import polars as pl
import portion
import pytest

from polars_io_tools import parse_plan
from polars_io_tools.io_sources.base import BinaryExprNode, LiteralNode, NodeTraverserParser, UnknownNode, has_exact_value
from polars_io_tools.io_sources.dnf_visitor import convert_expr_to_dnf
from polars_io_tools.io_sources.range_visitor import convert_expr_to_range
from polars_io_tools.io_sources.restrict_visitor import restrict_expr_to_columns


def arena(expr):
    lf = pl.LazyFrame(schema={"x": pl.Int64, "i": pl.Int64, "n": pl.Int64}).select(expr)
    visitor = lf._ldf.with_optimizations(pl.QueryOptFlags.none()._pyoptflags).visit()
    (ir,) = visitor.get_exprs()
    return NodeTraverserParser().parse_arena(visitor, ir.node, ir.output_name)


def test_arena_predicate_visitors():
    root = arena((pl.col("x") == 42).alias("matched"))
    assert isinstance(root, BinaryExprNode) and root.output_name == "matched"
    assert root.expr is None and root.left.expr is None and root.right.expr is None
    assert root.root_names() == ["x"]
    assert convert_expr_to_dnf(root) == [[("x", "=", 42)]]
    assert convert_expr_to_range(root, "x") == portion.singleton(42)
    assert restrict_expr_to_columns(root, {"x"}) is None


@pytest.mark.parametrize("value", [dt.date(2026, 1, 1), [1, 2], None])
def test_arena_literal(value):
    node = arena(pl.lit(value))
    assert isinstance(node, LiteralNode)
    assert node.expr is None and node.value == value
    assert has_exact_value(node, collection=isinstance(value, list))


def test_arena_series_preserves_precision():
    ticks = pl.Series([1, 2], dtype=pl.Datetime("ns"))
    node = arena(pl.lit(ticks))
    assert isinstance(node, LiteralNode)
    assert node.value == ticks.to_list()
    assert not has_exact_value(node, collection=True)


@pytest.mark.parametrize(
    ("unit", "ticks", "value", "exact"),
    [
        ("ms", 5, dt.timedelta(milliseconds=5), True),
        ("us", -999999, dt.timedelta(microseconds=-999999), True),
        ("ns", -12000, dt.timedelta(microseconds=-12), True),
        ("ns", 123, dt.timedelta(0), False),
    ],
)
def test_duration_literal_preserves_ticks_and_exposes_timedelta(unit, ticks, value, exact):
    dtype = pl.Duration(unit)
    predicate = pl.col("dur") == pl.lit(ticks, dtype=dtype)
    node = parse_plan(pl.LazyFrame(schema={"dur": dtype}).filter(predicate)).predicate
    assert node.right.value == value
    assert has_exact_value(node.right) is exact
    assert convert_expr_to_dnf(node) == ([[("dur", "=", value)]] if exact else None)
    assert convert_expr_to_range(node, "dur") == (portion.singleton(value) if exact else portion.open(-portion.inf, portion.inf))


def test_arena_child_roles():
    x, i, n = pl.col("x"), pl.col("i"), pl.col("n")
    for parse in (arena, NodeTraverserParser().parse):
        slice_node = parse(x.slice(i.first(), n.first()))
        assert [c.root_names() for c in slice_node.get_children()] == [["x"], ["i"], ["n"]]
        sort = parse(x.sort_by(i, n))
        assert sort.input.name == "x" and [c.name for c in sort.by] == ["i", "n"]
        gather = parse(x.gather(i))
        assert gather.input.name == "x" and gather.idx.name == "i"
        filtered = parse(x.filter(i > 1))
        assert filtered.input.name == "x" and filtered.by.left.name == "i"


def test_arena_unsupported_subtree():
    root = arena(pl.col("x") + pl.col("x").map_batches(lambda s: s, return_dtype=pl.Int64))
    assert isinstance(root, BinaryExprNode)
    assert root.left.name == "x" and isinstance(root.right, UnknownNode)
