import polars as pl
from packaging.version import Version

from polars_io_tools.io_sources.base import AggNode, ColumnNode, ExprVisitor, FunctionNode, NodeTraverserParser, UnknownNode, WindowNode
from polars_io_tools.io_sources.enum import EwmFunctionType, GenericFunctionType, RollingFunctionType


def test_aliased_aggregation():
    parse = NodeTraverserParser().parse
    root = parse(pl.col("x").nan_min().alias("minimum"))
    assert isinstance(root, AggNode)
    assert (root.output_name, root.name) == ("minimum", "min")
    assert root.options is True and parse(pl.col("x").min()).options is False
    (value,) = root.arguments
    assert isinstance(value, ColumnNode) and value.name == "x"


def test_ordered_window():
    root = NodeTraverserParser().parse(pl.col("x").sum().over(["a", "b"], order_by="t", descending=True, mapping_strategy="join"))
    assert isinstance(root, WindowNode)
    assert root.order_by_descending
    assert isinstance(root.order_by, ColumnNode) and root.order_by.name == "t"
    assert [key.name for key in root.partition_by] == ["a", "b"]
    events = []

    class Visitor(ExprVisitor):
        def visit_window(self, node):
            events.append(node.mapping)
            node.visit_children(self)

        def visit_agg(self, node):
            events.append(node.name)

    Visitor().visit(root)
    assert events == ["join", "sum"]


def test_uncategorized_function():
    root = NodeTraverserParser().parse(pl.col("x").clip(1, 3))
    assert isinstance(root, FunctionNode)
    assert root.function_type is GenericFunctionType.UNKNOWN
    assert root.function_data == ("clip", True, True)


def test_quantile_keeps_probability():
    root = NodeTraverserParser().parse(pl.col("x").quantile(0.3))
    operand, probability = root.get_children()
    assert operand.name == "x"
    assert probability.value == 0.3


def test_moving_statistics():
    parser = NodeTraverserParser()
    rolling = parser.parse(pl.col("x").rolling_std(7, ddof=3, center=True, min_samples=2))
    if Version(pl.__version__) < Version("1.42.0"):
        assert isinstance(rolling, UnknownNode)
    else:
        assert rolling.function_type is RollingFunctionType.STD
        assert rolling.options == {"window_size": 7, "min_periods": 2, "center": True, "weights": None, "ddof": 3}
    ewm = parser.parse(pl.col("x").ewm_std(alpha=0.25, min_samples=3, adjust=False, bias=True, ignore_nulls=True))
    if Version(pl.__version__) < Version("1.43.0"):
        assert isinstance(ewm, UnknownNode)
    else:
        assert ewm.function_type is EwmFunctionType.STD
        assert ewm.options == {"alpha": 0.25, "adjust": False, "bias": True, "min_periods": 3, "ignore_nulls": True}
