"""Typed, non-executable views of resolved Polars logical plans."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from .io_sources.base import BaseExprNode, NodeTraverserParser

if TYPE_CHECKING:
    from polars._plr import NodeTraverser, PyExprIR


class UnsupportedPlanError(NotImplementedError):
    """The reader does not support this logical plan."""


class UnsupportedPlanVersionError(UnsupportedPlanError):
    """The traverser version has no verified plan layout."""


class UnsupportedPlanNodeError(UnsupportedPlanError):
    """Polars cannot expose a node, or the reader does not support its view."""


@dataclass(frozen=True)
class RowSlice:
    offset: int
    length: int


@dataclass(frozen=True)
class Duration:
    """Unsigned components with a separate sign. For index durations, ``nanoseconds`` holds the index count."""

    months: int
    weeks: int
    days: int
    nanoseconds: int
    parsed_int: bool
    negative: bool


@dataclass(frozen=True)
class DynamicGroupOptions:
    index_column: str
    every: Duration
    period: Duration
    offset: Duration
    label: str
    include_boundaries: bool
    closed_window: str
    start_by: str


@dataclass(frozen=True)
class RollingGroupOptions:
    index_column: str
    period: Duration
    offset: Duration
    closed_window: str


@dataclass(frozen=True)
class AsOfOptions:
    """Numeric tolerance uses the join key's physical units. ``tolerance_str`` is the duration string, if available."""

    strategy: str
    tolerance: int | float | None
    tolerance_str: str | None
    left_by: tuple[str, ...] | None
    right_by: tuple[str, ...] | None
    allow_exact_matches: bool
    check_sortedness: bool


@dataclass(frozen=True)
class JoinOptions:
    """``coalesce`` indicates whether Polars combines the key columns. The plan omits join validation and execution settings."""

    how: str
    nulls_equal: bool
    slice: RowSlice | None
    suffix: str
    coalesce: bool
    maintain_order: str
    asof: AsOfOptions | None


@dataclass(frozen=True)
class SortOptions:
    maintain_order: bool
    nulls_last: tuple[bool, ...]
    descending: tuple[bool, ...]


@dataclass(frozen=True)
class DistinctOptions:
    keep: str
    subset: tuple[str, ...] | None
    maintain_order: bool
    slice: RowSlice | None


class PlanNode(ABC):
    @abstractmethod
    def accept(self, visitor: PlanVisitor) -> None: ...

    def get_children(self) -> tuple[PlanNode, ...]:
        """Return plan inputs in order, not the expressions attached to this node."""
        return ()

    def walk(self) -> Iterator[PlanNode]:
        """Yield this node and its inputs in left-to-right preorder, without recursion."""
        stack: list[PlanNode] = [self]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(reversed(node.get_children()))


@dataclass(frozen=True)
class DataFrameScan(PlanNode):
    schema: pl.Schema
    projection: tuple[str, ...] | None
    selection: BaseExprNode | None

    def accept(self, visitor: PlanVisitor) -> None:
        visitor.visit_dataframe_scan(self)


@dataclass(frozen=True)
class PythonScan(PlanNode):
    schema: pl.Schema

    def accept(self, visitor: PlanVisitor) -> None:
        visitor.visit_python_scan(self)


@dataclass(frozen=True)
class Scan(PlanNode):
    """File scan with its output schema, including synthetic columns such as a row index or hive keys."""

    schema: pl.Schema
    paths: tuple[str, ...]
    format: str
    predicate: BaseExprNode | None
    slice: RowSlice | None

    def accept(self, visitor: PlanVisitor) -> None:
        visitor.visit_scan(self)


@dataclass(frozen=True)
class _UnaryPlan(PlanNode):
    input: PlanNode

    def get_children(self) -> tuple[PlanNode, ...]:
        return (self.input,)


@dataclass(frozen=True)
class Filter(_UnaryPlan):
    predicate: BaseExprNode

    def accept(self, visitor: PlanVisitor) -> None:
        visitor.visit_filter(self)


@dataclass(frozen=True)
class Select(_UnaryPlan):
    exprs: tuple[BaseExprNode, ...]
    should_broadcast: bool

    def accept(self, visitor: PlanVisitor) -> None:
        visitor.visit_select(self)


@dataclass(frozen=True)
class HStack(_UnaryPlan):
    exprs: tuple[BaseExprNode, ...]
    should_broadcast: bool

    def accept(self, visitor: PlanVisitor) -> None:
        visitor.visit_hstack(self)


@dataclass(frozen=True)
class GroupBy(_UnaryPlan):
    keys: tuple[BaseExprNode, ...]
    aggs: tuple[BaseExprNode, ...]
    maintain_order: bool
    dynamic: DynamicGroupOptions | None
    rolling: RollingGroupOptions | None
    slice: RowSlice | None

    def accept(self, visitor: PlanVisitor) -> None:
        visitor.visit_group_by(self)


@dataclass(frozen=True)
class Join(PlanNode):
    left: PlanNode
    right: PlanNode
    left_on: tuple[BaseExprNode, ...]
    right_on: tuple[BaseExprNode, ...]
    options: JoinOptions
    predicate: BaseExprNode | None

    def get_children(self) -> tuple[PlanNode, ...]:
        return (self.left, self.right)

    def accept(self, visitor: PlanVisitor) -> None:
        visitor.visit_join(self)


@dataclass(frozen=True)
class Sort(_UnaryPlan):
    by: tuple[BaseExprNode, ...]
    options: SortOptions
    slice: RowSlice | None

    def accept(self, visitor: PlanVisitor) -> None:
        visitor.visit_sort(self)


@dataclass(frozen=True)
class Slice(_UnaryPlan):
    """Resolved row slice. Polars represents an omitted length by the index type's maximum value."""

    offset: int
    length: int

    def accept(self, visitor: PlanVisitor) -> None:
        visitor.visit_slice(self)


@dataclass(frozen=True)
class Distinct(_UnaryPlan):
    options: DistinctOptions

    def accept(self, visitor: PlanVisitor) -> None:
        visitor.visit_distinct(self)


class PlanVisitor:
    """Unlike ``ExprVisitor``, visit inputs recursively from left to right by default.

    Call ``super()`` in an overridden visit method to continue down that branch. For plans deep enough to hit
    Python's recursion limit, use ``PlanNode.walk()`` instead.
    """

    def visit(self, node: PlanNode) -> None:
        node.accept(self)

    def default_visit(self, node: PlanNode) -> None:
        for child in node.get_children():
            self.visit(child)

    def visit_dataframe_scan(self, node: DataFrameScan) -> None:
        self.default_visit(node)

    def visit_python_scan(self, node: PythonScan) -> None:
        self.default_visit(node)

    def visit_scan(self, node: Scan) -> None:
        self.default_visit(node)

    def visit_filter(self, node: Filter) -> None:
        self.default_visit(node)

    def visit_select(self, node: Select) -> None:
        self.default_visit(node)

    def visit_hstack(self, node: HStack) -> None:
        self.default_visit(node)

    def visit_group_by(self, node: GroupBy) -> None:
        self.default_visit(node)

    def visit_join(self, node: Join) -> None:
        self.default_visit(node)

    def visit_sort(self, node: Sort) -> None:
        self.default_visit(node)

    def visit_slice(self, node: Slice) -> None:
        self.default_visit(node)

    def visit_distinct(self, node: Distinct) -> None:
        self.default_visit(node)


# Exact NodeTraverser versions, not Polars package versions. The option layouts below
# agree on these builds; the Join predicate field first appears in (16, 0).
_PLAN_VERSIONS = frozenset({(12, 0), (12, 1), (13, 0), (14, 3), (14, 4), (14, 5), (14, 7), (15, 2), (16, 0), (16, 2)})


def _fields(raw: Any, count: int, name: str) -> tuple[Any, ...]:
    if not isinstance(raw, tuple) or len(raw) != count:
        raise UnsupportedPlanError(f"Unexpected {name} layout; expected a {count}-tuple")
    return raw


def _slice(raw: tuple[int, int] | None) -> RowSlice | None:
    return RowSlice(*_fields(raw, 2, "slice")) if raw is not None else None


def _duration(raw: Any) -> Duration:
    return Duration(*_fields(raw, 6, "duration"))


def _names(raw: list[str] | None) -> tuple[str, ...] | None:
    return tuple(raw) if raw is not None else None


def _dynamic(obj: Any) -> DynamicGroupOptions | None:
    if obj is None:
        return None
    return DynamicGroupOptions(
        index_column=obj.index_column,
        every=_duration(obj.every),
        period=_duration(obj.period),
        offset=_duration(obj.offset),
        label=obj.label,
        include_boundaries=obj.include_boundaries,
        closed_window=obj.closed_window,
        start_by=obj.start_by,
    )


def _rolling(obj: Any) -> RollingGroupOptions | None:
    if obj is None:
        return None
    return RollingGroupOptions(obj.index_column, _duration(obj.period), _duration(obj.offset), obj.closed_window)


def _join_options(raw: Any, version: tuple[int, int]) -> JoinOptions:
    how, nulls_equal, rows, suffix, coalesce, maintain_order = _fields(raw, 6, "Join options")
    asof = None
    if isinstance(how, tuple) and how[:1] == ("AsOf",) and version >= (14, 5):
        how, strategy, tolerance, tolerance_str, left_by, right_by, exact, check_sorted = _fields(how, 8, "as-of join")
        asof = AsOfOptions(strategy, tolerance, tolerance_str, _names(left_by), _names(right_by), exact, check_sorted)
    if how not in ("Inner", "Left", "Right", "Full", "Semi", "Anti", "Cross") and asof is None:
        raise UnsupportedPlanNodeError(f"Unsupported join kind: {how!r}")
    return JoinOptions(how.lower(), nulls_equal, _slice(rows), suffix, coalesce, maintain_order, asof)


class _PlanReader:
    def __init__(self, visitor: NodeTraverser) -> None:
        self.visitor = visitor
        self.version = visitor.version()
        if self.version not in _PLAN_VERSIONS:
            raise UnsupportedPlanVersionError(f"Unsupported plan traverser version {self.version} (Polars {pl.__version__})")
        self.expressions = NodeTraverserParser()

    def expr(self, ir: PyExprIR) -> BaseExprNode:
        return self.expressions.parse_arena(self.visitor, ir.node, ir.output_name)

    def exprs(self, irs: list[PyExprIR]) -> tuple[BaseExprNode, ...]:
        return tuple(self.expr(ir) for ir in irs)

    def optional_expr(self, ir: PyExprIR | None) -> BaseExprNode | None:
        return self.expr(ir) if ir is not None else None

    def read(self) -> PlanNode:
        v = self.visitor
        root = v.get_node()
        nodes: dict[int, PlanNode] = {}
        stack = [(root, False)]
        while stack:
            node_id, inputs_ready = stack.pop()
            if node_id in nodes:
                continue
            v.set_node(node_id)
            if inputs_ready:
                try:
                    obj = v.view_current_node()
                    nodes[node_id] = self.decode(obj, nodes)
                except UnsupportedPlanError:
                    raise
                except (NotImplementedError, pl.exceptions.PanicException) as exc:
                    raise UnsupportedPlanNodeError(f"Polars cannot expose plan node {node_id} (traverser {self.version}): {exc}") from exc
            else:
                stack.append((node_id, True))
                stack.extend((child, False) for child in reversed(v.get_inputs()))
        return nodes[root]

    def decode(self, obj: Any, inputs: dict[int, PlanNode]) -> PlanNode:
        from polars._plr import _ir_nodes as ir

        match obj:
            case ir.DataFrameScan():
                return DataFrameScan(pl.Schema(self.visitor.get_schema()), _names(obj.projection), self.optional_expr(obj.selection))
            case ir.PythonScan():
                return PythonScan(pl.Schema(self.visitor.get_schema()))
            case ir.Scan():
                return Scan(
                    pl.Schema(self.visitor.get_schema()),
                    tuple(obj.paths),
                    obj.scan_type[0],
                    self.optional_expr(obj.predicate),
                    _slice(obj.file_options.n_rows),
                )
            case ir.Filter():
                return Filter(inputs[obj.input], self.expr(obj.predicate))
            case ir.Select():
                return Select(inputs[obj.input], self.exprs(obj.expr), obj.should_broadcast)
            case ir.HStack():
                return HStack(inputs[obj.input], self.exprs(obj.exprs), obj.should_broadcast)
            case ir.GroupBy():
                options = obj.options
                return GroupBy(
                    inputs[obj.input],
                    self.exprs(obj.keys),
                    self.exprs(obj.aggs),
                    obj.maintain_order,
                    _dynamic(options.dynamic),
                    _rolling(options.rolling),
                    _slice(options.slice),
                )
            case ir.Join():
                return Join(
                    inputs[obj.input_left],
                    inputs[obj.input_right],
                    self.exprs(obj.left_on),
                    self.exprs(obj.right_on),
                    _join_options(obj.options, self.version),
                    self.optional_expr(obj.predicate) if self.version >= (16, 0) else None,
                )
            case ir.Sort():
                maintain_order, nulls_last, descending = _fields(obj.sort_options, 3, "Sort options")
                return Sort(
                    inputs[obj.input], self.exprs(obj.by_column), SortOptions(maintain_order, tuple(nulls_last), tuple(descending)), _slice(obj.slice)
                )
            case ir.Slice():
                return Slice(inputs[obj.input], obj.offset, obj.len)
            case ir.Distinct():
                keep, subset, maintain_order, rows = _fields(obj.options, 4, "Distinct options")
                return Distinct(inputs[obj.input], DistinctOptions(keep, _names(subset), maintain_order, _slice(rows)))
            case _:
                raise UnsupportedPlanNodeError(f"Unsupported plan node {type(obj).__name__} (traverser {self.version})")


def parse_plan(lf: pl.LazyFrame) -> PlanNode:
    """Read the resolved logical plan without optimizer rewrites or collecting the frame.

    Polars may read scan metadata during schema resolution. Invalid queries raise the original Polars error;
    unsupported traverser layouts or plan nodes raise ``UnsupportedPlanError``.
    """
    visitor = lf._ldf.with_optimizations(pl.QueryOptFlags.none()._pyoptflags).visit()
    return _PlanReader(visitor).read()
