from __future__ import annotations

import json
import logging
from functools import reduce
from typing import Literal

import polars as pl
from pydantic import BaseModel

from polars_io_tools.io_sources.base import (
    AliasNode,
    BaseExprNode,
    BinaryExprNode,
    CastNode,
    ExprVisitor,
    FunctionNode,
    LiteralNode,
)
from polars_io_tools.io_sources.enum import (
    BooleanFunctionType,
    DataType,
    OperatorType,
    TimeUnit,
)

from .base import get_parsed_expr

log = logging.getLogger(__name__)

__all__ = ("TranslatedPredicateVisitor", "translate_polars_predicate")


_BINARY_OPS = {
    OperatorType.AND: pl.Expr.and_,
    OperatorType.OR: pl.Expr.or_,
    OperatorType.EQ: pl.Expr.eq,
    OperatorType.EQ_VALIDITY: pl.Expr.eq_missing,
    OperatorType.NOT_EQ: pl.Expr.ne,
    OperatorType.NOT_EQ_VALIDITY: pl.Expr.ne_missing,
    OperatorType.GT: pl.Expr.gt,
    OperatorType.GT_EQ: pl.Expr.ge,
    OperatorType.LT: pl.Expr.lt,
    OperatorType.LT_EQ: pl.Expr.le,
}

_UNARY_FUNCTIONS = {
    BooleanFunctionType.IS_NULL: pl.Expr.is_null,
    BooleanFunctionType.IS_NOT_NULL: pl.Expr.is_not_null,
    BooleanFunctionType.NOT: pl.Expr.not_,
}


class TranslatedPredicateVisitor(ExprVisitor[pl.Expr | None]):
    """Visitor that rewrites predicates to operate on underlying storage types.

    Produces a new pl.Expr (or None if cannot be rewritten) by walking the AST.
    """

    def __init__(self, mapping: dict[str, pl.DataType]):
        self.mapping = mapping
        self._result: pl.Expr | None = None

    # Utilities
    def _eval(self, node: BaseExprNode) -> pl.Expr | None:
        node.accept(self)
        return self._result

    def process_results(self) -> pl.Expr | None:
        return self._result

    def default_visit(self, node: BaseExprNode) -> None:
        # An untranslated expression is only valid on the stored frame if it reads no mapped column.
        self._result = None if set(node.expr.meta.root_names()) & self.mapping.keys() else node.expr

    # Leaf nodes
    def visit_literal(self, node: LiteralNode) -> None:
        # Keep the typed literal: converting through Python values truncates sub-microsecond precision.
        self._result = node.expr

    def visit_alias(self, node: AliasNode) -> None:
        self._result = self._eval(node.input)

    def visit_column(self, node: BaseExprNode) -> None:  # ColumnNode
        # type: ignore[override]
        # Cast mapped columns to their target logical dtype inside predicate
        name = getattr(node, "name", None)
        if name is None:
            self._result = node.expr
            return
        m = self.mapping.get(name)
        # Same cast the reader applies to mapped columns; user casts are layered on top in visit_cast.
        self._result = pl.col(name) if m is None else pl.col(name).cast(m, strict=False)

    def visit_cast(self, node: CastNode) -> None:
        # Re-apply user casts on top of mapped base columns without undoing
        # the underlying mapping. If the input resolves to a column with a
        # mapping, first cast that column to the target logical dtype, then
        # apply the user cast on top.
        base = self._eval(node.input)
        # Unknown options may hide wrap_numerical=True, which changes values.
        if base is None or node.options is None:
            self._result = None
            return
        # If input is a simple column with mapping, _eval already applied
        # the mapped cast. So we simply cast the resulting expression to
        # the requested dtype, preserving the layering.
        try:
            self._result = base.cast(node.dtype, strict=False, wrap_numerical=node.options == "Overflowing")
        except Exception as e:  # noqa: BLE001 -- intentional broad catch (defensive fallback)
            log.warning(f"Recevied error {e!s} when applying a cast on {base!s}")
            self._result = None

    # Binary expressions
    def visit_binary_expr(self, node: BinaryExprNode) -> None:
        # Casts on literals are kept, as they can change the value.
        left_expr = self._eval(node.left)
        right_expr = self._eval(node.right)
        log.debug(f"Resolved binary operands left={left_expr} right={right_expr}")
        if left_expr is None or right_expr is None:
            self._result = None
            return
        op = _BINARY_OPS.get(node.op)
        if op is None:
            self.default_visit(node)
            return
        self._result = op(left_expr, right_expr)

    # Functions
    def visit_function(self, node: FunctionNode) -> None:
        ft = node.function_type
        if ft in _UNARY_FUNCTIONS and len(node.inputs) == 1:
            inner = self._eval(node.inputs[0])
            self._result = None if inner is None else _UNARY_FUNCTIONS[ft](inner)
            return
        if ft == BooleanFunctionType.IS_IN and len(node.inputs) == 2:
            base_expr, values = self._eval(node.inputs[0]), self._eval(node.inputs[1])
            if base_expr is None or values is None:
                self._result = None
            else:
                # Polars 1.8 has no ``nulls_equal`` keyword.
                self._result = base_expr.is_in(values, nulls_equal=True) if node.options.get("nulls_equal") else base_expr.is_in(values)
            return
        if ft == BooleanFunctionType.IS_BETWEEN and len(node.inputs) == 3:
            base_expr, lower, upper = (self._eval(n) for n in node.inputs)
            closed_str = str(node.options.get("closed", "both")).lower()
            # Validate closed parameter
            closed_val: Literal["left", "right", "both", "none"] = closed_str if closed_str in ("left", "right", "both", "none") else "both"  # type: ignore[assignment]
            self._result = None if base_expr is None or lower is None or upper is None else base_expr.is_between(lower, upper, closed=closed_val)
            return
        self.default_visit(node)


def translate_polars_predicate(predicate: pl.Expr | None, mapping: dict[str, pl.DataType]) -> pl.Expr | None:
    if predicate is None:
        return None
    node = get_parsed_expr(predicate)
    if node is None:
        return None
    visitor = TranslatedPredicateVisitor(mapping)
    # The original predicate is re-applied after the scan, so an untranslatable top-level conjunct can be dropped.
    conjuncts, parts = [node], []
    while conjuncts:
        cur = conjuncts.pop()
        if isinstance(cur, BinaryExprNode) and cur.op == OperatorType.AND:
            conjuncts += [cur.left, cur.right]
        elif (expr := visitor._eval(cur)) is not None:
            parts.append(expr)
    return reduce(pl.Expr.and_, parts) if parts else None


LOGICAL_MAPPING_META_KEY = b"cpl.logical_mapping.v1"


class LogicalSpec(BaseModel):
    dtype: DataType
    unit: TimeUnit | None = None
    time_zone: str | None = None


class NestedSpec(BaseModel):
    """The temporal types inside a List or Struct column: of the column itself, of the element of a List, or of fields of a Struct."""

    leaf: LogicalSpec | None = None
    inner: NestedSpec | None = None
    fields: dict[str, NestedSpec] | None = None


class LogicalMappingMetadata(BaseModel):
    version: int = 1
    columns: dict[str, LogicalSpec]
    nested: dict[str, NestedSpec] = {}


def _logical_spec(dt: pl.DataType) -> LogicalSpec:
    unit = TimeUnit.from_string(getattr(dt, "time_unit", None))
    tz = getattr(dt, "time_zone", None)
    return LogicalSpec(dtype=DataType.from_polars_dtype(dt), unit=unit, time_zone=tz)


def _nested_spec(dt: pl.DataType) -> NestedSpec | None:
    """The temporal types inside ``dt``, or None when it has none."""
    if isinstance(dt, pl.List):
        inner = _nested_spec(dt.inner)
        return None if inner is None else NestedSpec(inner=inner)
    if isinstance(dt, pl.Struct):
        fields = {field.name: spec for field in dt.fields if (spec := _nested_spec(field.dtype)) is not None}
        return NestedSpec(fields=fields) if fields else None
    if isinstance(dt, (pl.Datetime, pl.Duration)) or dt == pl.Time:
        return NestedSpec(leaf=_logical_spec(dt))
    return None


def mapping_to_metadata(mapping: dict[str, pl.DataType]) -> bytes:
    cols: dict[str, LogicalSpec] = {}
    nested: dict[str, NestedSpec] = {}
    for name, dt in mapping.items():
        if (spec := _nested_spec(dt)) is not None and spec.leaf is None:
            nested[name] = spec
            continue
        ed = DataType.from_polars_dtype(dt)
        if ed == DataType.UNKNOWN:
            raise ValueError(f"Unsupported dtype {dt} for column {name!r} in logical mapping metadata")
        cols[name] = _logical_spec(dt)
    data = LogicalMappingMetadata(version=1, columns=cols).model_dump(mode="json", exclude={"nested"})
    if nested:
        data["nested"] = {name: spec.model_dump(mode="json", exclude_none=True) for name, spec in nested.items()}
    return json.dumps(data).encode()


def _logical_dtype(spec: LogicalSpec) -> pl.DataType:
    if spec.dtype == DataType.DATETIME:
        unit_str = spec.unit.to_datetime_conversion() if spec.unit is not None else None
        kwargs = {}
        if unit_str:
            kwargs["time_unit"] = unit_str
        if spec.time_zone:
            kwargs["time_zone"] = spec.time_zone
        return pl.Datetime(**kwargs)
    if spec.dtype == DataType.DURATION:
        unit_str = spec.unit.to_datetime_conversion() if spec.unit is not None else None
        if unit_str and unit_str in ("ns", "us", "ms"):
            return pl.Duration(unit_str)  # type: ignore[arg-type]
        return pl.Duration()
    if spec.dtype == DataType.TIME:
        return pl.Time()
    return spec.dtype.get_class()


def _nested_logical_dtype(stored: pl.DataType, spec: NestedSpec) -> pl.DataType:
    """``stored`` with the temporal types of ``spec`` in place of the integers they are stored as."""
    if spec.leaf is not None:
        return _logical_dtype(spec.leaf)
    if spec.inner is not None and isinstance(stored, pl.List):
        return pl.List(_nested_logical_dtype(stored.inner, spec.inner))
    if spec.fields is not None and isinstance(stored, pl.Struct):
        return pl.Struct(
            [pl.Field(f.name, _nested_logical_dtype(f.dtype, spec.fields[f.name]) if f.name in spec.fields else f.dtype) for f in stored.fields]
        )
    return stored


def metadata_to_mapping(meta_bytes: bytes, stored_schema: dict[str, pl.DataType] | None = None) -> dict[str, pl.DataType]:
    """The mapping in ``meta_bytes``. List and Struct columns are included only with ``stored_schema``, the dtypes the columns are stored as."""
    data = json.loads(meta_bytes)
    model = LogicalMappingMetadata.model_validate(data)
    cols: dict[str, pl.DataType] = {name: _logical_dtype(spec) for name, spec in model.columns.items()}
    for name, spec in model.nested.items():
        if stored_schema is not None and name in stored_schema:
            cols[name] = _nested_logical_dtype(stored_schema[name], spec)
    return cols
