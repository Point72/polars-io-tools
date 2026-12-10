"""
Coordinated filter pushdown across a user-defined combine of multiple sources.

This module provides the ``pushdown_combine`` function for creating LazyFrames that
combine multiple data sources while automatically propagating and transforming
filters to each source appropriately.

Example usage::

    import polars_io_tools as cpl
    from polars_io_tools import pushdown_combine, FilterSpec

    lf = pushdown_combine(
        sources={
            "left": (left_lf, {
                "date": FilterSpec(),
                "id": FilterSpec(),
            }),
            "right": (right_lf, {
                "date": FilterSpec(lookback=timedelta(days=5)),
                "id": FilterSpec(source_col="identifier"),
            }),
        },
        combine=lambda s: s["left"].join(s["right"], on=["date", "id"]),
    )

    # Filters automatically propagate to both sources with transformations
    result = lf.filter(pl.col("date") > date(2024, 1, 1)).collect()
"""

from __future__ import annotations

import functools
import logging
import math
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any

import polars as pl
import portion

from .._compat import POLARS_HAS_LAZYFRAME_RESOLVER, POLARS_PANICS_ON_MIXED_TEMPORAL_BETWEEN
from .base import BaseExprNode, CastNode, FunctionNode, LiteralNode, get_parsed_expr
from .enum import BooleanFunctionType
from .range_visitor import (
    _convert_interval_to_polars_expr,
    _extend_dates_to_full_datetimes,
    _extend_to_full_dates,
    _lookahead_interval,
    _lookback_interval,
    _promote_dates_to_datetimes,
    convert_expr_to_datetime_range,
)
from .restrict_visitor import restrict_expr_to_columns
from .set_visitor import convert_expr_to_valid_values
from .util import (
    _explain_detail_or_facts,
    _is_in_collection,
    _membership_supported,
    _register_plan,
    collect_lf_in_io_source,
    register_io_source_with_is_pure,
)

__all__ = ("FilterSpec", "IntervalFilterSpec", "pushdown_combine")

log = logging.getLogger(__name__)


@dataclass
class FilterSpec:
    """
    Specification for how to transform a filter on an output column for a specific source.

    When the user filters on an output column, this spec describes how to apply
    that filter to this particular source.

    Args:
        source_col (str | None): Column name in the source LazyFrame to filter on.
            If None, defaults to the output column name (the dict key).
            This makes the common case (same column name) very concise.

        lookback (timedelta): Expand the filter range backward by this amount.
            Used when the source needs historical data beyond the requested range
            (e.g., for rolling windows, forward fills, or return calculations).
            Only applies to temporal (date/datetime) filters.

        lookahead (timedelta): Expand the filter range forward by this amount.
            Used when the source needs future data beyond the requested range.
            Only applies to temporal (date/datetime) filters.

        value_mapping (dict[Any, Any] | Callable[[Any], Any] | None): Transform filter values before applying to source.
            Used when the source uses different values than the output column.
            Can be a dict for direct mapping or a callable for custom logic.
            Applies to equality (==) and is_in() filters. A dict value or callable result that is a ``set`` or
            ``frozenset`` is a one-to-many mapping: the requested value is pushed as an ``is_in`` over all source
            values in the set (an empty set matches no source rows). Other types -- including ``list`` and
            ``tuple`` -- are single values. With a lookback or lookahead, the window is applied around
            each requested value and around its mapped value, so it may be declared relative to either; a bounded
            range on a ``Date`` output column is mapped day by day. Other ranges (open, or too long to enumerate) get
            the window around the requested range only, so the window must also cover the mapping's offset. On a
            windowed (lookback/lookahead) column a set-valued result is not honored (nothing is pushed for it).
            Mappings that fail or return None push nothing for the source column.

        same_row_as (str | None): Another output column of the same source entry that reads the same source column
            from the same source row, as when ``date`` is computed from ``data_date``. The ``==`` and ``is_in``
            filters of columns of one row must all hold on that row, so such a filter on one of them is pushed even
            when the others are not filtered. Without it, columns sharing a source column are taken to read separate
            rows (as in a self-join), and an ``==`` or ``is_in`` filter is only pushed when every one of them is
            filtered. A source column read with a lookback or lookahead cannot be linked.

    Examples:
        Same column name, no transformation::

            {"date": FilterSpec()}

        Different column name in source::

            {"date": FilterSpec(source_col="DataDate")}

        Need 5 days of lookback::

            {"date": FilterSpec(lookback=timedelta(days=5))}

        Value mapping with dict::

            {"region": FilterSpec(source_col="region_code", value_mapping={"NORTH_AMERICA": "NA"})}

        Value mapping with callable::

            {"ticker": FilterSpec(value_mapping=str.upper)}

        One-to-many value mapping (output ``group`` "A" is derived from several source members)::

            {"group": FilterSpec(source_col="member", value_mapping={"A": frozenset({"a1", "a2", "a3"})})}

        A column computed from another column of the same row (a filter on ``date`` alone is pushed)::

            {
                "data_date": FilterSpec(),
                "date": FilterSpec(source_col="data_date", value_mapping=previous_day, same_row_as="data_date"),
            }
    """

    source_col: str | None = None
    lookback: timedelta = field(default_factory=timedelta)
    lookahead: timedelta = field(default_factory=timedelta)
    value_mapping: dict[Any, Any] | Callable[[Any], Any] | None = None
    same_row_as: str | None = None


@dataclass
class IntervalFilterSpec:
    """
    Specification for pushing a filter into a validity-interval (history-of-change) source.

    Where :class:`FilterSpec` maps one output column to one source column, this maps a single
    output (request-date) column to a pair of source columns ``[start_col, end_col]`` that
    describe the window over which each source row is valid. When the user filters the output
    column to a range ``[lo, hi]``, the correct predicate is an *overlap*::

        start_col <= hi AND end_col >= lo          # closed="both"

    which cannot be expressed with a single-column ``FilterSpec``. This spec pushes that overlap
    to the source (so SQL/TickStore range-predicate pushdown is preserved) and, because the
    overlap is fully determined by each source row, resolves membership exactly at the source --
    consumers no longer re-implement ``start <= d <= end`` in their ``combine``.

    Args:
        start_col (str): Source column holding the window's inclusive lower bound.

        end_col (str): Source column holding the window's upper bound (see ``closed``).

        closed (str): Interval endpoint semantics -- one of ``"both"``, ``"left"``, ``"right"``,
            ``"none"``. The half-open variants flip the boundary comparison at the exact endpoints:

              - ``"both"``  (``[start, end]``): ``end >= lo`` and ``start <= hi``
              - ``"left"``  (``[start, end)``): ``end >  lo`` and ``start <= hi``
              - ``"right"`` (``(start, end]``): ``end >= lo`` and ``start <  hi``
              - ``"none"``  (``(start, end)``): ``end >  lo`` and ``start <  hi``

        value_mapping (dict[Any, Any] | Callable[[Any], Any] | timedelta | None): Transform the request
            bounds before pushdown (e.g. a business-day offset). A ``timedelta`` shifts both bounds; for a
            ``Date`` request a partial day is rounded outward to whole days, and a bound shifted out of range
            is left unbounded. A dict or callable maps every day of a bounded ``Date`` request of at most
            10,000 days, and the pushed range spans the mapped days. Open, ``Datetime`` or longer requests, a
            dict missing a requested day, a day mapped to None or to a ``set``/``frozenset`` (a one-to-many
            result is only honored by :class:`FilterSpec`), or a callable that raises push nothing for the
            interval. ``None`` passes bounds through.

    Notes:
        The pushdown is **conservative** -- it may keep non-overlapping rows, but never drops an
        overlapping one. The request column is virtual (produced by another source in ``combine``,
        not by the interval source), so unlike :class:`FilterSpec` there is no post-combine filter on
        it to trim the surplus; exact per-row membership is the consumer's ``combine``. Two cases
        over-select at the source:

          - **Disjoint requests** (e.g. ``date in [Jan1..Jan5] OR [Feb1..Feb5]``) collapse to their
            outer hull ``[Jan1, Feb5]``, so windows overlapping only the gap survive the pushdown.
          - **A ``value_mapping``** pushes the range spanning the mapped days, which may also cover
            windows that no single requested day needs.
    """

    start_col: str
    end_col: str
    closed: str = "both"
    value_mapping: dict[Any, Any] | Callable[[Any], Any] | timedelta | None = None

    def __post_init__(self) -> None:
        if self.closed not in _CLOSED_MODES:
            raise ValueError(f"closed must be one of {sorted(_CLOSED_MODES)}, got {self.closed!r}")


def _map_bound(value: Any, mapping: dict | Callable | None) -> tuple[Any, bool]:
    """Map a single interval request bound through ``value_mapping``.

    Returns ``(mapped_value, ok)``. ``ok`` is False when a dict mapping lacks the key, or when the mapping
    yields a ``set``/``frozenset`` (a one-to-many result has no single bound to compare against). In both
    cases the caller does not push that bound's predicate, mirroring the ``FilterSpec`` dict-miss behavior of
    deferring rather than pushing an incomplete filter. One-to-many mapping is only honored for discrete filters.
    """
    if mapping is None:
        return value, True
    if callable(mapping):
        mapped = mapping(value)
    elif value in mapping:
        mapped = mapping[value]
    else:
        return value, False
    if isinstance(mapped, (set, frozenset)):
        return value, False
    return mapped, True


def _apply_value_mapping(values: set[Any], mapping: dict | Callable | None) -> tuple[set[Any], set[Any]]:
    """Transform filter values using the provided mapping.

    Args:
        values (set[Any]): The values to transform
        mapping (dict | Callable | None): Either a dictionary for direct lookup, a callable to apply to each value,
            or None (returns values unchanged)

    Returns:
        tuple[set[Any], set[Any]]: A tuple of (mapped_values, unmapped_values).
            - For None mapping: all values are considered mapped (passthrough)
            - For callable mapping: all values are mapped via the callable
            - For dict mapping: only values present in the dict are mapped;
              values not in the dict are returned as unmapped (not pushed down)
    """
    mapped, unmapped = _map_values(values, mapping)
    return set(mapped), unmapped


def _union_discrete_filter(
    source_col: str,
    members: list[tuple[str, FilterSpec]],
    extracted_values: dict[str, set[Any] | None],
    dtype: pl.DataType,
    float32_outputs: Callable[[], frozenset[str]] = frozenset,
) -> pl.Expr | None:
    """Build a single discrete predicate for the output columns mapped to ``source_col``.

    When multiple output columns map to the same source column they are *alternative* consumers of the
    same source rows, so a source row is relevant if it can serve *any* of them: the correct predicate
    is the UNION of the per-member value sets, not their intersection (which AND-chaining would give).

    Returns ``None`` (push nothing) if ANY member is:
      - absent from ``extracted_values`` (unconstrained -> its universe is all rows, so the union is the
        full universe and no predicate can narrow the scan), OR
      - has an empty extracted set, OR
      - accepts null (a null-extended combine row could then survive the final predicate), OR
      - yields ``unmapped_values`` from its own ``spec.value_mapping`` (a partial dict mapping cannot be
        safely pushed; defer to the post-combine predicate).

    Otherwise returns a filter keeping rows whose ``source_col`` is in the union (a ``None`` value keeps null
    rows). Each member's values are mapped through that member's own ``spec.value_mapping`` before unioning.
    Values requested through an output column in ``float32_outputs`` over another numeric source dtype are matched
    against the source column cast to Float32.
    """
    union: dict[Any, Any] = {}
    # Values requested through a Float32 output over another numeric source dtype, matched after the same cast.
    cast_union: dict[Any, Any] = {}
    casts = dtype.is_numeric() and dtype != pl.Float32
    for output_col, spec in members:
        discrete_values = extracted_values.get(output_col)
        if discrete_values is None or len(discrete_values) == 0 or None in discrete_values:
            log.debug(f"Column '{output_col}' unconstrained/empty/null-accepting; pushing nothing for source col '{source_col}'")
            return None
        try:
            mapped_values, unmapped_values = _map_values(discrete_values, spec.value_mapping)
        except Exception:  # noqa: BLE001 -- a failing user mapping pushes nothing
            log.debug(f"value_mapping of column '{output_col}' failed; pushing nothing for source col '{source_col}'")
            return None
        if unmapped_values:
            log.debug(
                f"Values {unmapped_values} for column '{output_col}' not found in value_mapping; "
                f"pushing nothing for source col '{source_col}' (will be applied after combine)"
            )
            return None
        target = cast_union if casts and output_col in float32_outputs() else union
        for value in mapped_values:
            target.setdefault(_value_key(value), value)

    col = pl.col(source_col)
    exprs = []
    cast_expr = _float32_membership(col, list(cast_union.values()), dtype)
    if cast_expr is None:
        union.update(cast_union)
    else:
        exprs.append(cast_expr)
    # A value_mapping may map to None, or (via an empty set result) to no source values at all. Do not sort:
    # the values may be unorderable (e.g. mixed types).
    non_null = [v for v in union.values() if v is not None]
    if not non_null and not exprs:
        # An empty union (every requested value mapped to an empty set) matches no source row; a union of only
        # None(s) keeps null rows.
        return pl.lit(False) if not union else col.is_null()
    keeps_null = len(non_null) < len(union) or any(v is None for v in cast_union.values())
    if isinstance(dtype, pl.Datetime) and (days := [v for v in non_null if isinstance(v, date) and not isinstance(v, datetime)]):
        # A date requests every row of that day, not only midnight.
        non_null = [v for v in non_null if not (isinstance(v, date) and not isinstance(v, datetime))]
        exprs.append(_whole_days(source_col, days, dtype))
    if len(non_null) == 1:
        exprs.append(col == non_null[0])
    elif dtype.is_integer() and any(isinstance(v, float) for v in non_null):
        # Polars 2 rejects an is_in of floats on an integer column.
        exprs.append(pl.any_horizontal([col == v for v in non_null]))
    elif non_null:
        if not _membership_supported(non_null, dtype):
            log.debug(f"Values for source col '{source_col}' cannot form a membership on {dtype}; pushing nothing")
            return None
        exprs.append(col.is_in(_is_in_collection(non_null, dtype)))
    expr = exprs[0].or_(*exprs[1:]) if exprs else pl.lit(False)
    # ``== None`` and ``is_in`` never match null rows.
    return expr | col.is_null() if keeps_null else expr


def _whole_days(source_col: str, days: list[date], dtype: pl.Datetime) -> pl.Expr:
    """Rows of a Datetime ``source_col`` on any of ``days``: half-open day ranges, or the local date for a time zone."""
    if dtype.time_zone is not None:
        return pl.col(source_col).dt.date().is_in(_is_in_collection(days, pl.Date))
    periods = portion.empty()
    for day in days:
        start = datetime.combine(day, time.min)
        periods |= portion.closedopen(start, portion.inf if day == date.max else start + timedelta(days=1))
    return _convert_interval_to_polars_expr(periods, source_col)


def _same_row_filter(
    source_col: str,
    members: list[tuple[str, FilterSpec]],
    row_of: dict[str, str],
    extracted_values: dict[str, set[Any] | None],
    dtype: pl.DataType,
    float32_outputs: Callable[[], frozenset[str]],
) -> pl.Expr | None:
    """Discrete filter for the output columns of ``source_col``, grouped into source rows by ``row_of``.

    A source row is needed if it serves every filtered column of one row: the filters of one row's columns are ANDed,
    skipping columns without a filter of their own, and the rows are ORed. Nothing is pushed if a row has no filter,
    or if the filter or mapping of any of the columns accepts null: a join can then pad output rows with nulls that the
    final predicate keeps, and dropping a source row could create one. Columns missing from ``row_of`` are rows of
    their own.
    """
    by_row: dict[str, list[tuple[str, FilterSpec]]] = {}
    for output_col, spec in members:
        by_row.setdefault(row_of.get(output_col, output_col), []).append((output_col, spec))
        values = extracted_values.get(output_col)
        if values is None:
            continue
        try:
            mapped = _map_values(values, spec.value_mapping)[0]
        except Exception:  # noqa: BLE001 -- a failing user mapping pushes nothing
            return None
        if None in values or None in mapped:
            return None
    row_filters = []
    for row in by_row.values():
        filters = [f for member in row if (f := _union_discrete_filter(source_col, [member], extracted_values, dtype, float32_outputs)) is not None]
        if not filters:
            return None
        row_filters.append(filters[0].and_(*filters[1:]))
    return row_filters[0].or_(*row_filters[1:])


def _root(parent: dict[str, str], col: str) -> str:
    while parent[col] != col:
        col = parent[col]
    return col


def _same_rows(sources: dict[str, tuple[pl.LazyFrame, dict[str, FilterSpec | IntervalFilterSpec]]]) -> dict[str, dict[str, str]]:
    """For each source entry, the row of every output column linked by ``same_row_as``, named after one of its columns.

    Raises ValueError for a link to a column that is not another FilterSpec of the entry reading the same source
    column, or on a source column that a spec reads with a lookback or lookahead. Warns when columns sharing a source
    column include a ``value_mapping`` and no link, as a filter on the mapped column alone then pushes nothing.
    """
    rows: dict[str, dict[str, str]] = {}
    for source_name, (_, specs) in sources.items():
        filter_specs = {o: sp for o, sp in specs.items() if isinstance(sp, FilterSpec)}
        readers: dict[str, list[str]] = {}
        for output_col, spec in filter_specs.items():
            readers.setdefault(_get_source_col(output_col, spec), []).append(output_col)
        parent: dict[str, str] = {}
        for output_col, spec in filter_specs.items():
            target = spec.same_row_as
            if target is None:
                continue
            source_col = _get_source_col(output_col, spec)
            if target == output_col or target not in filter_specs or _get_source_col(target, filter_specs[target]) != source_col:
                raise ValueError(
                    f"{source_name}.{output_col}: same_row_as={target!r} must name another FilterSpec in the same source entry "
                    f"that reads source column {source_col!r}"
                )
            if any(_has_window(filter_specs[o]) for o in readers[source_col]):
                raise ValueError(
                    f"{source_name}.{output_col}: same_row_as cannot link columns of {source_col!r}, which is read with a lookback or lookahead"
                )
            parent.setdefault(output_col, output_col)
            parent.setdefault(target, target)
            parent[_root(parent, output_col)] = _root(parent, target)
        rows[source_name] = {col: _root(parent, col) for col in parent}
        for source_col, cols in readers.items():
            group = [filter_specs[o] for o in cols]
            if len(cols) > 1 and not any(_has_window(sp) or sp.same_row_as for sp in group) and any(sp.value_mapping is not None for sp in group):
                warnings.warn(
                    f"pushdown_combine: {source_name} columns {sorted(cols)} all read {source_col!r} and one has a value_mapping, so an "
                    "== or is_in filter on only some of them pushes nothing. If they come from the same source row, set same_row_as on the "
                    "computed column; if they come from separate rows (a self-join), list the source once per row.",
                    UserWarning,
                    stacklevel=3,
                )
    return rows


def _float32_membership(col: pl.Expr, values: list[Any], dtype: pl.DataType) -> pl.Expr | None:
    """Rows of ``col`` whose Float32 cast is one of the numeric ``values``, or None if ``values`` are not all numbers.

    Over an integer ``dtype`` the membership is also bounded by the integers that can round into its range, so a
    source can prune by column statistics.
    """
    numbers = [v for v in values if v is not None]
    if not numbers or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in numbers):
        return None
    try:
        targets = pl.Series(numbers).cast(pl.Float32)
    except Exception:  # noqa: BLE001 -- e.g. an integer too large for any Polars dtype
        return None
    expr = col.cast(pl.Float32).is_in(pl.lit(targets.implode()))
    finite = [v for v in targets.to_list() if math.isfinite(v)]
    if dtype.is_integer() and finite:
        # An integer rounds to a Float32 within half a Float32 step of it.
        lo, hi = min(finite), max(finite)
        lo = math.floor(lo) - max(1, 2 ** (math.frexp(lo)[1] - 24))
        hi = math.ceil(hi) + max(1, 2 ** (math.frexp(hi)[1] - 24))
        dtype_lo, dtype_hi = pl.select(dtype.min().alias("lo"), dtype.max().alias("hi")).row(0)
        lo, hi = max(lo, dtype_lo), min(hi, dtype_hi)
        if lo <= hi:
            expr = expr & col.is_between(lo, hi)
    return expr


def _value_key(value: Any) -> Any:
    """Key under which two values are the same filter value.

    Timezone-aware datetimes are keyed by wall time and UTC offset: the two readings of a repeated local hour
    (``fold``) are equal as Python objects but have different offsets.
    """
    if isinstance(value, datetime) and value.tzinfo is not None:
        # Converting to UTC instead could overflow near the date limits.
        return ("instant", value.replace(tzinfo=None), value.utcoffset())
    return value


def _expand_mapped(result: Any) -> list[Any]:
    """Expand one ``value_mapping`` result into the source value(s) it stands for.

    A ``set`` or ``frozenset`` is a one-to-many mapping ("any of these source values") and is flattened into
    its members. Every other type is a single source value -- including ``list`` and ``tuple``, which can be
    legitimate ``List``-dtype values.
    """
    if isinstance(result, (set, frozenset)):
        return list(result)
    return [result]


def _map_values(values: set[Any], mapping: dict | Callable | None) -> tuple[list[Any], set[Any]]:
    """Map ``values`` as :func:`_apply_value_mapping` does, returning a list so that values equal in Python are kept.

    A ``set``/``frozenset`` mapping result is flattened into its members (a one-to-many mapping), so one
    requested value can contribute several source values. An empty set contributes none.

    Returns ``(mapped, unmapped)``; with a dict mapping, ``unmapped`` holds the values that are not keys (a key
    present but mapped to an empty set is *not* unmapped -- it is mapped to no source values).
    """
    if mapping is None:
        return list(values), set()
    if callable(mapping):
        return [m for v in values for m in _expand_mapped(mapping(v))], set()
    unmapped = {v for v in values if v not in mapping}
    return [m for v in values if v in mapping for m in _expand_mapped(mapping[v])], unmapped


# Endpoint comparison operators per ``closed`` mode. ``lower`` is the ``end_col >= lo`` side (left
# endpoint of the request overlap); ``upper`` is the ``start_col <= hi`` side (right endpoint).
_CLOSED_TO_LEFT = {"both": portion.CLOSED, "left": portion.OPEN, "right": portion.CLOSED, "none": portion.OPEN}
_CLOSED_TO_RIGHT = {"both": portion.CLOSED, "left": portion.CLOSED, "right": portion.OPEN, "none": portion.OPEN}
_CLOSED_MODES = frozenset(_CLOSED_TO_LEFT)


def _bound_expr(value: Any, source_col: str, source_dtype: pl.DataType, *, is_lower: bool, boundary) -> pl.Expr | None:
    """Build a single-sided comparison predicate for an interval bound.

    ``is_lower=True`` emits ``end_col >= / > value`` (closed / open ``boundary``); ``is_lower=False``
    emits ``start_col <= / < value``.

    When ``value`` is a ``date`` (not ``datetime``) but the source column is ``Datetime``, the request
    is a whole *day*, so the comparison point is resolved to a datetime that keeps full-day overlap
    semantics -- independently of the endpoint open/closed-ness, which only governs the operator:

      - lower side (``end_col`` vs the request-day start): compare against ``datetime(day, 00:00)``.
        End-closed (``both``/``right``) -> ``>=``; end-open (``left``/``none``) -> ``>`` so a window
        ending exactly at that midnight is dropped.
      - upper side (``start_col`` vs the request-day end): a window starting anywhere within the day
        overlaps it, so always compare ``start < datetime(day + 1, 00:00)`` regardless of ``boundary``.

    Passing an open-boundary *date* interval through the day-granular widener would instead shift the
    value a full day (reading "open" as "strictly after day d"), silently dropping boundary-day rows.
    """
    is_date_on_datetime = isinstance(source_dtype, pl.Datetime) and isinstance(value, date) and not isinstance(value, datetime)
    if is_date_on_datetime:
        if is_lower:
            point = datetime.combine(value, time.min)
            interval = portion.Interval.from_atomic(boundary, point, portion.inf, portion.OPEN)
        else:
            if value == date.max:
                # Every datetime starts before the end of the last representable day.
                return None
            # Full-day upper: start strictly before the day after ``value`` (endpoint closed-ness is
            # immaterial for a day-wide request).
            point = datetime.combine(value + timedelta(days=1), time.min)
            interval = portion.Interval.from_atomic(portion.OPEN, -portion.inf, point, portion.OPEN)
    elif is_lower:
        interval = portion.Interval.from_atomic(boundary, value, portion.inf, portion.OPEN)
    else:
        interval = portion.Interval.from_atomic(portion.OPEN, -portion.inf, value, boundary)
    expr = _convert_interval_to_polars_expr(interval, source_col)
    # A one-sided finite interval is never empty/universe here, but stay defensive.
    return expr if isinstance(expr, pl.Expr) else None


def _shift_bound(bound: Any, shift: timedelta, overflow: Any) -> Any:
    """``bound`` shifted by ``shift``, ``overflow`` if the result is out of range; infinite bounds are kept.

    A ``date`` bound is shifted by whole days, rounding a partial day outward: down for a lower bound (``overflow`` is
    ``-inf``), up for an upper bound.
    """
    if not isinstance(bound, date):
        return bound
    try:
        if not isinstance(bound, datetime):
            whole_days = shift // timedelta(days=1) if overflow == -portion.inf else -(-shift // timedelta(days=1))
            shift = timedelta(days=whole_days)
        return bound + shift
    except OverflowError:
        return overflow


def _apply_interval_filter(
    filtered_lf: pl.LazyFrame,
    spec: IntervalFilterSpec,
    date_range: portion.Interval,
    source_schema: dict[str, pl.DataType],
) -> pl.LazyFrame:
    """Apply an interval-overlap filter to a source LazyFrame.

    Given the request range ``date_range`` extracted for the output column, push the overlap
    ``start_col <= hi AND end_col >= lo`` (adjusted for ``spec.closed``) onto the source. The overlap is
    fully determined per source row, so the surviving rows are exactly the overlapping windows -- no
    post-combine membership predicate is needed.

    A ``timedelta`` ``spec.value_mapping`` shifts ``lo`` and ``hi``, by whole days rounded outward for
    ``Date`` bounds. A dict or callable maps every day of a bounded ``Date`` request (see
    ``_MAX_ENUMERATED_DAYS``) and ``lo``/``hi`` become the least and greatest mapped days; when the days
    cannot be enumerated or one of them cannot be mapped, nothing is pushed.
    """
    if spec.start_col not in source_schema or spec.end_col not in source_schema:
        log.debug(f"Interval columns {spec.start_col!r}/{spec.end_col!r} not both in source, skipping interval pushdown")
        return filtered_lf
    # Request bounds are naive, so they cannot be compared with timezone-aware endpoints.
    if any(getattr(source_schema[c], "time_zone", None) is not None for c in (spec.start_col, spec.end_col)):
        return filtered_lf

    enclosure = date_range.enclosure
    lo, hi = enclosure.lower, enclosure.upper
    mapping = spec.value_mapping
    if isinstance(mapping, timedelta):
        lo, hi, mapping = _shift_bound(lo, mapping, -portion.inf), _shift_bound(hi, mapping, portion.inf), None
    elif mapping is not None:
        # The mapping need not be monotone, so every requested day is mapped, not only the range ends.
        # A day the mapping does not know (a missing dict key, a null result or an error) pushes nothing.
        try:
            mapped = [_map_bound(day, mapping) for day in _enumerate_days(date_range) or ()]
            if not mapped or not all(ok and v is not None for v, ok in mapped):
                return filtered_lf
            lo, hi, mapping = min(v for v, _ in mapped), max(v for v, _ in mapped), None
        except Exception:  # noqa: BLE001 -- a failing user mapping pushes nothing
            return filtered_lf

    conditions: list[pl.Expr] = []

    # end_col >= lo  (drops expired/seed rows). Skipped for an unbounded lower request bound.
    if lo != -portion.inf:
        lo_mapped, ok = _map_bound(lo, mapping)
        if ok:
            expr = _bound_expr(lo_mapped, spec.end_col, source_schema[spec.end_col], is_lower=True, boundary=_CLOSED_TO_LEFT[spec.closed])
            if expr is not None:
                conditions.append(expr)

    # start_col <= hi  (drops windows starting after the request). Skipped for an unbounded upper bound.
    if hi != portion.inf:
        hi_mapped, ok = _map_bound(hi, mapping)
        if ok:
            expr = _bound_expr(hi_mapped, spec.start_col, source_schema[spec.start_col], is_lower=False, boundary=_CLOSED_TO_RIGHT[spec.closed])
            if expr is not None:
                conditions.append(expr)

    for cond in conditions:
        filtered_lf = filtered_lf.filter(cond)

    return filtered_lf


_MAX_ENUMERATED_DAYS = 10_000
"""Most days a bounded ``Date`` range is enumerated over to map it through a ``value_mapping``."""


def _has_window(spec: FilterSpec) -> bool:
    return bool(spec.lookback) or bool(spec.lookahead)


def _is_naive_temporal(dtype: pl.DataType) -> bool:
    return _is_temporal_dtype(dtype) and getattr(dtype, "time_zone", None) is None


def _expand_to_source(interval: portion.Interval, spec: FilterSpec, source_dtype: pl.DataType) -> portion.Interval:
    """Widen ``interval`` (date or naive datetime bounds) by the spec's window, as bounds comparable with the source column."""
    if source_dtype == pl.Date:
        # Promote date bounds to midnight datetimes so sub-day lookback/lookahead nudges them across day boundaries;
        # ``_extend_to_full_dates`` below floors them back to dates.
        interval = _promote_dates_to_datetimes(interval)
    elif isinstance(source_dtype, pl.Datetime):
        # Widen date bounds to full-day datetime ranges before the window. ``date - timedelta(hours=18)`` truncates to
        # whole days in Python, and the upper bound would otherwise collapse to midnight and drop intraday rows.
        interval = _extend_dates_to_full_datetimes(interval)
    if spec.lookback:
        interval = _lookback_interval(interval, spec.lookback)
    if spec.lookahead:
        interval = _lookahead_interval(interval, spec.lookahead)
    if source_dtype == pl.Date:
        # Round sub-day bounds out to whole days (e.g. a 2d 18h lookback includes the start of day 3).
        interval = _extend_to_full_dates(interval)
    return interval


def _temporal_point(value: Any) -> portion.Interval | None:
    """A singleton interval for a ``date`` or naive ``datetime`` value, else None."""
    if isinstance(value, datetime):
        return portion.singleton(value) if value.tzinfo is None else None
    if isinstance(value, date):
        return portion.singleton(value)
    return None


def _enumerate_days(interval: portion.Interval) -> list[date] | None:
    """Every ``date`` in an interval with finite ``date`` bounds, or None if it is unbounded, not date-typed, or too long."""
    days: list[date] = []
    for atomic in interval:
        lo, hi = atomic.lower, atomic.upper
        if not all(isinstance(b, date) and not isinstance(b, datetime) for b in (lo, hi)):
            return None
        first = lo if atomic.left == portion.CLOSED else lo + timedelta(days=1)
        last = hi if atomic.right == portion.CLOSED else hi - timedelta(days=1)
        if (last - first).days + 1 + len(days) > _MAX_ENUMERATED_DAYS:
            return None
        days.extend(first + timedelta(days=i) for i in range((last - first).days + 1))
    return days


def _member_enclosure(
    output_col: str,
    spec: FilterSpec,
    source_dtype: pl.DataType,
    extracted_values: dict[str, set[Any] | None],
    extracted_ranges: dict[str, portion.Interval],
) -> portion.Interval | None:
    """Source values that rows requested through ``output_col`` may need, or None if no sound bound is known.

    Without a ``value_mapping`` this is the requested range (or values) widened by the window. With a mapping, each
    requested value ``v`` contributes the window around ``v`` itself (when ``v`` is a date or datetime) and around its
    mapped value, so the result covers a window declared relative to either. Requested ranges are mapped day by day,
    which needs finite ``date`` bounds; a dict mapping must then contain every day of the range.
    """
    mapping = spec.value_mapping
    if mapping is None:
        if output_col in extracted_ranges:
            return _expand_to_source(extracted_ranges[output_col], spec, source_dtype)
        values = extracted_values.get(output_col)
        if values is None or None in values:
            return None
        points = [_temporal_point(v) for v in values]
        if any(p is None for p in points):
            return None
        return portion.Interval(*[_expand_to_source(p, spec, source_dtype) for p in points])

    values = extracted_values.get(output_col)
    if values is None and output_col in extracted_ranges:
        values = _enumerate_days(extracted_ranges[output_col])
        if values is None:
            # A range that cannot be mapped value by value (open, too long, or not of dates) gets the window around the
            # requested range itself: the window must then also cover the mapping's offset.
            return _expand_to_source(extracted_ranges[output_col], spec, source_dtype) if _has_window(spec) else None
    if values is None or None in values:
        return None
    enclosure = portion.empty()
    for value in values:
        try:
            mapped = mapping(value) if callable(mapping) else mapping.get(value)  # a missing dict key gives None
        except Exception:  # noqa: BLE001 -- a failing user mapping pushes nothing
            return None
        mapped_point = _temporal_point(mapped)
        if mapped_point is None:
            # A non-temporal mapped value (including a set/frozenset one-to-many result, which is only honored
            # for discrete filters) has no window to enclose, so push nothing for this source column.
            return None
        enclosure |= _expand_to_source(mapped_point, spec, source_dtype)
        if _has_window(spec) and (own_point := _temporal_point(value)) is not None:
            enclosure |= _expand_to_source(own_point, spec, source_dtype)
    return enclosure


# The next two helpers are used only on polars 1.42.x; see POLARS_PANICS_ON_MIXED_TEMPORAL_BETWEEN.
def _has_is_between(node: BaseExprNode) -> bool:
    """Whether ``node`` or one of its inputs is an ``is_between``."""
    if isinstance(node, FunctionNode) and node.function_type == BooleanFunctionType.IS_BETWEEN:
        return True
    return any(_has_is_between(child) for child in node.get_children())


def _mixes_dates_and_datetimes(interval: portion.Interval, source_dtype: pl.DataType) -> bool:
    """Whether ``interval`` has a ``datetime`` bound while the source column holds dates, or a ``date`` bound while it holds datetimes."""
    if not _is_temporal_dtype(source_dtype):
        return False
    holds_datetimes = isinstance(source_dtype, pl.Datetime)
    return any(
        isinstance(bound, date) and isinstance(bound, datetime) != holds_datetimes for atomic in interval for bound in (atomic.lower, atomic.upper)
    )


def _is_unbounded(interval: portion.Interval) -> bool:
    """Whether ``interval`` is the whole temporal domain (no filter narrower than all rows)."""
    return interval == portion.open(-portion.inf, portion.inf)


def _window_group_filter(
    members: list[tuple[str, FilterSpec]],
    source_col: str,
    source_dtype: pl.DataType,
    extracted_values: dict[str, set[Any] | None],
    extracted_ranges: dict[str, portion.Interval],
) -> tuple[bool, pl.Expr | bool | None]:
    """Filter for a source column whose sharers cannot be handled one at a time by the temporal and discrete passes.

    Returns ``(handled, filter)``. ``handled`` is False when the passes can handle the column. Otherwise the column is
    taken out of both passes and ``filter`` is the expression to push, ``False`` if no row can match, or None to push
    nothing. A column is handled here when:

    - a sharer has a ``value_mapping`` and a window: the union of the source values each sharer the query constrains may
      need (see :func:`_member_enclosure`) is pushed, taking the sharers to describe the same source row; nothing is
      pushed if one of them has no known bound, or if the column is not a timezone-naive date or datetime;
    - a sharer's window cannot be applied (the column is not a timezone-naive date or datetime) or reaches the end of
      the temporal domain: nothing is pushed, so no sharer falls back to its unwidened values.
    """
    windowed = [(o, sp) for o, sp in members if _has_window(sp)]
    mapped_window = any(sp.value_mapping is not None for _, sp in windowed)
    if not windowed:
        return False, None
    if not _is_naive_temporal(source_dtype):
        return True, None
    if not mapped_window:
        for output_col, spec in windowed:
            if output_col not in extracted_ranges and output_col not in extracted_values:
                continue
            try:
                enclosure = _member_enclosure(output_col, spec, source_dtype, extracted_values, extracted_ranges)
            except (TypeError, ValueError, OverflowError):
                return True, None
            if enclosure is not None and _is_unbounded(enclosure):
                return True, None
        return False, None
    constrained = [(o, sp) for o, sp in members if o in extracted_ranges or o in extracted_values]
    if not constrained:
        return True, None
    enclosure = portion.empty()
    for output_col, spec in constrained:
        try:
            member = _member_enclosure(output_col, spec, source_dtype, extracted_values, extracted_ranges)
        except (TypeError, ValueError, OverflowError):
            member = None
        if member is None:
            return True, None
        enclosure |= member
    return True, _convert_interval_to_polars_expr(enclosure, source_col)


def _call_combine(
    combine: Callable[..., pl.LazyFrame],
    filtered_sources: dict[str, pl.LazyFrame],
    combine_kwargs: dict[str, Any] | None,
    sources_as_kwargs: bool,
) -> pl.LazyFrame:
    """Call the combine function with the appropriate signature.

    Args:
        combine (Callable[..., pl.LazyFrame]): The combine function
        filtered_sources (dict[str, pl.LazyFrame]): The filtered source LazyFrames
        combine_kwargs (dict[str, Any] | None): Additional keyword arguments to pass to combine
        sources_as_kwargs (bool): If True, pass sources as individual kwargs; if False, pass as a dict

    Returns:
        pl.LazyFrame: The combined LazyFrame
    """
    kwargs = combine_kwargs or {}
    if sources_as_kwargs:
        # Pass each source as a keyword argument
        return combine(**filtered_sources, **kwargs)
    else:
        # Pass sources as a single dict argument
        return combine(filtered_sources, **kwargs)


def _compute_output_schema(
    sources: dict[str, tuple[pl.LazyFrame, dict[str, FilterSpec | IntervalFilterSpec]]],
    combine: Callable[..., pl.LazyFrame],
    combine_kwargs: dict[str, Any] | None = None,
    sources_as_kwargs: bool = False,
) -> dict[str, pl.DataType]:
    """Compute the output schema by running combine on empty frames.

    This creates schema-only LazyFrames from each source and passes them
    through the combine function to determine the output schema without
    actually processing any data.

    Args:
        sources (dict[str, tuple[pl.LazyFrame, dict[str, FilterSpec | IntervalFilterSpec]]]): The source specifications
        combine (Callable[..., pl.LazyFrame]): The combine function
        combine_kwargs (dict[str, Any] | None): Additional keyword arguments to pass to combine
        sources_as_kwargs (bool): If True, pass sources as individual kwargs; if False, pass as a dict

    Returns:
        dict[str, pl.DataType]: The output schema
    """
    empty_sources = {name: pl.LazyFrame(schema=lf.collect_schema()) for name, (lf, _) in sources.items()}
    return _call_combine(combine, empty_sources, combine_kwargs, sources_as_kwargs).collect_schema()


def _get_source_col(output_col: str, spec: FilterSpec) -> str:
    """Get the source column name, defaulting to output column if not specified."""
    return spec.source_col if spec.source_col is not None else output_col


def _is_temporal_dtype(dtype: pl.DataType) -> bool:
    """Check if a dtype is temporal (Date or Datetime)."""
    return dtype in (pl.Date, pl.Datetime) or isinstance(dtype, pl.Datetime)


def pushdown_combine(
    sources: dict[str, tuple[pl.LazyFrame, dict[str, FilterSpec | IntervalFilterSpec]]],
    combine: Callable[..., pl.LazyFrame],
    *,
    combine_kwargs: dict[str, Any] | None = None,
    sources_as_kwargs: bool = False,
    log_explain: bool = False,
    description: str | None = None,
) -> pl.LazyFrame:
    """
    Create a LazyFrame from multiple sources with coordinated filter pushdown.

    When the returned LazyFrame is filtered and collected, filters are automatically
    transformed and applied to each source according to their FilterSpecs before
    the combine function is called.

    Args:
        sources (dict[str, tuple[pl.LazyFrame, dict[str, FilterSpec | IntervalFilterSpec]]]): Dictionary mapping source names to (LazyFrame, filter_specs) tuples.

            The filter_specs dict maps OUTPUT column names to FilterSpec objects
            that describe how to transform filters on that column for this source.

        combine (Callable[..., pl.LazyFrame]): Function that combines the filtered source LazyFrames into a single result.

            If ``sources_as_kwargs=False`` (default): Takes a dict of source LazyFrames
            as its first argument, plus any additional kwargs from ``combine_kwargs``.

            If ``sources_as_kwargs=True``: Takes each source LazyFrame as a keyword
            argument (using the source names as parameter names), plus any additional
            kwargs from ``combine_kwargs``.

            This function defines the join/transform logic and is called AFTER
            filters have been applied to each source.

            Common operations in combine: joins, with_columns, select, rename,
            drop, cast, group_by, unique, filter, etc. The final predicate is
            always applied after combine to ensure correct output.

        combine_kwargs (dict[str, Any] | None, default None): Additional keyword arguments to pass to the combine function.
            This allows parameterizing the combine logic without closures.

        sources_as_kwargs (bool, default False): If True, pass each source LazyFrame as a keyword argument to combine()
            using the source names as parameter names. If False (default), pass all
            sources as a single dict argument.

            Example with ``sources_as_kwargs=False`` (default)::

                def combine(sources, multiplier):
                    return sources["prices"].join(sources["rates"], on="date")

            Example with ``sources_as_kwargs=True``::

                def combine(prices, rates, multiplier):
                    return prices.join(rates, on="date")

        log_explain (bool, default False): If True, logs the query plans for debugging purposes.

        description (str | None, default None): Optional free-form description of this source instance, attached to
            its OpenTelemetry span (``explain_detail``) before polars 2.1. Defaults to the columns each source has a FilterSpec
            for. From polars 2.1 ``explain()`` shows the whole plan behind the source instead, and this is not used.

    Returns:
        pl.LazyFrame: A LazyFrame that, when filtered and collected, will:
            1. Intercept filter predicates
            2. Transform and apply EXPANDED filters to each source (with lookback/lookahead)
            3. Call combine() with filtered sources and combine_kwargs
            4. Apply ORIGINAL predicate to final result (trims lookback rows to exact request)

    Notes:
        **Filter transformation pattern:**

        In all cases, TRANSFORMED filters are applied to sources, and the ORIGINAL filter
        is applied at the end after combine() runs. This ensures sources fetch the right data
        while the final output matches exactly what the user requested.

        **Lookback/lookahead (temporal expansion):**

        When a FilterSpec has lookback or lookahead, the source receives an EXPANDED filter
        to fetch additional data needed for calculations (such as rolling ones). After combine() runs,
        the ORIGINAL filter is applied to trim back to exactly what the user requested.

        Example: User filters ``date == "2024-01-05"`` with ``lookback=timedelta(days=3)``:

        1. Source receives filter ``date.is_between("2024-01-02", "2024-01-05")`` (lower bound expanded by 3 days)
        2. combine() runs on Jan 2-5 data (can compute lag/rolling values)
        3. Original filter ``date == "2024-01-05"`` applied, returning only Jan 5 row
           (but with lag values correctly computed from the historical data)

        **Value mapping (value transformation):**

        When a FilterSpec has value_mapping and/or source_col, the source receives a filter
        with MAPPED values on the SOURCE column. After combine() runs (which typically creates
        the output column), the ORIGINAL filter is applied.

        Example: User filters ``region == "NORTH_AMERICA"`` with
        ``FilterSpec(source_col="region_code", value_mapping={"NORTH_AMERICA": "NA"})``:

        1. Source receives filter ``region_code == "NA"`` (mapped value on source column)
        2. combine() runs and creates ``region`` column from ``region_code``
        3. Original filter ``region == "NORTH_AMERICA"`` applied, ensuring correctness

        A ``lookback``/``lookahead`` is a declaration: the combine must only need source rows within the window of
        each requested (or mapped) value. A window on a timezone-aware source column cannot be applied, so nothing is
        pushed for that source column; a window reaching the end of the temporal domain pushes nothing for its output
        column. When a source column has a spec with a mapped window, the union of the windows of the sharers the
        query constrains is pushed: all sharers are taken to describe the same source row, so a self-join that reads
        one source as two independent rows must list the source twice.

        **Shared source column (union of discrete filters):**

        When multiple output columns map to the same ``source_col`` (e.g. a self-join that exposes
        ``group1`` and ``group2`` from one ``group`` column), those output columns are *alternative*
        consumers of the same source rows. Their discrete (``==`` / ``is_in``) filters are therefore
        **unioned** into a single ``is_in`` on that source column rather than AND-intersected. If any
        such output column is unconstrained by the query, the union is the full universe and **no
        predicate is pushed** for that source column (the source must supply all candidate rows); the
        original post-combine predicate still trims the output exactly.

        Example: source column ``group`` shared by output columns ``group1`` and ``group2``::

            sources={"src": (src_lf, {
                "group1": FilterSpec(source_col="group"),
                "group2": FilterSpec(source_col="group"),
            })}

        1. Filter ``group1 == "A" & group2 == "B"`` -> source receives ``group.is_in(["A", "B"])``
        2. Filter ``group1 == "A"`` alone (group2 unconstrained) -> no ``group`` predicate is pushed
        3. combine() runs and the original filter is applied, giving the exact requested pairs

        When the output columns instead read the *same* source row (``date`` computed from ``data_date``), set
        ``same_row_as`` on one of them to name the other: their filters must then all hold on that row, so they
        are ANDed, and an ``==`` or ``is_in`` filter on one of them alone is pushed. ``pushdown_combine`` warns
        when columns sharing a source column include a ``value_mapping`` and no ``same_row_as``.

        This union applies to **discrete** (``==`` / ``is_in``) filters only. **Temporal** (date/datetime
        range, ``lookback`` / ``lookahead``) specs that share a source column are still AND-**intersected**,
        not unioned. This is intentional: unlike the discrete case, ``source_col`` sharing does not by
        itself distinguish "alternative consumers" (which want a union) from "the same rows constrained
        via several columns" (which want the intersection). ``ts_with_columns`` relies on the intersection
        semantics (it maps ``index_col`` and every ``linked_col`` to one source column so the tightest
        available constraint narrows the scan). As a result, two output *date* columns that share a source
        column where one carries a ``lookback`` can intersect to an over-narrow (or empty) range; if you
        need union-of-ranges semantics there, keep those columns on distinct source columns.

    Examples:
        Basic usage with lookback::

            lf = pushdown_combine(
                sources={
                    "prices": (prices_lf, {
                        "date": FilterSpec(lookback=timedelta(days=5)),
                        "symbol": FilterSpec(),
                    }),
                    "fundamentals": (fundamentals_lf, {
                        "date": FilterSpec(),
                        "symbol": FilterSpec(source_col="ticker"),
                    }),
                },
                combine=lambda s: s["prices"].join(s["fundamentals"], on=["date", "symbol"]),
            )

            # Filter propagates: prices gets 5-day lookback, fundamentals gets exact range
            result = lf.filter(pl.col("date").is_between(start, end)).collect()

        Using combine_kwargs for parameterized combine logic::

            def combine_with_region_mapping(sources, region_to_code):
                return sources["primary"].join(
                    sources["reference"].with_columns(
                        pl.col("region_code").replace(region_to_code).alias("region")
                    ),
                    on=["date", "region"],
                )

            REGION_TO_CODE = {"NORTH_AMERICA": "NA", "EUROPE": "EU"}

            lf = pushdown_combine(
                sources={
                    "primary": (primary_lf, {"date": FilterSpec(), "region": FilterSpec()}),
                    "reference": (reference_lf, {"date": FilterSpec(lookback=timedelta(days=5))}),
                },
                combine=combine_with_region_mapping,
                combine_kwargs={"region_to_code": REGION_TO_CODE},
            )

        Validity-interval source via :class:`IntervalFilterSpec`::

            lf = pushdown_combine(
                sources={
                    # window rows valid over [valid_from, valid_to]
                    "schedule": (schedule_lf, {"date": IntervalFilterSpec(start_col="valid_from", end_col="valid_to")}),
                },
                combine=lambda s: s["schedule"],
            )

            # Pushes the overlap start<=hi AND end>=lo to the source; only covering windows survive.
            result = lf.filter(pl.col("date").is_between(start, end)).collect()
    """
    return _pushdown_combine(
        sources,
        combine,
        combine_kwargs=combine_kwargs,
        sources_as_kwargs=sources_as_kwargs,
        log_explain=log_explain,
        description=description,
        explain_name="pushdown_combine",
    )


def _pushdown_combine(
    sources: dict[str, tuple[pl.LazyFrame, dict[str, FilterSpec | IntervalFilterSpec]]],
    combine: Callable[..., pl.LazyFrame],
    *,
    combine_kwargs: dict[str, Any] | None = None,
    sources_as_kwargs: bool = False,
    log_explain: bool = False,
    description: str | None = None,
    explain_name: str,
) -> pl.LazyFrame:
    """``pushdown_combine``, registered as ``explain_name``, so that sources built on it show their own name."""
    # Compute output schema for the IO source.
    # Wrap in a lambda so that the schema (and the per-source `lf.collect_schema()`
    # calls it requires) is only resolved when Polars actually needs it (i.e. at
    # collect time), rather than eagerly when `pushdown_combine` is constructed.
    output_schema = lambda: _compute_output_schema(sources, combine, combine_kwargs, sources_as_kwargs)

    # Collect all output columns that have FilterSpecs across all sources
    output_col_set: set[str] = set()
    for _, specs in sources.values():
        output_col_set.update(specs.keys())
    # Sorted so the pickled closure (and hence the serialized plan) does not depend on PYTHONHASHSEED
    all_output_cols = tuple(sorted(output_col_set))
    same_rows = _same_rows(sources)

    def _filter_sources(predicate: pl.Expr | None) -> dict[str, pl.LazyFrame]:
        # Parse predicate to extract filter information
        parsed_predicate = get_parsed_expr(predicate) if predicate is not None else None

        # Get source schemas for dtype checking. Resolved lazily here (at
        # collect time) rather than eagerly at pushdown_combine construction so
        # we don't force schema resolution on each source until we actually
        # need it.
        source_schemas: dict[str, dict[str, pl.DataType]] = {name: lf.collect_schema() for name, (lf, _) in sources.items()}

        # Output columns backed by a temporal source column in at least one source. Only these are worth a
        # datetime-range extraction; attempting one on a non-temporal column (e.g. a string) never yields a
        # usable bound and makes the range visitor try to parse non-temporal literals as datetimes. The apply
        # pass below independently re-checks each source's own dtype, so extracting a range for a column that
        # is temporal in only some sources stays correct.
        temporal_output_cols: set[str] = set()
        for source_name, (_, specs) in sources.items():
            schema = source_schemas[source_name]
            for output_col, spec in specs.items():
                if isinstance(spec, IntervalFilterSpec):
                    # An interval spec maps a request-date output column onto a pair of temporal source
                    # columns, so the output column is a datetime range by definition.
                    temporal_output_cols.add(output_col)
                    continue
                dtype = schema.get(_get_source_col(output_col, spec))
                if dtype is not None and _is_temporal_dtype(dtype):
                    temporal_output_cols.add(output_col)

        # Extract filter values for each output column
        # We extract both temporal ranges and discrete values for each column
        extracted_ranges: dict[str, portion.Interval] = {}
        extracted_values: dict[str, set[Any] | None] = {}

        if parsed_predicate is not None:
            for col in all_output_cols:
                # Try to extract datetime range (returns universe interval if no constraints). Only attempt it
                # for temporal columns; a non-temporal column has no datetime bound to find.
                if col in temporal_output_cols:
                    try:
                        date_range = convert_expr_to_datetime_range(parsed_predicate, col, get_enclosure=False, preserve_dates=True)
                        # Only store if it's constraining (not the full universe)
                        if date_range != portion.closed(-portion.inf, portion.inf):
                            extracted_ranges[col] = date_range
                    except Exception:  # noqa: BLE001 -- intentional broad catch (defensive fallback)
                        log.debug(f"Failed to extract date range for column {col}")

                # Try to extract discrete values
                try:
                    discrete_values = convert_expr_to_valid_values(parsed_predicate, col)
                    if discrete_values is not None:
                        extracted_values[col] = discrete_values
                except Exception:  # noqa: BLE001 -- intentional broad catch (defensive fallback)
                    log.debug(f"Failed to extract discrete values for column {col}")

        log.debug(f"Extracted ranges: {extracted_ranges}")
        log.debug(f"Extracted values: {extracted_values}")

        @functools.cache
        def float32_outputs() -> frozenset[str]:
            return frozenset(name for name, dtype in output_schema().items() if dtype == pl.Float32)

        # Apply transformed filters to each source
        # IMPORTANT: For temporal columns with lookback/lookahead, we apply the EXPANDED
        # filter here (e.g., date >= Jan 2 for a lookback of 3 days when user filters >= Jan 5).
        # This ensures the source fetches enough historical/future data for rolling calculations.
        # The ORIGINAL filter is applied at the end (after combine) to trim back to exactly
        # what the user requested. We skip discrete filters for temporal columns when there's
        # expansion, as they would undo the lookback/lookahead.
        #
        # A constant false (or null) predicate keeps no rows, so no source needs to be read.
        keeps_nothing = (
            isinstance(parsed_predicate, (LiteralNode, CastNode))
            and parsed_predicate.can_extract_literal
            and (parsed_predicate.value is False or parsed_predicate.value is None)
        )
        mixed_between_panics = POLARS_PANICS_ON_MIXED_TEMPORAL_BETWEEN and parsed_predicate is not None and _has_is_between(parsed_predicate)
        filtered_sources: dict[str, pl.LazyFrame] = {}
        for source_name, (source_lf, specs) in sources.items():
            if keeps_nothing:
                filtered_sources[source_name] = source_lf.head(0)
                continue
            filtered_lf = source_lf
            source_schema = source_schemas[source_name]
            empty_temporal_range = False
            # Output columns whose discrete filter must be skipped because a temporal filter (or a bare
            # Datetime source) already encodes the constraint. Built in Pass 1, consulted in Pass 2 so
            # the discrete-union decision knows the per-column suppression before applying any filter.
            suppressed: set[str] = set()

            # Source columns whose sharers include a mapped window, or a window that cannot be applied, are filtered here
            # as a group and skipped by both passes (see _window_group_filter).
            groups: dict[str, list[tuple[str, FilterSpec]]] = {}
            for output_col, spec in specs.items():
                if not isinstance(spec, IntervalFilterSpec) and (source_col := _get_source_col(output_col, spec)) in source_schema:
                    groups.setdefault(source_col, []).append((output_col, spec))
            handled: set[str] = set()
            if mixed_between_panics:
                # NOTE, polars 1.42.x only: a pushed filter holds values of the source column's type. Next to an is_between
                # of the query on the other type it makes 1.42.0 and 1.42.1 panic, so nothing is pushed for a column the
                # query compares with the other type. The source reads more rows, but the result is the same: the
                # original predicate is still applied after combine.
                handled.update(
                    source_col
                    for source_col, members in groups.items()
                    if any(o in extracted_ranges and _mixes_dates_and_datetimes(extracted_ranges[o], source_schema[source_col]) for o, _ in members)
                )
            for source_col, members in groups.items():
                if source_col in handled:
                    continue
                is_handled, group_filter = _window_group_filter(members, source_col, source_schema[source_col], extracted_values, extracted_ranges)
                if not is_handled:
                    continue
                handled.add(source_col)
                if group_filter is False:
                    empty_temporal_range = True
                elif group_filter is not None:
                    filtered_lf = filtered_lf.filter(group_filter)
                    log.debug(f"Applied window filter to {source_name}.{source_col}: {group_filter}")
                else:
                    log.debug(f"No sound window for {source_name}.{source_col}; pushing nothing")

            # Pass 1: interval and temporal filters.
            for output_col, spec in specs.items():
                # Interval specs reference two source columns and push an overlap predicate; handle them
                # separately from the single-column FilterSpec path below.
                if isinstance(spec, IntervalFilterSpec):
                    if output_col in extracted_ranges:
                        filtered_lf = _apply_interval_filter(filtered_lf, spec, extracted_ranges[output_col], source_schema)
                    continue

                source_col = _get_source_col(output_col, spec)

                # Skip if source column doesn't exist in this source
                if source_col not in source_schema:
                    log.debug(f"Source column {source_col} not in source {source_name}, skipping")
                    continue
                if source_col in handled:
                    continue

                source_dtype = source_schema[source_col]

                # Apply temporal filter with lookback/lookahead
                if output_col in extracted_ranges:
                    date_range = extracted_ranges[output_col]

                    # Only apply lookback/lookahead to temporal columns. Bounds are naive UTC while date bounds stand for
                    # local days, so neither can be compared with a timezone-aware column and it is left unfiltered.
                    # A mapped column without a window is left to the discrete pass; with a window it was handled above.
                    if _is_naive_temporal(source_dtype) and spec.value_mapping is None:
                        has_expansion = _has_window(spec)
                        expanded_range = _expand_to_source(date_range, spec, source_dtype)

                        temporal_filter = _convert_interval_to_polars_expr(expanded_range, source_col)
                        if temporal_filter is False:
                            # Empty temporal range — no rows can match.
                            # Defer head(0) until after all filters are applied so
                            # they still act as a safety net if head(0) doesn't
                            # get pushed down to the underlying source.
                            empty_temporal_range = True
                            log.debug(f"Empty temporal range for {source_name}.{source_col}, will apply head(0) after filters")
                            # Skip the discrete filter for this column (it would undo the lookback/lookahead
                            # expansion; also skip unconditionally for bare Datetime sources).
                            if has_expansion or isinstance(source_dtype, pl.Datetime):
                                suppressed.add(output_col)
                        elif temporal_filter is not None:
                            filtered_lf = filtered_lf.filter(temporal_filter)
                            log.debug(f"Applied temporal filter to {source_name}.{source_col}: {temporal_filter}")
                            if has_expansion or isinstance(source_dtype, pl.Datetime):
                                suppressed.add(output_col)

            # Pass 2: discrete filters, grouped by resolved source column so that multiple output columns
            # sharing one source column union their value sets (rather than AND-intersecting).
            #
            # Skip for columns suppressed in Pass 1 (their constraint is already encoded temporally, and a
            # discrete filter would undo the lookback/lookahead expansion or re-promote date values on a
            # Datetime source and silently drop intraday rows).
            # Group ALL sharers of a source column together, regardless of whether each is individually
            # constrained. A sharer that is absent from extracted_values (unconstrained) must still count
            # as a member so the union rule can see it and push nothing (its universe is all rows).
            by_source_col: dict[str, list[tuple[str, FilterSpec]]] = {}
            for output_col, spec in specs.items():
                if isinstance(spec, IntervalFilterSpec) or output_col in suppressed:
                    continue
                source_col = _get_source_col(output_col, spec)
                if source_col not in source_schema or source_col in handled:
                    continue
                by_source_col.setdefault(source_col, []).append((output_col, spec))

            row_of = same_rows[source_name]
            for source_col, members in by_source_col.items():
                # Output columns sharing a source column push the UNION of their value sets, or nothing if any
                # sharer is unconstrained/unmappable (see _union_discrete_filter); columns linked by same_row_as
                # are one row (see _same_row_filter).
                if any(output_col in row_of for output_col, _ in members):
                    union_filter = _same_row_filter(source_col, members, row_of, extracted_values, source_schema[source_col], float32_outputs)
                else:
                    union_filter = _union_discrete_filter(source_col, members, extracted_values, source_schema[source_col], float32_outputs)
                if union_filter is not None:
                    filtered_lf = filtered_lf.filter(union_filter)
                    log.debug(f"Applied discrete filter to {source_name}.{source_col}: {union_filter}")

            if empty_temporal_range:
                filtered_lf = filtered_lf.head(0)

            filtered_sources[source_name] = filtered_lf

        return filtered_sources

    def build(predicate: pl.Expr | None, columns: list[str] | None) -> pl.LazyFrame:
        result_lf = _call_combine(combine, _filter_sources(predicate), combine_kwargs, sources_as_kwargs)
        if log_explain:
            log.debug(f"Combined LazyFrame plan:\n{result_lf.explain()}")
        return result_lf

    def source_generator(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        # Call user's combine function with filtered sources and any kwargs
        result_lf = _call_combine(combine, _filter_sources(predicate), combine_kwargs, sources_as_kwargs)

        if log_explain:
            log.debug(f"Combined LazyFrame plan before final filter:\n{result_lf.explain()}")

        # Apply original predicate to ensure exact output matches user's filter
        # This is critical: it trims any lookback/lookahead rows that were fetched for
        # rolling calculations, and handles any filters we couldn't push down.
        # Example: if user filters date == Jan 5 with 3-day lookback, the source fetched
        # Jan 2-5, combine ran (e.g., computed lag values), and now we filter to just Jan 5.
        #
        # An IntervalFilterSpec output column is a *virtual* request axis (e.g. "date") that maps to
        # source [start_col, end_col] and is not produced by combine, so it is absent from the output.
        # Its overlap was already resolved exactly at the source, so restrict the final predicate to
        # columns that actually exist in the output before applying it (a no-op for FilterSpec columns,
        # which combine does produce).
        if predicate is not None:
            output_cols = result_lf.collect_schema().names()
            restricted_predicate = restrict_expr_to_columns(predicate, output_cols)
            if restricted_predicate is not None:
                result_lf = result_lf.filter(restricted_predicate)

        # Select requested columns
        if with_columns is not None:
            result_lf = result_lf.select(with_columns)

        # Apply row limit
        if n_rows is not None:
            result_lf = result_lf.head(n_rows)

        if log_explain:
            log.debug(f"Final LazyFrame plan:\n{result_lf.explain()}")

        # Collect and yield
        try:
            yield from collect_lf_in_io_source(result_lf, batch_size)
        except Exception as e:
            err_msg = f"Failed during collection in pushdown_combine.\nPolars plan:\n{result_lf.explain()}\nError: {e.__class__.__name__}: {e}"
            raise RuntimeError(err_msg) from e

    if POLARS_HAS_LAZYFRAME_RESOLVER:
        return _register_plan(build, output_schema, explain_name)
    spec_columns = [f"{name}({', '.join(specs)})" for name, (_, specs) in sources.items()]
    detail = _explain_detail_or_facts(description, sources=spec_columns)
    return register_io_source_with_is_pure(source_generator, schema=output_schema, explain_name=explain_name, explain_detail=detail)
