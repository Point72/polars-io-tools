"""
``pushdown_pivot``: a pushdown-friendly wrapper around ``LazyFrame.pivot``.

Polars' lazy ``pivot`` (unstable as of 1.39) is implemented internally as a ``group_by`` followed by ``filter().item()``
aggregations — one per value in ``on_columns``. As a result, predicate and projection pushdown behave like they would for a
group-by aggregation:

* Filters on the ``index`` column flow through.
* A pure ``select(*index)`` drops the aggregations and projects the source to just the index column.
* Selecting only a subset of pivoted *output* columns could be rewritten as the upstream row filter
  ``col(on).is_in(subset)`` plus a projection of ``[*index, on, *values]``, but polars currently does not perform this rewrite.

``pushdown_pivot`` re-exposes the pivot output as a registered Python IO source so that polars pushes projections and
predicates *into* the wrapper, which then translates them into upstream-friendly operations.

Design notes:

* The full original predicate is always re-applied post-pivot; any upstream filter we synthesize on ``on`` is treated as an
  additional row reduction that may safely overshoot.
* The mapping ``on_value -> output column names`` is derived at construction time by calling
  ``source.pivot(on, on_columns=[v], ...).collect_schema()`` for each ``v in on_columns``. This avoids string-parsing the
  output column names and works with non-string ``on_columns``, ``column_naming="combine"``, and multi-``values`` pivots.
* When ``maintain_order=True``, the row-order of the output depends on the order of first appearance of values in ``on``;
  restricting ``on`` upstream could change that order, so the upstream filter is suppressed in that case.
* If a downstream predicate references output columns that have been dropped from the upstream filter (because they are not
  in ``with_columns``), we must keep them in the upstream filter too so the predicate can evaluate correctly.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from typing import Any, Literal

import polars as pl

from .._compat import POLARS_HAS_LAZYFRAME_RESOLVER
from .restrict_visitor import restrict_expr_to_columns
from .util import _explain_detail_or_facts, _is_in_collection, _register_plan, register_io_source_with_is_pure

__all__ = ("pushdown_pivot",)

log = logging.getLogger(__name__)


_TIME_UNIT_ORDER = {"ns": 0, "us": 1, "ms": 2}


def _coarser_unit_dtype(keys: pl.DataType, column: pl.DataType) -> pl.DataType | None:
    """The dtype to compare ``keys`` with ``column`` at, if they are different temporal dtypes Polars converts into each other.

    These are Datetimes in one time zone or Durations with different units, and a Date column with naive Datetime keys.
    Polars versions differ in which side ``pivot`` converts to the other's dtype. Comparing both at the coarser dtype
    matches every row either conversion matches. Only the keys are cast down to a Date, as casting an out-of-range
    Datetime column to Date panics.
    """
    if keys == column:
        return None
    if column == pl.Date and isinstance(keys, pl.Datetime):
        return pl.Date if keys.time_zone is None else None
    if not isinstance(column, (pl.Datetime, pl.Duration)) or keys.base_type() != column.base_type():
        return None
    if isinstance(column, pl.Datetime) and keys.time_zone != column.time_zone:
        return None
    unit = max(keys.time_unit, column.time_unit, key=_TIME_UNIT_ORDER.__getitem__)
    return pl.Datetime(unit, column.time_zone) if isinstance(column, pl.Datetime) else pl.Duration(unit)


def _temporal_series(values: list[Any]) -> pl.Series | None:
    """``values`` as a Series if Polars reads them as one temporal dtype (Python datetimes are microseconds), else None."""
    try:
        series = pl.Series(values)
    except Exception:  # noqa: BLE001 -- values of mixed types are not temporal keys
        return None
    return series if series.dtype.is_temporal() else None


def pushdown_pivot(
    source: pl.LazyFrame,
    on: str,
    on_columns: Sequence[Any],
    *,
    index: str | Sequence[str],
    values: str | Sequence[str],
    aggregate_function: Any = None,
    maintain_order: bool = False,
    separator: str = "_",
    column_naming: Literal["auto", "combine"] = "auto",
    is_pure: bool = True,
    dense_on: bool = False,
    description: str | None = None,
) -> pl.LazyFrame:
    """
    Like ``source.pivot(on, on_columns=on_columns, ...)`` but pushdown-friendly.

    Args:
        source (pl.LazyFrame): The source to pivot.
        on (str): The column whose values become new output columns.
        on_columns (Sequence[Any]): Explicit set of values from ``on`` whose output columns should be
            materialized. Required to pin the output schema.
        index (str | Sequence[str]): Column(s) that remain from the input to the output.
        values (str | Sequence[str]): Column(s) of values that move under the new pivoted columns.
        aggregate_function (optional): Currently unsupported; raises ``NotImplementedError`` if given.
        maintain_order (bool, default False): If True, suppress the upstream row-filter on ``on`` so that the
            first-appearance ordering matches a bare pivot.
        separator, column_naming: Forwarded to the underlying ``pivot``.
        is_pure (bool, default True): Whether the underlying source is pure (deterministic). Forwarded to
            ``register_io_source`` before polars 2.1. From polars 2.1 the plan is inlined, and this is not used.
        dense_on (bool, default False): Caller's assertion that every ``index`` value in the source has at least one row for every value in ``on_columns``.
            When the wrapper synthesizes an upstream row filter ``on ∈ S`` (because the downstream selects only some pivoted
            output columns), that filter drops index values that have no row for any value in ``S``. Bare ``pl.LazyFrame.pivot``
            would have kept those index values with nulls in the surviving columns. Two modes:

            * ``dense_on=False`` (default, *smart*): correctness preserved by a second narrow scan
              ``source.select(index).unique()`` joined back to the prefiltered pivot. Always matches bare semantics.
            * ``dense_on=True`` (*fast*): caller asserts density; the recovery scan and join are skipped. Roughly 2× faster but
              silently drops rows on sparse data — only set when the source is known to be dense (e.g. a freshly exploded matrix).

            Has no effect when no upstream ``on`` filter is synthesized (no projection, full projection, or
            ``maintain_order=True``).
        description (str | None, default None): Optional free-form description of this source instance, attached to
            its OpenTelemetry span (``explain_detail``) before polars 2.1. Defaults to ``on``, ``index`` and ``values``. From
            polars 2.1 ``explain()`` shows the whole plan behind the source instead, and this is not used.

    Returns:
        pl.LazyFrame: A LazyFrame whose output is identical to the equivalent ``source.pivot(...)`` call, but which the optimizer can push
            filters and projections into.

    Notes:
        Construction performs ``O(len(on_columns))`` lazy-plan walks (``source.pivot(...).collect_schema()`` once per value) to
        map each ``on``-value to its set of output columns. For pivots with very large ``on_columns`` lists (hundreds+) this can
        dominate construction time; consider chunking large pivots if this becomes a bottleneck.
    """
    if aggregate_function is not None:
        raise NotImplementedError("pushdown_pivot does not yet support aggregate_function; pass None.")
    if not isinstance(on, str):
        raise TypeError(f"pushdown_pivot: `on` must be a single column name, got {on!r}")

    index_cols: list[str] = [index] if isinstance(index, str) else list(index)
    value_cols: list[str] = [values] if isinstance(values, str) else list(values)
    # A Series is kept as is: pivot names columns after its dtype, which Python values can lose (e.g. nanoseconds).
    on_values: pl.Series | list[Any] = on_columns if isinstance(on_columns, pl.Series) else list(on_columns)

    pivot_kwargs = {
        "index": index_cols,
        "values": value_cols,
        "maintain_order": maintain_order,
        "separator": separator,
    }
    # Polars < 1.39 has no ``column_naming`` parameter; drop this once polars>=1.39 is required
    if column_naming != "auto":
        pivot_kwargs["column_naming"] = column_naming

    # Defer all `collect_schema()` walks (the source schema, the full pivot output schema, and the per-`on`-value pivot
    # schemas used for the output→on-value mapping) until Polars actually needs them — typically when it asks for the
    # registered schema at collect time. This avoids forcing schema resolution on the input LazyFrame eagerly when the
    # wrapper is constructed (the convention documented on `register_io_source_with_is_pure` and used by `pushdown_combine`).
    _resolved: dict[str, Any] = {}

    def _resolve() -> dict[str, Any]:
        if _resolved:
            return _resolved
        source_schema = source.collect_schema()
        source_cols = list(source_schema.names())
        for c in [on, *index_cols, *value_cols]:
            if c not in source_schema:
                raise ValueError(f"pushdown_pivot: column {c!r} not in source schema {source_cols!r}")
        declared_schema = source.pivot(on, on_columns=on_values, **pivot_kwargs).collect_schema()
        declared_cols = list(declared_schema.names())
        index_set = set(index_cols)
        # Parallel to on_values rather than keyed by value: distinct values can compare equal in Python (e.g. DST-fold datetimes).
        on_value_output_cols: list[list[str]] = []
        for i in range(len(on_values)):
            sub_schema = source.pivot(on, on_columns=on_values[i : i + 1], **pivot_kwargs).collect_schema()
            on_value_output_cols.append([c for c in sub_schema.names() if c not in index_set])
        output_cols = list(dict.fromkeys(c for cols in on_value_output_cols for c in cols))
        _resolved.update(
            source_schema=source_schema,
            source_cols=source_cols,
            declared_schema=declared_schema,
            declared_cols=declared_cols,
            on_value_output_cols=on_value_output_cols,
            # Stored as a list so the pickled closure does not depend on PYTHONHASHSEED
            output_cols=output_cols,
        )
        return _resolved

    def build(predicate: pl.Expr | None, with_columns: list[str] | None) -> pl.LazyFrame:
        state = _resolve()
        source_cols: list[str] = state["source_cols"]
        declared_schema: pl.Schema = state["declared_schema"]
        declared_cols: list[str] = state["declared_cols"]
        on_value_output_cols: list[list[str]] = state["on_value_output_cols"]
        output_col_set: set[str] = set(state["output_cols"])

        pred_index_safe: pl.Expr | None = None
        pred_root_names: set[str] = set()
        if predicate is not None:
            pred_root_names = set(predicate.meta.root_names())
            pred_index_safe = restrict_expr_to_columns(predicate, set(index_cols))

        wc_set: set[str] | None = set(with_columns) if with_columns is not None else None
        pred_output_refs = pred_root_names & output_col_set
        wc_output_refs: set[str] = (wc_set & output_col_set) if wc_set is not None else output_col_set

        if wc_set is not None:
            needed_output_materialized = wc_output_refs | pred_output_refs
        else:
            needed_output_materialized = output_col_set

        if needed_output_materialized:
            needed = [i for i, cols in enumerate(on_value_output_cols) if set(cols) & needed_output_materialized]
        else:
            needed = []
        needed_on = on_values[needed] if isinstance(on_values, pl.Series) else [on_values[i] for i in needed]

        push_on_filter = wc_set is not None and not maintain_order and bool(needed) and len(needed) < len(on_values)

        source_filter = pred_index_safe
        if push_on_filter:
            # Temporal values stay a Series, as Python objects can lose their precision.
            exact = isinstance(needed_on, pl.Series) and needed_on.dtype.is_temporal()
            non_null_on = needed_on.drop_nulls() if exact else [v for v in needed_on if v is not None]
            on_filter_expr: pl.Expr = pl.col(on).is_null()
            if len(non_null_on):
                source_dtype = state["source_schema"][on]
                keys = non_null_on if exact else _temporal_series(non_null_on)
                compare_dtype = _coarser_unit_dtype(keys.dtype, source_dtype) if keys is not None else None
                try:
                    if compare_dtype is not None:
                        matched = pl.col(on).cast(compare_dtype).is_in(pl.lit(keys.cast(compare_dtype).implode()))
                    elif len(non_null_on) == 1 and not exact:
                        matched = pl.col(on) == non_null_on[0]
                    else:
                        matched = pl.col(on).is_in(_is_in_collection(non_null_on, source_dtype))
                except pl.exceptions.InvalidOperationError:
                    # An ``on_columns`` value does not fit the Decimal ``on`` dtype.
                    matched = pl.lit(True)
                # ``==`` and ``is_in`` never match a null ``on`` value.
                on_filter_expr = matched | on_filter_expr if len(non_null_on) < len(needed_on) else matched
            source_filter = on_filter_expr if source_filter is None else (source_filter & on_filter_expr)

        internal_cols: list[str] = list(index_cols)
        if needed:
            if on not in internal_cols:
                internal_cols.append(on)
            for v in value_cols:
                if v not in internal_cols:
                    internal_cols.append(v)
        for c in source_cols:
            if c in internal_cols:
                continue
            if c in pred_root_names or (wc_set is not None and c in wc_set):
                internal_cols.append(c)

        subset = source
        if source_filter is not None:
            subset = subset.filter(source_filter)
        subset = subset.select(internal_cols)

        pivot_on_columns = needed_on if push_on_filter else on_values
        if needed:
            result_lf = subset.pivot(on, on_columns=pivot_on_columns, **pivot_kwargs)
            if push_on_filter and not dense_on:
                # Recover index values dropped by the synthesized `on ∈ S` filter: bare pivot would have produced one row
                # per distinct(source.index) (with nulls in unmatched cells).
                recovery = source
                if pred_index_safe is not None:
                    recovery = recovery.filter(pred_index_safe)
                full_index = recovery.select(index_cols).unique()
                result_lf = full_index.join(result_lf, on=index_cols, how="left", nulls_equal=True)
        else:
            result_lf = subset.unique(subset=index_cols, maintain_order=True)

        result_cols = result_lf.collect_schema().names()
        missing_declared = [c for c in declared_cols if c not in result_cols]
        if missing_declared:
            null_exprs = [pl.lit(None).cast(declared_schema[c]).alias(c) for c in missing_declared]
            result_lf = result_lf.with_columns(null_exprs)
        return result_lf.select(declared_cols)

    def source_generator(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        result_lf = build(predicate, with_columns)
        if predicate is not None:
            result_lf = result_lf.filter(predicate)
        if with_columns is not None:
            result_lf = result_lf.select(with_columns)
        if n_rows is not None:
            result_lf = result_lf.head(n_rows)

        out = result_lf.collect()
        if batch_size is None:
            yield out
        else:
            yield from out.iter_slices(n_rows=batch_size)

    if POLARS_HAS_LAZYFRAME_RESOLVER:
        return _register_plan(build, lambda: _resolve()["declared_schema"], "pushdown_pivot")
    return register_io_source_with_is_pure(
        source_generator,
        schema=lambda: _resolve()["declared_schema"],
        is_pure=is_pure,
        explain_detail=_explain_detail_or_facts(description, on=on, index=index_cols, values=value_cols),
    )
