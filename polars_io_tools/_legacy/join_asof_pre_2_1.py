"""``filtered_join_asof`` for Polars before 2.1.

Used only when ``POLARS_PUSHES_ASOF_FILTERS`` in ``polars_io_tools._compat`` is False. From Polars 2.1, Polars pushes these
filters itself and ``filtered_join_asof`` returns a plain ``join_asof``.

Once the minimum supported Polars is 2.1, delete this module, the flag, and the call to this module in
``polars_io_tools.io_sources.join.filtered_join_asof``.
"""

import datetime
import logging
from collections.abc import Iterator
from typing import Any, Literal

import polars as pl

from ..io_sources.base import get_parsed_expr
from ..io_sources.join import _key_facts
from ..io_sources.range_visitor import (
    _convert_interval_to_polars_expr,
    _extend_dates_to_full_datetimes,
    _extend_to_full_dates,
    _lookahead_interval,
    _lookback_interval,
    _promote_dates_to_datetimes,
    convert_expr_to_datetime_range,
)
from ..io_sources.util import _explain_detail_or_facts, collect_lf_in_io_source, register_io_source_with_is_pure

__all__ = ("filtered_join_asof_pre_2_1",)

# The logger of the module this code moved out of, so that its messages keep their logger name.
log = logging.getLogger("polars_io_tools.io_sources.join")


def filtered_join_asof_pre_2_1(
    lf1: pl.LazyFrame,
    lf2: pl.LazyFrame,
    *,
    left_on: list[str],
    right_on: list[str],
    by_left: list[str] | None,
    by_right: list[str] | None,
    strategy: Literal["backward", "forward", "nearest"],
    tolerance: str | float | datetime.timedelta | None,
    log_explain: bool,
    description: str | None,
    kwargs: dict[str, Any],
) -> pl.LazyFrame:
    """The asof join of ``lf1`` and ``lf2`` as an IO source that widens the filter on the left ``on`` column by
    ``tolerance`` and pushes it to ``lf2``.

    ``filtered_join_asof`` documents the arguments, which arrive here normalized: the join columns are lists, and
    ``kwargs`` holds the keyword arguments of ``LazyFrame.join_asof``.
    """
    l1_schema = lf1.collect_schema()
    l2_schema = lf2.collect_schema()

    # To get the schema, we match polars behavior by performing the join
    # on empty lazyframes with the same schemas and collecting the resulting schema
    schema = (
        pl.LazyFrame({}, schema=l1_schema)
        .join_asof(
            pl.LazyFrame({}, schema=l2_schema),
            **kwargs,  # type: ignore[arg-type]
        )
        .collect_schema()
    )

    def source_generator(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        # Each collection gets its own filtered plans. Keeping them local prevents a
        # previous query's predicate from narrowing later collections of this source.
        left_lf = lf1
        right_lf = lf2
        parsed_predicate = get_parsed_expr(predicate) if predicate is not None else None
        with_columns_set = set(with_columns) if with_columns is not None else None

        if parsed_predicate is not None:
            # Polars pushes the filters on the left frame's columns and on the by columns to both frames itself.
            # Only the filter on the right frame's on column, widened by the tolerance, is added here.
            right_extended_filters = []
            empty_interval = False

            # If we are given a tolerance
            if tolerance is not None and isinstance(tolerance, datetime.timedelta):
                if strategy == "nearest":
                    # We can restrict nearest to cover both lookback and lookahead intervals.
                    target_funcs = [_lookback_interval, _lookahead_interval]
                elif strategy == "backward":
                    target_funcs = [_lookback_interval]
                elif strategy == "forward":
                    target_funcs = [_lookahead_interval]
                else:
                    raise ValueError(f"Unknown strategy: {strategy}. Must be one of 'backward', 'forward', or 'nearest'.")
                for left_col, right_col in zip(left_on, right_on):
                    index_col_typ = l2_schema[right_col]
                    if getattr(index_col_typ, "time_zone", None) is not None:
                        # Interval bounds are naive, so they cannot be compared with a timezone-aware column.
                        continue
                    try:
                        index_col_interval = convert_expr_to_datetime_range(parsed_predicate, left_col, get_enclosure=False, preserve_dates=True)
                    except TypeError:
                        # Predicate mixes ``date`` and ``datetime`` literals against the same column; ``preserve_dates``
                        # can produce uncomparable bounds. Fall back to coercing to datetime — pushdown may be slightly
                        # looser but the original predicate is still reapplied by the caller for correctness.
                        index_col_interval = convert_expr_to_datetime_range(parsed_predicate, left_col, get_enclosure=False)
                    if index_col_typ == pl.Date:
                        # Date right column: promote preserved date bounds to midnight datetimes so sub-day tolerances
                        # still cross day boundaries; floored back below.
                        index_col_interval = _promote_dates_to_datetimes(index_col_interval)
                    elif isinstance(index_col_typ, pl.Datetime):
                        # Datetime right column with date-typed filter literals: widen date bounds to full-day datetime
                        # ranges before applying tolerance. ``date - timedelta(hours=18)`` truncates to whole days in
                        # Python, so sub-day shifts would otherwise be silently dropped, and the upper bound would
                        # collapse to midnight and drop intraday rows on the bound day.
                        index_col_interval = _extend_dates_to_full_datetimes(index_col_interval)
                    # We apply the range expansion transformations
                    for target_func in target_funcs:
                        index_col_interval = target_func(index_col_interval, tolerance)
                    if index_col_typ == pl.Date:
                        # We have to restrict only on dates.
                        index_col_interval = _extend_to_full_dates(index_col_interval)
                    new_filter = _convert_interval_to_polars_expr(index_col_interval, right_col)
                    if new_filter is False:
                        empty_interval = True
                    elif new_filter is not None:
                        right_extended_filters.append(new_filter)

            if right_extended_filters:
                # Apply temporal filters first so they get pushed down unobstructed.
                right_lf = right_lf.filter(
                    pl.all_horizontal(*right_extended_filters) if len(right_extended_filters) > 1 else right_extended_filters[0]
                )

            if empty_interval:
                # Empty interval — no right-side rows can match.
                # Applied after filters so the temporal bounds still act as a
                # safety net if head(0) doesn't get pushed down to the source.
                right_lf = right_lf.head(0)

        lf_joined = left_lf.join_asof(
            right_lf,
            **kwargs,  # type: ignore[arg-type]
        )

        if predicate is not None:
            lf_joined = lf_joined.filter(predicate)

        # A source must return only the columns Polars asks for: the in-memory engine does not drop the others itself.
        if with_columns_set is not None:
            lf_joined = lf_joined.select([col for col in schema if col in with_columns_set])

        if n_rows is not None:
            lf_joined = lf_joined.head(n_rows)

        if log_explain:
            log.debug(f"filtered_join_asof: LazyFrame plan:\n{lf_joined.explain()!s}")
        try:
            yield from collect_lf_in_io_source(lf_joined, batch_size)
        except Exception as e:
            err_msg = f"Failed during collection for filtered join_asof. Plan: \n{lf_joined.explain()!s}"
            err_msg += f"\n\nError: {e.__class__.__name__}:{e}"
            raise RuntimeError(err_msg) from e

    detail = _explain_detail_or_facts(
        description,
        **_key_facts("on", left_on, right_on, "left_on", "right_on"),
        **_key_facts("by", by_left, by_right, "by_left", "by_right"),
        strategy=strategy,
        tolerance=tolerance,
    )
    # explain_name is given because the default is the name of the enclosing function, which this code moved out of.
    return register_io_source_with_is_pure(source_generator, schema=schema, explain_name="filtered_join_asof", explain_detail=detail)
