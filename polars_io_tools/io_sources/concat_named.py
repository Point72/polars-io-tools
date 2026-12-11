import logging
import re
from collections.abc import Iterator
from datetime import datetime
from typing import Any

import polars as pl

from polars_io_tools.io_sources.restrict_visitor import restrict_expr_to_columns

from .._compat import POLARS_HAS_LAZYFRAME_RESOLVER
from .util import _explain_detail_or_facts, _register_plan, collect_lf_in_io_source, register_io_source_with_is_pure

__all__ = ("concat_named",)

log = logging.getLogger(__name__)


def concat_named(
    lf_dict: dict[Any, pl.LazyFrame],
    identifier_cols: list[str | tuple[str, pl.DataType]],
    *,
    log_explain: bool = False,
    description: str | None = None,
    **kwargs: Any,
) -> pl.LazyFrame:
    """
    Concatenate multiple LazyFrames into a single LazyFrame with added identifier columns.

    This function vertically concatenates LazyFrames (horizontal and other concatenation types are not supported yet)
    from a dictionary mapping identifier tuples to LazyFrames.
    It adds the identifier values as columns to each LazyFrame, allowing downstream filtering
    on these identifier columns. The function optimizes filter operations by only materializing
    LazyFrames whose identifiers match the filter conditions, significantly improving performance
    when working with large collections of LazyFrames where queries typically target specific subsets.

    This addresses a limitation in Polars where filters on constant-valued columns in unions
    do not prune branches. See https://github.com/pola-rs/polars/issues/24782 for context.
    With native ``pl.concat``, filtering on a literal column still executes all branches;
    ``concat_named`` intercepts the predicate and only materializes matching LazyFrames.
    From polars 2.1, ``explain()`` shows the concat of the matching LazyFrames instead of a Python scan.

    Args:
        lf_dict (Dict[Any, pl.LazyFrame]): Dictionary mapping identifier tuples to LazyFrames. Each key should be a tuple whose length
            matches the length of `identifier_cols`. The values in these tuples will be added as columns
            to identify the source LazyFrame for each row.

        identifier_cols (List[Union[str, Tuple[str, pl.DataType]]]): A list specifying the identifier columns to add. Each element can be either:
            - A string: the column name (data type will be inferred)
            - A tuple: (column_name, data_type) to explicitly set the column type
            The order of elements in this list must match the order of values in the dictionary keys.

        log_explain (bool, default False): If True, logs the LazyFrame execution plan for debugging purposes. Not used
            from polars 2.1, where ``explain()`` shows it.

        description: Optional free-form description of this source instance, attached to its OpenTelemetry span
            (``explain_detail``) before polars 2.1. Not used from polars 2.1.

        **kwargs (Any): Additional arguments passed to `pl.concat()` for concatenation.

    Returns:
        pl.LazyFrame: A LazyFrame representing the concatenated data with added identifier columns.

    Notes:
        - Filter operations on the identifier columns are optimized to only load the LazyFrames
          that match the filter conditions.
        - The LazyFrames are concatenated in the same order as they appear in the input dictionary.

        Temporal string identifiers are trimmed. For a Datetime dtype without a time zone,
        input offsets are ignored and wall-clock values are retained. Time-zone-aware
        target dtypes use their declared time zone. Python datetime keys retain native
        Polars cast semantics.

        Explicit datetime string offsets use ISO syntax with numeric offsets or uppercase
        ``Z``. Named-zone suffixes and bracketed zone annotations are not interpreted
        as offsets.

    Examples:
        Basic usage with single identifier column:
            >>> lf1 = pl.LazyFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
            >>> lf2 = pl.LazyFrame({"a": [7, 8, 9], "b": [10, 11, 12]})
            >>> result = concat_named({("foo",): lf1, ("bar",): lf2}, ["source"]).collect()
            >>> print(result)
            shape: (6, 3)
            ┌─────┬─────┬────────┐
            │ a   ┆ b   ┆ source │
            │ --- ┆ --- ┆ ---    │
            │ i64 ┆ i64 ┆ str    │
            ╞═════╪═════╪════════╡
            │ 1   ┆ 4   ┆ foo    │
            │ 2   ┆ 5   ┆ foo    │
            │ 3   ┆ 6   ┆ foo    │
            │ 7   ┆ 10  ┆ bar    │
            │ 8   ┆ 11  ┆ bar    │
            │ 9   ┆ 12  ┆ bar    │
            └─────┴─────┴────────┘

        With filter optimization (only lf1 will be materialized):
            >>> result = concat_named({("foo",): lf1, ("bar",): lf2}, ["source"]).filter(pl.col("source") == "foo").collect()
            >>> print(result)
            shape: (3, 3)
            ┌─────┬─────┬────────┐
            │ a   ┆ b   ┆ source │
            │ --- ┆ --- ┆ ---    │
            │ i64 ┆ i64 ┆ str    │
            ╞═════╪═════╪════════╡
            │ 1   ┆ 4   ┆ foo    │
            │ 2   ┆ 5   ┆ foo    │
            │ 3   ┆ 6   ┆ foo    │
            └─────┴─────┴────────┘

        With multiple identifier columns and explicit types:
            >>> lf1 = pl.LazyFrame({"data": [1, 2]})
            >>> lf2 = pl.LazyFrame({"data": [3, 4]})
            >>> result = concat_named(
            ...     {("east", "2023-01-01"): lf1, ("west", "2023-01-02"): lf2},
            ...     [("region", pl.Utf8), ("date", pl.Date)]
            ... ).collect()
            >>> print(result)
            shape: (4, 3)
            ┌──────┬────────┬────────────┐
            │ data ┆ region ┆ date       │
            │ ---  ┆ ---    ┆ ---        │
            │ i64  ┆ str    ┆ date       │
            ╞══════╪════════╪════════════╡
            │ 1    ┆ east   ┆ 2023-01-01 │
            │ 2    ┆ east   ┆ 2023-01-01 │
            │ 3    ┆ west   ┆ 2023-01-02 │
            │ 4    ┆ west   ┆ 2023-01-02 │
            └──────┴────────┴────────────┘
    """
    if not lf_dict:
        raise ValueError("Cannot concatenate an empty dictionary of LazyFrames.")
    # We concatenate these, and make sure we have a list of unique columns that
    # will extract the correct lazyframe from.
    data_dict = {}
    col_names = [col if isinstance(col, str) else col[0] for col in identifier_cols]
    index_lf = {col: [] for col in col_names}
    lf_id_col = "__lf_id"
    index_lf[lf_id_col] = []

    for keys, lf in lf_dict.items():
        expr_list = []
        if len(identifier_cols) != len(keys):
            raise ValueError(f"Number of unique columns {len(identifier_cols)} does not match number of keys {len(keys)}")
        for col_info, value in zip(identifier_cols, keys):
            if isinstance(col_info, tuple):
                col_name, dtype = col_info
            else:
                col_name = col_info
                dtype = None  # inferred
            expr = pl.lit(value)
            expected_microseconds = None
            if dtype is not None:
                if isinstance(value, str):
                    resolved_dtype = pl.Series(dtype=dtype).dtype
                    if resolved_dtype.base_type() in (pl.Date, pl.Datetime, pl.Time):
                        value = value.strip()
                        expr = pl.lit(value)
                        offset = None
                        if isinstance(resolved_dtype, pl.Datetime) and resolved_dtype.time_zone is None:
                            try:
                                offset = datetime.fromisoformat(value).utcoffset()
                            except ValueError:
                                pass
                        if offset is not None:
                            value = re.sub(r"(?:Z|[+-]\d{2}(?::?\d{2}(?::?\d{2}(?:[.,]\d+)?)?)?)$", "", value).rstrip()
                            expr = pl.lit(value)
                        if isinstance(resolved_dtype, pl.Datetime) and resolved_dtype.time_unit == "ns":
                            microsecond_dtype = pl.Datetime("us", resolved_dtype.time_zone)
                            expected_microseconds = pl.select(expr.str.strptime(microsecond_dtype).dt.epoch("us")).item()
                        expr = expr.str.strptime(resolved_dtype)
                expr = expr.cast(dtype)
            # Evaluated so the pruning index has the identifier column's dtype (e.g. Int32 for a small int literal).
            value = pl.select(expr.alias(col_name)).to_series()
            if expected_microseconds is not None and value.dt.epoch("ns").item() // 1000 != expected_microseconds:
                raise pl.exceptions.InvalidOperationError("Datetime nanosecond identifier is out of range")
            index_lf[col_name].append(value)
            expr = expr.alias(col_name)
            expr_list.append(expr)
        lf = lf.with_columns(expr_list)
        id_ = id(lf)
        index_lf[lf_id_col].append(id_)
        data_dict[id_] = lf

    schema = pl.concat(data_dict.values(), **kwargs).collect_schema()
    # Relaxed so identifiers of differing dtypes (e.g. Int32 and Int64) take their supertype, as in a relaxed data concat.
    index_df = pl.DataFrame(
        {
            name: values if name == lf_id_col else pl.concat([v.to_frame() for v in values], how="vertical_relaxed").to_series()
            for name, values in index_lf.items()
        }
    )

    def build(predicate: pl.Expr | None, columns: list[str] | None) -> pl.LazyFrame:
        restricted_predicate = restrict_expr_to_columns(predicate, col_names) if predicate is not None else None
        if restricted_predicate is None:
            return pl.concat(data_dict.values(), **kwargs)  # type: ignore[return-value]
        lf_ids = set(index_df.filter(restricted_predicate).select(lf_id_col).to_series().to_list())
        lf_to_concat = [lf for lf_id, lf in data_dict.items() if lf_id in lf_ids]
        if not lf_to_concat:
            return pl.LazyFrame(schema=schema)
        if kwargs.get("how", "vertical").startswith(("vertical", "diagonal")):
            lf_to_concat.insert(0, pl.LazyFrame(schema=schema))
        return pl.concat(lf_to_concat, **kwargs)

    def source_gen(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        true_lf = build(predicate, with_columns)
        if predicate is not None:
            true_lf = true_lf.filter(predicate)
        if with_columns is not None:
            true_lf = true_lf.select(with_columns)

        if n_rows is not None:
            true_lf = true_lf.limit(n_rows)
        if log_explain:
            log.debug(f"concat_named: LazyFrame plan:\n{true_lf.explain()!s}")
        try:
            yield from collect_lf_in_io_source(true_lf, batch_size)
        except Exception as e:
            err_msg = f"Failed to collect lazy frame in concat_named.\nPolars plan:\n{true_lf.explain()}"
            err_msg += f"\n\nWhile running the above, received error: {e.__class__.__name__}:{e}"
            raise RuntimeError(err_msg) from e

    if POLARS_HAS_LAZYFRAME_RESOLVER:
        return _register_plan(build, lambda: schema, "concat_named")
    detail = _explain_detail_or_facts(description, identifier_cols=col_names, frames=len(lf_dict))
    return register_io_source_with_is_pure(source_gen, schema=schema, explain_detail=detail)
