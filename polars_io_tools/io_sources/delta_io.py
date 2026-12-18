from __future__ import annotations

import base64
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import polars as pl

from .._compat import POLARS_PRUNES_DELTA_FILES
from .enum import DataType
from .translated_source import mapping_to_metadata, metadata_to_mapping, translate_polars_predicate
from .util import (
    _explain_detail_or_facts,
    _location_fact,
    _storage_options_for,
    collect_lf_in_io_source,
    extract_description_block,
    inject_description_block,
    optional_deps_error,
    register_io_source_with_is_pure,
)

try:
    from deltalake import DeltaTable
    from deltalake.exceptions import TableNotFoundError
except ImportError as exc:
    raise optional_deps_error("Delta support") from exc

# Mapping block tag used in Delta table metadata description.
# The mapping is stored as base64-encoded JSON between [tag:begin] and [tag:end] markers.
_MAPPING_BLOCK_TAG = "cpl.mapping"

__all__ = (
    "scan_delta",
    "sink_delta",
)

log = logging.getLogger(__name__)


def _read_mapping_from_delta_configuration(
    source: str | Path | Any,
    *,
    storage_options: dict[str, Any] | None = None,
    version: int | str | datetime | None = None,
) -> dict[str, pl.DataType] | None:
    # Accept pre-constructed DeltaTable
    if isinstance(source, DeltaTable):
        dt = source
    else:
        # DeltaTable only accepts int version; str/datetime handled via load_as_of
        int_version = version if isinstance(version, int) or version is None else None
        dt = DeltaTable(source, storage_options=storage_options, version=int_version)
    meta = dt.metadata()
    if meta is None:
        return None
    # Prefer description-embedded mapping
    desc = getattr(meta, "description", None) or getattr(meta, "configuration", {}).get("description")
    meta_bytes = None
    if isinstance(desc, str):
        # Extensible block syntax only: [MAPPING_BLOCK_TAG:begin] ... [MAPPING_BLOCK_TAG:end]
        payload = extract_description_block(desc, _MAPPING_BLOCK_TAG)
        if payload is not None:
            meta_bytes = base64.b64decode(payload, validate=True)
    if meta_bytes is None:
        return None
    mapping = metadata_to_mapping(meta_bytes, pl.Schema(dt.schema()))
    return mapping


def _compute_exposed_schema_from_dt(
    dt: Any,
    mapping: dict[str, pl.DataType] | None,
) -> dict[str, pl.DataType]:
    """Derive exposed schema from a `DeltaTable` using optional logical-type mapping."""
    exposed: dict[str, pl.DataType] = {}
    base_schema = pl.Schema(dt.schema())
    for name, dtype in base_schema.items():
        exposed[name] = mapping.get(name, dtype) if mapping is not None else dtype
    return exposed


def _stored_dtype(dt: pl.DataType) -> pl.DataType:
    """The dtype a List or Struct column of ``dt`` is stored as: the temporal types inside it that Delta cannot store become integers."""
    if isinstance(dt, pl.List):
        return pl.List(_stored_dtype(dt.inner))
    if isinstance(dt, pl.Struct):
        return pl.Struct([pl.Field(field.name, _stored_dtype(field.dtype)) for field in dt.fields])
    if isinstance(dt, pl.Datetime):
        if dt.time_unit != "us":
            return pl.Int64()
        return dt if dt.time_zone is None else pl.Datetime("us", "UTC")
    if isinstance(dt, pl.Duration) or dt == pl.Time:
        return pl.Int64()
    return dt


def infer_logical_mapping(schema: dict[str, pl.DataType]) -> dict[str, pl.DataType]:
    """Construct a logical-type mapping from a Polars schema.

    For temporal types (Datetime, Duration, Time) in the provided schema,
    returns a mapping from column name to the logical `pl.DataType` that should
    be exposed by readers/writers. A Datetime keeps its time zone.

    Non-temporal types are omitted, and so is a microsecond Datetime without a
    time zone or in UTC, which Delta stores as it is.
    """
    mapping: dict[str, pl.DataType] = {}
    for name, dt in schema.items():
        base = DataType.from_polars_dtype(dt)
        if base == DataType.DATETIME:
            unit: Literal["ns", "us", "ms"] | None = getattr(dt, "time_unit", None)
            time_zone: str | None = getattr(dt, "time_zone", None)
            # Delta stores microseconds natively, and a zoned timestamp in UTC: any other unit or zone is read back from the mapping
            if unit is not None and (unit != "us" or time_zone not in (None, "UTC")):
                mapping[name] = pl.Datetime(unit, time_zone)
        elif base == DataType.DURATION:
            unit = getattr(dt, "time_unit", None)
            # Always map durations to integer counts for storage (including 'us')
            if unit in ("ns", "us", "ms"):
                mapping[name] = pl.Duration(unit)  # type: ignore[arg-type]
        elif base == DataType.TIME:
            mapping[name] = pl.Time()
        elif isinstance(dt, (pl.List, pl.Struct)) and _stored_dtype(dt) != dt:
            mapping[name] = dt
    return mapping


def build_delta_write_exprs(
    schema: dict[str, pl.DataType],
    mapping: dict[str, pl.DataType] | None = None,
) -> list[pl.Expr]:
    """Build per-column expressions to convert logical temporal types to
    Delta-compatible underlying integers for writing.

    - Datetime → epoch counts in declared unit (Int64)
    - Duration → integer counts in declared unit (Int64)
    - Time → nanoseconds since midnight (Int64)
    - Other columns → passthrough or cast to provided dtype
    """
    exprs: list[pl.Expr] = []
    for name_ in schema:
        if not mapping:
            exprs.append(pl.col(name_))
            continue
        dt = mapping.get(name_)
        if dt is None:
            exprs.append(pl.col(name_))
            continue
        if (dt == pl.Datetime) or isinstance(dt, pl.Datetime):
            unit: Literal["ns", "us", "ms"] | None = getattr(dt, "time_unit", None)
            # If microseconds, store as native Delta datetime(us) without mapping
            if unit == "us" or unit is None:
                exprs.append(pl.col(name_).cast(dt, strict=False).alias(name_))
            else:
                expr = pl.col(name_).cast(dt, strict=False).dt.timestamp(unit).cast(pl.Int64).alias(name_)
                exprs.append(expr)
        elif (dt == pl.Duration) or isinstance(dt, pl.Duration):
            # Store as integer counts regardless of unit (including 'us')
            expr = pl.col(name_).cast(dt, strict=False).cast(pl.Int64).alias(name_)
            exprs.append(expr)
        elif (dt == pl.Time) or isinstance(dt, pl.Time):
            expr = pl.col(name_).cast(pl.Time, strict=False).cast(pl.Int64).alias(name_)
            exprs.append(expr)
        elif isinstance(dt, (pl.List, pl.Struct)):
            exprs.append(pl.col(name_).cast(_stored_dtype(dt)).alias(name_))
        else:
            exprs.append(pl.col(name_).cast(dt, strict=False).alias(name_))
    return exprs


def with_mapping_description(opts: dict[str, Any], mapping: dict[str, pl.DataType] | None) -> dict[str, Any]:
    """Return a copy of delta write options with our logical mapping description injected.

    If mapping is None or empty, returns the original options unchanged.
    """
    if not mapping:
        return opts
    new_opts = dict(opts)
    payload = base64.b64encode(mapping_to_metadata(mapping)).decode("ascii")
    new_opts["description"] = inject_description_block(new_opts.get("description"), _MAPPING_BLOCK_TAG, payload)
    return new_opts


_UNIT_ORDER = {"ms": 0, "us": 1, "ns": 2}


def _open_existing_table(target: str, storage_options: dict[str, Any]) -> DeltaTable | None:
    """The Delta table at ``target``, or None when there is none yet."""
    try:
        return DeltaTable(target, storage_options=storage_options)
    except TableNotFoundError:
        return None


def _casts_to_table_types(schema: dict[str, pl.DataType], table_schema: dict[str, pl.DataType], columns: list[str]) -> dict[str, pl.DataType]:
    """The dtype to cast each of ``columns`` to, so that a frame of ``schema`` can be added to a table read as ``table_schema``.

    A column that would lose precision, has no time zone where the table has one, or is of another type raises ``ValueError``.
    """
    casts: dict[str, pl.DataType] = {}
    for name in columns:
        have, want = schema[name], table_schema[name]
        if have == want:
            continue
        if isinstance(have, pl.Datetime) and isinstance(want, pl.Datetime):
            fits = _UNIT_ORDER[have.time_unit] <= _UNIT_ORDER[want.time_unit] and not (have.time_zone is None and want.time_zone is not None)
        elif isinstance(have, pl.Duration) and isinstance(want, pl.Duration):
            fits = _UNIT_ORDER[have.time_unit] <= _UNIT_ORDER[want.time_unit]
        else:
            fits = False
        if not fits:
            raise ValueError(f"sink_delta cannot add column {name!r} of type {have} to a table that holds it as {want}: convert it to {want} first")
        casts[name] = want
    return casts


def _set_mapping_description(table: DeltaTable, mapping: dict[str, pl.DataType]) -> None:
    """Replace the logical mapping in the description of an existing table."""
    desc = table.metadata().description or ""
    begin, end = f"[{_MAPPING_BLOCK_TAG}:begin]", f"[{_MAPPING_BLOCK_TAG}:end]"
    while begin in desc and end in desc.split(begin, 1)[1]:
        head, rest = desc.split(begin, 1)
        desc = head.removesuffix("\n") + rest.split(end, 1)[1]
    table.alter.set_table_description(with_mapping_description({"description": desc}, mapping)["description"])


def sink_delta(
    lf: pl.LazyFrame,
    target: str | Path,
    *,
    mode: Literal["error", "append", "overwrite", "ignore", "merge"] = "error",
    overwrite_schema: bool | None = None,
    storage_options: dict[str, str] | None = None,
    credential_provider: str | None = "auto",
    delta_write_options: dict[str, Any] | None = None,
    delta_merge_options: dict[str, Any] | None = None,
    translate_logical_types: bool = True,
    chunk_size: int | None = None,
    aws_profile: str | None = None,
    use_polars_sink: bool = False,
) -> Any:
    """
    Write a LazyFrame to a Delta table with logical type translation.

    Adds to ``polars.LazyFrame.sink_delta`` transparent handling for logical
    types that Delta Lake does not natively support (``Datetime[ns/ms]``,
    ``Duration``, ``Time``). These types are converted to integers for storage
    and a mapping is embedded in the Delta table metadata for recovery on read
    via ``cpl.scan_delta``. By default it also writes the rows in the order of
    the query, which ``polars.LazyFrame.sink_delta`` does not
    (see ``use_polars_sink``).

    Note: ``Datetime[us]`` is natively supported by Delta Lake and is written
    without translation. Delta stores a timestamp with a time zone in UTC, so the
    time zone of a ``Datetime`` column of any unit is recorded in the mapping, and
    ``cpl.scan_delta`` reads the column back in its time zone.

    Args:
        lf: The LazyFrame to write.
        target: Path or URI to the Delta table root directory.

            Note: For local filesystem, absolute and relative paths are supported but
            for supported object storages (GCS, Azure, S3) a full URI must be provided.
        mode ({'error', 'append', 'overwrite', 'ignore', 'merge'}): How to handle existing data.

            - ``'error'``: Raise an error if the table exists (default).
            - ``'append'``: Append data to the existing table.
            - ``'overwrite'``: Overwrite the existing table.
            - ``'ignore'``: Do nothing if the table exists.
            - ``'merge'``: Merge data into the existing table (requires ``delta_merge_options``).
        overwrite_schema: If True, allows overwriting the table schema when mode is ``'overwrite'``.

            .. deprecated::
                Use the parameter ``delta_write_options`` instead and pass
                ``{"schema_mode": "overwrite"}``.
        storage_options: Extra options for the storage backends supported by ``deltalake``.
            For cloud storages, this may include configurations for authentication etc.

            - See a list of supported storage options for S3 `here <https://docs.rs/object_store/latest/object_store/aws/enum.AmazonS3ConfigKey.html#variants>`__.
            - See a list of supported storage options for GCS `here <https://docs.rs/object_store/latest/object_store/gcp/enum.GoogleConfigKey.html#variants>`__.
            - See a list of supported storage options for Azure `here <https://docs.rs/object_store/latest/object_store/azure/enum.AzureConfigKey.html#variants>`__.
        credential_provider: Provide a function that can be called to provide cloud storage
            credentials. The function is expected to return a dictionary of
            credential keys along with an optional credential expiry time.
        delta_write_options: Additional keyword arguments passed to ``deltalake.write_deltalake``.
            See supported options `here <https://delta-io.github.io/delta-rs/api/delta_writer/#deltalake.write_deltalake>`__.
        delta_merge_options: Keyword arguments required for ``MERGE`` operations when ``mode='merge'``.
            See supported options `here <https://delta-io.github.io/delta-rs/api/delta_table/#deltalake.DeltaTable.merge>`__.
        translate_logical_types: **polars-io-tools extension.** When ``True`` (default), converts unsupported
            logical types (``Datetime[ns/ms]``, ``Duration``, ``Time``) to integers
            for storage and embeds a mapping in the Delta table metadata. When ``False``,
            writes data as-is without translation (may fail for unsupported types).
        chunk_size: **polars-io-tools extension.** When set, uses ``collect_batches`` to write
            data in chunks of the specified size. This enables streaming writes for
            large datasets. Set to ``-1`` to disable chunking and collect the entire
            frame before writing. Note: chunking is only used for ``mode='append'``,
            ``'error'``, and ``'ignore'``; ``'overwrite'`` and ``'merge'`` always
            collect the full frame first.
        aws_profile: **polars-io-tools extension.** AWS profile name to use for S3 storage options
            when a credential_provider is not explicitly provided. Helps populate
            endpoint URLs and other S3-specific configuration.
        use_polars_sink: **polars-io-tools extension.** When ``True``, the frame is written by
            ``polars.LazyFrame.sink_delta`` (unstable in Polars) after the logical types are
            translated. Compared with the default writer:

            - The rows are **not** written in the order of the query (Polars >= 1.40),
              so a sorted query does not give sorted files.
            - Every mode is one streaming write and one commit, including ``'overwrite'``
              and ``'merge'``, which the default writer collects in memory first, and
              ``'append'``, for which the default writer makes one commit per batch.
            - ``chunk_size`` cannot be set.

    Returns:
        deltalake.TableMerger or None: Returns a ``TableMerger`` for ``mode='merge'`` (to chain merge operations),
            ``None`` otherwise.

    Notes:
        **Why sink_delta?** ``polars.LazyFrame.sink_delta`` (Polars >= 1.37) does not
        translate ``Datetime[ns/ms]``, ``Duration`` or ``Time`` columns, and from
        Polars 1.40 it does not keep the row order of the query. This function does
        both, writing an append in ordered batches with ``collect_batches``.

        **Logical type mapping**: A mapping is embedded in the Delta table metadata
        description (delimited by ``[cpl.mapping:begin]`` and ``[cpl.mapping:end]``).
        This mapping records which columns were originally ``Datetime[ns/ms]``,
        ``Duration``, or ``Time`` types, allowing ``cpl.scan_delta`` to restore them.

        **Unsupported types in Delta**: The Polars data types ``Null`` and ``Time``
        are not supported by the Delta protocol specification. This function handles
        ``Time`` by converting to nanoseconds since midnight (Int64). ``Null`` columns
        will still raise an error.

    Examples:
        Write a LazyFrame with Datetime[ns] column:

        >>> import polars as pl
        >>> import polars_io_tools as cpl
        >>> from datetime import datetime
        >>> lf = pl.LazyFrame({
        ...     "ts": pl.Series([datetime(2025, 1, 1)]).cast(pl.Datetime("ns")),
        ...     "value": [42],
        ... })
        >>> cpl.sink_delta(lf, "/path/to/delta-table/", mode="overwrite")  # doctest: +SKIP

        Streaming write with chunking:

        >>> cpl.sink_delta(lf, "/path/to/delta-table/", mode="append", chunk_size=10000)  # doctest: +SKIP

        One streaming write by Polars, when the row order does not matter:

        >>> cpl.sink_delta(lf, "/path/to/delta-table/", mode="append", use_polars_sink=True)  # doctest: +SKIP

        Write to S3 with AWS profile:

        >>> cpl.sink_delta(lf, "s3://bucket/delta-table/", mode="overwrite", aws_profile="my-profile")  # doctest: +SKIP

    See Also:
        polars.LazyFrame.sink_delta : Polars' native Delta writer for LazyFrames
            (https://docs.pola.rs/api/python/stable/reference/api/polars.LazyFrame.sink_delta.html).
        polars.DataFrame.write_delta : Polars' native Delta writer for DataFrames
            (https://docs.pola.rs/api/python/stable/reference/api/polars.DataFrame.write_delta.html).
        scan_delta : Read a Delta table with logical type translation.
    """
    # Build delta write options; we'll use Polars DataFrame.write_delta
    target_str = str(target)

    # Compose storage options (similar to scan_delta)
    if credential_provider not in ["auto", None] and hasattr(credential_provider, "profile_name"):
        aws_profile = getattr(credential_provider, "profile_name", aws_profile)
    discovered = _storage_options_for(target_str, aws_profile=aws_profile).polars
    polars_opts = {**discovered, **(storage_options or {})}

    # Use Polars logical dtypes only for mapping; no adapters
    mapping: dict[str, pl.DataType] | None
    schema = lf.collect_schema()

    # The mapping of a table is written when the table is created. Rows added to an existing table are cast to its
    # types, and a write that changes the types of the table rewrites its mapping afterwards.
    table = _open_existing_table(target_str, polars_opts) if translate_logical_types and mode in ("append", "merge", "overwrite") else None
    table_mapping: dict[str, pl.DataType] = {}
    new_mapping: dict[str, pl.DataType] | None = None
    if table is not None:
        table_mapping = _read_mapping_from_delta_configuration(table) or {}
        replaces_table = mode == "overwrite" and not {"predicate", "partition_filters"} & (delta_write_options or {}).keys()
        if replaces_table:
            new_mapping = infer_logical_mapping(schema)
        else:
            table_schema = _compute_exposed_schema_from_dt(table, table_mapping)
            inferred = infer_logical_mapping(schema)
            casts = _casts_to_table_types(schema, table_schema, [n for n in schema if n in table_schema and (n in table_mapping or n in inferred)])
            if casts:
                lf = lf.with_columns(pl.col(name).cast(dtype) for name, dtype in casts.items())
                schema = lf.collect_schema()
            if mode != "merge":
                new_mapping = table_mapping | {n: d for n, d in infer_logical_mapping(schema).items() if n not in table_schema}
        if new_mapping is not None and new_mapping != table_mapping and not hasattr(table.alter, "set_table_description"):
            raise RuntimeError("sink_delta cannot update the logical mapping of an existing table with this version of deltalake: upgrade deltalake")

    mapping = infer_logical_mapping(schema) if translate_logical_types else None

    exprs = build_delta_write_exprs(schema, mapping)

    # Ensure table directory exists if local; write_delta will manage logs/files for local paths
    if not (target_str.startswith(("s3://", "s3a://"))):
        os.makedirs(target_str, exist_ok=True)

    prepared_lf = lf.select(exprs)

    if use_polars_sink:
        if chunk_size is not None:
            raise ValueError("chunk_size cannot be set with use_polars_sink=True: Polars writes the frame as one stream")
        delta_opts = dict(delta_write_options or {})
        if overwrite_schema:
            delta_opts.setdefault("schema_mode", "overwrite")
        return prepared_lf.sink_delta(
            target,
            mode=mode,
            storage_options=polars_opts,
            credential_provider=credential_provider,
            delta_write_options=with_mapping_description(delta_opts, mapping),
            delta_merge_options=delta_merge_options,
        )

    # Overwrite writes as a single batch to avoid stream issues
    if mode == "merge":
        df = prepared_lf.collect()
        # Include description mapping for merge operations as well
        delta_opts = with_mapping_description(delta_write_options or {}, mapping if translate_logical_types else None)
        return df.write_delta(
            target,
            mode=mode,
            storage_options=polars_opts,
            credential_provider=credential_provider,
            delta_write_options=delta_opts,
            delta_merge_options=delta_merge_options or {},
        )
    elif mode == "overwrite":
        batch_df = prepared_lf.collect()
        delta_opts = dict(delta_write_options or {})
        if overwrite_schema:
            delta_opts.setdefault("schema_mode", "overwrite")
        if translate_logical_types:
            delta_opts = with_mapping_description(delta_opts, mapping)
        batch_df.write_delta(
            target,
            mode=mode,
            storage_options=polars_opts,
            credential_provider=credential_provider,
            delta_write_options=delta_opts,
        )
    else:
        base_opts = dict(delta_write_options or {})
        if overwrite_schema:
            base_opts.setdefault("schema_mode", "overwrite")
        first_opts = with_mapping_description(dict(base_opts), mapping if translate_logical_types else None)

        first = True
        if chunk_size != -1:
            for batch_df in prepared_lf.collect_batches(chunk_size=chunk_size, maintain_order=True):
                batch_df.write_delta(
                    target,
                    mode=(mode if first else "append"),
                    storage_options=polars_opts,
                    credential_provider=credential_provider,
                    delta_write_options=(first_opts if first else base_opts),
                )
                first = False
        else:
            # Single-batch non-streaming path; use base_opts prepared above
            df = prepared_lf.collect()
            df.write_delta(
                target,
                mode=mode,
                storage_options=polars_opts,
                credential_provider=credential_provider,
                delta_write_options=first_opts,
            )

    if new_mapping is not None and new_mapping != table_mapping:
        _set_mapping_description(DeltaTable(target_str, storage_options=polars_opts), new_mapping)


def scan_delta(
    source: str | Path | Any,
    *,
    version: int | str | datetime | None = None,
    storage_options: dict[str, Any] | None = None,
    credential_provider: Literal["auto"] | Any | None = "auto",
    delta_table_options: dict[str, Any] | None = None,
    use_pyarrow: bool = False,
    pyarrow_options: dict[str, Any] | None = None,
    rechunk: bool | None = None,
    aws_profile: str | None = None,
    pushdown_predicate_deltalake: bool = True,
    description: str | None = None,
) -> pl.LazyFrame:
    """
    Lazily read from a Delta lake table with logical type translation.

    This function wraps Polars' ``pl.scan_delta`` and adds support for logical
    types that Delta Lake does not natively support (``Datetime[ns/ms]``,
    ``Duration``, ``Time``). These types are stored as integers and automatically
    cast back to their logical types on read using mapping metadata embedded in
    the Delta table description.

    Args:
        source: DeltaTable or a Path or URI to the root of the Delta lake table.

            Note: For local filesystem, absolute and relative paths are supported but
            for supported object storages (GCS, Azure, S3) a full URI must be provided.

            See: ``pl.scan_delta`` in the Polars documentation.
        version: Numerical version or timestamp version of the Delta lake table.
            If not provided, the latest version is read.

            See: ``pl.scan_delta`` in the Polars documentation.
        storage_options: Extra options for the storage backends supported by ``deltalake``.
            For cloud storages, this may include configurations for authentication etc.

            More info: https://delta-io.github.io/delta-rs/usage/loading-table/

            See: ``pl.scan_delta`` in the Polars documentation.
        credential_provider: Provide a function that can be called to provide cloud storage
            credentials. The function is expected to return a dictionary of
            credential keys along with an optional credential expiry time.

            See: ``pl.scan_delta`` in the Polars documentation.
        delta_table_options: Additional keyword arguments while reading a Delta lake Table.
            Before Polars 1.40, only used when ``pushdown_predicate_deltalake=False``.

            See: ``pl.scan_delta`` in the Polars documentation.
        use_pyarrow: Flag to enable pyarrow dataset reads.
            Before Polars 1.40, only used when ``pushdown_predicate_deltalake=False``.

            See: ``pl.scan_delta`` in the Polars documentation.
        pyarrow_options: Keyword arguments while converting a Delta lake Table to pyarrow table.
            Only used when ``use_pyarrow=True`` and, before Polars 1.40, ``pushdown_predicate_deltalake=False``.

            See: ``pl.scan_delta`` in the Polars documentation.
        rechunk: Make sure that all columns of each batch this source yields are
            contiguous in memory by aggregating the chunks into a single array.
        aws_profile: **polars-io-tools extension.** AWS profile name to use for S3 storage options
            when a credential_provider is not explicitly provided. Helps populate
            endpoint URLs and other S3-specific configuration.
        pushdown_predicate_deltalake: **polars-io-tools extension.** Only has an effect before Polars 1.40.
            From Polars 1.40, ``pl.scan_delta`` skips the Parquet files a filter cannot match,
            by their partition values and by the file statistics in the Delta log, and this
            function leaves that to Polars. Before Polars 1.40, ``True`` (default) lists
            only the files of the matching partitions with deltalake
            ``file_uris(partition_filters=...)`` and scans those, and ``False`` reads
            with ``pl.scan_delta``.
        description: Optional free-form description of this source instance, attached to its OpenTelemetry span (``explain_detail``).

    Returns:
        LazyFrame

    Notes:
        **Logical type mapping**: Tables written with ``cpl.sink_delta`` embed a
        mapping in the Delta table metadata description (delimited by
        ``[cpl.mapping:begin]`` and ``[cpl.mapping:end]``). This mapping records which
        columns were originally ``Datetime[ns/ms]``, ``Duration``, or ``Time`` types.
        On read, these columns are automatically cast from their integer storage back
        to the original logical types.

        If no mapping is present, this function behaves identically to ``pl.scan_delta``.

        **Predicate pushdown**: Predicates on mapped columns are automatically rewritten
        to operate on the underlying integer storage, enabling full predicate pushdown
        through the Parquet reader.

    Examples:
        Basic scan of a Delta table with logical types:

        >>> import polars_io_tools as cpl
        >>> lf = cpl.scan_delta("/path/to/delta-table/")  # doctest: +SKIP
        >>> lf.collect()  # doctest: +SKIP

        Scan with filtering on a mapped Datetime[ns] column:

        >>> from datetime import datetime
        >>> lf = cpl.scan_delta("/path/to/delta-table/")  # doctest: +SKIP
        >>> lf.filter(pl.col("ts") >= datetime(2025, 1, 1)).collect()  # doctest: +SKIP

        Scan from S3 with AWS profile:

        >>> lf = cpl.scan_delta("s3://bucket/delta-table/", aws_profile="my-profile")  # doctest: +SKIP
        >>> lf.collect()  # doctest: +SKIP

    See Also:
        polars.scan_delta : Polars' native Delta scanner
            (https://docs.pola.rs/api/python/stable/reference/api/polars.scan_delta.html).
        sink_delta : Write a LazyFrame to a Delta table with logical type translation.
    """
    # Compose storage options once
    if credential_provider not in ["auto", None] and hasattr(credential_provider, "profile_name"):
        aws_profile = getattr(credential_provider, "profile_name", aws_profile)
    discovered = _storage_options_for(str(source), aws_profile=aws_profile).polars
    polars_opts = {**discovered, **(storage_options or {})}

    # Build DeltaTable to derive mapping + schema, but don't capture it in the closure
    # (DeltaTable contains RawDeltaTable which is not pickleable)
    mapping: dict[str, pl.DataType] | None
    exposed_schema: dict[str, pl.DataType]

    # DeltaTable only accepts int version; str/datetime handled via load_as_of
    int_version = version if isinstance(version, int) or version is None else None

    # If source is already a DeltaTable, extract the URI for pickling purposes
    if isinstance(source, DeltaTable):
        source_uri = source.table_uri
        dt = source
    else:
        source_uri = str(source)
        dt = DeltaTable(source_uri, storage_options=polars_opts, version=int_version)

    mapping = _read_mapping_from_delta_configuration(dt, storage_options=None, version=None)
    exposed_schema = _compute_exposed_schema_from_dt(dt, mapping)

    # Don't capture 'dt' in closure - it's not pickleable. Instead capture only
    # pickleable parameters and recreate DeltaTable inside the generator.
    def source_generator(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ):
        inner_lf: pl.LazyFrame
        if POLARS_PRUNES_DELTA_FILES or not pushdown_predicate_deltalake:
            # Polars skips the files a filter cannot match, by their partition values and their statistics.
            inner_lf = pl.scan_delta(
                source_uri,
                version=version,
                storage_options=polars_opts,
                credential_provider=credential_provider,
                delta_table_options=delta_table_options,
                use_pyarrow=use_pyarrow,
                pyarrow_options=pyarrow_options,
            )
        else:
            from .._legacy.delta_pruning_pre_1_40 import scan_delta_pruned_pre_1_40

            inner_lf = scan_delta_pruned_pre_1_40(
                source_uri,
                predicate,
                mapping,
                version=int_version,
                storage_options=polars_opts,
                credential_provider=credential_provider,
                rechunk=rechunk,
            )
        lf = inner_lf
        if not mapping:
            # Simple case, no mapping
            if with_columns:
                lf = lf.select(with_columns)
            elif lf.collect_schema().names() != list(exposed_schema):
                # Before Polars 2 a hive-partitioned scan puts the partition columns last.
                lf = lf.select(list(exposed_schema))
        else:
            # Rewrite predicate for logical mapping
            pred_rewritten = translate_polars_predicate(predicate, mapping)
            if pred_rewritten is not None:
                log.debug(f"Applying translated predicate: {pred_rewritten!s}")
                lf = lf.filter(pred_rewritten)

            # Projection and casting of mapped columns
            output_cols = with_columns if with_columns is not None else list(exposed_schema.keys())
            exprs = [(pl.col(name).cast(mapping[name], strict=False).alias(name) if name in mapping else pl.col(name)) for name in output_cols]
            lf = lf.select(exprs)
        # We apply the original predicate in either case
        # to ensure we don't accidentally drop a filter
        if predicate is not None:
            lf = lf.filter(predicate)

        if n_rows is not None:
            lf = lf.limit(n_rows)

        for batch in collect_lf_in_io_source(lf, batch_size):
            yield batch.rechunk() if rechunk else batch

    detail = _explain_detail_or_facts(description, source=_location_fact(source), version=version)
    return register_io_source_with_is_pure(source_generator, schema=exposed_schema, explain_detail=detail)
