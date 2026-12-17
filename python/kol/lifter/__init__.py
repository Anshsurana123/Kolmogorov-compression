"""Stage 1: Universal structural channel lifters (modular package re-exporting full API)."""

from .binary import (
    _bits_per_byte_for_view,
    _channel_predictability_cost,
    _encode_framed_schema_bytes,
    _find_candidate_prefix_offsets,
    _partition_mixed_struct,
    detect_best_i32_stride,
    detect_framed_binary_layout,
)
from .table import (
    _detect_fixed_width_ws_columns,
    _encode_table_schema_template,
    _finalize_table_lift,
    _infer_col_spec,
    _split_delimited_bytes,
    try_lift_ascii_csv,
    try_lift_general_table,
)
from .types import (
    COL_FIXED_DEC32,
    COL_FIXED_DEC64,
    COL_INT32,
    COL_INT64,
    COL_ISO8601,
    COL_KIND_WIDTH,
    COL_RAW_STR,
    FLAG_BIG_ENDIAN,
    FLAG_FLOAT_SORTABLE,
    PACK_BIT12_LE_PAIR,
    PACK_RECORD_STRUCT,
    LiftedChannel,
    LiftedLayout,
    _DEC_RE,
    _INT_RE,
    _ISO_PATTERNS,
    _MISSING_TOKENS,
    _array_from_channel,
    order_channels_causally,
)
