"""Public exports for exact-precision multi-station VLBI gradient and feature reduction."""

from vlbi_slot_ranker.array_merge.contracts import (
    ReducedArrayStats,
    ShardGradientAccumulator,
)
from vlbi_slot_ranker.array_merge.service import (
    ArrayMergeReducer,
    compute_reduction_digest,
)

__all__ = [
    "ArrayMergeReducer",
    "ReducedArrayStats",
    "ShardGradientAccumulator",
    "compute_reduction_digest",
]
