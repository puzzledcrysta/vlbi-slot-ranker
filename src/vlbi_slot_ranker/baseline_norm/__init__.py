"""Public exports for shift-invariant VLBI telemetry feature normalization."""

from vlbi_slot_ranker.baseline_norm.contracts import (
    FeatureMomentAccumulator,
    FrameMomentSummary,
    NormalizedSlotFeature,
    WindowCalibrationStats,
)
from vlbi_slot_ranker.baseline_norm.service import (
    BaselineNormalizer,
    extract_raw_telemetry_features,
    merge_frame_moments,
)

__all__ = [
    "BaselineNormalizer",
    "FeatureMomentAccumulator",
    "FrameMomentSummary",
    "NormalizedSlotFeature",
    "WindowCalibrationStats",
    "extract_raw_telemetry_features",
    "merge_frame_moments",
]
