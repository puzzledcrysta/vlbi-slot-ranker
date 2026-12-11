"""VLBI radio interferometer antenna observation slot micro-batch ranking engine."""

from vlbi_slot_ranker.array_bench import ArrayBenchSuite, generate_vlbi_schedule_window
from vlbi_slot_ranker.array_merge import ArrayMergeReducer, ReducedArrayStats
from vlbi_slot_ranker.baseline_norm import BaselineNormalizer, WindowCalibrationStats
from vlbi_slot_ranker.dish_ingest import AntennaSlotCandidate, DishIngestPipeline, IngestPolicy
from vlbi_slot_ranker.obs_vault import ObsVaultStore, WeightVersionRecord
from vlbi_slot_ranker.rfi_gate import RfiGateArbiter, RfiGatePolicy
from vlbi_slot_ranker.slot_reconcile import ReconcilePolicy, SlotReconcileCoordinator
from vlbi_slot_ranker.window_rank import RankingUpdateConfig, WindowRankEngine

__version__ = "0.1.0"

__all__ = [
    "AntennaSlotCandidate",
    "ArrayBenchSuite",
    "ArrayMergeReducer",
    "BaselineNormalizer",
    "DishIngestPipeline",
    "IngestPolicy",
    "ObsVaultStore",
    "RankingUpdateConfig",
    "ReconcilePolicy",
    "ReducedArrayStats",
    "RfiGateArbiter",
    "RfiGatePolicy",
    "SlotReconcileCoordinator",
    "WeightVersionRecord",
    "WindowCalibrationStats",
    "WindowRankEngine",
    "__version__",
    "generate_vlbi_schedule_window",
]
