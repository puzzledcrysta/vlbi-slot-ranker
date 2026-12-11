"""Public exports for VLBI antenna slot ingestion, slicing, and window cutoff."""

from vlbi_slot_ranker.dish_ingest.contracts import (
    AntennaSlotCandidate,
    IngestFrame,
    IngestPolicy,
    IngestReport,
    TaggedSlotRecord,
)
from vlbi_slot_ranker.dish_ingest.service import (
    DishIngestPipeline,
    canonical_slot_key,
    compute_slot_payload_digest,
    make_stowed_pad_slot,
)

__all__ = [
    "AntennaSlotCandidate",
    "DishIngestPipeline",
    "IngestFrame",
    "IngestPolicy",
    "IngestReport",
    "TaggedSlotRecord",
    "canonical_slot_key",
    "compute_slot_payload_digest",
    "make_stowed_pad_slot",
]
