"""KnowledgeReduce v1.6.1 shard schema, lossless JSON/JSONL mappers, and diff engine."""

from __future__ import annotations

from beliefaudit.shards.diff_engine import diff_candidate_against_golden, diff_model_shards
from beliefaudit.shards.kr_schema import (
    KR_SHARD_SCHEMA_VERSION,
    KRClaim,
    KRConflictRecord,
    KRConflictStrategy,
    KREntity,
    KREvidence,
    KRKnowledgeLayer,
    KRLayerData,
    KRLayerTier,
    KRMergeMode,
    KRRelation,
    KRReliabilityRating,
    KRSourceDocument,
    KRSourceType,
    ShardFormatError,
)
from beliefaudit.shards.mapper import (
    beliefs_to_kr_layer,
    export_kr_json,
    export_kr_sharded,
    golden_snapshot_to_kr_layer,
    import_kr_json,
    import_kr_sharded,
    is_belief_flagged,
)

__all__ = [
    "KR_SHARD_SCHEMA_VERSION",
    "KRClaim",
    "KRConflictRecord",
    "KRConflictStrategy",
    "KREntity",
    "KREvidence",
    "KRKnowledgeLayer",
    "KRLayerData",
    "KRLayerTier",
    "KRMergeMode",
    "KRRelation",
    "KRReliabilityRating",
    "KRSourceDocument",
    "KRSourceType",
    "ShardFormatError",
    "beliefs_to_kr_layer",
    "diff_candidate_against_golden",
    "diff_model_shards",
    "export_kr_json",
    "export_kr_sharded",
    "golden_snapshot_to_kr_layer",
    "import_kr_json",
    "import_kr_sharded",
    "is_belief_flagged",
]
