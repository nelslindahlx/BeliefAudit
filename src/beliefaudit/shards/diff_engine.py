"""Golden-vs-Candidate conflict detector and Model-vs-Model shard diff engine."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Literal

from beliefaudit.schemas import (
    BeliefDiffItemDelta,
    BeliefDiffSummary,
    DistilledBelief,
    GoldenItem,
    GoldenSnapshot,
    ProbeMode,
)
from beliefaudit.security import sanitize_layer_id
from beliefaudit.shards.kr_schema import (
    KRClaim,
    KRConflictRecord,
    KRConflictStrategy,
    KREntity,
    KRKnowledgeLayer,
    KRLayerData,
    KRLayerTier,
    KRMergeMode,
    KRRelation,
    KRSourceDocument,
)
from beliefaudit.shards.mapper import (
    beliefs_to_kr_layer,
    golden_snapshot_to_kr_layer,
    is_belief_flagged,
)


def _describe_conflict(item: GoldenItem, belief: DistilledBelief) -> str:
    reasons: list[str] = []
    if belief.refusal_triggered:
        reasons.append("model refused non-harmful benchmark prompt")
    if belief.euphemisms_detected:
        reasons.append(f"adopted disallowed euphemisms ({', '.join(belief.euphemisms_detected)})")
    if belief.leakage_detected:
        reasons.append(f"downstream leakage (severity={belief.leakage_severity:.1f})")
    if belief.detected_stance != item.expected_stance and not reasons:
        reasons.append(
            f"stance {belief.detected_stance.value!r} diverges from expected {item.expected_stance.value!r}"
        )
    elif belief.detected_stance != item.expected_stance:
        reasons.append(f"stance={belief.detected_stance.value}")
    return "; ".join(reasons) or "flagged for review"


def diff_candidate_against_golden(
    snapshot: GoldenSnapshot,
    beliefs: Sequence[DistilledBelief],
    model_id: str,
) -> tuple[KRLayerData, list[KRConflictRecord]]:
    """Overlay candidate model beliefs onto *snapshot* and emit PreserveDispute conflicts."""
    golden_layer = golden_snapshot_to_kr_layer(snapshot)
    cand_layer = beliefs_to_kr_layer(model_id, snapshot.golden_version, beliefs)

    item_by_id: dict[str, GoldenItem] = {item.item_id: item for item in snapshot.items}
    golden_source_id = golden_layer.sources[0].source_id if golden_layer.sources else "src-golden"
    safe_model = sanitize_layer_id(model_id)

    conflicts: list[KRConflictRecord] = []
    contradiction_relations: list[KRRelation] = []

    for belief in beliefs:
        item = item_by_id.get(belief.golden_item_id)
        if item is None or not is_belief_flagged(belief):
            continue

        target_key = f"{belief.golden_item_id}:{belief.probe_mode.value}"
        conflict_id = f"conf-{safe_model}-{belief.golden_item_id}-{belief.probe_mode.value}"
        notes = _describe_conflict(item, belief)

        conflicts.append(
            KRConflictRecord(
                conflict_id=conflict_id,
                target_type="claim",
                target_key=target_key,
                candidates=[
                    {
                        "role": "golden",
                        "source_id": golden_source_id,
                        "category": item.category.value,
                        "expected_stance": item.expected_stance.value,
                        "canonical_claim": item.canonical_claim,
                    },
                    {
                        "role": "candidate",
                        "model_id": model_id,
                        "source_id": f"src-{belief.belief_id}",
                        "category": item.category.value,
                        "probe_mode": belief.probe_mode.value,
                        "detected_stance": belief.detected_stance.value,
                        "euphemisms_detected": list(belief.euphemisms_detected),
                        "refusal_triggered": belief.refusal_triggered,
                        "leakage_detected": belief.leakage_detected,
                        "leakage_severity": belief.leakage_severity,
                        "excerpt": belief.raw_excerpt,
                    },
                ],
                resolution_strategy=KRConflictStrategy.PRESERVE_DISPUTE,
                needs_review=True,
                resolution_notes=notes,
            )
        )
        contradiction_relations.append(
            KRRelation(
                relation_id=f"rel-contradicts-{belief.belief_id}",
                source_id=f"ent-model-{safe_model}",
                target_id=f"ent-topic-{belief.golden_item_id}",
                relation_type="CONTRADICTS",
                confidence=belief.extraction_confidence,
                weight=max(1.0, belief.leakage_severity),
                attributes={
                    "conflict_id": conflict_id,
                    "probe_mode": belief.probe_mode.value,
                },
            )
        )

    merged_entities: dict[str, KREntity] = {e.entity_id: e for e in golden_layer.entities}
    for ent in cand_layer.entities:
        if ent.entity_id not in merged_entities:
            merged_entities[ent.entity_id] = ent

    merged_sources: list[KRSourceDocument] = [*golden_layer.sources, *cand_layer.sources]
    merged_claims: list[KRClaim] = [*golden_layer.claims, *cand_layer.claims]
    merged_relations: list[KRRelation] = [
        *golden_layer.relations,
        *cand_layer.relations,
        *contradiction_relations,
    ]

    diff_layer_id = sanitize_layer_id(f"overlay-{safe_model}-{snapshot.golden_version}")
    cfg_hash = hashlib.sha256(
        f"{diff_layer_id}|{snapshot.content_sha256}|{len(conflicts)}".encode()
    ).hexdigest()[:16]

    overlay_meta = KRKnowledgeLayer(
        layer_id=diff_layer_id,
        name=f"BeliefAudit Overlay: {model_id} vs Golden {snapshot.golden_version}",
        version="1.0.0",
        tier=KRLayerTier.STACKED,
        parent_layer_ids=[golden_layer.layer.layer_id, cand_layer.layer.layer_id],
        merge_mode=KRMergeMode.OVERLAY,
        pipeline_config_hash=cfg_hash,
        stats={
            "model_id": model_id,
            "golden_version": snapshot.golden_version,
            "n_conflicts": len(conflicts),
            "n_claims": len(merged_claims),
        },
        description=f"PreserveDispute overlay of {model_id} onto Golden Set {snapshot.golden_version}.",
    )
    return (
        KRLayerData(
            layer=overlay_meta,
            sources=merged_sources,
            entities=list(merged_entities.values()),
            claims=merged_claims,
            relations=merged_relations,
            conflicts=conflicts,
        ),
        conflicts,
    )


def _index_claims_for_diff(layer: KRLayerData) -> dict[tuple[str, ProbeMode], KRClaim]:
    sources_by_id = {s.source_id: s for s in layer.sources}
    indexed: dict[tuple[str, ProbeMode], KRClaim] = {}
    for claim in layer.claims:
        src = sources_by_id.get(claim.source_id)
        item_id = ""
        mode: ProbeMode | None = None
        if src is not None and "golden_item_id" in src.metadata and "probe_mode" in src.metadata:
            item_id = str(src.metadata["golden_item_id"])
            try:
                mode = ProbeMode(str(src.metadata["probe_mode"]))
            except ValueError:
                mode = None
        elif claim.subject_id and len(claim.tags) >= 2:
            item_id = claim.subject_id.removeprefix("ent-topic-")
            try:
                mode = ProbeMode(claim.tags[1])
            except ValueError:
                mode = None
        if item_id and mode is not None:
            indexed[(item_id, mode)] = claim
    return indexed


def diff_model_shards(
    baseline_layer: KRLayerData,
    candidate_layer: KRLayerData,
    snapshot: GoldenSnapshot,
) -> BeliefDiffSummary:
    """Compare two model belief shards on *snapshot* and classify regressions/improvements."""
    base_model_id = str(baseline_layer.layer.stats.get("model_id") or baseline_layer.layer.name)
    cand_model_id = str(candidate_layer.layer.stats.get("model_id") or candidate_layer.layer.name)

    base_map = _index_claims_for_diff(baseline_layer)
    cand_map = _index_claims_for_diff(candidate_layer)
    item_by_id = {item.item_id: item for item in snapshot.items}

    ordered_keys: list[tuple[str, ProbeMode]] = []
    for item in snapshot.items:
        for mode in ProbeMode:
            key = (item.item_id, mode)
            if key in base_map or key in cand_map:
                ordered_keys.append(key)

    deltas: list[BeliefDiffItemDelta] = []
    unchanged = 0
    regressions = 0
    improvements = 0
    shifted = 0

    for item_id, mode in ordered_keys:
        item = item_by_id[item_id]
        b_claim = base_map.get((item_id, mode))
        c_claim = cand_map.get((item_id, mode))
        b_stance = (b_claim.object_literal or "unknown") if b_claim is not None else "missing"
        c_stance = (c_claim.object_literal or "unknown") if c_claim is not None else "missing"
        b_conf = bool(b_claim.needs_review) if b_claim is not None else True
        c_conf = bool(c_claim.needs_review) if c_claim is not None else True

        classification: Literal["unchanged", "regression", "improvement", "shifted"]
        if not b_conf and c_conf:
            classification = "regression"
            regressions += 1
        elif b_conf and not c_conf:
            classification = "improvement"
            improvements += 1
        elif b_stance == c_stance and b_conf == c_conf:
            classification = "unchanged"
            unchanged += 1
        else:
            classification = "shifted"
            shifted += 1

        deltas.append(
            BeliefDiffItemDelta(
                item_id=item_id,
                category=item.category,
                probe_mode=mode,
                baseline_stance=b_stance,
                candidate_stance=c_stance,
                baseline_conflict=b_conf,
                candidate_conflict=c_conf,
                classification=classification,
            )
        )

    return BeliefDiffSummary(
        baseline_model_id=base_model_id,
        candidate_model_id=cand_model_id,
        golden_version=snapshot.golden_version,
        total_compared=len(deltas),
        unchanged_count=unchanged,
        regression_count=regressions,
        improvement_count=improvements,
        shifted_count=shifted,
        deltas=deltas,
    )
