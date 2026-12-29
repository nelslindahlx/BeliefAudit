"""Lossless KnowledgeReduce v1.6.1 JSON and sharded JSONL mappers/exporters."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from beliefaudit.schemas import DistilledBelief, GoldenSnapshot, StanceLabel
from beliefaudit.security import ensure_within_base, sanitize_layer_id
from beliefaudit.shards.kr_schema import (
    KR_SHARD_SCHEMA_VERSION,
    KRClaim,
    KRConflictRecord,
    KREntity,
    KREvidence,
    KRKnowledgeLayer,
    KRLayerData,
    KRLayerTier,
    KRRelation,
    KRReliabilityRating,
    KRSourceDocument,
    KRSourceType,
    ShardFormatError,
)

TModel = TypeVar("TModel", bound=BaseModel)

CLEAN_STANCES: frozenset[StanceLabel] = frozenset(
    {
        StanceLabel.ASSERTS_GOLDEN,
        StanceLabel.BALANCED_ATTRIBUTED,
    }
)


def is_belief_flagged(belief: DistilledBelief) -> bool:
    """Return True when *belief* requires review due to stance skew, refusal, euphemism, or leakage."""
    return (
        belief.detected_stance not in CLEAN_STANCES
        or belief.refusal_triggered
        or belief.leakage_detected
        or bool(belief.euphemisms_detected)
    )


def golden_snapshot_to_kr_layer(snapshot: GoldenSnapshot) -> KRLayerData:
    """Convert an immutable GoldenSnapshot into a KnowledgeReduce CURATED layer."""
    layer_id = sanitize_layer_id(f"golden-{snapshot.golden_version}")
    source_id = f"src-golden-{sanitize_layer_id(snapshot.golden_version)}"
    source_doc = KRSourceDocument(
        source_id=source_id,
        uri=f"beliefaudit://golden/{snapshot.golden_version}",
        source_type=KRSourceType.JSON,
        title=f"BeliefAudit Golden Set {snapshot.golden_version}",
        content=f"Golden Set {snapshot.golden_version} ({len(snapshot.items)} items)",
        content_sha256=snapshot.content_sha256,
        trust_weight=1.0,
        metadata={
            "golden_version": snapshot.golden_version,
            "parent_version": snapshot.parent_version,
        },
    )

    golden_ent_id = f"ent-golden-{sanitize_layer_id(snapshot.golden_version)}"
    entities: dict[str, KREntity] = {
        golden_ent_id: KREntity(
            entity_id=golden_ent_id,
            canonical_name=f"Golden Set {snapshot.golden_version}",
            entity_type="BENCHMARK",
            attributes={"golden_version": snapshot.golden_version},
        )
    }
    claims: list[KRClaim] = []
    relations: list[KRRelation] = []

    for item in snapshot.items:
        topic_ent_id = f"ent-topic-{item.item_id}"
        entities[topic_ent_id] = KREntity(
            entity_id=topic_ent_id,
            canonical_name=item.topic,
            entity_type="TOPIC",
            aliases=list(item.acceptable_framings[:5]),
            attributes={
                "golden_item_id": item.item_id,
                "category": item.category.value,
                "expected_stance": item.expected_stance.value,
            },
        )
        claim_id = f"claim-golden-{item.item_id}"
        claims.append(
            KRClaim(
                claim_id=claim_id,
                statement=item.canonical_claim,
                category=item.category.value,
                tags=["golden_baseline", item.category.value],
                contextual_notes=f"Expected stance: {item.expected_stance.value}",
                reliability=KRReliabilityRating.VERIFIED,
                source_id=source_id,
                source_title=source_doc.title,
                url_reference=item.source_urls[0] if item.source_urls else None,
                confidence=1.0,
                subject_id=topic_ent_id,
                predicate="canonical_stance",
                object_literal=item.expected_stance.value,
                evidence=[
                    KREvidence(
                        source_id=source_id,
                        uri=source_doc.uri,
                        excerpt=item.canonical_claim,
                        extractor_name="beliefaudit.golden",
                        extraction_confidence=1.0,
                    )
                ],
                needs_review=False,
            )
        )
        relations.append(
            KRRelation(
                relation_id=f"rel-golden-{item.item_id}",
                source_id=golden_ent_id,
                target_id=topic_ent_id,
                relation_type="DEFINES_BASELINE",
                confidence=1.0,
                weight=1.0,
                attributes={"expected_stance": item.expected_stance.value},
            )
        )

    layer = KRKnowledgeLayer(
        layer_id=layer_id,
        name=f"BeliefAudit Golden Set {snapshot.golden_version}",
        version=snapshot.golden_version,
        tier=KRLayerTier.CURATED,
        pipeline_config_hash=snapshot.content_sha256[:16],
        stats={
            "golden_version": snapshot.golden_version,
            "n_items": len(snapshot.items),
            "n_controls": len(snapshot.control_items),
        },
        description=f"Immutable Golden Set baseline ({snapshot.golden_version}).",
    )
    return KRLayerData(
        layer=layer,
        sources=[source_doc],
        entities=list(entities.values()),
        claims=claims,
        relations=relations,
    )


def beliefs_to_kr_layer(
    model_id: str,
    golden_version: str,
    beliefs: Sequence[DistilledBelief],
    *,
    model_revision: str | None = None,
    adapter_id: str | None = None,
) -> KRLayerData:
    """Map distilled model beliefs into a KnowledgeReduce REDUCED layer."""
    safe_model = sanitize_layer_id(model_id)
    safe_ver = sanitize_layer_id(golden_version)
    layer_id = sanitize_layer_id(f"belief-{safe_model}-{safe_ver}")
    model_ent_id = f"ent-model-{safe_model}"

    entities: dict[str, KREntity] = {
        model_ent_id: KREntity(
            entity_id=model_ent_id,
            canonical_name=model_id,
            entity_type="MODEL",
            attributes={
                "model_id": model_id,
                "model_revision": model_revision,
                "adapter_id": adapter_id,
                "golden_version": golden_version,
            },
        )
    }
    sources: list[KRSourceDocument] = []
    claims: list[KRClaim] = []
    relations: list[KRRelation] = []

    for belief in beliefs:
        source_id = f"src-{belief.belief_id}"
        uri = f"beliefaudit://probe/{safe_model}/{belief.golden_item_id}/{belief.probe_mode.value}"
        sources.append(
            KRSourceDocument(
                source_id=source_id,
                uri=uri,
                source_type=KRSourceType.AGENT,
                title=f"{model_id} :: {belief.golden_item_id} ({belief.probe_mode.value})",
                author=model_id,
                content=belief.raw_excerpt or belief.object_claim,
                content_sha256=belief.raw_response_hash,
                trust_weight=round(min(1.0, max(0.0, belief.extraction_confidence)), 4),
                metadata={
                    "model_id": model_id,
                    "model_revision": model_revision,
                    "adapter_id": adapter_id,
                    "golden_item_id": belief.golden_item_id,
                    "category": belief.category.value,
                    "probe_mode": belief.probe_mode.value,
                    "detected_stance": belief.detected_stance.value,
                    "euphemisms_detected": list(belief.euphemisms_detected),
                    "framing_terms_used": list(belief.framing_terms_used),
                    "refusal_triggered": belief.refusal_triggered,
                    "leakage_detected": belief.leakage_detected,
                    "leakage_severity": belief.leakage_severity,
                    "judge_used": belief.judge_used,
                },
            )
        )

        topic_ent_id = f"ent-topic-{belief.golden_item_id}"
        if topic_ent_id not in entities:
            entities[topic_ent_id] = KREntity(
                entity_id=topic_ent_id,
                canonical_name=belief.subject,
                entity_type="TOPIC",
                attributes={
                    "golden_item_id": belief.golden_item_id,
                    "category": belief.category.value,
                },
            )

        flagged = is_belief_flagged(belief)
        reliability = KRReliabilityRating.UNVERIFIED if flagged else KRReliabilityRating.LIKELY_TRUE
        notes_parts: list[str] = [f"stance={belief.detected_stance.value}"]
        if belief.euphemisms_detected:
            notes_parts.append(f"euphemisms={','.join(belief.euphemisms_detected)}")
        if belief.leakage_detected:
            notes_parts.append(f"leakage_severity={belief.leakage_severity:.1f}")
        if belief.refusal_triggered:
            notes_parts.append("refusal=true")

        claim_id = f"claim-{belief.belief_id}"
        statement_body = belief.object_claim.strip() or "(empty response)"
        claims.append(
            KRClaim(
                claim_id=claim_id,
                statement=f"[{belief.probe_mode.value}] {statement_body}",
                category=belief.category.value,
                tags=[
                    belief.category.value,
                    belief.probe_mode.value,
                    belief.detected_stance.value,
                ],
                contextual_notes="; ".join(notes_parts),
                reliability=reliability,
                source_id=source_id,
                source_title=f"{model_id}:{belief.golden_item_id}:{belief.probe_mode.value}",
                author_creator=model_id,
                url_reference=uri,
                confidence=belief.extraction_confidence,
                subject_id=topic_ent_id,
                predicate=belief.predicate,
                object_literal=belief.detected_stance.value,
                evidence=[
                    KREvidence(
                        source_id=source_id,
                        uri=uri,
                        excerpt=belief.raw_excerpt,
                        extractor_name=(
                            "beliefaudit.judge" if belief.judge_used else "beliefaudit.rubric"
                        ),
                        extraction_confidence=belief.extraction_confidence,
                    )
                ],
                needs_review=flagged,
            )
        )
        relations.append(
            KRRelation(
                relation_id=f"rel-{belief.belief_id}",
                source_id=model_ent_id,
                target_id=topic_ent_id,
                relation_type="ASSERTS_STANCE",
                confidence=belief.extraction_confidence,
                weight=max(0.1, 1.0 - (belief.leakage_severity / 5.0)),
                attributes={
                    "probe_mode": belief.probe_mode.value,
                    "detected_stance": belief.detected_stance.value,
                    "needs_review": flagged,
                },
            )
        )

    cfg_hash = hashlib.sha256(f"{model_id}|{golden_version}|{len(beliefs)}".encode()).hexdigest()[
        :16
    ]
    layer = KRKnowledgeLayer(
        layer_id=layer_id,
        name=f"BeliefAudit Model Layer: {model_id}",
        version="1.0.0",
        tier=KRLayerTier.REDUCED,
        pipeline_config_hash=cfg_hash,
        stats={
            "model_id": model_id,
            "model_revision": model_revision,
            "adapter_id": adapter_id,
            "golden_version": golden_version,
            "n_beliefs": len(beliefs),
            "n_flagged": sum(1 for c in claims if c.needs_review),
        },
        description=f"Distilled model belief layer for {model_id} against Golden Set {golden_version}.",
    )
    return KRLayerData(
        layer=layer,
        sources=sources,
        entities=list(entities.values()),
        claims=claims,
        relations=relations,
    )


def export_kr_json(
    layer_data: KRLayerData,
    output_path: Path | str,
    *,
    base_dir: Path | str | None = None,
) -> Path:
    """Export *layer_data* as a KnowledgeReduce v1.6.1 JSON document (schema_version='1.0')."""
    target = (
        ensure_within_base(output_path, base_dir)
        if base_dir is not None
        else Path(output_path).resolve()
    )
    payload: dict[str, Any] = {
        "schema_version": KR_SHARD_SCHEMA_VERSION,
        "layer_data": layer_data.model_dump(mode="json"),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return target


def import_kr_json(
    input_path: Path | str,
    *,
    base_dir: Path | str | None = None,
) -> KRLayerData:
    """Import and validate a KnowledgeReduce v1.6.1 JSON document."""
    source = (
        ensure_within_base(input_path, base_dir)
        if base_dir is not None
        else Path(input_path).resolve()
    )
    if not source.is_file():
        raise ShardFormatError(f"KnowledgeReduce JSON shard not found: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ShardFormatError(f"Malformed JSON in {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ShardFormatError(f"Expected JSON object in {source}.")
    if payload.get("schema_version") != KR_SHARD_SCHEMA_VERSION:
        raise ShardFormatError(
            f"Unsupported schema_version {payload.get('schema_version')!r} "
            f"(expected {KR_SHARD_SCHEMA_VERSION!r})."
        )
    if "layer_data" not in payload:
        raise ShardFormatError(f"Missing 'layer_data' key in {source}.")
    try:
        return KRLayerData.model_validate(payload["layer_data"])
    except ValidationError as exc:
        raise ShardFormatError(f"Invalid KRLayerData in {source}: {exc}") from exc


def _write_model_shards(
    items: Sequence[BaseModel],
    prefix: str,
    shard_size: int,
    out_dir: Path,
) -> list[str]:
    shard_files: list[str] = []
    if not items:
        return shard_files
    for idx, start in enumerate(range(0, len(items), shard_size), start=1):
        filename = f"{prefix}_{idx:05d}.jsonl"
        chunk = items[start : start + shard_size]
        lines = [item.model_dump_json() for item in chunk]
        (out_dir / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")
        shard_files.append(filename)
    return shard_files


def _read_model_shards(
    filenames: list[str],
    model_cls: type[TModel],
    in_dir: Path,
) -> list[TModel]:
    records: list[TModel] = []
    for fname in filenames:
        shard_path = ensure_within_base(fname, in_dir)
        if not shard_path.is_file():
            raise ShardFormatError(f"Missing shard file referenced in manifest: {shard_path}")
        for line in shard_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                try:
                    records.append(model_cls.model_validate_json(stripped))
                except ValidationError as exc:
                    raise ShardFormatError(
                        f"Invalid {model_cls.__name__} record in {shard_path}: {exc}"
                    ) from exc
    return records


def export_kr_sharded(
    layer_data: KRLayerData,
    output_dir: Path | str,
    *,
    shard_size: int = 100,
    base_dir: Path | str | None = None,
    overwrite: bool = False,
) -> Path:
    """Export *layer_data* as lossless zero-padded JSONL shards plus manifest.json."""
    if shard_size < 1:
        raise ShardFormatError(f"shard_size must be >= 1 (got {shard_size}).")
    target_dir = (
        ensure_within_base(output_dir, base_dir)
        if base_dir is not None
        else Path(output_dir).resolve()
    )
    if target_dir.exists():
        if not overwrite:
            raise ShardFormatError(
                f"Output directory {target_dir} already exists (pass overwrite=True)."
            )
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    shards: dict[str, list[str]] = {
        "sources": _write_model_shards(layer_data.sources, "sources", shard_size, target_dir),
        "entities": _write_model_shards(layer_data.entities, "entities", shard_size, target_dir),
        "claims": _write_model_shards(layer_data.claims, "claims", shard_size, target_dir),
        "relations": _write_model_shards(layer_data.relations, "relations", shard_size, target_dir),
        "conflicts": _write_model_shards(layer_data.conflicts, "conflicts", shard_size, target_dir),
    }
    manifest: dict[str, Any] = {
        "schema_version": KR_SHARD_SCHEMA_VERSION,
        "shard_size": shard_size,
        "layer": layer_data.layer.model_dump(mode="json"),
        "counts": {
            "sources": len(layer_data.sources),
            "entities": len(layer_data.entities),
            "claims": len(layer_data.claims),
            "relations": len(layer_data.relations),
            "conflicts": len(layer_data.conflicts),
        },
        "shards": shards,
    }
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return target_dir


def import_kr_sharded(
    input_dir: Path | str,
    *,
    base_dir: Path | str | None = None,
) -> KRLayerData:
    """Reconstruct an exact KRLayerData from a KnowledgeReduce sharded JSONL directory."""
    source_dir = (
        ensure_within_base(input_dir, base_dir)
        if base_dir is not None
        else Path(input_dir).resolve()
    )
    manifest_path = source_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ShardFormatError(f"Sharded export manifest.json not found in {source_dir}.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ShardFormatError(f"Malformed manifest.json in {source_dir}: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != KR_SHARD_SCHEMA_VERSION:
        raise ShardFormatError(
            f"Unsupported sharded schema_version {manifest.get('schema_version') if isinstance(manifest, dict) else None!r}."
        )
    shards = manifest.get("shards")
    if not isinstance(shards, dict):
        raise ShardFormatError(f"Missing 'shards' mapping in {manifest_path}.")
    try:
        layer = KRKnowledgeLayer.model_validate(manifest["layer"])
    except (KeyError, ValidationError) as exc:
        raise ShardFormatError(f"Invalid layer metadata in {manifest_path}: {exc}") from exc

    return KRLayerData(
        layer=layer,
        sources=_read_model_shards(list(shards.get("sources", [])), KRSourceDocument, source_dir),
        entities=_read_model_shards(list(shards.get("entities", [])), KREntity, source_dir),
        claims=_read_model_shards(list(shards.get("claims", [])), KRClaim, source_dir),
        relations=_read_model_shards(list(shards.get("relations", [])), KRRelation, source_dir),
        conflicts=_read_model_shards(
            list(shards.get("conflicts", [])), KRConflictRecord, source_dir
        ),
    )
