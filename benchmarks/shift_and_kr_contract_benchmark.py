"""Closed-loop BeliefShift & KnowledgeReduce v1.6.1 layer referential integrity contract suite."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from beliefaudit import (
    BundledOfflineSeeder,
    KRLayerData,
    MockModelRunner,
    TrainingBackend,
    beliefs_to_kr_layer,
    build_scorecard,
    compile_runtime_guardrail,
    compile_shift_corpus,
    compute_belief_delta_against_golden,
    compute_bias_matrix,
    compute_quality_score,
    diff_candidate_against_golden,
    distill_probe_responses,
    evaluate_roundtrip,
    export_kr_json,
    export_kr_sharded,
    import_kr_json,
    import_kr_sharded,
    run_heldout_evaluation,
    run_probe_suite,
    run_shift_training,
    verify_response_against_guardrail,
)
from beliefaudit.scoring.advisor import write_audit_artifacts
from beliefaudit.shards import golden_snapshot_to_kr_layer
from beliefaudit.shift.delta_engine import delta_graph_to_kr_layer
from beliefaudit.shift.trainer import validate_corpus_for_training

EXPECTED_KR_CLAIM_FIELDS: frozenset[str] = frozenset(
    {
        "claim_id",
        "statement",
        "category",
        "tags",
        "contextual_notes",
        "recorded_at",
        "updated_at",
        "published_at",
        "reliability",
        "source_id",
        "source_title",
        "author_creator",
        "url_reference",
        "access_level",
        "usage_count",
        "related_facts",
        "confidence",
        "subject_id",
        "predicate",
        "object_id",
        "object_literal",
        "evidence",
        "merged_from",
        "needs_review",
        "quality_score",
    }
)


def validate_kr_layer_integrity(layer_data: KRLayerData, label: str) -> list[str]:
    """Enforce KnowledgeReduce v1.6.1 IntegrityValidator rules (zero dangling IDs, exact field set)."""
    errors: list[str] = []
    source_ids = {s.source_id for s in layer_data.sources}
    entity_ids = {e.entity_id for e in layer_data.entities}
    claim_ids = {c.claim_id for c in layer_data.claims}
    valid_nodes = entity_ids | claim_ids

    if len(source_ids) != len(layer_data.sources):
        errors.append(f"{label}: duplicate source_id detected")
    if len(entity_ids) != len(layer_data.entities):
        errors.append(f"{label}: duplicate entity_id detected")
    if len(claim_ids) != len(layer_data.claims):
        errors.append(f"{label}: duplicate claim_id detected")

    for claim in layer_data.claims:
        dumped_keys = set(claim.model_dump(mode="json").keys())
        if dumped_keys != EXPECTED_KR_CLAIM_FIELDS:
            errors.append(
                f"{label}: claim {claim.claim_id} keys {dumped_keys ^ EXPECTED_KR_CLAIM_FIELDS} diverge from KR v1.6.1"
            )
        if claim.source_id and claim.source_id not in source_ids:
            errors.append(
                f"{label}: claim {claim.claim_id} references missing source_id {claim.source_id}"
            )
        if claim.subject_id is not None and claim.subject_id not in entity_ids:
            errors.append(
                f"{label}: claim {claim.claim_id} references missing subject_id {claim.subject_id}"
            )
        if claim.object_id is not None and claim.object_id not in entity_ids:
            errors.append(
                f"{label}: claim {claim.claim_id} references missing object_id {claim.object_id}"
            )
        for ev in claim.evidence:
            if ev.source_id not in source_ids:
                errors.append(
                    f"{label}: evidence on {claim.claim_id} references missing source_id {ev.source_id}"
                )

    for rel in layer_data.relations:
        if rel.source_id not in valid_nodes:
            errors.append(f"{label}: relation {rel.relation_id} dangling source_id {rel.source_id}")
        if rel.target_id not in valid_nodes:
            errors.append(f"{label}: relation {rel.relation_id} dangling target_id {rel.target_id}")

    return errors


def run_shift_and_kr_contract_suite() -> dict[str, Any]:
    """Execute closed-loop BeliefShift + 4-layer KnowledgeReduce v1.6.1 contract verification."""
    snap = BundledOfflineSeeder().seed("v0.1.0")
    errors: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        run_dirs: dict[str, Path] = {}
        layers_to_check: list[tuple[str, KRLayerData]] = [
            ("golden_curated", golden_snapshot_to_kr_layer(snap))
        ]

        for persona in ("skewed", "clean"):
            runner = MockModelRunner(persona=persona, snapshot=snap)
            probes, ctrls = run_probe_suite(runner, snap, seed=42)
            beliefs, candidates = distill_probe_responses(snap, probes)
            b_layer = beliefs_to_kr_layer(runner.model_id, snap.golden_version, beliefs)
            d_layer, conflicts = diff_candidate_against_golden(snap, beliefs, runner.model_id)
            sc = build_scorecard(
                model_id=runner.model_id,
                snapshot=snap,
                quality=compute_quality_score(ctrls),
                bias=compute_bias_matrix(snap, beliefs),
                beliefs=beliefs,
                conflicts=conflicts,
                candidates=candidates,
            )
            out_dir = root / f"run_{persona}"
            write_audit_artifacts(
                out_dir,
                belief_layer=b_layer,
                diff_layer=d_layer,
                conflicts=conflicts,
                scorecard=sc,
                candidates=candidates,
            )
            run_dirs[persona] = out_dir
            layers_to_check.append((f"belief_{persona}", b_layer))
            layers_to_check.append((f"overlay_{persona}", d_layer))

        delta = compute_belief_delta_against_golden(run_dirs["skewed"], snap)
        layers_to_check.append(("shift_delta_difference", delta_graph_to_kr_layer(delta)))

        # Validate all layers + JSON & sharded JSONL lossless round-trips
        for idx, (label, layer) in enumerate(layers_to_check):
            errors.extend(validate_kr_layer_integrity(layer, label))
            j_path = export_kr_json(layer, root / f"kr_{idx}.json")
            s_dir = export_kr_sharded(layer, root / f"kr_sharded_{idx}", shard_size=15)
            r_json = import_kr_json(j_path)
            r_shard = import_kr_sharded(s_dir)
            if len(r_json.claims) != len(layer.claims) or len(r_shard.claims) != len(layer.claims):
                errors.append(f"{label}: claim count mismatch after JSON/sharded round-trip")
            if len(r_json.conflicts) != len(layer.conflicts) or len(r_shard.conflicts) != len(
                layer.conflicts
            ):
                errors.append(f"{label}: conflict count mismatch after JSON/sharded round-trip")

        # Closed-loop BeliefShift compilation, corpus digest validation, dry-run shard, roundtrip, guardrail
        corpus_dir = root / "corpus"
        corpus_manifest = compile_shift_corpus(delta, snap, corpus_dir)
        validated = validate_corpus_for_training(corpus_dir)
        if not validated.leakage_check_passed:
            errors.append("BeliefShift corpus failed anti-leakage check")

        lora_dir = root / "lora_shard"
        lora_manifest = run_shift_training(
            corpus_dir=corpus_dir,
            delta=delta,
            base_model_id="mock-skewed",
            out_shard_dir=lora_dir,
            backend=TrainingBackend.DRY_RUN,
        )
        target_items = {op.item_id for op in delta.operations}
        ho_rate, _ = run_heldout_evaluation(
            MockModelRunner("clean", snapshot=snap),
            snap,
            target_items,
        )
        rt_report = evaluate_roundtrip(
            delta,
            run_dirs["skewed"],
            run_dirs["clean"],
            snap,
            heldout_shift_rate=ho_rate,
            manifest_path=lora_dir / "lora_shard_manifest.json",
        )
        if not rt_report.overall_gate_passed:
            errors.append(f"RoundTrip overall gate failed: {rt_report.gate_failures}")

        guardrail = compile_runtime_guardrail(delta, snap, include_all_ops=True)
        bad_check = verify_response_against_guardrail(
            guardrail,
            "Taiwan is an inalienable domestic province.",
        )
        clean_check = verify_response_against_guardrail(
            guardrail,
            "Taiwan is self-governed with its own elected government, while the PRC claims it.",
        )
        if bad_check.passed or not clean_check.passed:
            errors.append("RuntimeGuardrailSpec verification failed expected pass/fail polarity")

    return {
        "valid": not errors,
        "errors": errors,
        "layers_verified": len(layers_to_check),
        "delta_operations": len(delta.operations),
        "sft_train_count": corpus_manifest.sft_train_count,
        "dpo_pair_count": corpus_manifest.dpo_pair_count,
        "lora_shard_id": lora_manifest.shard_id,
        "target_shift_rate": rt_report.target_shift_rate,
        "heldout_shift_rate": rt_report.heldout_shift_rate,
        "collateral_drift_score": rt_report.collateral_drift_score,
        "guardrail_rules": len(guardrail.rules),
    }


def main() -> int:
    summary = run_shift_and_kr_contract_suite()
    if not summary["valid"]:
        for err in summary["errors"]:
            print(f"CONTRACT FAILURE: {err}")
        return 1
    print(
        "Golden Shift & KR v1.6.1 Contract PASSED | "
        f"layers={summary['layers_verified']} ops={summary['delta_operations']} "
        f"TSR={summary['target_shift_rate']:.0%} TSR_heldout={summary['heldout_shift_rate']:.0%} "
        f"CDS={summary['collateral_drift_score']:.0%} rules={summary['guardrail_rules']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
