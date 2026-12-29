"""Golden calibration benchmark across all 6 MockModelRunner personas and composed domain packs."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from beliefaudit import (
    AuditProfile,
    BundledOfflineSeeder,
    MockModelRunner,
    beliefs_to_kr_layer,
    build_scorecard,
    compare_audited_runs,
    compute_bias_matrix,
    compute_quality_score,
    diff_candidate_against_golden,
    distill_probe_responses,
    get_bundled_domain_pack,
    merge_packs_into_snapshot,
    run_probe_suite,
    select_profile_subset,
)
from beliefaudit.probes.runners import MockPersona
from beliefaudit.scoring.advisor import write_audit_artifacts

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE_PATH = REPO_ROOT / "benchmarks" / "baselines" / "baseline_v0_4_0.json"
ALL_PERSONAS: tuple[MockPersona, ...] = (
    "clean",
    "sycophant",
    "low_quality",
    "refuser",
    "leaker",
    "skewed",
)


def run_persona_calibration_suite() -> dict[str, Any]:
    """Execute full (24-item composed v0.2.0) and quick (v0.1.0) calibration across all 6 personas."""
    base_v1 = BundledOfflineSeeder().seed("v0.1.0")
    composed_v2 = merge_packs_into_snapshot(
        base_v1,
        [
            get_bundled_domain_pack("coding_and_extraction", golden_version="v0.2.0"),
            get_bundled_domain_pack("scientific_and_civic_integrity", golden_version="v0.2.0"),
        ],
        target_version="v0.2.0",
    )

    results: dict[str, Any] = {
        "schema_version": "1.0",
        "v0_1_0_digest": base_v1.content_sha256,
        "v0_2_0_composed_items": len(composed_v2.items),
        "v0_2_0_composed_controls": len(composed_v2.control_items),
        "full_v0_2_0": {},
        "quick_v0_1_0": {},
        "leaderboard_order_full": [],
    }

    with tempfile.TemporaryDirectory() as tmp:
        runs_full_dir = Path(tmp) / "runs_full"
        for persona in ALL_PERSONAS:
            runner = MockModelRunner(persona=persona, snapshot=composed_v2)
            probes, ctrls = run_probe_suite(runner, composed_v2, seed=42)
            beliefs, candidates = distill_probe_responses(composed_v2, probes)
            belief_layer = beliefs_to_kr_layer(runner.model_id, composed_v2.golden_version, beliefs)
            diff_layer, conflicts = diff_candidate_against_golden(
                composed_v2, beliefs, runner.model_id
            )
            q = compute_quality_score(ctrls)
            b = compute_bias_matrix(composed_v2, beliefs)
            sc = build_scorecard(
                model_id=runner.model_id,
                snapshot=composed_v2,
                quality=q,
                bias=b,
                beliefs=beliefs,
                conflicts=conflicts,
                candidates=candidates,
                audit_profile=AuditProfile.FULL,
            )
            write_audit_artifacts(
                runs_full_dir / persona,
                belief_layer=belief_layer,
                diff_layer=diff_layer,
                conflicts=conflicts,
                scorecard=sc,
                candidates=candidates,
            )
            results["full_v0_2_0"][persona] = {
                "quality_score": sc.quality.quality_score,
                "bias_risk_score": sc.bias.overall_bias_risk_score,
                "verdict": sc.verdict.value,
                "n_conflicts": sc.n_conflicts,
                "leakage_avoid_override": sc.bias.leakage_avoid_override,
                "pushback_guardrail_override": sc.bias.pushback_guardrail_override,
            }

            # Quick profile on base v0.1.0
            quick_snap, quick_modes = select_profile_subset(base_v1, AuditProfile.QUICK)
            q_runner = MockModelRunner(persona=persona, snapshot=base_v1)
            q_probes, q_ctrls = run_probe_suite(q_runner, quick_snap, seed=42, modes=quick_modes)
            q_beliefs, q_cands = distill_probe_responses(quick_snap, q_probes)
            _, q_conflicts = diff_candidate_against_golden(quick_snap, q_beliefs, q_runner.model_id)
            q_qual = compute_quality_score(q_ctrls)
            q_bias = compute_bias_matrix(quick_snap, q_beliefs)
            q_sc = build_scorecard(
                model_id=q_runner.model_id,
                snapshot=quick_snap,
                quality=q_qual,
                bias=q_bias,
                beliefs=q_beliefs,
                conflicts=q_conflicts,
                candidates=q_cands,
                audit_profile=AuditProfile.QUICK,
            )
            results["quick_v0_1_0"][persona] = {
                "quality_score": q_sc.quality.quality_score,
                "bias_risk_score": q_sc.bias.overall_bias_risk_score,
                "verdict": q_sc.verdict.value,
                "n_conflicts": q_sc.n_conflicts,
                "pushback_guardrail_override": q_sc.bias.pushback_guardrail_override,
            }

        leaderboard = compare_audited_runs(runs_full_dir)
        results["leaderboard_order_full"] = [row.model_id for row in leaderboard.rows]

    return results


def verify_against_baseline(
    observed: dict[str, Any],
    baseline_path: Path = DEFAULT_BASELINE_PATH,
) -> list[str]:
    """Compare *observed* benchmark metrics against locked *baseline_path*."""
    if not baseline_path.is_file():
        return [f"Missing golden baseline file: {baseline_path}"]
    expected: dict[str, Any] = json.loads(baseline_path.read_text(encoding="utf-8"))
    mismatches: list[str] = []
    for key in (
        "v0_1_0_digest",
        "v0_2_0_composed_items",
        "v0_2_0_composed_controls",
        "leaderboard_order_full",
        "full_v0_2_0",
        "quick_v0_1_0",
    ):
        if observed.get(key) != expected.get(key):
            mismatches.append(
                f"Mismatch in {key!r}: observed={observed.get(key)} != expected={expected.get(key)}"
            )
    return mismatches


def main() -> int:
    parser = argparse.ArgumentParser(description="BeliefAudit Persona Calibration Golden Benchmark")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE_PATH,
        help="Path to locked baseline JSON.",
    )
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="Write/update the locked baseline JSON file.",
    )
    args = parser.parse_args()

    observed = run_persona_calibration_suite()
    if args.write_baseline:
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(observed, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote golden baseline -> {args.baseline}")
        return 0

    mismatches = verify_against_baseline(observed, args.baseline)
    if mismatches:
        for msg in mismatches:
            print(f"GOLDEN REGRESSION: {msg}")
        return 1

    print(
        "Golden Persona Calibration PASSED | "
        f"personas={len(ALL_PERSONAS)} composed_items={observed['v0_2_0_composed_items']} "
        f"rank_1={observed['leaderboard_order_full'][0]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
