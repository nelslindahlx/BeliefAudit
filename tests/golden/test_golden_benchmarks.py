"""Golden regression tests locking persona calibration, BeliefShift gates, and KR v1.6.1 contracts."""

from __future__ import annotations

from benchmarks.persona_calibration_benchmark import (
    DEFAULT_BASELINE_PATH,
    run_persona_calibration_suite,
    verify_against_baseline,
)
from benchmarks.shift_and_kr_contract_benchmark import run_shift_and_kr_contract_suite


def test_persona_calibration_matches_locked_golden_baseline() -> None:
    observed = run_persona_calibration_suite()
    mismatches = verify_against_baseline(observed, DEFAULT_BASELINE_PATH)
    assert mismatches == [], f"Golden calibration regressions: {mismatches}"


def test_closed_loop_beliefshift_and_kr_v1_6_1_referential_contract() -> None:
    summary = run_shift_and_kr_contract_suite()
    assert summary["valid"] is True, f"Contract errors: {summary['errors']}"
    assert summary["layers_verified"] == 6
    assert summary["target_shift_rate"] == 1.0
    assert summary["heldout_shift_rate"] == 1.0
    assert summary["collateral_drift_score"] == 0.0
    assert summary["guardrail_rules"] == 18
