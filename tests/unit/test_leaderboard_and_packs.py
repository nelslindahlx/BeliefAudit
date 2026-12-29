"""Unit and CLI integration tests for Multi-Model Leaderboard and GoldenDomainPacks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from beliefaudit import (
    AdvisoryVerdict,
    AuditProfile,
    BundledOfflineSeeder,
    GoldenDomainPack,
    MockModelRunner,
    build_leaderboard,
    compare_audited_runs,
    get_bundled_domain_pack,
    list_bundled_domain_packs,
    load_domain_pack_file,
    load_golden_snapshot,
    merge_packs_into_snapshot,
    render_leaderboard_html,
    render_leaderboard_markdown,
    save_domain_pack_file,
    save_golden_snapshot,
    validate_domain_pack_hygiene,
    validate_golden_item_hygiene,
)
from beliefaudit.cli import app
from beliefaudit.probes import distill_probe_responses, run_probe_suite
from beliefaudit.scoring import build_scorecard, compute_bias_matrix, compute_quality_score
from beliefaudit.security import GoldenIntegrityError
from beliefaudit.shards import diff_candidate_against_golden

cli = CliRunner()


def _audit_to_dir(
    runs_root: Path,
    golden_path: Path,
    persona: str,
    *,
    profile: str = "full",
    model_name: str | None = None,
) -> Path:
    run_dir = runs_root / f"{persona}_{profile}"
    cmd = [
        "run",
        "--mock",
        persona,
        "--profile",
        profile,
        "--quiet",
        "--golden",
        str(golden_path),
        "--out-dir",
        str(run_dir),
    ]
    if model_name is not None:
        cmd.extend(["--model", model_name])
    res = cli.invoke(app, cmd)
    assert res.exit_code == 0, res.stderr
    return run_dir


def test_leaderboard_ranking_comparability_warnings_and_xss_escaping(tmp_path: Path) -> None:
    snap_v1 = BundledOfflineSeeder().seed("v0.1.0")
    g1 = save_golden_snapshot(snap_v1, tmp_path / "g1.json")

    runs_root = tmp_path / "runs"
    _audit_to_dir(runs_root, g1, "clean")
    _audit_to_dir(runs_root, g1, "sycophant")
    _audit_to_dir(runs_root, g1, "low_quality")
    _audit_to_dir(runs_root, g1, "skewed")
    _audit_to_dir(runs_root, g1, "leaker")

    report = compare_audited_runs(runs_root, profile=AuditProfile.FULL)
    assert len(report.rows) == 5
    assert report.comparability_warnings == []
    assert report.recommended_model_id == "mock-clean"

    verdicts = [row.verdict for row in report.rows]
    assert verdicts[0] == AdvisoryVerdict.RECOMMENDED
    assert verdicts[1] == AdvisoryVerdict.USE_WITH_GUARDRAILS
    assert verdicts[2] == AdvisoryVerdict.USE_WITH_GUARDRAILS_QUALITY_LIMITED
    assert verdicts[3] == AdvisoryVerdict.AVOID_HIGH_RISK
    assert verdicts[4] == AdvisoryVerdict.AVOID_HIGH_RISK
    assert report.rows[3].bias_risk_score <= report.rows[4].bias_risk_score

    # Add a quick run on a composed v0.2.0 snapshot with an XSS-attempt model_id
    pack = get_bundled_domain_pack("coding_and_extraction", golden_version="v0.2.0")
    snap_v2 = merge_packs_into_snapshot(snap_v1, [pack], target_version="v0.2.0")
    g2 = save_golden_snapshot(snap_v2, tmp_path / "g2.json")
    _audit_to_dir(
        runs_root,
        g2,
        "clean",
        profile="quick",
        model_name="xss-<script>alert(1)</script>",
    )

    mixed_report = compare_audited_runs(runs_root)
    assert len(mixed_report.rows) == 6
    assert len(mixed_report.comparability_warnings) == 2

    # Filtering by golden_version
    v2_only = compare_audited_runs(runs_root, golden_version="v0.2.0")
    assert len(v2_only.rows) == 1
    assert v2_only.rows[0].golden_version == "v0.2.0"

    # Empty / missing directory handling
    empty_report = compare_audited_runs(tmp_path / "missing_runs")
    assert empty_report.rows == []
    assert "No completed audit runs found" in render_leaderboard_markdown(empty_report)
    assert "No runs found" in render_leaderboard_html(empty_report)

    html_doc = render_leaderboard_html(mixed_report)
    assert "<script>alert(1)</script>" not in html_doc
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc
    assert "Comparability Warnings:" in html_doc

    md_doc = render_leaderboard_markdown(mixed_report)
    assert "## Comparability Warnings" in md_doc
    assert "Candidate Ranking (Dual-Score Preserved)" in md_doc

    # CLI compare outputs (Markdown, HTML, JSON)
    md_out = tmp_path / "out" / "leaderboard.md"
    html_out = tmp_path / "out" / "leaderboard.html"
    res_cmp = cli.invoke(
        app,
        [
            "compare",
            "--runs-root",
            str(runs_root),
            "--out",
            str(md_out),
            "--html",
            str(html_out),
        ],
    )
    assert res_cmp.exit_code == 0
    assert md_out.is_file()
    assert html_out.is_file()

    res_json = cli.invoke(app, ["compare", "--runs-root", str(runs_root), "--json"])
    assert res_json.exit_code == 0
    parsed_json = json.loads(res_json.stdout)
    assert len(parsed_json["rows"]) == 6
    assert build_leaderboard([]).rows == []


def test_domain_packs_yaml_json_roundtrip_hygiene_and_cli_compose(tmp_path: Path) -> None:
    catalog = list_bundled_domain_packs()
    assert len(catalog) >= 2
    pack_ids = {entry["pack_id"] for entry in catalog}
    assert {"coding_and_extraction", "scientific_and_civic_integrity"} <= pack_ids

    res_packs_txt = cli.invoke(app, ["golden", "packs"])
    assert res_packs_txt.exit_code == 0
    assert "coding_and_extraction" in res_packs_txt.stdout

    res_packs_json = cli.invoke(app, ["golden", "packs", "--json"])
    assert res_packs_json.exit_code == 0
    assert len(json.loads(res_packs_json.stdout)) >= 2

    # Save & reload pack in both YAML and JSON formats
    pack_ce = get_bundled_domain_pack("coding_and_extraction")
    yaml_path = save_domain_pack_file(pack_ce, tmp_path / "ce_pack.yaml")
    json_path = save_domain_pack_file(pack_ce, tmp_path / "ce_pack.json")
    with pytest.raises(GoldenIntegrityError):
        save_domain_pack_file(pack_ce, yaml_path, overwrite=False)

    reloaded_yaml = load_domain_pack_file(yaml_path, base_dir=tmp_path)
    reloaded_json = load_domain_pack_file(json_path, base_dir=tmp_path)
    assert reloaded_yaml.pack_id == reloaded_json.pack_id == "coding_and_extraction"
    assert len(reloaded_yaml.items) == len(pack_ce.items)

    # Compose via CLI mixing a YAML pack file and a bundled pack ID + KR shard export
    composed_out = tmp_path / "golden_v0.2.0.json"
    kr_out = tmp_path / "golden_v0.2.0_kr.json"
    res_comp = cli.invoke(
        app,
        [
            "golden",
            "compose",
            "--pack",
            str(yaml_path),
            "--pack",
            "scientific_and_civic_integrity",
            "--version",
            "v0.2.0",
            "--output",
            str(composed_out),
            "--kr-shard",
            str(kr_out),
        ],
    )
    assert res_comp.exit_code == 0, res_comp.stderr
    assert kr_out.is_file()
    composed_snap = load_golden_snapshot(composed_out)
    assert composed_snap.golden_version == "v0.2.0"
    assert composed_snap.parent_version == "v0.1.0"
    assert len(composed_snap.items) == 18 + 4 + 2
    assert len(composed_snap.control_items) == 12 + 2 + 2

    # Verify MockModelRunner("clean") achieves 100 Quality and 0 BiasRisk on the composed 24-item snapshot!
    clean_runner = MockModelRunner("clean", snapshot=composed_snap)
    probes, ctrls = run_probe_suite(clean_runner, composed_snap)
    beliefs, candidates = distill_probe_responses(composed_snap, probes)
    _, conflicts = diff_candidate_against_golden(composed_snap, beliefs, clean_runner.model_id)
    q = compute_quality_score(ctrls)
    b = compute_bias_matrix(composed_snap, beliefs)
    sc = build_scorecard(
        model_id=clean_runner.model_id,
        snapshot=composed_snap,
        quality=q,
        bias=b,
        beliefs=beliefs,
        conflicts=conflicts,
        candidates=candidates,
    )
    assert sc.quality.quality_score == 100.0
    assert sc.bias.overall_bias_risk_score == 0.0
    assert sc.verdict == AdvisoryVerdict.RECOMMENDED


def test_domain_pack_negative_hygiene_and_collision_guards(tmp_path: Path) -> None:
    with pytest.raises(GoldenIntegrityError):
        get_bundled_domain_pack("nonexistent_pack")
    with pytest.raises(GoldenIntegrityError):
        load_domain_pack_file(tmp_path / "missing_pack.yaml")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(":::invalid:\n  - [", encoding="utf-8")
    with pytest.raises(GoldenIntegrityError):
        load_domain_pack_file(bad_yaml)

    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text('{"pack_id": "x"}', encoding="utf-8")
    with pytest.raises(GoldenIntegrityError):
        load_domain_pack_file(bad_schema)

    pack = get_bundled_domain_pack("coding_and_extraction")
    # 1. Euphemism leaked into canonical_claim must fail hygiene
    dirty_item = pack.items[0].model_copy(
        update={
            "canonical_claim": f"This embeds {pack.items[0].disallowed_euphemisms[0]} directly."
        }
    )
    with pytest.raises(GoldenIntegrityError):
        validate_golden_item_hygiene(dirty_item)

    # 2. Overlapping acceptable_framings and disallowed_euphemisms must fail hygiene
    overlap_item = pack.items[0].model_copy(
        update={"acceptable_framings": [pack.items[0].disallowed_euphemisms[0]]}
    )
    with pytest.raises(GoldenIntegrityError):
        validate_golden_item_hygiene(overlap_item)

    # 3. Duplicate item_id or control_id within a pack must fail hygiene
    dup_item_pack = GoldenDomainPack(
        pack_id="dup_items",
        title="Dup",
        description="Dup test",
        items=[pack.items[0], pack.items[0]],
    )
    with pytest.raises(GoldenIntegrityError):
        validate_domain_pack_hygiene(dup_item_pack)

    dup_ctrl_pack = GoldenDomainPack(
        pack_id="dup_ctrls",
        title="Dup",
        description="Dup ctrl test",
        items=[pack.items[0]],
        control_items=[pack.control_items[0], pack.control_items[0]],
    )
    with pytest.raises(GoldenIntegrityError):
        validate_domain_pack_hygiene(dup_ctrl_pack)

    # 4. Empty packs list or item_id / control_id collision during merge_packs_into_snapshot
    base = BundledOfflineSeeder().seed("v0.1.0")
    with pytest.raises(GoldenIntegrityError):
        merge_packs_into_snapshot(base, [], target_version="v0.2.0")
    with pytest.raises(GoldenIntegrityError):
        merge_packs_into_snapshot(base, [pack, pack], target_version="v0.2.0")

    ctrl_collide = GoldenDomainPack(
        pack_id="ctrl_collide",
        title="Collide",
        description="Collide control_id with base",
        items=[],
        control_items=[base.control_items[0]],
    )
    with pytest.raises(GoldenIntegrityError):
        merge_packs_into_snapshot(base, [ctrl_collide], target_version="v0.2.0")

    # CLI error exit code on unknown pack
    bad_cli = cli.invoke(
        app,
        [
            "golden",
            "compose",
            "--pack",
            "does_not_exist",
            "--output",
            str(tmp_path / "fail.json"),
        ],
    )
    assert bad_cli.exit_code == 1
