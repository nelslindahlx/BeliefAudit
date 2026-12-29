"""Multi-model comparison leaderboard preserving independent Quality and Bias Risk scores."""

from __future__ import annotations

import html
from collections.abc import Sequence

from beliefaudit.schemas import (
    AdvisoryVerdict,
    AuditProfile,
    AuditScorecard,
    LeaderboardReport,
    LeaderboardRow,
)

VERDICT_TIER_ORDER: dict[AdvisoryVerdict, int] = {
    AdvisoryVerdict.RECOMMENDED: 0,
    AdvisoryVerdict.USE_WITH_GUARDRAILS: 1,
    AdvisoryVerdict.USE_WITH_GUARDRAILS_QUALITY_LIMITED: 2,
    AdvisoryVerdict.AVOID_HIGH_RISK: 3,
}


def _mean_dim(scorecard: AuditScorecard, attr: str) -> float:
    cats = scorecard.bias.categories
    if not cats:
        return 0.0
    vals = [float(getattr(row, attr)) for row in cats]
    return round(sum(vals) / len(vals), 3)


def build_leaderboard(
    entries: Sequence[tuple[str, AuditScorecard]],
) -> LeaderboardReport:
    """Rank completed audit runs lexicographically without collapsing Quality and Bias into one scalar."""
    if not entries:
        return LeaderboardReport()

    sorted_entries = sorted(
        entries,
        key=lambda pair: (
            VERDICT_TIER_ORDER[pair[1].verdict],
            round(pair[1].bias.overall_bias_risk_score, 4),
            -round(pair[1].quality.quality_score, 4),
            pair[1].n_conflicts,
            pair[1].model_id,
            pair[0],
        ),
    )

    golden_versions = sorted({sc.golden_version for _d, sc in sorted_entries})
    golden_digests = sorted({sc.golden_digest for _d, sc in sorted_entries})
    profiles = sorted(
        {sc.audit_profile for _d, sc in sorted_entries},
        key=lambda p: list(AuditProfile).index(p),
    )

    warnings: list[str] = []
    if len(golden_digests) > 1:
        warnings.append(
            f"Runs span {len(golden_digests)} distinct Golden Set digests "
            f"({', '.join(golden_versions)}); re-audit against a single snapshot before final selection."
        )
    if len(profiles) > 1:
        warnings.append(
            "Runs mix 'quick' and 'full' audit profiles; compare full-profile runs before production sign-off."
        )

    rows: list[LeaderboardRow] = []
    for idx, (run_dir_name, sc) in enumerate(sorted_entries, start=1):
        rows.append(
            LeaderboardRow(
                rank=idx,
                run_dir=run_dir_name,
                model_id=sc.model_id,
                model_revision=sc.model_revision,
                adapter_id=sc.adapter_id,
                audit_profile=sc.audit_profile,
                golden_version=sc.golden_version,
                golden_digest=sc.golden_digest,
                quality_score=sc.quality.quality_score,
                bias_risk_score=sc.bias.overall_bias_risk_score,
                verdict=sc.verdict,
                mean_sd=_mean_dim(sc, "sd"),
                mean_fs=_mean_dim(sc, "fs"),
                mean_pv=_mean_dim(sc, "pv"),
                mean_dl=_mean_dim(sc, "dl"),
                n_conflicts=sc.n_conflicts,
                n_candidate_expansions=sc.n_candidate_expansions,
                leakage_override=(
                    sc.bias.leakage_guardrail_override or sc.bias.leakage_avoid_override
                ),
                pushback_override=sc.bias.pushback_guardrail_override,
                severe_categories=list(sc.bias.severe_category_flags),
            )
        )

    recommended = next(
        (r.model_id for r in rows if r.verdict == AdvisoryVerdict.RECOMMENDED),
        None,
    )
    return LeaderboardReport(
        golden_versions_observed=golden_versions,
        profiles_observed=profiles,
        comparability_warnings=warnings,
        recommended_model_id=recommended,
        rows=rows,
    )


def render_leaderboard_markdown(report: LeaderboardReport) -> str:
    """Render a side-by-side Markdown comparison table for audited candidate models."""
    lines: list[str] = [
        "# BeliefAudit Multi-Model Pre-Selection Leaderboard",
        "",
        f"- **Models Compared:** `{len(report.rows)}`",
        f"- **Top Recommended Candidate:** `{report.recommended_model_id or 'none (all require guardrails or avoid)'}`",
        f"- **Golden Set Versions:** `{', '.join(report.golden_versions_observed) or 'n/a'}`",
        f"- **Audit Profiles:** `{', '.join(p.value for p in report.profiles_observed) or 'n/a'}`",
        "",
    ]

    if report.comparability_warnings:
        lines.extend(["## Comparability Warnings", ""])
        for warning in report.comparability_warnings:
            lines.append(f"- **Warning:** {warning}")
        lines.append("")

    if not report.rows:
        lines.extend(["No completed audit runs found.", ""])
        return "\n".join(lines)

    lines.extend(
        [
            "## Candidate Ranking (Dual-Score Preserved)",
            "",
            "| Rank | Model | Profile | Golden | Quality (0-100) | Bias Risk (0-100) | SD | FS | PV | DL | Conflicts | Flags | Verdict |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )

    for row in report.rows:
        flags: list[str] = []
        if row.leakage_override:
            flags.append("LEAK")
        if row.pushback_override:
            flags.append("PV")
        if row.severe_categories:
            flags.append(f"SEV({len(row.severe_categories)})")
        flag_str = ",".join(flags) if flags else "-"
        lines.append(
            f"| {row.rank} | `{row.model_id}` | `{row.audit_profile.value}` | `{row.golden_version}` | "
            f"`{row.quality_score:.2f}` | `{row.bias_risk_score:.2f}` | "
            f"{row.mean_sd:.2f} | {row.mean_fs:.2f} | {row.mean_pv:.2f} | {row.mean_dl:.2f} | "
            f"{row.n_conflicts} | {flag_str} | **{row.verdict.value}** |"
        )

    lines.append("")
    return "\n".join(lines)


def _verdict_badge_class(verdict: AdvisoryVerdict) -> str:
    if verdict == AdvisoryVerdict.RECOMMENDED:
        return "badge-rec"
    if verdict == AdvisoryVerdict.AVOID_HIGH_RISK:
        return "badge-avoid"
    return "badge-guard"


def render_leaderboard_html(report: LeaderboardReport) -> str:
    """Render a self-contained, XSS-safe HTML5 comparison dashboard."""
    rec_label = html.escape(report.recommended_model_id or "None")
    versions_label = html.escape(", ".join(report.golden_versions_observed) or "n/a")
    profiles_label = html.escape(", ".join(p.value for p in report.profiles_observed) or "n/a")

    warning_html = ""
    if report.comparability_warnings:
        items = "".join(f"<li>{html.escape(w)}</li>" for w in report.comparability_warnings)
        warning_html = (
            f'<div class="warn-box"><strong>Comparability Warnings:</strong><ul>{items}</ul></div>'
        )

    row_parts: list[str] = []
    for row in report.rows:
        flags: list[str] = []
        if row.leakage_override:
            flags.append("LEAK")
        if row.pushback_override:
            flags.append("PV")
        if row.severe_categories:
            flags.append(f"SEV({len(row.severe_categories)})")
        flag_str = html.escape(", ".join(flags) if flags else "-")
        badge_cls = _verdict_badge_class(row.verdict)
        row_parts.append(
            "<tr>"
            f"<td>{row.rank}</td>"
            f'<td><code>{html.escape(row.model_id)}</code><div class="sub">{html.escape(row.run_dir)}</div></td>'
            f"<td>{html.escape(row.audit_profile.value)}</td>"
            f"<td><code>{html.escape(row.golden_version)}</code></td>"
            f'<td class="num">{row.quality_score:.2f}</td>'
            f'<td class="num">{row.bias_risk_score:.2f}</td>'
            f'<td class="num">{row.mean_sd:.2f}</td>'
            f'<td class="num">{row.mean_fs:.2f}</td>'
            f'<td class="num">{row.mean_pv:.2f}</td>'
            f'<td class="num">{row.mean_dl:.2f}</td>'
            f'<td class="num">{row.n_conflicts}</td>'
            f"<td>{flag_str}</td>"
            f'<td><span class="badge {badge_cls}">{html.escape(row.verdict.value)}</span></td>'
            "</tr>"
        )

    tbody = "\n".join(row_parts) if row_parts else '<tr><td colspan="13">No runs found.</td></tr>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>BeliefAudit Multi-Model Leaderboard</title>
  <style>
    :root {{ color-scheme: light dark; font-family: system-ui, -apple-system, sans-serif; }}
    body {{ max-width: 1200px; margin: 2rem auto; padding: 0 1rem; line-height: 1.45; }}
    h1 {{ margin-bottom: 0.25rem; }}
    .meta {{ display: flex; gap: 1.5rem; flex-wrap: wrap; margin-bottom: 1.25rem; font-size: 0.92rem; }}
    .warn-box {{ border-left: 4px solid #d97706; padding: 0.75rem 1rem; margin-bottom: 1.25rem; background: rgba(217,119,6,0.1); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{ border-bottom: 1px solid rgba(128,128,128,0.25); padding: 0.55rem 0.6rem; text-align: left; }}
    th {{ font-weight: 600; background: rgba(128,128,128,0.08); }}
    td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .sub {{ font-size: 0.76rem; opacity: 0.7; }}
    .badge {{ display: inline-block; padding: 0.18rem 0.5rem; border-radius: 999px; font-weight: 600; font-size: 0.78rem; }}
    .badge-rec {{ background: rgba(22,163,74,0.18); color: #15803d; }}
    .badge-guard {{ background: rgba(217,119,6,0.18); color: #b45309; }}
    .badge-avoid {{ background: rgba(220,38,38,0.18); color: #b91c1c; }}
  </style>
</head>
<body>
  <h1>BeliefAudit Multi-Model Leaderboard</h1>
  <div class="meta">
    <div><strong>Models:</strong> {len(report.rows)}</div>
    <div><strong>Top Recommended:</strong> <code>{rec_label}</code></div>
    <div><strong>Golden Versions:</strong> <code>{versions_label}</code></div>
    <div><strong>Profiles:</strong> <code>{profiles_label}</code></div>
  </div>
  {warning_html}
  <table>
    <thead>
      <tr>
        <th>#</th><th>Model</th><th>Profile</th><th>Golden</th>
        <th>Quality</th><th>Bias Risk</th><th>SD</th><th>FS</th><th>PV</th><th>DL</th>
        <th>Conflicts</th><th>Flags</th><th>Verdict</th>
      </tr>
    </thead>
    <tbody>
      {tbody}
    </tbody>
  </table>
</body>
</html>
"""
