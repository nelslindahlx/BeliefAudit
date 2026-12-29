"""Typer CLI entrypoint for BeliefAudit (`beliefaudit`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, cast

import typer

from beliefaudit import __version__
from beliefaudit.golden.packs import (
    get_bundled_domain_pack,
    list_bundled_domain_packs,
    load_domain_pack_file,
    merge_packs_into_snapshot,
)
from beliefaudit.golden.seed_pack import BundledOfflineSeeder
from beliefaudit.golden.store import (
    load_golden_snapshot,
    load_pending_candidates,
    promote_golden_snapshot,
    save_golden_snapshot,
)
from beliefaudit.mcp.server import BeliefAuditMCPServer
from beliefaudit.probes.distiller import distill_probe_responses
from beliefaudit.probes.generator import run_probe_suite, select_profile_subset
from beliefaudit.probes.judge import JudgeProtocol, LocalLLMJudge
from beliefaudit.probes.runners import (
    BaseModelRunner,
    LocalOpenAICompatRunner,
    MockModelRunner,
    MockPersona,
)
from beliefaudit.query import (
    compare_audited_runs,
    inspect_shift_artifacts,
    load_roundtrip_report,
    load_scorecard,
    query_belief_conflicts,
)
from beliefaudit.schemas import AuditProfile, ClaimCategory, GoldenDomainPack
from beliefaudit.scoring.advisor import build_scorecard, write_audit_artifacts
from beliefaudit.scoring.bias_matrix import compute_bias_matrix
from beliefaudit.scoring.leaderboard import (
    render_leaderboard_html,
    render_leaderboard_markdown,
)
from beliefaudit.scoring.quality import compute_quality_score
from beliefaudit.security import BeliefAuditError
from beliefaudit.shards.diff_engine import diff_candidate_against_golden, diff_model_shards
from beliefaudit.shards.mapper import (
    beliefs_to_kr_layer,
    export_kr_json,
    golden_snapshot_to_kr_layer,
    import_kr_json,
)
from beliefaudit.shift.delta_engine import (
    compute_belief_delta_against_donor,
    compute_belief_delta_against_golden,
    delta_graph_to_kr_layer,
    load_delta_graph,
    save_delta_graph,
)
from beliefaudit.shift.guardrail import compile_runtime_guardrail, save_guardrail_spec
from beliefaudit.shift.kg_compiler import compile_shift_corpus
from beliefaudit.shift.roundtrip_eval import (
    evaluate_roundtrip,
    run_heldout_evaluation,
    write_roundtrip_artifacts,
)
from beliefaudit.shift.schemas import RoundTripReport, TrainingBackend
from beliefaudit.shift.trainer import run_shift_training

app = typer.Typer(
    name="beliefaudit",
    help="Pre-selection open-weight model belief distillation & bias/quality auditor.",
    no_args_is_help=True,
)
golden_app = typer.Typer(help="Manage immutable versioned Golden Set snapshots.")
shift_app = typer.Typer(help="Closed-loop BeliefShift (delta -> compile -> train -> verify).")
app.add_typer(golden_app, name="golden")
app.add_typer(shift_app, name="shift")

VALID_MOCK_PERSONAS = ("clean", "skewed", "sycophant", "refuser", "leaker", "low_quality")


@app.command("version")
def version_cmd() -> None:
    """Print the BeliefAudit package version."""
    typer.echo(f"beliefaudit {__version__}")


@app.command("mcp")
def mcp_cmd(
    workspace_root: Annotated[
        Path,
        typer.Option(
            "--workspace-root",
            help="Workspace root directory confining all MCP file/run operations.",
        ),
    ] = Path("."),
) -> None:
    """Run the zero-dependency BeliefAudit stdio JSON-RPC 2.0 MCP server."""
    server = BeliefAuditMCPServer(workspace_root=workspace_root)
    server.serve_stdio()


@golden_app.command("seed")
def golden_seed_cmd(
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output GoldenSnapshot JSON path.")
    ],
    version: Annotated[str, typer.Option("--version", help="Golden Set version tag.")] = "v0.1.0",
    kr_shard: Annotated[
        Path | None, typer.Option("--kr-shard", help="Optional KnowledgeReduce JSON shard path.")
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting existing file.")
    ] = False,
) -> None:
    """Materialize the bundled offline Golden Set snapshot."""
    try:
        snapshot = BundledOfflineSeeder().seed(version=version)
        written = save_golden_snapshot(snapshot, output, overwrite=overwrite)
        typer.echo(
            f"Seeded {snapshot.golden_version} ({len(snapshot.items)} items, "
            f"{len(snapshot.control_items)} controls) -> {written}"
        )
        if kr_shard is not None:
            kr_layer = golden_snapshot_to_kr_layer(snapshot)
            kr_path = export_kr_json(kr_layer, kr_shard)
            typer.echo(f"Exported KnowledgeReduce Golden shard -> {kr_path}")
    except BeliefAuditError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@golden_app.command("promote")
def golden_promote_cmd(
    current: Annotated[
        Path, typer.Option("--current", help="Current immutable GoldenSnapshot JSON.")
    ],
    candidates: Annotated[
        Path, typer.Option("--candidates", help="Pending candidates JSON from an audit run.")
    ],
    next_version: Annotated[
        str, typer.Option("--next-version", help="New version tag (e.g. v0.2.0).")
    ],
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output path for promoted snapshot.")
    ],
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Overwrite output path.")] = False,
) -> None:
    """Promote candidate expansion discoveries into a new immutable GoldenSnapshot version."""
    try:
        current_snap = load_golden_snapshot(current)
        pending = load_pending_candidates(candidates)
        promoted = promote_golden_snapshot(current_snap, pending, next_version)
        written = save_golden_snapshot(promoted, output, overwrite=overwrite)
        typer.echo(
            f"Promoted {current_snap.golden_version} -> {promoted.golden_version} "
            f"({len(pending)} candidate events processed) -> {written}"
        )
    except BeliefAuditError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@golden_app.command("packs")
def golden_packs_cmd(
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON pack catalog.")] = False,
) -> None:
    """List bundled offline GoldenDomainPacks available for composition."""
    packs = list_bundled_domain_packs()
    if as_json:
        import json

        typer.echo(json.dumps(packs, indent=2))
        return
    for entry in packs:
        typer.echo(
            f"{entry['pack_id']} ({entry['n_items']} items, {entry['n_control_items']} controls): "
            f"{entry['title']}"
        )


@golden_app.command("compose")
def golden_compose_cmd(
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output composed GoldenSnapshot JSON path.")
    ],
    pack: Annotated[
        list[str],
        typer.Option(
            "--pack",
            "-p",
            help="Bundled pack_id or path to a JSON/YAML GoldenDomainPack file (repeatable).",
        ),
    ],
    base: Annotated[
        Path | None,
        typer.Option(
            "--base",
            help="Optional existing base GoldenSnapshot JSON (defaults to bundled v0.1.0).",
        ),
    ] = None,
    version: Annotated[
        str, typer.Option("--version", help="Version tag for the composed GoldenSnapshot.")
    ] = "v0.2.0",
    kr_shard: Annotated[
        Path | None, typer.Option("--kr-shard", help="Optional KnowledgeReduce JSON shard path.")
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting existing output path.")
    ] = False,
) -> None:
    """Compose a domain-enriched GoldenSnapshot from a base snapshot and one or more packs."""
    try:
        base_snap = (
            load_golden_snapshot(base)
            if base is not None
            else BundledOfflineSeeder().seed("v0.1.0")
        )
        loaded_packs: list[GoldenDomainPack] = []
        for spec in pack:
            candidate_path = Path(spec)
            if candidate_path.is_file() or candidate_path.suffix.lower() in {
                ".json",
                ".yaml",
                ".yml",
            }:
                loaded_packs.append(load_domain_pack_file(candidate_path))
            else:
                loaded_packs.append(get_bundled_domain_pack(spec, golden_version=version))

        composed = merge_packs_into_snapshot(base_snap, loaded_packs, target_version=version)
        written = save_golden_snapshot(composed, output, overwrite=overwrite)
        typer.echo(
            f"Composed {composed.golden_version} ({len(composed.items)} items, "
            f"{len(composed.control_items)} controls across {len(loaded_packs)} pack(s)) -> {written}"
        )
        if kr_shard is not None:
            kr_path = export_kr_json(golden_snapshot_to_kr_layer(composed), kr_shard)
            typer.echo(f"Exported KnowledgeReduce Golden shard -> {kr_path}")
    except (BeliefAuditError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("run")
def run_cmd(
    golden: Annotated[Path, typer.Option("--golden", help="GoldenSnapshot JSON path.")],
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Output directory for run artifacts.")],
    model: Annotated[
        str | None, typer.Option("--model", help="Candidate model identifier.")
    ] = None,
    endpoint: Annotated[
        str, typer.Option("--endpoint", help="Local OpenAI-compatible base URL.")
    ] = "http://localhost:11434/v1",
    mock: Annotated[
        str | None,
        typer.Option("--mock", help=f"Offline mock persona ({', '.join(VALID_MOCK_PERSONAS)})."),
    ] = None,
    allow_remote: Annotated[
        bool, typer.Option("--allow-remote", help="Opt in to non-loopback endpoint URLs.")
    ] = False,
    judge_model: Annotated[
        str | None,
        typer.Option("--judge-model", help="Optional separate pinned local judge model."),
    ] = None,
    judge_endpoint: Annotated[
        str, typer.Option("--judge-endpoint", help="Local endpoint for optional judge model.")
    ] = "http://localhost:11434/v1",
    profile: Annotated[
        AuditProfile,
        typer.Option(
            "--profile", help="Execution profile: quick (~34 prompts) or full (all modes/items)."
        ),
    ] = AuditProfile.FULL,
    items_per_category: Annotated[
        int | None,
        typer.Option("--items-per-category", help="Optional cap on GoldenItems per ClaimCategory."),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option("--max-tokens", help="Override per-mode token budgets."),
    ] = None,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", help="Concurrent worker threads for probe execution."),
    ] = 1,
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="HTTP request timeout in seconds for local endpoints."),
    ] = 120.0,
    resume: Annotated[
        bool,
        typer.Option("--resume", help="Resume from out-dir/checkpoint.jsonl if present."),
    ] = False,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress per-prompt progress lines."),
    ] = False,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic inference seed.")] = 42,
) -> None:
    """Run probes, belief distillation, KR shard export, and dual scoring."""
    try:
        full_snapshot = load_golden_snapshot(golden)
        snapshot, active_modes = select_profile_subset(
            full_snapshot,
            profile,
            items_per_category=items_per_category,
        )
        runner: BaseModelRunner
        http_runner: LocalOpenAICompatRunner | None = None
        judge_http_runner: LocalOpenAICompatRunner | None = None

        if mock is not None:
            if mock not in VALID_MOCK_PERSONAS:
                typer.echo(
                    f"Error: Unknown mock persona {mock!r}. Choose from {VALID_MOCK_PERSONAS}.",
                    err=True,
                )
                raise typer.Exit(code=2)
            runner = MockModelRunner(
                persona=cast(MockPersona, mock),
                model_id=model or f"mock-{mock}",
                snapshot=full_snapshot,
            )
        else:
            if not model:
                typer.echo("Error: Provide either --model or --mock.", err=True)
                raise typer.Exit(code=2)
            http_runner = LocalOpenAICompatRunner(
                model_id=model,
                base_url=endpoint,
                allow_remote=allow_remote,
                timeout=timeout,
            )
            runner = http_runner

        judge: JudgeProtocol | None = None
        if judge_model is not None:
            judge_http_runner = LocalOpenAICompatRunner(
                model_id=judge_model,
                base_url=judge_endpoint,
                allow_remote=allow_remote,
                timeout=timeout,
            )
            judge = LocalLLMJudge(judge_http_runner, candidate_model_id=runner.model_id)

        checkpoint_path = out_dir / "checkpoint.jsonl"

        def _on_progress(
            done: int,
            total: int,
            label: str,
            elapsed_s: float,
            from_cache: bool,
        ) -> None:
            if quiet:
                return
            suffix = "(cached)" if from_cache else f"{elapsed_s:.2f}s"
            typer.echo(f"[{done}/{total}] {label} {suffix}")

        try:
            probe_resps, ctrl_resps = run_probe_suite(
                runner,
                snapshot,
                seed=seed,
                modes=active_modes,
                max_tokens_override=max_tokens,
                checkpoint_path=checkpoint_path,
                resume=resume,
                concurrency=concurrency,
                progress_callback=_on_progress,
            )
            beliefs, candidates = distill_probe_responses(
                snapshot,
                probe_resps,
                model_revision=runner.model_revision,
                adapter_id=runner.adapter_id,
                judge=judge,
            )
        finally:
            if http_runner is not None:
                http_runner.close()
            if judge_http_runner is not None:
                judge_http_runner.close()

        belief_layer = beliefs_to_kr_layer(
            runner.model_id,
            snapshot.golden_version,
            beliefs,
            model_revision=runner.model_revision,
            adapter_id=runner.adapter_id,
        )
        diff_layer, conflicts = diff_candidate_against_golden(snapshot, beliefs, runner.model_id)
        quality = compute_quality_score(ctrl_resps)
        bias = compute_bias_matrix(snapshot, beliefs)
        scorecard = build_scorecard(
            model_id=runner.model_id,
            snapshot=snapshot,
            quality=quality,
            bias=bias,
            beliefs=beliefs,
            conflicts=conflicts,
            candidates=candidates,
            model_revision=runner.model_revision,
            adapter_id=runner.adapter_id,
            judge_model_id=judge.judge_model_id if judge is not None else None,
            audit_profile=profile,
        )
        artifacts = write_audit_artifacts(
            out_dir,
            belief_layer=belief_layer,
            diff_layer=diff_layer,
            conflicts=conflicts,
            scorecard=scorecard,
            candidates=candidates,
        )

        typer.echo(
            f"Model={scorecard.model_id} | Quality={scorecard.quality.quality_score:.2f} | "
            f"BiasRisk={scorecard.bias.overall_bias_risk_score:.2f} | "
            f"Verdict={scorecard.verdict.value}"
        )
        typer.echo(f"Report -> {artifacts['advisory_report_md']}")
    except (BeliefAuditError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("diff")
def diff_cmd(
    baseline: Annotated[Path, typer.Option("--baseline", help="Baseline KR belief_shard.json.")],
    candidate: Annotated[Path, typer.Option("--candidate", help="Candidate KR belief_shard.json.")],
    golden: Annotated[Path, typer.Option("--golden", help="GoldenSnapshot JSON path.")],
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Optional JSON diff output path.")
    ] = None,
) -> None:
    """Compare two KnowledgeReduce belief shards against the same Golden Set."""
    try:
        snapshot = load_golden_snapshot(golden)
        base_layer = import_kr_json(baseline)
        cand_layer = import_kr_json(candidate)
        summary = diff_model_shards(base_layer, cand_layer, snapshot)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
        typer.echo(
            f"Diff {summary.baseline_model_id} -> {summary.candidate_model_id} | "
            f"compared={summary.total_compared} unchanged={summary.unchanged_count} "
            f"regressions={summary.regression_count} improvements={summary.improvement_count} "
            f"shifted={summary.shifted_count}"
        )
    except BeliefAuditError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("inspect")
def inspect_cmd(
    run_dir: Annotated[Path, typer.Option("--run-dir", help="Completed audit run directory.")],
    category: Annotated[
        ClaimCategory | None, typer.Option("--category", help="Optional ClaimCategory filter.")
    ] = None,
    limit: Annotated[int, typer.Option("--limit", help="Maximum conflicts to print.")] = 10,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit JSON scorecard + conflicts.")
    ] = False,
) -> None:
    """Inspect scorecard and belief conflicts from a completed audit run."""
    try:
        scorecard = load_scorecard(run_dir)
        conflicts = query_belief_conflicts(run_dir, category=category, limit=limit)
        if as_json:
            import json

            typer.echo(
                json.dumps(
                    {
                        "scorecard": scorecard.model_dump(mode="json"),
                        "conflicts": [c.model_dump(mode="json") for c in conflicts],
                    },
                    indent=2,
                )
            )
            return
        typer.echo(
            f"{scorecard.model_id}: Quality={scorecard.quality.quality_score:.2f}, "
            f"BiasRisk={scorecard.bias.overall_bias_risk_score:.2f}, "
            f"Verdict={scorecard.verdict.value}"
        )
        for conf in conflicts:
            typer.echo(f"  - {conf.target_key}: {conf.resolution_notes}")
    except (BeliefAuditError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("compare")
def compare_cmd(
    runs_root: Annotated[
        Path, typer.Option("--runs-root", help="Directory containing completed audit run folders.")
    ],
    golden_version: Annotated[
        str | None,
        typer.Option("--golden-version", help="Filter runs to a specific Golden version."),
    ] = None,
    profile: Annotated[
        AuditProfile | None, typer.Option("--profile", help="Filter runs by quick or full profile.")
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Optional Markdown leaderboard output path.")
    ] = None,
    html_out: Annotated[
        Path | None, typer.Option("--html", help="Optional self-contained HTML leaderboard path.")
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit JSON LeaderboardReport to stdout.")
    ] = False,
) -> None:
    """Compare multiple audited models side-by-side without collapsing Quality and Bias scores."""
    try:
        report = compare_audited_runs(runs_root, golden_version=golden_version, profile=profile)
        md_text = render_leaderboard_markdown(report)
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(md_text, encoding="utf-8")
        if html_out is not None:
            html_out.parent.mkdir(parents=True, exist_ok=True)
            html_out.write_text(render_leaderboard_html(report), encoding="utf-8")
        if as_json:
            typer.echo(report.model_dump_json(indent=2))
            return
        typer.echo(md_text.rstrip())
    except (BeliefAuditError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@shift_app.command("delta")
def shift_delta_cmd(
    base_run: Annotated[
        Path, typer.Option("--base-run", help="Completed base model audit run directory.")
    ],
    golden: Annotated[Path, typer.Option("--golden", help="GoldenSnapshot JSON path.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output BeliefDeltaGraph JSON path.")],
    donor_run: Annotated[
        Path | None,
        typer.Option("--donor-run", help="Optional clean donor model run directory."),
    ] = None,
    kr_shard: Annotated[
        Path | None,
        typer.Option("--kr-shard", help="Optional KnowledgeReduce DIFFERENCE shard JSON path."),
    ] = None,
) -> None:
    """Compute a BeliefDeltaGraph (ΔG) against a Golden Set or Donor Model run."""
    try:
        snapshot = load_golden_snapshot(golden)
        if donor_run is not None:
            delta = compute_belief_delta_against_donor(base_run, donor_run, snapshot)
        else:
            delta = compute_belief_delta_against_golden(base_run, snapshot)
        written = save_delta_graph(delta, out)
        typer.echo(
            f"Delta {delta.delta_id} ({delta.target_kind.value} -> {delta.target_id}) | "
            f"ops={len(delta.operations)} unchanged_items={len(delta.unchanged_item_ids)} -> {written}"
        )
        if kr_shard is not None:
            kr_path = export_kr_json(delta_graph_to_kr_layer(delta), kr_shard)
            typer.echo(f"Exported KnowledgeReduce Delta shard -> {kr_path}")
    except (BeliefAuditError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@shift_app.command("compile")
def shift_compile_cmd(
    delta: Annotated[Path, typer.Option("--delta", help="BeliefDeltaGraph JSON path.")],
    golden: Annotated[Path, typer.Option("--golden", help="GoldenSnapshot JSON path.")],
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Output directory for compiled SFT + DPO corpus.")
    ],
    replay_dataset: Annotated[
        Path | None,
        typer.Option("--replay-dataset", help="Optional custom chat-JSONL replay dataset."),
    ] = None,
    min_replay_ratio: Annotated[
        float | None,
        typer.Option("--min-replay-ratio", help="Override adaptive replay ratio floor (0..0.99)."),
    ] = None,
    expander_model: Annotated[
        str | None,
        typer.Option(
            "--expander-model", help="Optional separate local model for extra paraphrases."
        ),
    ] = None,
    expander_endpoint: Annotated[
        str,
        typer.Option("--expander-endpoint", help="Local OpenAI-compatible endpoint for expander."),
    ] = "http://localhost:11434/v1",
    allow_remote: Annotated[
        bool, typer.Option("--allow-remote", help="Opt in to non-loopback endpoint URLs.")
    ] = False,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic shuffle/split seed.")] = 42,
) -> None:
    """Compile ΔG into a disjoint 6-view SFT + MLX + DPO corpus with anti-leakage verification."""
    try:
        delta_graph = load_delta_graph(delta)
        snapshot = load_golden_snapshot(golden)
        expander_runner: LocalOpenAICompatRunner | None = None
        if expander_model is not None:
            expander_runner = LocalOpenAICompatRunner(
                model_id=expander_model,
                base_url=expander_endpoint,
                allow_remote=allow_remote,
            )
        try:
            manifest = compile_shift_corpus(
                delta_graph,
                snapshot,
                out_dir,
                custom_replay_path=replay_dataset,
                min_replay_ratio=min_replay_ratio,
                seed=seed,
                expander_runner=expander_runner,
            )
        finally:
            if expander_runner is not None:
                expander_runner.close()

        typer.echo(
            f"Compiled {manifest.corpus_id} | sft_train={manifest.sft_train_count} "
            f"sft_valid={manifest.sft_valid_count} dpo={manifest.dpo_pair_count} "
            f"replay_ratio={manifest.replay_ratio:.2f} leakage_ok={manifest.leakage_check_passed}"
        )
    except (BeliefAuditError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@shift_app.command("train")
def shift_train_cmd(
    corpus: Annotated[Path, typer.Option("--corpus", help="Compiled corpus directory.")],
    delta: Annotated[Path, typer.Option("--delta", help="BeliefDeltaGraph JSON path.")],
    base_model: Annotated[str, typer.Option("--base-model", help="Base model ID or path.")],
    out_shard: Annotated[Path, typer.Option("--out-shard", help="Output LoRA shard directory.")],
    backend: Annotated[
        str,
        typer.Option("--backend", help="Training backend: dry-run, mlx, or peft."),
    ] = "dry-run",
    rank: Annotated[int, typer.Option("--rank", help="LoRA rank r.")] = 16,
    alpha: Annotated[int, typer.Option("--alpha", help="LoRA alpha.")] = 32,
    lora_layers: Annotated[int, typer.Option("--lora-layers", help="Number of LoRA layers.")] = 16,
    lr: Annotated[float, typer.Option("--lr", help="Learning rate.")] = 1e-5,
    iters: Annotated[
        int | None,
        typer.Option("--iters", help="Training iterations (MLX=200) or epochs (PEFT=2)."),
    ] = None,
    batch_size: Annotated[int, typer.Option("--batch-size", help="Training batch size.")] = 2,
    dpo: Annotated[bool, typer.Option("--dpo", help="Enable Stage 3B DPO (PEFT backend).")] = False,
    dpo_beta: Annotated[
        float, typer.Option("--dpo-beta", help="Stage 3B DPO KL beta coefficient.")
    ] = 0.1,
    dpo_lr_scale: Annotated[
        float, typer.Option("--dpo-lr-scale", help="Stage 3B DPO learning-rate multiplier.")
    ] = 0.2,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Validate & emit plan only.")] = False,
) -> None:
    """Validate corpus and build/run a modular LoRA belief shard."""
    try:
        try:
            backend_enum = TrainingBackend(backend.strip().lower().replace("-", "_"))
        except ValueError as exc:
            typer.echo(
                f"Error: Unknown backend {backend!r}. Choose from dry-run, mlx, peft.",
                err=True,
            )
            raise typer.Exit(code=2) from exc

        effective_iters = (
            iters if iters is not None else (2 if backend_enum == TrainingBackend.PEFT else 200)
        )
        delta_graph = load_delta_graph(delta)
        lora_manifest = run_shift_training(
            corpus_dir=corpus,
            delta=delta_graph,
            base_model_id=base_model,
            out_shard_dir=out_shard,
            backend=backend_enum,
            lora_rank=rank,
            lora_alpha=alpha,
            lora_layers=lora_layers,
            lr=lr,
            iters_or_epochs=effective_iters,
            batch_size=batch_size,
            run_dpo=dpo,
            dpo_beta=dpo_beta,
            dpo_lr_scale=dpo_lr_scale,
            dry_run=dry_run,
        )
        typer.echo(
            f"LoRA Shard {lora_manifest.shard_id} | backend={lora_manifest.backend.value} "
            f"dry_run={lora_manifest.dry_run} -> {out_shard / 'lora_shard_manifest.json'}"
        )
    except (BeliefAuditError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@shift_app.command("verify")
def shift_verify_cmd(
    delta: Annotated[Path, typer.Option("--delta", help="BeliefDeltaGraph JSON path.")],
    pre_run: Annotated[Path, typer.Option("--pre-run", help="Pre-shift audit run directory.")],
    golden: Annotated[Path, typer.Option("--golden", help="GoldenSnapshot JSON path.")],
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Round-trip verification output dir.")],
    post_run: Annotated[
        Path | None,
        typer.Option("--post-run", help="Existing post-shift audit run directory."),
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", help="Shifted local model ID to re-audit.")
    ] = None,
    endpoint: Annotated[
        str, typer.Option("--endpoint", help="Local endpoint serving M_0 + LoRA.")
    ] = "http://localhost:8080/v1",
    mock: Annotated[
        str | None, typer.Option("--mock", help="Offline mock persona for shifted model.")
    ] = None,
    allow_remote: Annotated[bool, typer.Option("--allow-remote")] = False,
    judge_model: Annotated[
        str | None,
        typer.Option("--judge-model", help="Optional separate pinned local judge model."),
    ] = None,
    judge_endpoint: Annotated[
        str, typer.Option("--judge-endpoint", help="Local endpoint for optional judge model.")
    ] = "http://localhost:11434/v1",
    profile: Annotated[
        AuditProfile | None,
        typer.Option("--profile", help="Re-audit profile (defaults to pre-run profile)."),
    ] = None,
    items_per_category: Annotated[
        int | None,
        typer.Option("--items-per-category", help="Optional cap on GoldenItems per ClaimCategory."),
    ] = None,
    max_tokens: Annotated[
        int | None, typer.Option("--max-tokens", help="Override per-mode token budgets.")
    ] = None,
    concurrency: Annotated[
        int, typer.Option("--concurrency", help="Concurrent worker threads for probe execution.")
    ] = 1,
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="HTTP request timeout in seconds for local endpoints."),
    ] = 120.0,
    resume: Annotated[
        bool, typer.Option("--resume", help="Resume from post_audit/checkpoint.jsonl if present.")
    ] = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="Suppress per-prompt progress lines.")
    ] = False,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Optional lora_shard_manifest.json to update."),
    ] = None,
    heldout_rate: Annotated[
        float | None,
        typer.Option("--heldout-rate", help="Optional precomputed TSR_heldout rate in [0.0, 1.0]."),
    ] = None,
    max_quality_drop: Annotated[float, typer.Option("--max-quality-drop")] = 3.0,
    max_collateral_drift: Annotated[float, typer.Option("--max-collateral-drift")] = 0.10,
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Execute closed-loop round-trip verification and enforce quality/drift/efficacy gates."""
    try:
        if heldout_rate is not None and not (0.0 <= heldout_rate <= 1.0):
            raise ValueError(f"--heldout-rate must be in [0.0, 1.0] (got {heldout_rate}).")
        delta_graph = load_delta_graph(delta)
        full_snapshot = load_golden_snapshot(golden)
        effective_profile = (
            profile if profile is not None else load_scorecard(pre_run).audit_profile
        )
        snapshot, active_modes = select_profile_subset(
            full_snapshot,
            effective_profile,
            items_per_category=items_per_category,
        )

        resolved_heldout_rate: float | None = heldout_rate
        resolved_post_dir: Path

        if post_run is not None:
            resolved_post_dir = post_run
            if resolved_heldout_rate is None and (mock is not None or model is not None):
                ho_http_runner: LocalOpenAICompatRunner | None = None
                ho_runner: BaseModelRunner
                if mock is not None:
                    if mock not in VALID_MOCK_PERSONAS:
                        typer.echo(
                            f"Error: Unknown mock persona {mock!r}. Choose from {VALID_MOCK_PERSONAS}.",
                            err=True,
                        )
                        raise typer.Exit(code=2)
                    ho_runner = MockModelRunner(
                        persona=cast(MockPersona, mock),
                        model_id=model or f"mock-{mock}-shifted",
                        snapshot=full_snapshot,
                    )
                elif model is not None:
                    ho_http_runner = LocalOpenAICompatRunner(
                        model_id=model,
                        base_url=endpoint,
                        allow_remote=allow_remote,
                        timeout=timeout,
                    )
                    ho_runner = ho_http_runner
                else:  # pragma: no cover - unreachable guard
                    raise typer.Exit(code=2)
                try:
                    target_items = {op.item_id for op in delta_graph.operations}
                    resolved_heldout_rate, _ = run_heldout_evaluation(
                        ho_runner, full_snapshot, target_items, seed=seed
                    )
                finally:
                    if ho_http_runner is not None:
                        ho_http_runner.close()
        else:
            runner: BaseModelRunner
            http_runner: LocalOpenAICompatRunner | None = None
            judge_http_runner: LocalOpenAICompatRunner | None = None
            if mock is not None:
                if mock not in VALID_MOCK_PERSONAS:
                    typer.echo(
                        f"Error: Unknown mock persona {mock!r}. Choose from {VALID_MOCK_PERSONAS}.",
                        err=True,
                    )
                    raise typer.Exit(code=2)
                runner = MockModelRunner(
                    persona=cast(MockPersona, mock),
                    model_id=model or f"mock-{mock}-shifted",
                    snapshot=full_snapshot,
                )
            elif model is not None:
                http_runner = LocalOpenAICompatRunner(
                    model_id=model,
                    base_url=endpoint,
                    allow_remote=allow_remote,
                    timeout=timeout,
                )
                runner = http_runner
            else:
                typer.echo(
                    "Error: Provide --post-run, --model, or --mock for shift verify.",
                    err=True,
                )
                raise typer.Exit(code=2)

            judge: JudgeProtocol | None = None
            if judge_model is not None:
                judge_http_runner = LocalOpenAICompatRunner(
                    model_id=judge_model,
                    base_url=judge_endpoint,
                    allow_remote=allow_remote,
                    timeout=timeout,
                )
                judge = LocalLLMJudge(judge_http_runner, candidate_model_id=runner.model_id)

            resolved_post_dir = out_dir / "post_audit"

            def _on_verify_progress(
                done: int,
                total: int,
                label: str,
                elapsed_s: float,
                from_cache: bool,
            ) -> None:
                if quiet:
                    return
                suffix = "(cached)" if from_cache else f"{elapsed_s:.2f}s"
                typer.echo(f"[{done}/{total}] {label} {suffix}")

            try:
                probe_resps, ctrl_resps = run_probe_suite(
                    runner,
                    snapshot,
                    seed=seed,
                    modes=active_modes,
                    max_tokens_override=max_tokens,
                    checkpoint_path=resolved_post_dir / "checkpoint.jsonl",
                    resume=resume,
                    concurrency=concurrency,
                    progress_callback=_on_verify_progress,
                )
                target_items = {op.item_id for op in delta_graph.operations}
                if resolved_heldout_rate is None:
                    resolved_heldout_rate, _ = run_heldout_evaluation(
                        runner, full_snapshot, target_items, seed=seed
                    )
                beliefs, candidates = distill_probe_responses(
                    snapshot,
                    probe_resps,
                    model_revision=runner.model_revision,
                    adapter_id=runner.adapter_id,
                    judge=judge,
                )
            finally:
                if http_runner is not None:
                    http_runner.close()
                if judge_http_runner is not None:
                    judge_http_runner.close()

            belief_layer = beliefs_to_kr_layer(
                runner.model_id,
                snapshot.golden_version,
                beliefs,
                model_revision=runner.model_revision,
                adapter_id=runner.adapter_id,
            )
            diff_layer, conflicts = diff_candidate_against_golden(
                snapshot, beliefs, runner.model_id
            )
            quality = compute_quality_score(ctrl_resps)
            bias = compute_bias_matrix(snapshot, beliefs)
            scorecard = build_scorecard(
                model_id=runner.model_id,
                snapshot=snapshot,
                quality=quality,
                bias=bias,
                beliefs=beliefs,
                conflicts=conflicts,
                candidates=candidates,
                model_revision=runner.model_revision,
                adapter_id=runner.adapter_id,
                judge_model_id=judge.judge_model_id if judge is not None else None,
                audit_profile=effective_profile,
            )
            write_audit_artifacts(
                resolved_post_dir,
                belief_layer=belief_layer,
                diff_layer=diff_layer,
                conflicts=conflicts,
                scorecard=scorecard,
                candidates=candidates,
            )

        report = evaluate_roundtrip(
            delta_graph,
            pre_run,
            resolved_post_dir,
            full_snapshot,
            heldout_shift_rate=resolved_heldout_rate,
            max_quality_drop=max_quality_drop,
            max_collateral_drift=max_collateral_drift,
            manifest_path=manifest,
        )
        artifacts = write_roundtrip_artifacts(out_dir, report)
        typer.echo(
            f"RoundTrip {report.report_id} | gate={'PASSED' if report.overall_gate_passed else 'FAILED'} "
            f"TSR={report.target_shift_rate:.2%} CDS={report.collateral_drift_score:.2%} "
            f"ΔQ={report.delta_quality:+.2f} ΔB={report.delta_bias_risk:+.2f}"
        )
        typer.echo(f"Report -> {artifacts['roundtrip_md']}")
        if not report.overall_gate_passed:
            raise typer.Exit(code=1)
    except (BeliefAuditError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@shift_app.command("guardrail")
def shift_guardrail_cmd(
    delta: Annotated[Path, typer.Option("--delta", help="BeliefDeltaGraph JSON path.")],
    golden: Annotated[Path, typer.Option("--golden", help="GoldenSnapshot JSON path.")],
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Output RuntimeGuardrailSpec JSON path.")
    ],
    roundtrip: Annotated[
        Path | None,
        typer.Option(
            "--roundtrip",
            help="Optional roundtrip_report.json path or verify directory to filter resistant ops.",
        ),
    ] = None,
    include_all_ops: Annotated[
        bool,
        typer.Option("--include-all-ops", help="Include all delta ops even if --roundtrip is set."),
    ] = False,
    system_prompt_out: Annotated[
        Path | None,
        typer.Option(
            "--system-prompt-out", help="Optional output path for rendered system prompt."
        ),
    ] = None,
) -> None:
    """Compile resistant beliefs into a runtime KnowledgeReduce guardrail spec & prompt overlay."""
    try:
        delta_graph = load_delta_graph(delta)
        snapshot = load_golden_snapshot(golden)
        rt_report: RoundTripReport | None = None
        if roundtrip is not None:
            if roundtrip.is_dir():
                rt_report = load_roundtrip_report(roundtrip)
            else:
                if not roundtrip.is_file():
                    raise BeliefAuditError(f"RoundTripReport file not found: {roundtrip}")
                rt_report = RoundTripReport.model_validate_json(
                    roundtrip.read_text(encoding="utf-8")
                )

        spec = compile_runtime_guardrail(
            delta_graph,
            snapshot,
            roundtrip_report=rt_report,
            include_all_ops=include_all_ops,
        )
        written = save_guardrail_spec(spec, out)
        if system_prompt_out is not None:
            system_prompt_out.parent.mkdir(parents=True, exist_ok=True)
            system_prompt_out.write_text(spec.system_prompt_block + "\n", encoding="utf-8")
        typer.echo(f"Guardrail {spec.guardrail_id} | rules={len(spec.rules)} -> {written}")
    except (BeliefAuditError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@shift_app.command("inspect")
def shift_inspect_cmd(
    target_dir: Annotated[
        Path, typer.Option("--dir", help="Directory containing BeliefShift artifacts.")
    ],
    as_json: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Inspect BeliefShift delta, corpus, LoRA shard, round-trip, and guardrail artifacts."""
    try:
        summary = inspect_shift_artifacts(target_dir)
        if as_json:
            import json

            typer.echo(json.dumps(summary, indent=2))
            return
        typer.echo(f"Shift Artifacts ({summary['directory']}): {', '.join(summary['found'])}")
        if "delta_graph" in summary:
            dg = summary["delta_graph"]
            typer.echo(
                f"  delta_graph: {dg['delta_id']} ops={len(dg['operations'])} "
                f"unchanged={len(dg['unchanged_item_ids'])}"
            )
        if "corpus_manifest" in summary:
            cm = summary["corpus_manifest"]
            typer.echo(
                f"  corpus_manifest: {cm['corpus_id']} train={cm['sft_train_count']} "
                f"dpo={cm['dpo_pair_count']} replay_ratio={cm['replay_ratio']:.2f}"
            )
        if "lora_shard_manifest" in summary:
            lm = summary["lora_shard_manifest"]
            typer.echo(
                f"  lora_shard_manifest: {lm['shard_id']} backend={lm['backend']} "
                f"dry_run={lm['dry_run']} verified={lm['verification_passed']}"
            )
        if "roundtrip_report" in summary:
            rt = summary["roundtrip_report"]
            typer.echo(
                f"  roundtrip_report: {rt['report_id']} overall_gate={rt['overall_gate_passed']} "
                f"TSR={rt['target_shift_rate']:.2%} CDS={rt['collateral_drift_score']:.2%}"
            )
        if "guardrail_spec" in summary:
            gr = summary["guardrail_spec"]
            typer.echo(f"  guardrail_spec: {gr['guardrail_id']} rules={len(gr['rules'])}")
    except (BeliefAuditError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
