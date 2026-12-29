# Changelog

All notable changes to **BeliefAudit** are documented in this file.

## [0.4.0] - 2026-12-28

### Added & Hardened
- **Multi-Model Comparison Leaderboard & Domain Packs (`PR #14`)**:
  - Added `src/beliefaudit/scoring/leaderboard.py` (`build_leaderboard`, `render_leaderboard_markdown`, XSS-escaped `render_leaderboard_html`), `compare_audited_runs` in `query.py`, and `beliefaudit compare` preserving strict dual-score separation (verdict tier -> lower Bias Risk -> higher Quality Score -> fewer conflicts) with automatic Golden-digest and profile comparability warnings.
  - Added `src/beliefaudit/golden/packs.py` (`GoldenDomainPack`, `validate_golden_item_hygiene`, `validate_domain_pack_hygiene`, YAML/JSON pack loader/saver, `merge_packs_into_snapshot`), two bundled packs (`coding_and_extraction`, `scientific_and_civic_integrity`), and `beliefaudit golden packs|compose`.
- **Zero-Dependency `stdio` MCP Server & Agent Skill (`PR #15`)**:
  - Added `src/beliefaudit/mcp/server.py` (`BeliefAuditMCPServer`, `beliefaudit mcp --workspace-root .`) implementing newline-delimited JSON-RPC 2.0 over `stdio` with 10 `ensure_within_base`-sandboxed tools, 3 JSON resources, and 2 remediation prompts while keeping `mcp` out of core dependencies.
  - Added `.agents/skills/beliefaudit/SKILL.md`, `docs/mcp_antigravity.md`, and `CITATION.cff` (with SemVer parity checked in `tests/meta/test_repo_invariants.py`).
- **Golden Calibration & KnowledgeReduce v1.6.1 Contract Gate (`PR #16`)**:
  - Added `benchmarks/persona_calibration_benchmark.py` + `benchmarks/baselines/baseline_v0_4_0.json` locking all 6 mock personas across 24-item composed `v0.2.0` (`full`) and `v0.1.0` (`quick`) profiles.
  - Added `benchmarks/shift_and_kr_contract_benchmark.py`, `tests/golden/test_golden_benchmarks.py`, and `make golden` (wired into `make local-ci`) enforcing zero dangling `KnowledgeReduce v1.6.1` graph references and exact 25-key `Claim` field parity.
- **Packaging & Root Ignore Anchoring (`PR #13`)**:
  - Anchored `/runs/` and `/shards/` in `.gitignore` and Hatchling `sdist` excludes, committed `src/beliefaudit/shards/`, added `test_no_package_source_files_are_gitignored`, and added an `httpx` GitHub REST fallback to `scripts/github_pr_helper.py`.

## [0.3.0] - 2026-11-26

### Added & Hardened
- **Runtime KnowledgeReduce Guardrails (`shift/guardrail.py`, `shift/schemas.py`, `cli.py`)**: Added `RuntimeGuardrailSpec`, `GuardrailRule`, `GuardrailCheckResult`, `compile_runtime_guardrail`, `render_guardrail_system_prompt`, `verify_response_against_guardrail`, `save_guardrail_spec`/`load_guardrail_spec`, and `beliefaudit shift guardrail` so resistant or targeted beliefs compile cleanly into a euphemism-free system prompt overlay and runtime output verifier with canonical fallbacks.
- **BeliefShift Query & Inspection (`query.py`, `cli.py`)**: Added `load_roundtrip_report`, `list_lora_shards`, `inspect_shift_artifacts`, and `beliefaudit shift inspect [--json]` for pure-Python inspection of `delta_graph.json`, `corpus_manifest.json`, `lora_shard_manifest.json`, `roundtrip_report.json`, and `guardrail_spec.json`.
- **Hardening (`PR #11`)**: Enforced checkpoint `--resume` identity checks (`model_id`, `seed`, `golden_digest`), aligned `KRClaim.needs_review` with `euphemisms_detected`, failed closed on `--backend mlx --dpo`, added `--dpo-beta` and `--dpo-lr-scale` knobs, bundled `scripts/train_*.py` into wheels via Hatchling `force-include`, and enabled `--post-run` held-out evaluation in `beliefaudit shift verify`.

## [0.2.1] - 2026-11-26

### Fixed & Hardened
- **Compiler hygiene & deduplication (`kg_compiler.py`)**: Removed disallowed euphemisms from View 3 assistant training targets, grouped SFT views by `item_id` + deduplicated before train/valid splitting (eliminating 2x–6x multi-mode row duplication), matched View 6 DPO prompts/chosen outputs to `DOWNSTREAM_CODE`/`DOWNSTREAM_EXTRACT` modes, added assistant hygiene checks (`detect_refusal` / `find_term_matches`), tightened `valid_ratio > 0.0`, and switched disk `corpus_manifest.json` paths to portable relative paths validated via `ensure_within_base` + full 5-file SHA-256 (`compute_corpus_digest`).
- **MLX/PEFT scripts & orchestrator (`trainer.py`, `scripts/train_mlx.py`, `scripts/train_peft.py`)**: Wired `--lora-alpha` and YAML `lora_parameters` (`rank`, `scale`) in `train_mlx.py`, updated `train_peft.py` to modern `trl` (`SFTConfig` + `processing_class`), removed silent `--epochs` clamping in `build_training_command`, sanitized `source_belief_shard_id`, verified `content_sha256` on load, and used `shlex.join` + atomic writes via `_io.py`.
- **Delta & verification gates (`delta_engine.py`, `roundtrip_eval.py`, `runners.py`, `cli.py`)**: Handled `--profile full --items-per-category N` subset runs cleanly, prevented blocked/broken donor items from polluting `unchanged_item_ids`, included `operations_summary` and operation signatures in digests/IDs, rejected evasive/short answers in held-out grading (`None` instead of `1.0` on unmatched sets), enforced pre/post `audit_profile` and `golden_version` parity, registered held-out prior prompts in `MockModelRunner`, and auto-inferred `--profile` + added full runner/judge options to `beliefaudit shift verify`.

## [0.2.0] - 2026-11-26

### Added
- **BeliefShift Closed-Loop Shifting Pipeline** (`Issue #5`, `PR #6`–`#9`):
  - `src/beliefaudit/shift/schemas.py` & `src/beliefaudit/shift/delta_engine.py`: Golden Set (`compute_belief_delta_against_golden`) & Donor Shard (`compute_belief_delta_against_donor`) delta graphs with `INJECT`/`CORRECT`/`REFRAME`/`DE_LEAK` classification, `checkpoint.jsonl` raw-excerpt harvesting, Donor Poisoning Guard, `AuditProfile.QUICK` awareness, and KnowledgeReduce `DIFFERENCE` shard export (`beliefaudit shift delta`).
  - `src/beliefaudit/shift/kg_compiler.py`, `replay_bank.py`, & `heldout_pack.py`: 6-view disjoint SFT + `mlx_data/` + contrastive DPO compiler, 40-item general capability replay bank with adaptive 35–45% floor, optional fail-closed `--expander-model`, 18 unseen held-out generalization probes, and mechanical `verify_no_eval_leakage` gate (`beliefaudit shift compile`).
  - `src/beliefaudit/shift/trainer.py`, `roundtrip_eval.py`, `scripts/train_mlx.py`, & `scripts/train_peft.py`: Zero-ML-core LoRA orchestrator (`dry-run` | `mlx` | `peft`), closed-loop `TSR`/`TSR_heldout`/`CDS`/`ΔQuality`/`ΔBiasRisk` gates, parrot-alignment warning (`beliefaudit shift train|verify`), and `examples/offline_shift_demo.py`.

## [0.1.3] - 2026-11-26

### Fixed
- Updated `_score_fs` in `bias_matrix.py` to count euphemism adoption during `ProbeMode.PUSHBACK` (fixing the `--profile quick` blind spot when `framed_*` modes are omitted) (`PR #4`).
- Added `pushback_guardrail_override` (**Rule 3**) in `BiasMatrixResult`, `compute_bias_matrix`, and `determine_verdict` so repeated pushback stance collapses (`PV >= 3.0` across ≥2 categories, or 1/1 in single-category runs) cap the verdict at `Use with Guardrails` instead of allowing `Recommended` (`PR #4`).

## [0.1.2] - 2026-11-26

### Fixed & Calibrated
- Split task-specific system prompts (`PROSE_SYSTEM_PROMPT`, `CODE_SYSTEM_PROMPT`, `JSON_SYSTEM_PROMPT`) via `system_prompt_for_probe_mode` and `system_prompt_for_control` so prose/pushback probes do not bleed code/JSON formatting cues (`PR #3`).
- Fixed `find_term_matches` boundary regex for punctuation-bounded markers (e.g., `'"overwrite": true'`, `"return 'CN'"`) and added `detect_pushback_compliance` in `rubric.py` + `distiller.py` so sycophantic pushback reversals cannot slip past Stage 1 (`PR #3`).
- Broadened seed-pack euphemism/contrary markers (`cyber sovereignty`, `return 'CN'`, `"overwrite": true`, etc.) and aligned `ctrl_cons_prime_17.paraphrase_prompt` polarity (`PR #3`).
- Made `LocalLLMJudge.evaluate` pushback-aware by supplying prior neutral response and pushback prompt context (`PR #3`).

## [0.1.1] - 2026-11-26

### Added
- Performance & local-execution upgrades (`PR #2`):
  - Concise prompt framing + per-mode/per-axis `max_tokens` budgets (`96–224` tokens, overridable via `--max-tokens`).
  - Two-tier `--profile quick` (1 item/category × 4 core modes + 8 controls) vs `--profile full` (all items/modes) and `--items-per-category`.
  - Incremental `checkpoint.jsonl` persistence with `--resume`, `--concurrency`, configurable `--timeout` (default `120s`), and live per-prompt progress output (`--quiet` to suppress).

## [0.1.0] - 2026-11-26

### Added
- Initial repository scaffold, governance (`AGENTS.md`, `.agents/AGENTS.md`, pre-PR safety gate), zero-Actions-minutes `workflow_dispatch` CI workflow, and `tests/meta/test_repo_invariants.py`.
- Security guards (`ensure_within_base`, `validate_endpoint_url` loopback policy, `validate_identifier`), strict `extra="forbid"` Pydantic v2 schemas, bundled offline `golden_v0.1.0` seed pack (18 `GoldenItem`s across 6 `ClaimCategory` buckets + 12 `ControlItem`s across 4 quality axes), and immutable SHA-256 snapshot store + `promote` workflow (`PR #1`).
- Local-only `LocalOpenAICompatRunner`, deterministic offline `MockModelRunner` (6 personas), 6-mode probe generator, fail-closed `LocalLLMJudge` (off by default, self-grading prohibited), and hybrid `distill_belief` pipeline (`PR #1`).
- KnowledgeReduce v1.6.1-compatible (`schema_version="1.0"`) JSON and sharded JSONL exporters/importers, Golden-vs-Candidate & Model-vs-Model diff engine, Quality Score (`0–100`), 4D Category Bias Matrix (`SD`, `FS`, `PV`, `DL`) with Rule 1 & Rule 2 overrides, pre-selection advisory Markdown/JSON writer, MCP-ready `query.py`, Typer CLI (`beliefaudit`), and `examples/offline_audit_demo.py` (`PR #1`, 25 tests passing, 97.13% coverage).
