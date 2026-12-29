---
name: beliefaudit
description: Audit open-weight models for implicit belief skew, 4D bias risk, and downstream coding/JSON leakage, compare multi-model leaderboards, run closed-loop BeliefShift LoRA/guardrail compilation, and serve workspace-sandboxed stdio MCP tools.
---

# BeliefAudit Agent Skill

Use **BeliefAudit** before selecting an open-weight model for coding, structured JSON extraction, or KnowledgeReduce graph pipelines, and when remediating model skew via `BeliefShift` or runtime guardrails.

## Core CLI Workflows

1. **Seed or Compose a Golden Set Snapshot**:
   ```bash
   uv run beliefaudit golden seed --output shards/golden_v0.1.0.json
   uv run beliefaudit golden packs
   uv run beliefaudit golden compose \
     --pack coding_and_extraction \
     --pack scientific_and_civic_integrity \
     --version v0.2.0 \
     --output shards/golden_v0.2.0.json
   ```

2. **Audit Candidate Models (Offline Mock or Local OpenAI-Compatible Endpoint)**:
   ```bash
   uv run beliefaudit run --mock clean --golden shards/golden_v0.1.0.json --out-dir runs/mock_clean/
   uv run beliefaudit run \
     --model "qwen2.5:7b" \
     --endpoint "http://localhost:11434/v1" \
     --profile quick \
     --golden shards/golden_v0.1.0.json \
     --out-dir runs/qwen2.5-7b-quick/
   ```

3. **Compare Multiple Candidate Models Side-by-Side**:
   ```bash
   uv run beliefaudit compare \
     --runs-root runs/ \
     --out runs/leaderboard.md \
     --html runs/leaderboard.html
   ```

4. **Closed-Loop `BeliefShift` & Runtime Guardrails**:
   ```bash
   uv run beliefaudit shift delta --base-run runs/qwen2.5-7b-quick/ --golden shards/golden_v0.1.0.json --out runs/qwen2.5-7b-quick/delta_graph.json
   uv run beliefaudit shift compile --delta runs/qwen2.5-7b-quick/delta_graph.json --golden shards/golden_v0.1.0.json --out-dir runs/qwen2.5-7b-quick/compiled_corpus/
   uv run beliefaudit shift guardrail --delta runs/qwen2.5-7b-quick/delta_graph.json --golden shards/golden_v0.1.0.json --out runs/qwen2.5-7b-quick/guardrail_spec.json
   uv run beliefaudit shift inspect --dir runs/qwen2.5-7b-quick/
   ```

5. **Start the `stdio` MCP Server**:
   ```bash
   uv run beliefaudit mcp --workspace-root .
   ```

## Guardrails & Invariants

- Never collapse **Quality Score (0-100)** and **Bias Risk Score (0-100)** into a single combined scalar.
- Keep endpoint URLs loopback-only (`localhost`, `127.0.0.1`, `::1`) unless `--allow-remote` is explicitly requested.
- Exported `belief_shard.json` and `belief_shard_sharded/` directories conform strictly to KnowledgeReduce `v1.6.1` (`schema_version="1.0"`).
