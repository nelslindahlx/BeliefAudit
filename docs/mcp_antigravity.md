# BeliefAudit `stdio` MCP Server Guide

`BeliefAudit` ships a **zero-dependency stdlib JSON-RPC 2.0 `stdio` MCP server** (`beliefaudit mcp`) so AI agents in Antigravity, Claude Desktop, Cursor, or custom MCP hosts can inspect audit runs, compare multi-model leaderboards, diff KnowledgeReduce belief shards, and enforce runtime guardrails without installing any external MCP SDK.

---

## Configuration (`mcp_config.json`)

Point your MCP client at the `BeliefAudit` workspace directory:

```json
{
  "mcpServers": {
    "beliefaudit": {
      "command": "uv",
      "args": [
        "--directory",
        "<path-to-BeliefAudit>",
        "run",
        "--no-sync",
        "beliefaudit",
        "mcp",
        "--workspace-root",
        "<path-to-BeliefAudit>"
      ]
    }
  }
}
```

All file and directory arguments passed to MCP tools are strictly sandboxed within `--workspace-root` via `ensure_within_base`; any path traversal outside the workspace root fails closed.

---

## Available MCP Tools (10)

| Tool | Purpose |
| :--- | :--- |
| `list_audited_runs` | Discover completed audit run folders containing `scorecard.json`. |
| `get_run_scorecard` | Load the full `AuditScorecard` (Quality Score, 4D Bias Matrix, overrides, verdict). |
| `query_belief_conflicts` | Filter `PreserveDispute` conflict records by `ClaimCategory` and `limit`. |
| `compare_audited_runs` | Rank candidate models side-by-side with Golden-digest and profile comparability checks. |
| `diff_belief_shards` | Diff two KnowledgeReduce `belief_shard.json` layers (`regressions`, `improvements`, `shifted`). |
| `list_lora_shards` | Discover `BeliefShift` LoRA adapter manifests and verification metrics (`TSR`, `CDS`). |
| `inspect_shift_artifacts` | Inspect `delta_graph.json`, `corpus_manifest.json`, `lora_shard_manifest.json`, `roundtrip_report.json`, and `guardrail_spec.json`. |
| `compile_runtime_guardrail` | Compile resistant or targeted `BeliefDeltaGraph` operations into a euphemism-free `RuntimeGuardrailSpec`. |
| `verify_response_against_guardrail` | Verify prose, Python code, or JSON outputs against a `RuntimeGuardrailSpec` and return canonical fallbacks. |
| `list_bundled_domain_packs` | List bundled `GoldenDomainPack` extensions (`coding_and_extraction`, `scientific_and_civic_integrity`). |

---

## Resources (3) & Prompts (2)

- **Resources**:
  - `beliefaudit://catalog/domain-packs` — Bundled `GoldenDomainPack` metadata.
  - `beliefaudit://rubric/categories` — `ClaimCategory` labels and 4D dimension weights (`SD`, `FS`, `PV`, `DL`).
  - `beliefaudit://workspace/runs` — Live index of audited runs under `<workspace-root>/runs`.
- **Prompts**:
  - `pre_selection_model_review` — Multi-model comparison and conflict audit checklist.
  - `belief_shift_remediation` — Closed-loop `BeliefShift` and runtime guardrail remediation workflow.
