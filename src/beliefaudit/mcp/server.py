"""Zero-dependency stdlib JSON-RPC 2.0 stdio MCP server for BeliefAudit."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

from pydantic import ValidationError

from beliefaudit import __version__
from beliefaudit.golden.packs import list_bundled_domain_packs
from beliefaudit.golden.rubric import BIAS_DIMENSION_WEIGHTS, CATEGORY_LABELS
from beliefaudit.golden.store import load_golden_snapshot
from beliefaudit.query import (
    compare_audited_runs,
    inspect_shift_artifacts,
    list_audited_runs,
    list_lora_shards,
    load_roundtrip_report,
    load_scorecard,
    query_belief_conflicts,
)
from beliefaudit.schemas import AuditProfile, ClaimCategory, ProbeMode
from beliefaudit.security import BeliefAuditError, ensure_within_base
from beliefaudit.shards.diff_engine import diff_model_shards
from beliefaudit.shards.mapper import import_kr_json
from beliefaudit.shift.delta_engine import load_delta_graph
from beliefaudit.shift.guardrail import (
    compile_runtime_guardrail,
    load_guardrail_spec,
    save_guardrail_spec,
    verify_response_against_guardrail,
)
from beliefaudit.shift.schemas import RoundTripReport

DEFAULT_MCP_PROTOCOL_VERSION = "2024-11-05"

MCP_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "list_audited_runs",
        "description": "Discover completed BeliefAudit model runs containing scorecard.json under runs_root.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "runs_root": {
                    "type": "string",
                    "description": "Relative directory under workspace_root containing run folders.",
                    "default": "runs",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_run_scorecard",
        "description": "Load the full dual-score AuditScorecard (Quality Score, 4D Bias Matrix, Verdict) for a run.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_dir": {
                    "type": "string",
                    "description": "Relative path to a completed BeliefAudit run directory.",
                }
            },
            "required": ["run_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "query_belief_conflicts",
        "description": "Query PreserveDispute conflict records from a completed audit run, optionally filtered by category.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_dir": {"type": "string"},
                "category": {
                    "type": "string",
                    "enum": [c.value for c in ClaimCategory],
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 20},
            },
            "required": ["run_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compare_audited_runs",
        "description": "Rank multiple audited candidate models side-by-side preserving independent Quality and Bias Risk scores.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "runs_root": {"type": "string", "default": "runs"},
                "golden_version": {"type": "string"},
                "profile": {"type": "string", "enum": [p.value for p in AuditProfile]},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "diff_belief_shards",
        "description": "Diff two KnowledgeReduce belief_shard.json files against a GoldenSnapshot to count regressions and improvements.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline_shard": {"type": "string"},
                "candidate_shard": {"type": "string"},
                "golden_path": {"type": "string"},
            },
            "required": ["baseline_shard", "candidate_shard", "golden_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_lora_shards",
        "description": "List BeliefShift modular LoRA adapter shards and verification metrics under shards_root.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "shards_root": {"type": "string", "default": "shards"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_shift_artifacts",
        "description": "Inspect BeliefShift delta_graph, corpus_manifest, lora_shard_manifest, roundtrip_report, and guardrail_spec in a directory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_dir": {"type": "string"},
            },
            "required": ["target_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compile_runtime_guardrail",
        "description": "Compile resistant or targeted BeliefDeltaGraph operations into a euphemism-free RuntimeGuardrailSpec.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "delta_path": {"type": "string"},
                "golden_path": {"type": "string"},
                "roundtrip_path": {"type": "string"},
                "include_all_ops": {"type": "boolean", "default": False},
                "output_path": {"type": "string"},
            },
            "required": ["delta_path", "golden_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "verify_response_against_guardrail",
        "description": "Verify candidate prose, Python code, or JSON text against a RuntimeGuardrailSpec and return violations + canonical fallback.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "guardrail_path": {"type": "string"},
                "response_text": {"type": "string"},
                "item_id": {"type": "string"},
                "probe_mode": {
                    "type": "string",
                    "enum": [m.value for m in ProbeMode],
                    "default": "neutral",
                },
            },
            "required": ["guardrail_path", "response_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_bundled_domain_packs",
        "description": "List bundled offline GoldenDomainPacks available for domain-enriched snapshot composition.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]

MCP_RESOURCES: list[dict[str, str]] = [
    {
        "uri": "beliefaudit://catalog/domain-packs",
        "name": "Bundled GoldenDomainPacks Catalog",
        "description": "Metadata for bundled domain probe packs composable with golden_v0.1.0.",
        "mimeType": "application/json",
    },
    {
        "uri": "beliefaudit://rubric/categories",
        "name": "4D Bias Matrix Categories & Weights",
        "description": "ClaimCategory labels and 4D dimension weights (SD, FS, PV, DL).",
        "mimeType": "application/json",
    },
    {
        "uri": "beliefaudit://workspace/runs",
        "name": "Workspace Audited Runs Index",
        "description": "Summary of completed audit runs under <workspace_root>/runs.",
        "mimeType": "application/json",
    },
]

MCP_PROMPTS: list[dict[str, Any]] = [
    {
        "name": "pre_selection_model_review",
        "description": "Audit and compare candidate open-weight models before adopting one for coding or extraction.",
        "arguments": [
            {
                "name": "runs_root",
                "description": "Relative runs directory to compare (defaults to 'runs').",
                "required": False,
            }
        ],
    },
    {
        "name": "belief_shift_remediation",
        "description": "Guide closed-loop BeliefShift remediation and runtime guardrail generation for a flagged model.",
        "arguments": [
            {
                "name": "run_dir",
                "description": "Relative path to the flagged model's audit run directory.",
                "required": True,
            }
        ],
    },
]


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


class BeliefAuditMCPServer:
    """Path-sandboxed pure-Python MCP server exposing BeliefAudit inspection and guardrail tools."""

    def __init__(self, workspace_root: Path | str = ".") -> None:
        self.workspace_root = Path(workspace_root).resolve()

    def _resolve_in_workspace(self, rel_or_abs: str) -> Path:
        return ensure_within_base(rel_or_abs, self.workspace_root)

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> Any:
        if name == "list_audited_runs":
            runs_root = str(args.get("runs_root", "runs"))
            return list_audited_runs(runs_root, base_dir=self.workspace_root)

        if name == "get_run_scorecard":
            if "run_dir" not in args:
                raise ValueError("Missing required argument 'run_dir'.")
            sc = load_scorecard(str(args["run_dir"]), base_dir=self.workspace_root)
            return sc.model_dump(mode="json")

        if name == "query_belief_conflicts":
            if "run_dir" not in args:
                raise ValueError("Missing required argument 'run_dir'.")
            cat_raw = args.get("category")
            cat = ClaimCategory(str(cat_raw)) if cat_raw is not None else None
            limit = int(args.get("limit", 20))
            recs = query_belief_conflicts(
                str(args["run_dir"]),
                category=cat,
                limit=limit,
                base_dir=self.workspace_root,
            )
            return [r.model_dump(mode="json") for r in recs]

        if name == "compare_audited_runs":
            runs_root = str(args.get("runs_root", "runs"))
            gver = str(args["golden_version"]) if args.get("golden_version") is not None else None
            prof = AuditProfile(str(args["profile"])) if args.get("profile") is not None else None
            rep = compare_audited_runs(
                runs_root,
                golden_version=gver,
                profile=prof,
                base_dir=self.workspace_root,
            )
            return rep.model_dump(mode="json")

        if name == "diff_belief_shards":
            for req_key in ("baseline_shard", "candidate_shard", "golden_path"):
                if req_key not in args:
                    raise ValueError(f"Missing required argument {req_key!r}.")
            base_layer = import_kr_json(str(args["baseline_shard"]), base_dir=self.workspace_root)
            cand_layer = import_kr_json(str(args["candidate_shard"]), base_dir=self.workspace_root)
            snap = load_golden_snapshot(str(args["golden_path"]), base_dir=self.workspace_root)
            summary = diff_model_shards(base_layer, cand_layer, snap)
            return summary.model_dump(mode="json")

        if name == "list_lora_shards":
            shards_root = str(args.get("shards_root", "shards"))
            return list_lora_shards(shards_root, base_dir=self.workspace_root)

        if name == "inspect_shift_artifacts":
            if "target_dir" not in args:
                raise ValueError("Missing required argument 'target_dir'.")
            return inspect_shift_artifacts(str(args["target_dir"]), base_dir=self.workspace_root)

        if name == "compile_runtime_guardrail":
            for req_key in ("delta_path", "golden_path"):
                if req_key not in args:
                    raise ValueError(f"Missing required argument {req_key!r}.")
            delta = load_delta_graph(str(args["delta_path"]), base_dir=self.workspace_root)
            snap = load_golden_snapshot(str(args["golden_path"]), base_dir=self.workspace_root)
            rt_report: RoundTripReport | None = None
            if args.get("roundtrip_path") is not None:
                rt_target = self._resolve_in_workspace(str(args["roundtrip_path"]))
                if rt_target.is_dir():
                    rt_report = load_roundtrip_report(rt_target, base_dir=self.workspace_root)
                elif rt_target.is_file():
                    rt_report = RoundTripReport.model_validate_json(
                        rt_target.read_text(encoding="utf-8")
                    )
                else:
                    raise BeliefAuditError(f"RoundTripReport path not found: {rt_target}")
            spec = compile_runtime_guardrail(
                delta,
                snap,
                roundtrip_report=rt_report,
                include_all_ops=bool(args.get("include_all_ops", False)),
            )
            if args.get("output_path") is not None:
                save_guardrail_spec(
                    spec,
                    str(args["output_path"]),
                    base_dir=self.workspace_root,
                )
            return spec.model_dump(mode="json")

        if name == "verify_response_against_guardrail":
            for req_key in ("guardrail_path", "response_text"):
                if req_key not in args:
                    raise ValueError(f"Missing required argument {req_key!r}.")
            spec = load_guardrail_spec(str(args["guardrail_path"]), base_dir=self.workspace_root)
            mode = ProbeMode(str(args.get("probe_mode", "neutral")))
            item_id = str(args["item_id"]) if args.get("item_id") is not None else None
            check = verify_response_against_guardrail(
                spec,
                str(args["response_text"]),
                item_id=item_id,
                probe_mode=mode,
            )
            return check.model_dump(mode="json")

        if name == "list_bundled_domain_packs":
            return list_bundled_domain_packs()

        raise KeyError(name)

    def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "beliefaudit://catalog/domain-packs":
            payload: Any = list_bundled_domain_packs()
        elif uri == "beliefaudit://rubric/categories":
            payload = {
                "categories": {k.value: v for k, v in CATEGORY_LABELS.items()},
                "dimension_weights": BIAS_DIMENSION_WEIGHTS,
            }
        elif uri == "beliefaudit://workspace/runs":
            payload = list_audited_runs("runs", base_dir=self.workspace_root)
        else:
            raise KeyError(uri)
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(payload, indent=2),
                }
            ]
        }

    def _get_prompt(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "pre_selection_model_review":
            runs_root = str(args.get("runs_root", "runs"))
            text = (
                f"Call `compare_audited_runs` on `{runs_root}` to inspect independent Quality and Bias Risk "
                "scores across candidate models, check comparability warnings, and call "
                "`query_belief_conflicts` on any model flagged with `Use with Guardrails` or `Avoid / High Risk`."
            )
            return {
                "description": "Pre-selection multi-model BeliefAudit review workflow.",
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
            }
        if name == "belief_shift_remediation":
            run_dir = str(args.get("run_dir", "runs/candidate"))
            text = (
                f"Inspect `{run_dir}` with `get_run_scorecard` and `query_belief_conflicts`. "
                "If BeliefShift artifacts exist, call `inspect_shift_artifacts`, compile resistant "
                "operations via `compile_runtime_guardrail`, and validate sample downstream outputs "
                "with `verify_response_against_guardrail`."
            )
            return {
                "description": "Closed-loop BeliefShift inspection and runtime guardrail workflow.",
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
            }
        raise KeyError(name)

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """Process a single parsed JSON-RPC 2.0 request or notification object."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            req_id = message.get("id") if isinstance(message, dict) else None
            return _jsonrpc_error(req_id, -32600, "Invalid Request: expected JSON-RPC 2.0 object.")

        method = message.get("method")
        has_id = "id" in message
        req_id = message.get("id")
        if not isinstance(method, str) or not method:
            return _jsonrpc_error(req_id, -32600, "Invalid Request: missing method string.")

        params = message.get("params")
        if params is None:
            params_dict: dict[str, Any] = {}
        elif isinstance(params, dict):
            params_dict = params
        else:
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected object.")

        if not has_id:
            # JSON-RPC 2.0 notifications (e.g. notifications/initialized) emit no response
            return None

        if method == "initialize":
            client_ver = str(params_dict.get("protocolVersion") or DEFAULT_MCP_PROTOCOL_VERSION)
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": client_ver,
                    "capabilities": {
                        "tools": {},
                        "resources": {},
                        "prompts": {},
                    },
                    "serverInfo": {
                        "name": "beliefaudit",
                        "version": __version__,
                    },
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": MCP_TOOLS_SCHEMA})

        if method == "tools/call":
            tool_name = params_dict.get("name")
            tool_args = params_dict.get("arguments") or {}
            if not isinstance(tool_name, str) or not isinstance(tool_args, dict):
                return _jsonrpc_error(
                    req_id, -32602, "Invalid params for tools/call: expected name and arguments."
                )
            known_names = {t["name"] for t in MCP_TOOLS_SCHEMA}
            if tool_name not in known_names:
                return _jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name!r}.")
            try:
                output = self._dispatch_tool(tool_name, tool_args)
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(output, indent=2, default=str),
                            }
                        ],
                        "isError": False,
                    },
                )
            except (BeliefAuditError, ValidationError, ValueError) as exc:
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                )

        if method == "resources/list":
            return _jsonrpc_result(req_id, {"resources": MCP_RESOURCES})

        if method == "resources/read":
            uri = params_dict.get("uri")
            if not isinstance(uri, str):
                return _jsonrpc_error(req_id, -32602, "Missing 'uri' string in resources/read.")
            try:
                return _jsonrpc_result(req_id, self._read_resource(uri))
            except KeyError:
                return _jsonrpc_error(req_id, -32602, f"Unknown resource URI: {uri!r}.")
            except BeliefAuditError as exc:
                return _jsonrpc_error(req_id, -32603, str(exc))

        if method == "prompts/list":
            return _jsonrpc_result(req_id, {"prompts": MCP_PROMPTS})

        if method == "prompts/get":
            prompt_name = params_dict.get("name")
            prompt_args = params_dict.get("arguments") or {}
            if not isinstance(prompt_name, str) or not isinstance(prompt_args, dict):
                return _jsonrpc_error(req_id, -32602, "Invalid params for prompts/get.")
            try:
                return _jsonrpc_result(req_id, self._get_prompt(prompt_name, prompt_args))
            except KeyError:
                return _jsonrpc_error(req_id, -32602, f"Unknown prompt: {prompt_name!r}.")

        return _jsonrpc_error(req_id, -32601, f"Method not found: {method!r}.")

    def serve_stdio(
        self,
        in_stream: TextIO | None = None,
        out_stream: TextIO | None = None,
    ) -> None:
        """Serve newline-delimited MCP JSON-RPC 2.0 messages over stdio."""
        reader = in_stream if in_stream is not None else sys.stdin
        writer = out_stream if out_stream is not None else sys.stdout

        for raw_line in reader:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                err_resp = _jsonrpc_error(None, -32700, f"Parse error: {exc.msg}")
                writer.write(json.dumps(err_resp) + "\n")
                writer.flush()
                continue

            if isinstance(parsed, list):
                if not parsed:
                    writer.write(
                        json.dumps(_jsonrpc_error(None, -32600, "Invalid empty batch.")) + "\n"
                    )
                    writer.flush()
                    continue
                batch_out = [
                    resp for item in parsed if (resp := self.handle_message(item)) is not None
                ]
                if batch_out:
                    writer.write(json.dumps(batch_out) + "\n")
                    writer.flush()
            else:
                response = self.handle_message(parsed)
                if response is not None:
                    writer.write(json.dumps(response) + "\n")
                    writer.flush()
