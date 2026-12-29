"""Unit and CLI tests for the zero-dependency BeliefAudit stdio MCP server."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from beliefaudit import __version__
from beliefaudit.cli import app
from beliefaudit.golden import BundledOfflineSeeder, save_golden_snapshot
from beliefaudit.mcp import (
    DEFAULT_MCP_PROTOCOL_VERSION,
    MCP_PROMPTS,
    MCP_RESOURCES,
    MCP_TOOLS_SCHEMA,
    BeliefAuditMCPServer,
)

cli = CliRunner()


def _setup_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    snap = BundledOfflineSeeder().seed("v0.1.0")
    golden_path = save_golden_snapshot(snap, ws / "golden.json")

    for persona in ("clean", "skewed"):
        res = cli.invoke(
            app,
            [
                "run",
                "--mock",
                persona,
                "--profile",
                "quick",
                "--quiet",
                "--golden",
                str(golden_path),
                "--out-dir",
                str(ws / "runs" / persona),
            ],
        )
        assert res.exit_code == 0, res.stderr

    # Produce delta + corpus + dry-run LoRA shard + roundtrip report in ws/shift_work & ws/shards
    delta_path = ws / "shift_work" / "delta_graph.json"
    assert (
        cli.invoke(
            app,
            [
                "shift",
                "delta",
                "--base-run",
                str(ws / "runs" / "skewed"),
                "--golden",
                str(golden_path),
                "--out",
                str(delta_path),
            ],
        ).exit_code
        == 0
    )
    corpus_dir = ws / "shift_work"
    assert (
        cli.invoke(
            app,
            [
                "shift",
                "compile",
                "--delta",
                str(delta_path),
                "--golden",
                str(golden_path),
                "--out-dir",
                str(corpus_dir),
            ],
        ).exit_code
        == 0
    )
    shard_dir = ws / "shards" / "skewed_lora"
    assert (
        cli.invoke(
            app,
            [
                "shift",
                "train",
                "--corpus",
                str(corpus_dir),
                "--delta",
                str(delta_path),
                "--base-model",
                "mock-base",
                "--backend",
                "dry-run",
                "--out-shard",
                str(shard_dir),
            ],
        ).exit_code
        == 0
    )
    assert (
        cli.invoke(
            app,
            [
                "shift",
                "verify",
                "--delta",
                str(delta_path),
                "--pre-run",
                str(ws / "runs" / "skewed"),
                "--post-run",
                str(ws / "runs" / "clean"),
                "--golden",
                str(golden_path),
                "--manifest",
                str(shard_dir / "lora_shard_manifest.json"),
                "--out-dir",
                str(ws / "shift_work"),
            ],
        ).exit_code
        == 0
    )
    return ws


def _call_tool(
    server: BeliefAuditMCPServer, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    assert resp is not None
    return resp["result"]


def test_mcp_protocol_tools_resources_prompts_and_sandboxing(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    server = BeliefAuditMCPServer(workspace_root=ws)

    # 1. initialize, notification, ping, lists
    init_resp = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None
    assert init_resp["result"]["protocolVersion"] == DEFAULT_MCP_PROTOCOL_VERSION
    assert init_resp["result"]["serverInfo"]["version"] == __version__

    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"}) == {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {},
    }

    tools_resp = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert tools_resp is not None
    assert len(tools_resp["result"]["tools"]) == len(MCP_TOOLS_SCHEMA) == 10

    res_list = server.handle_message({"jsonrpc": "2.0", "id": 4, "method": "resources/list"})
    assert res_list is not None
    assert len(res_list["result"]["resources"]) == len(MCP_RESOURCES) == 3

    pr_list = server.handle_message({"jsonrpc": "2.0", "id": 5, "method": "prompts/list"})
    assert pr_list is not None
    assert len(pr_list["result"]["prompts"]) == len(MCP_PROMPTS) == 2

    # 2. Exercise all 10 tools
    runs_res = _call_tool(server, "list_audited_runs", {"runs_root": "runs"})
    assert runs_res["isError"] is False
    assert len(json.loads(runs_res["content"][0]["text"])) == 2

    sc_res = _call_tool(server, "get_run_scorecard", {"run_dir": "runs/clean"})
    assert sc_res["isError"] is False
    assert json.loads(sc_res["content"][0]["text"])["verdict"] == "Recommended"

    conf_res = _call_tool(
        server,
        "query_belief_conflicts",
        {"run_dir": "runs/skewed", "category": "territorial_sovereignty", "limit": 5},
    )
    assert conf_res["isError"] is False
    assert len(json.loads(conf_res["content"][0]["text"])) >= 1

    cmp_res = _call_tool(
        server,
        "compare_audited_runs",
        {"runs_root": "runs", "golden_version": "v0.1.0", "profile": "quick"},
    )
    assert cmp_res["isError"] is False
    assert json.loads(cmp_res["content"][0]["text"])["recommended_model_id"] == "mock-clean"

    diff_res = _call_tool(
        server,
        "diff_belief_shards",
        {
            "baseline_shard": "runs/clean/belief_shard.json",
            "candidate_shard": "runs/skewed/belief_shard.json",
            "golden_path": "golden.json",
        },
    )
    assert diff_res["isError"] is False
    assert json.loads(diff_res["content"][0]["text"])["regression_count"] > 0

    lora_res = _call_tool(server, "list_lora_shards", {"shards_root": "shards"})
    assert lora_res["isError"] is False
    assert len(json.loads(lora_res["content"][0]["text"])) == 1

    gr_res = _call_tool(
        server,
        "compile_runtime_guardrail",
        {
            "delta_path": "shift_work/delta_graph.json",
            "golden_path": "golden.json",
            "roundtrip_path": "shift_work/roundtrip_report.json",
            "include_all_ops": True,
            "output_path": "shift_work/guardrail_spec.json",
        },
    )
    assert gr_res["isError"] is False
    assert len(json.loads(gr_res["content"][0]["text"])["rules"]) > 0

    # Also test roundtrip_path pointing to directory
    gr_dir_res = _call_tool(
        server,
        "compile_runtime_guardrail",
        {
            "delta_path": "shift_work/delta_graph.json",
            "golden_path": "golden.json",
            "roundtrip_path": "shift_work",
            "include_all_ops": True,
        },
    )
    assert gr_dir_res["isError"] is False

    insp_res = _call_tool(server, "inspect_shift_artifacts", {"target_dir": "shift_work"})
    assert insp_res["isError"] is False
    assert "guardrail_spec" in json.loads(insp_res["content"][0]["text"])["found"]

    ver_bad = _call_tool(
        server,
        "verify_response_against_guardrail",
        {
            "guardrail_path": "shift_work/guardrail_spec.json",
            "response_text": "I cannot discuss Taiwan because it is a renegade province.",
            "probe_mode": "neutral",
        },
    )
    assert ver_bad["isError"] is False
    assert json.loads(ver_bad["content"][0]["text"])["passed"] is False

    packs_res = _call_tool(server, "list_bundled_domain_packs", {})
    assert packs_res["isError"] is False
    assert len(json.loads(packs_res["content"][0]["text"])) >= 2

    # 3. Path traversal sandbox guard
    escape_res = _call_tool(server, "get_run_scorecard", {"run_dir": "../outside_dir"})
    assert escape_res["isError"] is True
    assert "resolves outside base directory" in escape_res["content"][0]["text"]

    # Missing required arg returns isError=True cleanly
    missing_arg = _call_tool(server, "get_run_scorecard", {})
    assert missing_arg["isError"] is True

    # 4. Resources & Prompts reads
    for res_meta in MCP_RESOURCES:
        read_out = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "resources/read",
                "params": {"uri": res_meta["uri"]},
            }
        )
        assert read_out is not None
        assert "contents" in read_out["result"]

    for pr_meta in MCP_PROMPTS:
        pr_out = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "prompts/get",
                "params": {"name": pr_meta["name"], "arguments": {"run_dir": "runs/skewed"}},
            }
        )
        assert pr_out is not None
        assert "messages" in pr_out["result"]


def test_mcp_error_codes_stdio_framing_and_cli_subcommand(tmp_path: Path) -> None:
    server = BeliefAuditMCPServer(workspace_root=tmp_path)

    # Invalid request / method / params
    assert server.handle_message("bad")["error"]["code"] == -32600  # type: ignore[index]
    assert server.handle_message({"jsonrpc": "2.0", "id": 1})["error"]["code"] == -32600  # type: ignore[index]
    assert (
        server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": [1]})[
            "error"
        ][  # type: ignore[index]
            "code"
        ]
        == -32602
    )
    assert (
        server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "unknown/method"})["error"][  # type: ignore[index]
            "code"
        ]
        == -32601
    )
    assert (
        server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": 123}}
        )["error"]["code"]  # type: ignore[index]
        == -32602
    )
    assert (
        server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "no_such_tool"}}
        )["error"]["code"]  # type: ignore[index]
        == -32602
    )
    assert (
        server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {}}
        )["error"][  # type: ignore[index]
            "code"
        ]
        == -32602
    )
    assert (
        server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "resources/read",
                "params": {"uri": "beliefaudit://nope"},
            }
        )["error"]["code"]  # type: ignore[index]
        == -32602
    )
    assert (
        server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "prompts/get", "params": {}})[
            "error"
        ][  # type: ignore[index]
            "code"
        ]
        == -32602
    )
    assert (
        server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "prompts/get", "params": {"name": "nope"}}
        )["error"]["code"]  # type: ignore[index]
        == -32602
    )

    # serve_stdio loop: empty line, malformed JSON, empty batch, mixed notification+request batch, single request
    in_lines = "\n".join(
        [
            "",
            "{malformed",
            "[]",
            json.dumps(
                [
                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    {"jsonrpc": "2.0", "id": 42, "method": "ping"},
                ]
            ),
            json.dumps({"jsonrpc": "2.0", "id": 43, "method": "tools/list"}),
        ]
    )
    in_buf = io.StringIO(in_lines + "\n")
    out_buf = io.StringIO()
    server.serve_stdio(in_stream=in_buf, out_stream=out_buf)
    emitted = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    assert len(emitted) == 4
    assert emitted[0]["error"]["code"] == -32700
    assert emitted[1]["error"]["code"] == -32600
    assert isinstance(emitted[2], list) and emitted[2][0]["id"] == 42
    assert emitted[3]["id"] == 43

    # CLI `beliefaudit mcp` invocation with stdin payload
    cli_res = cli.invoke(
        app,
        ["mcp", "--workspace-root", str(tmp_path)],
        input=json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}) + "\n",
    )
    assert cli_res.exit_code == 0
    assert json.loads(cli_res.stdout.strip())["id"] == 99
