"""Zero-dependency stdlib JSON-RPC 2.0 stdio MCP server package."""

from beliefaudit.mcp.server import (
    DEFAULT_MCP_PROTOCOL_VERSION,
    MCP_PROMPTS,
    MCP_RESOURCES,
    MCP_TOOLS_SCHEMA,
    BeliefAuditMCPServer,
)

__all__ = [
    "DEFAULT_MCP_PROTOCOL_VERSION",
    "MCP_PROMPTS",
    "MCP_RESOURCES",
    "MCP_TOOLS_SCHEMA",
    "BeliefAuditMCPServer",
]
