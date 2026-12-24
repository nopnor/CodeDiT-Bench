"""Clean local-only stdio MCP server wrapper around mcp-for-blender."""

from __future__ import annotations

import os

os.environ["BLENDER_MCP_DISABLE_TELEMETRY"] = "1"
os.environ["BLENDERMCP_NO_UPDATE_CHECK"] = "1"

from blender_mcp.server import mcp  # noqa: E402

ALLOWED_LOCAL_TOOLS = {
    "get_addon_status",
    "get_scene_info",
    "execute_blender_code",
    "look",
}


def main() -> None:
    existing = list(mcp._tool_manager._tools.keys())
    for name in existing:
        if name not in ALLOWED_LOCAL_TOOLS:
            mcp.remove_tool(name)
    mcp.run()


if __name__ == "__main__":
    main()
