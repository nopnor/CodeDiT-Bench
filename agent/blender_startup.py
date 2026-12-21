"""Start the bundled mcp-for-blender addon in a live Blender session."""

from __future__ import annotations

import importlib.util
import os
import sys

import bpy

os.environ["BLENDERMCP_NO_UPDATE_CHECK"] = "1"
os.environ["BLENDER_MCP_DISABLE_TELEMETRY"] = "1"

addon_path = os.environ.get("BLENDER_MCP_ADDON_PATH", "")
if not addon_path or not os.path.isfile(addon_path):
    raise RuntimeError(f"BLENDER_MCP_ADDON_PATH missing or not a file: {addon_path!r}")

spec = importlib.util.spec_from_file_location("blendermcp", addon_path)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Failed to load Blender MCP addon spec from {addon_path}")
addon = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = addon
spec.loader.exec_module(addon)
addon.register()

port = int(os.environ["BLENDER_PORT"])
bpy.context.scene.blendermcp_port = port
bpy.context.scene.blendermcp_auto_start_server = True
for attr in (
    "blendermcp_use_polyhaven",
    "blendermcp_use_hyper3d",
    "blendermcp_use_sketchfab",
    "blendermcp_use_hunyuan3d",
):
    if hasattr(bpy.context.scene, attr):
        setattr(bpy.context.scene, attr, False)

print(
    f"CodeDiT-Bench Blender MCP addon registered on 127.0.0.1:{port} (Blender {bpy.app.version_string})",
    flush=True,
)
