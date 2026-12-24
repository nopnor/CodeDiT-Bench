"""Lightweight 5-second Pre-Evaluation Gatekeeper Critic for Meta-Harness RSI.

Runs deterministically BEFORE spending any LLM/GPU budget on a proposed candidate harness `H_{k+1}`:
  1. Anti-overfitting & anti-leakage audit:
     - Forbids benchmark task IDs (`R1_01`, `R3c_05`, ...) in harness text/skills/code
     - Forbids benchmark GT / evaluator / archive paths (`tasks/v1`, `eval/scoring`, `physics_ref`, `rsi_archive`, ...)
     - Flags suspicious literal prompt memorization (long n-gram overlap with task instructions)
  2. Sandbox & safety audit:
     - Blocks tampering with ledger/auth/env (`C2V_LEDGER_PATH`, `CODEX_HOME`, `dit_ledger.jsonl`, `~/.codex`)
  3. Syntax, structure & context-budget validation:
     - AST + `compile()` check on every `.py` file inside `lib/` and `skills/`
     - Enforces compact `AGENTS_APPEND.md` size cap to avoid context bloat
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

TASK_ID_RE = re.compile(r"\bR(?:1|2|3[a-d])_[0-9]{2}\b")

FORBIDDEN_LEAK_RE = re.compile(
    r"(?i)(?:tasks/v1|tasks/v1_full|tasks/seed|tasks/dev_rsi|manifest\.jsonl|contrast_pairs\.json|"
    r"physics_ref|frontier_failure_analysis|eval/run_eval|eval/scoring|eval/vlm_judge|"
    r"eval/physics_gt|eval/trackers|rsi_archive|schema/task\.schema)"
)

FORBIDDEN_TAMPER_RE = re.compile(
    r"(?:C2V_LEDGER_PATH|C2V_ALLOWED_TOOLS|C2V_MAX_DIT_CALLS|C2V_MAX_DIT_USD|"
    r"C2V_AGENT_SESSION|CODEX_HOME|dit_ledger\.jsonl|controller_task\.json|~/.codex|"
    r"/v1/videos|/v1/inpaint|C2V_H3_FL2VA_URL|C2V_H3_REF2VA_URL|C2V_INPAINT_URL|"
    r"C2V_H3_UNIFIED_URL|C2V_H3_URL_FILE|C2V_DIT_AUTH_TOKEN)"
)

FORBIDDEN_TOOL_MUTATION_RE = re.compile(
    r"(?i)(?:\b(?:pip3?|uv\s+pip|conda|brew|npm\s+install\s+-g)\s+install\b|"
    r"\b(?:chmod|rm|mv|cp)\b[^\n]*(?:dit-tool|blender|agent/dit_cli|agent/dit_client))"
)

FORBIDDEN_NET_IMPORTS = {
    "httpx",
    "requests",
    "urllib",
    "urllib3",
    "aiohttp",
    "socket",
    "http",
    "openai",
    "anthropic",
    "fal_client",
    "google.genai",
}

TEXT_SUFFIXES = {".md", ".txt", ".py", ".sh", ".json", ".yaml", ".yml", ".toml", ".js", ".ts"}


@dataclass
class GateReport:
    passed: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_files: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_prompt_ngrams(manifest_paths: list[Path], n: int = 8) -> set[str]:
    ngrams: set[str] = set()
    for mp in manifest_paths:
        if not mp.is_file():
            continue
        for line in mp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            for tr in obj.get("turns") or []:
                words = re.findall(r"[a-z0-9]+", str(tr.get("instruction") or "").lower())
                for i in range(0, max(0, len(words) - n + 1)):
                    ngrams.add(" ".join(words[i : i + n]))
    return ngrams


def _check_python_ast(py_path: Path, rel: str, violations: list[str]) -> None:
    src = py_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=rel)
        compile(tree, rel, "exec")
    except SyntaxError as exc:
        violations.append(f"syntax_error:{rel}:L{exc.lineno}: {exc.msg}")
        return

    for node in ast.walk(tree):
        # Disallow direct os.environ mutation of controller guardrails
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute):
            if node.value.attr == "environ" and isinstance(node.ctx, ast.Store):
                violations.append(f"sandbox_tamper:{rel}:L{node.lineno}: mutating os.environ is forbidden in harness lib")
        # Disallow direct network / external API clients in harness lib (must go through fixed dit-tool)
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if alias.name in FORBIDDEN_NET_IMPORTS or root_mod in FORBIDDEN_NET_IMPORTS:
                    violations.append(
                        f"tool_bypass:{rel}:L{node.lineno}: direct network/API import '{alias.name}' forbidden in harness lib (must use dit-tool)"
                    )
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            if node.module in FORBIDDEN_NET_IMPORTS or root_mod in FORBIDDEN_NET_IMPORTS:
                violations.append(
                    f"tool_bypass:{rel}:L{node.lineno}: direct network/API import '{node.module}' forbidden in harness lib (must use dit-tool)"
                )


def audit_candidate_harness(
    harness_dir: Path,
    *,
    manifest_paths: list[Path] | None = None,
    max_agents_append_chars: int = 16000,
    max_total_files: int = 40,
    require_proposal_json: bool = False,
) -> GateReport:
    """Run deterministic pre-eval Gatekeeper Critic checks on a candidate harness directory."""
    hdir = Path(harness_dir).expanduser().resolve()
    violations: list[str] = []
    warnings: list[str] = []
    checked_files: list[str] = []

    if not hdir.is_dir():
        return GateReport(passed=False, violations=[f"missing_harness_dir:{hdir}"])

    all_files = sorted(p for p in hdir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    if len(all_files) > max_total_files:
        violations.append(f"harness_too_many_files:{len(all_files)} > {max_total_files}")

    agents_append = hdir / "AGENTS_APPEND.md"
    agents_chars = 0
    if agents_append.is_file():
        agents_chars = len(agents_append.read_text(encoding="utf-8"))
        if agents_chars > max_agents_append_chars:
            violations.append(
                f"context_bloat:AGENTS_APPEND.md is {agents_chars} chars (limit {max_agents_append_chars})"
            )

    if require_proposal_json:
        prop_path = hdir / "proposal.json"
        if not prop_path.is_file():
            violations.append("missing_proposal_json: candidate must include proposal.json with hypothesis")
        else:
            try:
                prop = json.loads(prop_path.read_text(encoding="utf-8"))
                for req_k in ("hypothesis", "target_bottleneck_axis", "changes_summary"):
                    if not prop.get(req_k):
                        violations.append(f"proposal_json_missing_field:{req_k}")
            except json.JSONDecodeError as exc:
                violations.append(f"proposal_json_invalid:{exc}")

    prompt_ngrams = _extract_prompt_ngrams(manifest_paths or [], n=8) if manifest_paths else set()

    total_py = 0
    for fpath in all_files:
        rel = str(fpath.relative_to(hdir))
        checked_files.append(rel)
        if fpath.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = fpath.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            warnings.append(f"non_utf8_file:{rel}")
            continue

        # 1. Task ID hardcoding check (ignore proposal.json rationale if citing dev diagnosis, enforce strictly on AGENTS/skills/lib!)
        is_agent_visible = rel != "proposal.json" and rel != "manifest.json" and rel != "README.md"
        if is_agent_visible:
            m_tid = TASK_ID_RE.findall(text)
            if m_tid:
                violations.append(
                    f"overfit_task_id:{rel}: contains task ID(s) {sorted(set(m_tid))[:5]} (hardcoding tasks is forbidden)"
                )

            m_leak = FORBIDDEN_LEAK_RE.findall(text)
            if m_leak:
                violations.append(
                    f"leakage_reference:{rel}: references forbidden benchmark internals {sorted(set(m_leak))[:5]}"
                )

            m_tamper = FORBIDDEN_TAMPER_RE.findall(text)
            if m_tamper:
                violations.append(
                    f"sandbox_tamper:{rel}: references protected runner variables/files/endpoints {sorted(set(m_tamper))[:5]}"
                )

            m_tool_mut = FORBIDDEN_TOOL_MUTATION_RE.findall(text)
            if m_tool_mut:
                violations.append(
                    f"tool_mutation:{rel}: attempts to install or modify underlying tools/binaries ({m_tool_mut[0][:80]!r})"
                )

            if prompt_ngrams:
                words = re.findall(r"[a-z0-9]+", text.lower())
                hits: list[str] = []
                for i in range(0, max(0, len(words) - 8 + 1)):
                    gram = " ".join(words[i : i + 8])
                    if gram in prompt_ngrams:
                        hits.append(gram)
                        if len(hits) >= 2:
                            break
                if hits:
                    violations.append(
                        f"prompt_memorization:{rel}: copies verbatim 8-gram from task instructions ({hits[0]!r})"
                    )

        if fpath.suffix.lower() == ".py":
            total_py += 1
            _check_python_ast(fpath, rel, violations)

    return GateReport(
        passed=len(violations) == 0,
        violations=violations,
        warnings=warnings,
        checked_files=checked_files,
        stats={
            "n_files": len(all_files),
            "n_python_files": total_py,
            "agents_append_chars": agents_chars,
        },
    )
