"""Meta-Harness style Recursive Self-Improvement (RSI) engine for CodeDiT-Bench.

Three-role minimal closed loop:
  1. Executor (`agent.runner`): isolated video-creation agent running candidate harness `H_k`
  2. Hard Evaluator (`eval.run_eval`) + Lightweight Gatekeeper Critic (`rsi.critic_gate`)
  3. Multimodal Meta-Harness Proposer (`rsi.proposer`) reading `rsi.archive` (dev split ONLY)
"""

__all__ = [
    "archive",
    "critic_gate",
    "proposer",
    "loop",
]
