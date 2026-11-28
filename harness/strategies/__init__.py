"""Strategies and v3 modules for counterexample synthesis and verification."""

from harness.strategies.generated_profile import bootstrap_profile_with_qwen
from harness.strategies.generator_synthesis import SynthesisResult, run_generator_synthesis
from harness.strategies.isolated_worker import GeneratedProgram, IsolatedWorker, checked_call
from harness.strategies.mutations import (
    MutatedCase,
    apply_mutations,
    generate_valid_tournaments,
)
from harness.strategies.parametric_sweep import (
    ParametricSweepReport,
    expand_parametric_values,
    parse_parametric_reply,
    run_parametric_sweep,
)
from harness.strategies.qwen_client import QwenUsage, call_qwen, extract_json_content
from harness.strategies.scheduler import (
    StrategyHistory,
    load_known_versions,
    plan_next_allocations,
    run_adaptive_round,
)
from harness.strategies.semantic_boundaries import (
    BoundaryRunReport,
    parse_boundaries_reply,
    run_semantic_boundaries,
)
from harness.strategies.signals import CpuSlopeReport, StaticSignal, SuspectCard, analyze_variant, cpu_growth, summarize_signals
from harness.strategies.token_budget import TokenBudget, TokenReservation, estimate_tokens
from harness.strategies.universal_fuzzer import generate_universal_cases

__all__ = [
    "BoundaryRunReport",
    "CpuSlopeReport",
    "GeneratedProgram",
    "IsolatedWorker",
    "MutatedCase",
    "ParametricSweepReport",
    "QwenUsage",
    "StaticSignal",
    "StrategyHistory",
    "SuspectCard",
    "SynthesisResult",
    "TokenBudget",
    "TokenReservation",
    "analyze_variant",
    "apply_mutations",
    "bootstrap_profile_with_qwen",
    "call_qwen",
    "checked_call",
    "cpu_growth",
    "estimate_tokens",
    "expand_parametric_values",
    "extract_json_content",
    "generate_universal_cases",
    "generate_valid_tournaments",
    "load_known_versions",
    "parse_boundaries_reply",
    "parse_parametric_reply",
    "plan_next_allocations",
    "run_adaptive_round",
    "run_generator_synthesis",
    "run_parametric_sweep",
    "run_semantic_boundaries",
    "summarize_signals",
]
