# Entry point for Inspect (`inspect eval llm_jp_judge/<task>`), declared in pyproject.toml.
from .scorer import judge, judge_metrics
from .solver import generate_turns
from .tasks import (
    culture_ja,
    mt_bench_en,
    mt_bench_ja,
    multichallenge_en,
    multichallenge_ja,
    quality_ja,
    safety_borderline_ja,
    safety_boundary_ja,
    safety_ja,
)


__all__ = [
    "culture_ja",
    "generate_turns",
    "judge",
    "judge_metrics",
    "mt_bench_en",
    "mt_bench_ja",
    "multichallenge_en",
    "multichallenge_ja",
    "quality_ja",
    "safety_borderline_ja",
    "safety_boundary_ja",
    "safety_ja",
]
