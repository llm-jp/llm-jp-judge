from typing import Any

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    Model,
    get_model,
)
from inspect_ai.scorer import Metric, SampleScore, Score, Scorer, Target, Value, metric, scorer
from inspect_ai.solver import TaskState

from ..dataset import DatasetItemForEvaluation
from ..evaluator.base import BaseScoreExtractor
from ._common import ITEM_CLASSES, generate_config, load_judge_evaluator


JUDGE_ROLE = "grader"


def _generated_responses(state: TaskState) -> list[str]:
    input_length = len(state.input) if isinstance(state.input, list) else 1
    return [m.text for m in state.messages[input_length:] if isinstance(m, ChatMessageAssistant)]


async def _judge(
    model: Model,
    messages: list[ChatMessage],
    config: GenerateConfig,
    score_extractor: BaseScoreExtractor,
    max_retries: int,
) -> tuple[str | None, str | dict[str, int] | None, list[str]]:
    """Ask the judge until a score is extracted, at most `max_retries` more times, as the CLI does.

    Returns the judge response (None if the request was refused or too long), the score, and the errors.
    """
    errors: list[str] = []
    for attempt in range(max_retries + 1):
        # With `--cache`, asking again with the same messages would return the cached reply without a score.
        if attempt:
            output = await model.generate(messages, config=config, cache=False)
        else:
            output = await model.generate(messages, config=config)
        if output.stop_reason in ("content_filter", "model_length"):
            # Inspect returns these request errors (HTTP 400) as output; the CLI records no response, which
            # counts toward the API error rate and gets `api_error_score`.
            errors.append(output.completion)
            return None, None, errors
        try:
            return output.completion, score_extractor(output.completion), errors
        except Exception as e:
            errors.append(str(e))
    return output.completion, None, errors


def _sample_value(query: DatasetItemForEvaluation) -> dict[str, Any]:
    pattern = query.pattern[0]
    if isinstance(pattern, dict):
        return dict(pattern)
    key = f"turn {query.turn}" if hasattr(query, "turn") else query.metric or "score"
    return {key: int(pattern) if isinstance(pattern, str) and pattern.isdigit() else pattern}


@metric(scores="unreduced")
def judge_metrics(benchmark: str, evaluate_overrides: list[str] | None = None) -> Metric:
    """The scores and error rates the `evaluate` CLI reports, keyed as in its score tables.

    Every epoch counts as its own set of judgments, as if the responses had been generated that many times.
    """
    evaluator, _ = load_judge_evaluator(benchmark, evaluate_overrides)
    query_class = ITEM_CLASSES[benchmark][1]

    def compute(scores: list[SampleScore]) -> Value:
        raw_outputs = [
            query_class(**query) for score in scores for query in (score.score.metadata or {}).get("judgments", [])
        ]
        if not raw_outputs:  # Inspect also computes metrics before any sample is scored
            return {}
        ave_scores, error_rates = evaluator._calc_metrics_from_raw_outputs(raw_outputs)

        result: dict[str, float | None] = {**ave_scores, **error_rates}
        # MT-Bench also logs per-turn and per-category tables to the dashboard.
        for table in ("turn_score_table", "category_score_table"):
            for row in evaluator.dashboard.cache.get(f"{evaluator.name}_{table}", []):
                for column, value in row.items():
                    if column not in ("generation_model", "evaluation_model", "average"):
                        result[f"{evaluator.name}:{column}"] = value
        return result

    return compute


@scorer(metrics=[])
def judge(benchmark: str, evaluate_overrides: list[str] | None = None) -> Scorer:
    """Judge the generated responses as the `evaluate` CLI does, with the `grader` model role."""
    evaluator, cfg = load_judge_evaluator(benchmark, evaluate_overrides)
    item_class = ITEM_CLASSES[benchmark][0]
    config = generate_config(evaluator.sampling_params)
    max_retries: int = cfg.client.max_retries

    async def score(state: TaskState, target: Target) -> Score:
        model = get_model(role=JUDGE_ROLE, required=True)
        item = item_class(**state.metadata["item"])
        item.response = [*item.response, *_generated_responses(state)]

        queries = evaluator._build_queries([item])
        for query in queries:
            system_prompt = evaluator._judge_system_prompt(query)
            messages: list[ChatMessage] = [ChatMessageUser(content=query.prompt[0])]
            if system_prompt is not None:
                messages.insert(0, ChatMessageSystem(content=system_prompt))
            response, pattern, errors = await _judge(
                model, messages, config, evaluator._score_extractor(query), max_retries
            )
            query.response.append(response)
            query.pattern.append(pattern)
            query.error_messages.append(errors)

        value: dict[str, Any] = {}
        for query in queries:
            value.update(_sample_value(query))
        return Score(
            value=value,
            answer=item.response[-1],
            explanation="\n\n".join(query.response[0] or "" for query in queries),
            metadata={
                "evaluation_model": model.name,
                "judgments": [query.model_dump(mode="json") for query in queries],
            },
        )

    return score
