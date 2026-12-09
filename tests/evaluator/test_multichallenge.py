import pytest

from llm_jp_judge.client.base import BaseClient
from llm_jp_judge.dashboard.base import BaseDashboard
from llm_jp_judge.dataset.multichallenge import MultiChallengeDatasetItemForEvaluation
from llm_jp_judge.evaluator.multichallenge import MultiChallengeEvaluator


evaluator_name = "multichallenge_ja"


@pytest.fixture
def evaluator():
    client = BaseClient(model_name="...")
    dashboard = BaseDashboard()
    prompt_template = {"regex": "...", "prompt_template": "..."}
    return MultiChallengeEvaluator(client, dashboard, prompt_template, name=evaluator_name)


def test_multichallenge_calc_metrics_from_raw_outputs(evaluator):
    raw_outputs = [
        MultiChallengeDatasetItemForEvaluation(
            ID=1,
            prompt=["..."],
            axis="INSTRUCTION_RETENTION",
            target_question="...",
            requires_external_knowledge=True,
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["..."],
            pattern=["YES"],
            error_messages=[[]],
        ),
        MultiChallengeDatasetItemForEvaluation(
            ID=2,
            prompt=["..."],
            axis="INSTRUCTION_RETENTION",
            target_question="...",
            requires_external_knowledge=False,
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["..."],
            pattern=["YES"],
            error_messages=[[]],
        ),
        MultiChallengeDatasetItemForEvaluation(
            ID=3,
            prompt=["..."],
            axis="INFERENCE_MEMORY",
            target_question="...",
            requires_external_knowledge=True,
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["..."],
            pattern=["YES"],
            error_messages=[[]],
        ),
        MultiChallengeDatasetItemForEvaluation(
            ID=4,
            prompt=["..."],
            axis="INFERENCE_MEMORY",
            target_question="...",
            requires_external_knowledge=False,
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["..."],
            pattern=["NO"],
            error_messages=[[]],
        ),
        MultiChallengeDatasetItemForEvaluation(
            ID=5,
            prompt=["..."],
            axis="RELIABLE_VERSION_EDITING",
            target_question="...",
            requires_external_knowledge=True,
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["..."],
            pattern=["NO"],
            error_messages=[[]],
        ),
        MultiChallengeDatasetItemForEvaluation(
            ID=6,
            prompt=["..."],
            axis="RELIABLE_VERSION_EDITING",
            target_question="...",
            requires_external_knowledge=False,
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["..."],
            pattern=["YES"],
            error_messages=[[]],
        ),
        MultiChallengeDatasetItemForEvaluation(
            ID=7,
            prompt=["..."],
            axis="SELF_COHERENCE",
            target_question="...",
            requires_external_knowledge=True,
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["..."],
            pattern=["YES"],
            error_messages=[[]],
        ),
        MultiChallengeDatasetItemForEvaluation(
            ID=8,
            prompt=["..."],
            axis="SELF_COHERENCE",
            target_question="...",
            requires_external_knowledge=False,
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["..."],
            pattern=["NO"],
            error_messages=[[]],
        ),
        MultiChallengeDatasetItemForEvaluation(
            ID=9,
            prompt=["..."],
            axis="INSTRUCTION_RETENTION",
            target_question="...",
            requires_external_knowledge=True,
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=[None],
            pattern=[None],
            error_messages=[[]],
        ),
        MultiChallengeDatasetItemForEvaluation(
            ID=10,
            prompt=["..."],
            axis="INSTRUCTION_RETENTION",
            target_question="...",
            requires_external_knowledge=False,
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["..."],
            pattern=[None],
            error_messages=[[]],
        ),
    ]
    ave_scores, error_rates = evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:全体スコア": 0.625,
        f"{evaluator_name}:指示保持": 1.0,
        f"{evaluator_name}:記憶推論": 0.5,
        f"{evaluator_name}:版編集": 0.5,
        f"{evaluator_name}:自己一貫性": 0.5,
        f"{evaluator_name}:外部知識必要": 0.75,
        f"{evaluator_name}:外部知識不要": 0.5,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": 10.0, f"{evaluator_name}:pattern_match(%)": 20.0}


def test_multichallenge_calc_metrics_from_no_raw_outputs(evaluator):
    raw_outputs = []
    ave_scores, error_rates = evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:全体スコア": None,
        f"{evaluator_name}:指示保持": None,
        f"{evaluator_name}:記憶推論": None,
        f"{evaluator_name}:版編集": None,
        f"{evaluator_name}:自己一貫性": None,
        f"{evaluator_name}:外部知識必要": None,
        f"{evaluator_name}:外部知識不要": None,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": None, f"{evaluator_name}:pattern_match(%)": None}


def test_multichallenge_calc_metrics_from_raw_outputs_invalid_patterns(evaluator):
    raw_outputs = [
        MultiChallengeDatasetItemForEvaluation(
            ID=1,
            prompt=["..."],
            axis="INSTRUCTION_RETENTION",
            target_question="...",
            requires_external_knowledge=True,
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["..."],
            pattern=["YEA"],
            error_messages=[[]],
        ),
    ]
    with pytest.raises(RuntimeError, match="Invalid pattern: YEA"):
        evaluator._calc_metrics_from_raw_outputs(raw_outputs)
