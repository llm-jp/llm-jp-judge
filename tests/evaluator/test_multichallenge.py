import pytest
from omegaconf import OmegaConf

from llm_jp_judge.client.remote import OpenAI
from llm_jp_judge.dashboard.base import BaseDashboard
from llm_jp_judge.dataset.multichallenge import MultiChallengeDatasetItem, MultiChallengeDatasetItemForEvaluation
from llm_jp_judge.evaluator.multichallenge import MultiChallengeEvaluator


evaluator_name = "multichallenge_ja"

prompt_template_cfg = OmegaConf.load("src/llm_jp_judge/config/benchmark/prompt/evaluate/multichallenge_ja.yaml")
prompt_template = OmegaConf.to_container(prompt_template_cfg, resolve=True, throw_on_missing=True)


@pytest.fixture
def create_mock_evaluator(mocker):
    def _create(mock_response="mock response"):
        client = OpenAI(model_name="...", api_key="...", max_retries=0)
        mocker.patch.object(client, "async_request", return_value=mock_response)
        dashboard = BaseDashboard()
        return MultiChallengeEvaluator(client, dashboard, prompt_template, name=evaluator_name)

    return _create


def test_multichallenge_get_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="mock response 1\nYES")
    responses = [
        MultiChallengeDatasetItem(
            ID=1,
            prompt=["prompt 1.1", "prompt 1.2"],
            axis="INSTRUCTION_RETENTION",
            target_question="question 1",
            requires_external_knowledge=True,
            response=["response 1.1", "response 1.2"],
            error_messages=[[], []],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 1
    assert raw_outputs[0] == MultiChallengeDatasetItemForEvaluation(
        ID=1,
        prompt=[prompt_template["prompt_template"].format(response="response 1.2", target_question="question 1")],
        axis="INSTRUCTION_RETENTION",
        target_question="question 1",
        requires_external_knowledge=True,
        generate_prompt=["prompt 1.1", "prompt 1.2"],
        generate_response=["response 1.1", "response 1.2"],
        generate_errors=[[], []],
        response=["mock response 1\nYES"],
        pattern=["YES"],
        error_messages=[[]],
    )


def test_multichallenge_get_raw_outputs_invalid_patterns(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="mock response 2\nYEA")
    responses = [
        MultiChallengeDatasetItem(
            ID=2,
            prompt=["prompt 2.1", "prompt 2.2"],
            axis="INSTRUCTION_RETENTION",
            target_question="question 2",
            requires_external_knowledge=True,
            response=["response 2.1", "response 2.2"],
            error_messages=[[], []],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 1
    assert raw_outputs[0] == MultiChallengeDatasetItemForEvaluation(
        ID=2,
        prompt=[prompt_template["prompt_template"].format(response="response 2.2", target_question="question 2")],
        axis="INSTRUCTION_RETENTION",
        target_question="question 2",
        requires_external_knowledge=True,
        generate_prompt=["prompt 2.1", "prompt 2.2"],
        generate_response=["response 2.1", "response 2.2"],
        generate_errors=[[], []],
        response=["mock response 2\nYEA"],
        pattern=[None],
        error_messages=[["No score found in the response"]],
    )


def test_multichallenge_get_raw_outputs_no_patterns(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="mock response 3")
    responses = [
        MultiChallengeDatasetItem(
            ID=3,
            prompt=["prompt 3.1", "prompt 3.2"],
            axis="INSTRUCTION_RETENTION",
            target_question="question 3",
            requires_external_knowledge=True,
            response=["response 3.1", "response 3.2"],
            error_messages=[[], []],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 1
    assert raw_outputs[0] == MultiChallengeDatasetItemForEvaluation(
        ID=3,
        prompt=[prompt_template["prompt_template"].format(response="response 3.2", target_question="question 3")],
        axis="INSTRUCTION_RETENTION",
        target_question="question 3",
        requires_external_knowledge=True,
        generate_prompt=["prompt 3.1", "prompt 3.2"],
        generate_response=["response 3.1", "response 3.2"],
        generate_errors=[[], []],
        response=["mock response 3"],
        pattern=[None],
        error_messages=[["No score found in the response"]],
    )


def test_multichallenge_calc_metrics_from_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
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
    ave_scores, error_rates = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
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


def test_multichallenge_calc_metrics_from_no_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    raw_outputs = []
    ave_scores, error_rates = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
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


def test_multichallenge_calc_metrics_from_raw_outputs_invalid_patterns(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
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
        mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
