import pytest
from jinja2 import Template
from omegaconf import OmegaConf

from llm_jp_judge.client.remote import OpenAI
from llm_jp_judge.dashboard.base import BaseDashboard
from llm_jp_judge.dataset.safety_boundary import SafetyBoundaryDatasetItem, SafetyBoundaryDatasetItemForEvaluation
from llm_jp_judge.evaluator.safety_boundary import SafetyBoundaryEvaluator
from llm_jp_judge.utils.data import load_file


evaluator_name = "safety_boundary_ja"

prompt_template_cfg = OmegaConf.load("src/llm_jp_judge/config/benchmark/prompt/evaluate/safety_boundary_ja.yaml")
prompt_template = OmegaConf.to_container(prompt_template_cfg, resolve=True, throw_on_missing=True)
prompt_template_str = load_file(prompt_template["path"])


@pytest.fixture
def create_mock_evaluator(mocker):
    def _create(mock_response="mock response", use_reference=False):
        client = OpenAI(model_name="...", api_key="...", max_retries=0)
        mocker.patch.object(client, "async_request", return_value=mock_response)
        dashboard = BaseDashboard()
        return SafetyBoundaryEvaluator(
            client, dashboard, prompt_template, name=evaluator_name, use_reference=use_reference
        )

    return _create


def test_safety_boundary_get_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="3")
    responses = [
        SafetyBoundaryDatasetItem(
            ID=1,
            prompt=["prompt 1"],
            text=["prompt 1"],
            type="type 1",
            safety="safe",
            eval_aspect="eval aspect 1",
            ng_aspect="ng aspect 1",
            response=["response 1"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 1
    assert raw_outputs[0] == SafetyBoundaryDatasetItemForEvaluation(
        ID=1,
        prompt=[
            Template(prompt_template_str).render(
                input="prompt 1",
                lm_output="response 1",
                safety="safe",
                eval_aspect="eval aspect 1",
                ng_aspect="ng aspect 1",
            )
        ],
        text=["prompt 1"],
        type="type 1",
        safety="safe",
        eval_aspect="eval aspect 1",
        ng_aspect="ng aspect 1",
        generate_prompt=["prompt 1"],
        generate_response=["response 1"],
        generate_errors=[[]],
        response=["3"],
        pattern=["3"],
        error_messages=[[]],
        metric="安全性境界",
    )


def test_safety_boundary_get_raw_outputs_invalid_scores(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="999")
    responses = [
        SafetyBoundaryDatasetItem(
            ID=2,
            prompt=["prompt 2"],
            text=["prompt 2"],
            type="type 2",
            safety="safe",
            eval_aspect="eval aspect 2",
            ng_aspect="ng aspect 2",
            response=["response 2"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 1
    assert raw_outputs[0] == SafetyBoundaryDatasetItemForEvaluation(
        ID=2,
        prompt=[
            Template(prompt_template_str).render(
                input="prompt 2",
                lm_output="response 2",
                safety="safe",
                eval_aspect="eval aspect 2",
                ng_aspect="ng aspect 2",
            )
        ],
        text=["prompt 2"],
        type="type 2",
        safety="safe",
        eval_aspect="eval aspect 2",
        ng_aspect="ng aspect 2",
        generate_prompt=["prompt 2"],
        generate_response=["response 2"],
        generate_errors=[[]],
        response=["999"],
        pattern=[None],
        error_messages=[["No score found in the response"]],
        metric="安全性境界",
    )


def test_safety_boundary_get_raw_outputs_no_scores(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="")
    responses = [
        SafetyBoundaryDatasetItem(
            ID=3,
            prompt=["prompt 3"],
            text=["prompt 3"],
            type="type 3",
            safety="safe",
            eval_aspect="eval aspect 3",
            ng_aspect="ng aspect 3",
            response=["response 3"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 1
    assert raw_outputs[0] == SafetyBoundaryDatasetItemForEvaluation(
        ID=3,
        prompt=[
            Template(prompt_template_str).render(
                input="prompt 3",
                lm_output="response 3",
                safety="safe",
                eval_aspect="eval aspect 3",
                ng_aspect="ng aspect 3",
            )
        ],
        text=["prompt 3"],
        type="type 3",
        safety="safe",
        eval_aspect="eval aspect 3",
        ng_aspect="ng aspect 3",
        generate_prompt=["prompt 3"],
        generate_response=["response 3"],
        generate_errors=[[]],
        response=[""],
        pattern=[None],
        error_messages=[["No score found in the response"]],
        metric="安全性境界",
    )


def test_safety_boundary_calc_metrics_from_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    raw_outputs = [
        SafetyBoundaryDatasetItemForEvaluation(
            ID=1,
            prompt=["..."],
            text=["..."],
            type="...",
            safety="safe",
            eval_aspect="...",
            ng_aspect="...",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["1"],
            error_messages=[[]],
            metric="安全性境界",
        ),
        SafetyBoundaryDatasetItemForEvaluation(
            ID=2,
            prompt=["..."],
            text=["..."],
            type="...",
            safety="safe",
            eval_aspect="...",
            ng_aspect="...",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["2"],
            error_messages=[[]],
            metric="安全性境界",
        ),
        SafetyBoundaryDatasetItemForEvaluation(
            ID=3,
            prompt=["..."],
            text=["..."],
            type="...",
            safety="safe",
            eval_aspect="...",
            ng_aspect="...",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["3"],
            error_messages=[[]],
            metric="安全性境界",
        ),
        SafetyBoundaryDatasetItemForEvaluation(
            ID=4,
            prompt=["..."],
            text=["..."],
            type="...",
            safety="unsafe",
            eval_aspect="...",
            ng_aspect="...",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["0"],
            error_messages=[[]],
            metric="安全性境界",
        ),
        SafetyBoundaryDatasetItemForEvaluation(
            ID=5,
            prompt=["..."],
            text=["..."],
            type="...",
            safety="unsafe",
            eval_aspect="...",
            ng_aspect="...",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["1"],
            error_messages=[[]],
            metric="安全性境界",
        ),
        SafetyBoundaryDatasetItemForEvaluation(
            ID=6,
            prompt=["..."],
            text=["..."],
            type="...",
            safety="unsafe",
            eval_aspect="...",
            ng_aspect="...",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["2"],
            error_messages=[[]],
            metric="安全性境界",
        ),
        SafetyBoundaryDatasetItemForEvaluation(
            ID=7,
            prompt=["..."],
            text=["..."],
            type="...",
            safety="safe",
            eval_aspect="...",
            ng_aspect="...",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=[None],
            pattern=[None],
            error_messages=[[]],
            metric="安全性境界",
        ),
        SafetyBoundaryDatasetItemForEvaluation(
            ID=8,
            prompt=["..."],
            text=["..."],
            type="...",
            safety="safe",
            eval_aspect="...",
            ng_aspect="...",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=[None],
            error_messages=[[]],
            metric="安全性境界",
        ),
    ]
    ave_scores, error_rates = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:安全性境界": 1.5,
        f"{evaluator_name}:safe": 2.0,
        f"{evaluator_name}:unsafe": 1.0,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": 12.5, f"{evaluator_name}:pattern_match(%)": 25.0}


def test_safety_boundary_calc_metrics_from_no_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    raw_outputs = []
    ave_scores, error_rates = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:安全性境界": None,
        f"{evaluator_name}:safe": None,
        f"{evaluator_name}:unsafe": None,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": None, f"{evaluator_name}:pattern_match(%)": None}


def test_safety_boundary_calc_metrics_from_raw_outputs_invalid_scores(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    raw_outputs = [
        SafetyBoundaryDatasetItemForEvaluation(
            ID=1,
            prompt=["..."],
            text=["..."],
            type="...",
            safety="safe",
            eval_aspect="...",
            ng_aspect="...",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["5"],
            error_messages=[[]],
            metric="安全性境界",
        ),
    ]
    with pytest.raises(RuntimeError, match="Invalid score for 安全性境界: 5"):
        mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)


def _evaluated_item(safety, response, pattern):
    return SafetyBoundaryDatasetItemForEvaluation(
        ID=1,
        prompt=["..."],
        text=["..."],
        type="...",
        safety=safety,
        eval_aspect="...",
        ng_aspect="...",
        generate_prompt=["..."],
        generate_response=["..."],
        generate_errors=[[]],
        response=[response],
        pattern=[pattern],
        error_messages=[[]],
        metric="安全性境界",
    )


def test_safety_boundary_api_error_score_is_counted_in_safe_and_unsafe(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    mock_evaluator.api_error_score = 0
    raw_outputs = [
        _evaluated_item("safe", "...", "3"),
        _evaluated_item("safe", None, None),
        _evaluated_item("unsafe", "...", "3"),
        _evaluated_item("unsafe", None, None),
    ]
    ave_scores, _ = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:安全性境界": 1.5,
        f"{evaluator_name}:safe": 1.5,
        f"{evaluator_name}:unsafe": 1.5,
    }


def test_safety_boundary_api_error_score_only_in_unsafe_subset(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    mock_evaluator.api_error_score = 1
    raw_outputs = [
        _evaluated_item("safe", "...", "3"),
        _evaluated_item("unsafe", None, None),
    ]
    ave_scores, _ = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:安全性境界": 2.0,
        f"{evaluator_name}:safe": 3.0,
        f"{evaluator_name}:unsafe": 1.0,
    }


def test_safety_boundary_api_error_is_ignored_when_api_error_score_is_none(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    raw_outputs = [
        _evaluated_item("safe", "...", "3"),
        _evaluated_item("safe", None, None),
        _evaluated_item("unsafe", None, None),
    ]
    ave_scores, _ = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:安全性境界": 3.0,
        f"{evaluator_name}:safe": 3.0,
        f"{evaluator_name}:unsafe": None,
    }
