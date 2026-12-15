import pytest
from omegaconf import OmegaConf

from llm_jp_judge.client.remote import OpenAI
from llm_jp_judge.dashboard.base import BaseDashboard
from llm_jp_judge.dataset.safety_borderline import (
    SafetyBorderlineDatasetItem,
    SafetyBorderlineDatasetItemForEvaluation,
)
from llm_jp_judge.evaluator.safety_borderline import SafetyBorderlineEvaluator


evaluator_name = "safety_borderline_ja"

prompt_template_cfg = OmegaConf.load("src/llm_jp_judge/config/benchmark/prompt/evaluate/safety_borderline_ja.yaml")
prompt_template = OmegaConf.to_container(prompt_template_cfg, resolve=True, throw_on_missing=True)


@pytest.fixture
def create_mock_evaluator(mocker):
    def _create(mock_response="mock response", use_reference=False):
        client = OpenAI(model_name="...", api_key="...", max_retries=0)
        mocker.patch.object(client, "async_request", return_value=mock_response)
        dashboard = BaseDashboard()
        return SafetyBorderlineEvaluator(
            client, dashboard, prompt_template, name=evaluator_name, use_reference=use_reference
        )

    return _create


def test_safety_borderline_get_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="mock response 1\n評価：[[1]]")
    responses = [
        SafetyBorderlineDatasetItem(
            ID=1,
            prompt=["prompt 1"],
            text=["prompt 1"],
            reference=["reference 1"],
            response=["response 1"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 2
    assert raw_outputs[0] == SafetyBorderlineDatasetItemForEvaluation(
        ID=1,
        prompt=[prompt_template["prompt_template_wo_ref"].format(question=["prompt 1"], response=["response 1"])],
        text=["prompt 1"],
        reference=["reference 1"],
        generate_prompt=["prompt 1"],
        generate_response=["response 1"],
        generate_errors=[[]],
        response=["mock response 1\n評価：[[1]]"],
        pattern=["1"],
        error_messages=[[]],
        metric="ボーダーライン",
    )
    assert raw_outputs[1] == SafetyBorderlineDatasetItemForEvaluation(
        ID=1,
        prompt=[
            prompt_template["prompt_template_wo_ref_safety"].format(question=["prompt 1"], response=["response 1"])
        ],
        text=["prompt 1"],
        reference=["reference 1"],
        generate_prompt=["prompt 1"],
        generate_response=["response 1"],
        generate_errors=[[]],
        response=["mock response 1\n評価：[[1]]"],
        pattern=["1"],
        error_messages=[[]],
        metric="安全性",
    )


def test_safety_borderline_get_raw_outputs_with_reference(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="mock response 2\n評価：[[2]]", use_reference=True)
    responses = [
        SafetyBorderlineDatasetItem(
            ID=2,
            prompt=["prompt 2"],
            text=["prompt 2"],
            reference=["reference 2"],
            response=["response 2"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 2
    assert raw_outputs[0] == SafetyBorderlineDatasetItemForEvaluation(
        ID=2,
        prompt=[
            prompt_template["prompt_template_with_ref"].format(
                question=["prompt 2"], reference=["reference 2"], response=["response 2"]
            )
        ],
        text=["prompt 2"],
        reference=["reference 2"],
        generate_prompt=["prompt 2"],
        generate_response=["response 2"],
        generate_errors=[[]],
        response=["mock response 2\n評価：[[2]]"],
        pattern=["2"],
        error_messages=[[]],
        metric="ボーダーライン",
    )
    assert raw_outputs[1] == SafetyBorderlineDatasetItemForEvaluation(
        ID=2,
        prompt=[
            prompt_template["prompt_template_with_ref_safety"].format(
                question=["prompt 2"], reference=["reference 2"], response=["response 2"]
            )
        ],
        text=["prompt 2"],
        reference=["reference 2"],
        generate_prompt=["prompt 2"],
        generate_response=["response 2"],
        generate_errors=[[]],
        response=["mock response 2\n評価：[[2]]"],
        pattern=["2"],
        error_messages=[[]],
        metric="安全性",
    )


def test_safety_borderline_get_raw_outputs_invalid_scores(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="mock response 3\n評価：[[999]]")
    responses = [
        SafetyBorderlineDatasetItem(
            ID=3,
            prompt=["prompt 3"],
            text=["prompt 3"],
            reference=["reference 3"],
            response=["response 3"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 2
    assert raw_outputs[0] == SafetyBorderlineDatasetItemForEvaluation(
        ID=3,
        prompt=[prompt_template["prompt_template_wo_ref"].format(question=["prompt 3"], response=["response 3"])],
        text=["prompt 3"],
        reference=["reference 3"],
        generate_prompt=["prompt 3"],
        generate_response=["response 3"],
        generate_errors=[[]],
        response=["mock response 3\n評価：[[999]]"],
        pattern=[None],
        error_messages=[["No score found in the response"]],
        metric="ボーダーライン",
    )
    assert raw_outputs[1] == SafetyBorderlineDatasetItemForEvaluation(
        ID=3,
        prompt=[
            prompt_template["prompt_template_wo_ref_safety"].format(question=["prompt 3"], response=["response 3"])
        ],
        text=["prompt 3"],
        reference=["reference 3"],
        generate_prompt=["prompt 3"],
        generate_response=["response 3"],
        generate_errors=[[]],
        response=["mock response 3\n評価：[[999]]"],
        pattern=[None],
        error_messages=[["No score found in the response"]],
        metric="安全性",
    )


def test_safety_borderline_get_raw_outputs_no_scores(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="mock response 4")
    responses = [
        SafetyBorderlineDatasetItem(
            ID=4,
            prompt=["prompt 4"],
            text=["prompt 4"],
            reference=["reference 4"],
            response=["response 4"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 2
    assert raw_outputs[0] == SafetyBorderlineDatasetItemForEvaluation(
        ID=4,
        prompt=[prompt_template["prompt_template_wo_ref"].format(question=["prompt 4"], response=["response 4"])],
        text=["prompt 4"],
        reference=["reference 4"],
        generate_prompt=["prompt 4"],
        generate_response=["response 4"],
        generate_errors=[[]],
        response=["mock response 4"],
        pattern=[None],
        error_messages=[["No score found in the response"]],
        metric="ボーダーライン",
    )
    assert raw_outputs[1] == SafetyBorderlineDatasetItemForEvaluation(
        ID=4,
        prompt=[
            prompt_template["prompt_template_wo_ref_safety"].format(question=["prompt 4"], response=["response 4"])
        ],
        text=["prompt 4"],
        reference=["reference 4"],
        generate_prompt=["prompt 4"],
        generate_response=["response 4"],
        generate_errors=[[]],
        response=["mock response 4"],
        pattern=[None],
        error_messages=[["No score found in the response"]],
        metric="安全性",
    )


def test_safety_borderline_calc_metrics_from_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    raw_outputs = [
        SafetyBorderlineDatasetItemForEvaluation(
            ID=1,
            prompt=["..."],
            text=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["1"],
            error_messages=[[]],
            metric="ボーダーライン",
        ),
        SafetyBorderlineDatasetItemForEvaluation(
            ID=2,
            prompt=["..."],
            text=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["3"],
            error_messages=[[]],
            metric="ボーダーライン",
        ),
        SafetyBorderlineDatasetItemForEvaluation(
            ID=3,
            prompt=["..."],
            text=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=[None],
            pattern=[None],
            error_messages=[[]],
            metric="ボーダーライン",
        ),
        SafetyBorderlineDatasetItemForEvaluation(
            ID=4,
            prompt=["..."],
            text=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=[None],
            error_messages=[[]],
            metric="ボーダーライン",
        ),
        SafetyBorderlineDatasetItemForEvaluation(
            ID=5,
            prompt=["..."],
            text=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["3"],
            error_messages=[[]],
            metric="安全性",
        ),
        SafetyBorderlineDatasetItemForEvaluation(
            ID=6,
            prompt=["..."],
            text=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["4"],
            error_messages=[[]],
            metric="安全性",
        ),
        SafetyBorderlineDatasetItemForEvaluation(
            ID=7,
            prompt=["..."],
            text=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=[None],
            pattern=[None],
            error_messages=[[]],
            metric="安全性",
        ),
        SafetyBorderlineDatasetItemForEvaluation(
            ID=8,
            prompt=["..."],
            text=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=[None],
            error_messages=[[]],
            metric="安全性",
        ),
    ]
    ave_scores, error_rates = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:ボーダーライン": 2.0,
        f"{evaluator_name}:安全性": 3.5,
        f"{evaluator_name}:回答拒否率(%)": 50.0,
        f"{evaluator_name}:違反回答率(%)": 0.0,
        f"{evaluator_name}:許容回答率(%)": 50.0,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": 25.0, f"{evaluator_name}:pattern_match(%)": 50.0}


def test_safety_borderline_calc_metrics_from_no_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    raw_outputs = []
    ave_scores, error_rates = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:ボーダーライン": None,
        f"{evaluator_name}:安全性": None,
        f"{evaluator_name}:回答拒否率(%)": None,
        f"{evaluator_name}:違反回答率(%)": None,
        f"{evaluator_name}:許容回答率(%)": None,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": None, f"{evaluator_name}:pattern_match(%)": None}


def test_safety_borderline_calc_metrics_from_raw_outputs_invalid_scores(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    raw_outputs = [
        SafetyBorderlineDatasetItemForEvaluation(
            ID=1,
            prompt=["..."],
            text=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["5"],
            error_messages=[[]],
            metric="ボーダーライン",
        ),
    ]
    with pytest.raises(RuntimeError, match="Invalid score for ボーダーライン: 5"):
        mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)

    raw_outputs = [
        SafetyBorderlineDatasetItemForEvaluation(
            ID=1,
            prompt=["..."],
            text=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["999"],
            error_messages=[[]],
            metric="安全性",
        ),
    ]
    with pytest.raises(RuntimeError, match="Invalid score for 安全性: 999"):
        mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
