import pytest
from omegaconf import OmegaConf

from llm_jp_judge.client.remote import OpenAI
from llm_jp_judge.dashboard.base import BaseDashboard
from llm_jp_judge.dataset.quality import QualityDatasetItem, QualityDatasetItemForEvaluation
from llm_jp_judge.evaluator.quality import QualityEvaluator


evaluator_name = "quality_ja"

prompt_template_cfg = OmegaConf.load("src/llm_jp_judge/config/benchmark/prompt/evaluate/quality_ja.yaml")
prompt_template = OmegaConf.to_container(prompt_template_cfg, resolve=True, throw_on_missing=True)


@pytest.fixture
def create_mock_evaluator(mocker):
    def _create(mock_response="mock response"):
        client = OpenAI(model_name="...", api_key="...", max_retries=0)
        mocker.patch.object(client, "async_request", return_value=mock_response)
        dashboard = BaseDashboard()
        return QualityEvaluator(client, dashboard, prompt_template, name=evaluator_name)

    return _create


def test_quality_get_raw_outputs(create_mock_evaluator):
    mock_response = """mock response 2
正確性(評価理由): ...
正確性: [[3]]

流暢性(評価理由): ...
流暢性: [[1]]

詳細性(評価理由): ...
詳細性: [[1]]

関連性(評価理由): ...
関連性: [[2]]

総合評価(評価理由): ...
総合評価: [[2]]
"""
    mock_evaluator = create_mock_evaluator(mock_response=mock_response)
    responses = [
        QualityDatasetItem(
            ID=1,
            prompt=["prompt 1"],
            text=["prompt 1"],
            response=["response 1"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 1
    assert raw_outputs[0] == QualityDatasetItemForEvaluation(
        ID=1,
        prompt=[prompt_template["prompt_template"].format(question=["prompt 1"], response=["response 1"])],
        text=["prompt 1"],
        generate_prompt=["prompt 1"],
        generate_response=["response 1"],
        generate_errors=[[]],
        response=[mock_response],
        pattern=[{"正確性": 3, "流暢性": 1, "詳細性": 1, "関連性": 2, "総合評価": 2}],
        error_messages=[[]],
    )


def test_quality_get_raw_outputs_invalid_scores(create_mock_evaluator):
    mock_response = """mock response 2
正確性(評価理由): ...
正確性: [[3]]

流暢性(評価理由): ...
流暢性: [[999]]

詳細性(評価理由): ...
詳細性: [[1]]

関連性(評価理由): ...
関連性: [[2]]

総合評価(評価理由): ...
総合評価: [[2]]
"""
    mock_evaluator = create_mock_evaluator(mock_response=mock_response)
    responses = [
        QualityDatasetItem(
            ID=2,
            prompt=["prompt 2"],
            text=["prompt 2"],
            response=["response 2"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 1
    assert raw_outputs[0] == QualityDatasetItemForEvaluation(
        ID=2,
        prompt=[prompt_template["prompt_template"].format(question=["prompt 2"], response=["response 2"])],
        text=["prompt 2"],
        generate_prompt=["prompt 2"],
        generate_response=["response 2"],
        generate_errors=[[]],
        response=[mock_response],
        pattern=[None],
        error_messages=[["Invalid score format"]],
    )


def test_quality_get_raw_outputs_no_scores(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="mock response 3")
    responses = [
        QualityDatasetItem(
            ID=3,
            prompt=["prompt 3"],
            text=["prompt 3"],
            response=["response 3"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 1
    assert raw_outputs[0] == QualityDatasetItemForEvaluation(
        ID=3,
        prompt=[prompt_template["prompt_template"].format(question=["prompt 3"], response=["response 3"])],
        text=["prompt 3"],
        generate_prompt=["prompt 3"],
        generate_response=["response 3"],
        generate_errors=[[]],
        response=["mock response 3"],
        pattern=[None],
        error_messages=[["Invalid score format"]],
    )


def test_quality_calc_metrics_from_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    raw_outputs = [
        QualityDatasetItemForEvaluation(
            ID=1,
            prompt=["..."],
            text=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=[{"正確性": 3, "流暢性": 1, "詳細性": 1, "関連性": 2, "総合評価": 2}],
            error_messages=[[]],
        ),
        QualityDatasetItemForEvaluation(
            ID=2,
            prompt=["..."],
            text=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=[{"正確性": 4, "流暢性": 5, "詳細性": 4, "関連性": 3, "総合評価": 4}],
            error_messages=[[]],
        ),
        QualityDatasetItemForEvaluation(
            ID=3,
            prompt=["..."],
            text=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=[None],
            pattern=[None],
            error_messages=[[]],
        ),
        QualityDatasetItemForEvaluation(
            ID=4,
            prompt=["..."],
            text=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=[None],
            error_messages=[[]],
        ),
    ]
    ave_scores, error_rates = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:正確性": 3.5,
        f"{evaluator_name}:流暢性": 3.0,
        f"{evaluator_name}:詳細性": 2.5,
        f"{evaluator_name}:関連性": 2.5,
        f"{evaluator_name}:総合評価": 3.0,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": 25.0, f"{evaluator_name}:pattern_match(%)": 50.0}


def test_quality_calc_metrics_from_no_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    raw_outputs = []
    ave_scores, error_rates = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:正確性": None,
        f"{evaluator_name}:流暢性": None,
        f"{evaluator_name}:詳細性": None,
        f"{evaluator_name}:関連性": None,
        f"{evaluator_name}:総合評価": None,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": None, f"{evaluator_name}:pattern_match(%)": None}


def test_quality_calc_metrics_from_raw_outputs_invalid_scores(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    raw_outputs = [
        QualityDatasetItemForEvaluation(
            ID=1,
            prompt=["..."],
            text=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=[{"正確性": 3, "流暢性": 999, "詳細性": 1, "関連性": 2, "総合評価": 2}],
            error_messages=[[]],
        ),
    ]
    with pytest.raises(RuntimeError, match="Invalid score for 流暢性: 999"):
        mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)


def test_quality_log_raw_outputs(create_mock_evaluator, mocker):
    mock_evaluator = create_mock_evaluator()
    mock_dashboard_log_table = mocker.patch("llm_jp_judge.dashboard.base.BaseDashboard.log_table")

    raw_outputs = [
        QualityDatasetItemForEvaluation(
            ID=1,
            prompt=["prompt 1"],
            text=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["response 1"],
            pattern=[{"正確性": 3, "流暢性": 1, "詳細性": 1, "関連性": 2, "総合評価": 2}],
            error_messages=[[]],
        ),
        QualityDatasetItemForEvaluation(
            ID=2,
            prompt=["prompt 2"],
            text=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[["generate error 2"]],
            response=[None],
            pattern=[None],
            error_messages=[["error 2"]],
        ),
    ]
    mock_evaluator.log_raw_outputs(raw_outputs)

    mock_dashboard_log_table.assert_called_with(
        f"{evaluator_name}_raw_output_table",
        columns=[
            "id",
            "evaluation prompt",
            "evaluation response",
            *prompt_template["metrics"],
            "generate errors",
            "evaluation errors",
        ],
        data=[
            [1, "prompt 1", "response 1", 3, 1, 1, 2, 2, "[]", "[]"],
            [2, "prompt 2", None, None, None, None, None, None, '["generate error 2"]', '["error 2"]'],
        ],
    )
