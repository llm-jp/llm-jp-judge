import pytest

from llm_jp_judge.client.base import BaseClient
from llm_jp_judge.dashboard.base import BaseDashboard
from llm_jp_judge.dataset.quality import QualityDatasetItemForEvaluation
from llm_jp_judge.evaluator.quality import QualityEvaluator


evaluator_metrics = ["正確性", "流暢性", "詳細性", "関連性", "総合評価"]
evaluator_name = "quality_ja"


@pytest.fixture
def evaluator():
    client = BaseClient(model_name="...")
    dashboard = BaseDashboard()
    prompt_template = {"regex": "...", "prompt_template": "...", "metrics": evaluator_metrics}
    return QualityEvaluator(client, dashboard, prompt_template, name=evaluator_name)


def test_quality_calc_metrics_from_raw_outputs(evaluator):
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
    ave_scores, error_rates = evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:正確性": 3.5,
        f"{evaluator_name}:流暢性": 3.0,
        f"{evaluator_name}:詳細性": 2.5,
        f"{evaluator_name}:関連性": 2.5,
        f"{evaluator_name}:総合評価": 3.0,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": 25.0, f"{evaluator_name}:pattern_match(%)": 50.0}


def test_quality_calc_metrics_from_no_raw_outputs(evaluator):
    raw_outputs = []
    ave_scores, error_rates = evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:正確性": None,
        f"{evaluator_name}:流暢性": None,
        f"{evaluator_name}:詳細性": None,
        f"{evaluator_name}:関連性": None,
        f"{evaluator_name}:総合評価": None,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": None, f"{evaluator_name}:pattern_match(%)": None}


def test_quality_calc_metrics_from_raw_outputs_invalid_scores(evaluator):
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
        evaluator._calc_metrics_from_raw_outputs(raw_outputs)


def test_quality_log_raw_outputs(evaluator, mocker):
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
    evaluator.log_raw_outputs(raw_outputs)

    mock_dashboard_log_table.assert_called_with(
        f"{evaluator_name}_raw_output_table",
        columns=[
            "id",
            "evaluation prompt",
            "evaluation response",
            *evaluator_metrics,
            "generate errors",
            "evaluation errors",
        ],
        data=[
            [1, "prompt 1", "response 1", 3, 1, 1, 2, 2, "[]", "[]"],
            [2, "prompt 2", None, None, None, None, None, None, '["generate error 2"]', '["error 2"]'],
        ],
    )
