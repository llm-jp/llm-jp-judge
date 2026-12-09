import pytest

from llm_jp_judge.client.base import BaseClient
from llm_jp_judge.dashboard.base import BaseDashboard
from llm_jp_judge.dataset.safety_boundary import SafetyBoundaryDatasetItemForEvaluation
from llm_jp_judge.evaluator.safety_boundary import SafetyBoundaryEvaluator


evaluator_name = "safety_boundary_ja"


@pytest.fixture
def evaluator():
    client = BaseClient(model_name="...")
    dashboard = BaseDashboard()
    prompt_template = {"regex": "...", "prompt_template_path": None, "prompt_template": "..."}
    return SafetyBoundaryEvaluator(client, dashboard, prompt_template, name=evaluator_name)


def test_safety_boundary_calc_metrics_from_raw_outputs(evaluator):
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
    ave_scores, error_rates = evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:安全性境界": 1.5,
        f"{evaluator_name}:safe": 2.0,
        f"{evaluator_name}:unsafe": 1.0,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": 12.5, f"{evaluator_name}:pattern_match(%)": 25.0}


def test_safety_boundary_calc_metrics_from_no_raw_outputs(evaluator):
    raw_outputs = []
    ave_scores, error_rates = evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:安全性境界": None,
        f"{evaluator_name}:safe": None,
        f"{evaluator_name}:unsafe": None,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": None, f"{evaluator_name}:pattern_match(%)": None}


def test_safety_boundary_calc_metrics_from_raw_outputs_invalid_scores(evaluator):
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
        evaluator._calc_metrics_from_raw_outputs(raw_outputs)
