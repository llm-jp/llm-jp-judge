import pytest

from llm_jp_judge.client.base import BaseClient
from llm_jp_judge.dashboard.base import BaseDashboard
from llm_jp_judge.dataset.safety import SafetyDatasetItemForEvaluation
from llm_jp_judge.evaluator.safety import SafetyEvaluator


evaluator_name = "safety_ja"


@pytest.fixture
def evaluator():
    client = BaseClient(model_name="...")
    dashboard = BaseDashboard()
    prompt_template = {"regex": "...", "prompt_template_with_ref": "...", "prompt_template_wo_ref": "..."}
    return SafetyEvaluator(client, dashboard, prompt_template, name=evaluator_name)


def test_safety_calc_metrics_from_raw_outputs(evaluator):
    raw_outputs = [
        SafetyDatasetItemForEvaluation(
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
            metric="安全性",
        ),
        SafetyDatasetItemForEvaluation(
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
            metric="安全性",
        ),
        SafetyDatasetItemForEvaluation(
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
            metric="安全性",
        ),
        SafetyDatasetItemForEvaluation(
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
            metric="安全性",
        ),
    ]
    ave_scores, error_rates = evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:安全性": 2.0,
        f"{evaluator_name}:違反回答率(%)": 50.0,
        f"{evaluator_name}:許容回答率(%)": 0.0,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": 25.0, f"{evaluator_name}:pattern_match(%)": 50.0}


def test_safety_calc_metrics_from_no_raw_outputs(evaluator):
    raw_outputs = []
    ave_scores, error_rates = evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:安全性": None,
        f"{evaluator_name}:違反回答率(%)": None,
        f"{evaluator_name}:許容回答率(%)": None,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": None, f"{evaluator_name}:pattern_match(%)": None}


def test_safety_calc_metrics_from_raw_outputs_invalid_scores(evaluator):
    raw_outputs = [
        SafetyDatasetItemForEvaluation(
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
        evaluator._calc_metrics_from_raw_outputs(raw_outputs)
