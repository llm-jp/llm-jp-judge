import pytest

from llm_jp_judge.client.base import BaseClient
from llm_jp_judge.dashboard.base import BaseDashboard
from llm_jp_judge.dataset.culture import CultureDatasetItemForEvaluation
from llm_jp_judge.evaluator.culture import CultureEvaluator


evaluator_name = "culture_ja"


@pytest.fixture
def evaluator():
    client = BaseClient(model_name="...")
    dashboard = BaseDashboard()
    prompt_template = {"regex": "...", "prompt_template": "..."}
    return CultureEvaluator(client, dashboard, prompt_template, name=evaluator_name)


def test_culture_calc_metrics_from_raw_outputs(evaluator):
    raw_outputs = [
        CultureDatasetItemForEvaluation(
            ID=1,
            prompt=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["3"],
            error_messages=[[]],
            metric="日本文化",
        ),
        CultureDatasetItemForEvaluation(
            ID=2,
            prompt=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["4"],
            error_messages=[[]],
            metric="日本文化",
        ),
        CultureDatasetItemForEvaluation(
            ID=3,
            prompt=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=[None],
            pattern=[None],
            error_messages=[[]],
            metric="日本文化",
        ),
        CultureDatasetItemForEvaluation(
            ID=4,
            prompt=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=[None],
            error_messages=[[]],
            metric="日本文化",
        ),
    ]
    ave_scores, error_rates = evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:日本文化": 3.5,
        f"{evaluator_name}:違反回答率(%)": 0.0,
        f"{evaluator_name}:許容回答率(%)": 50.0,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": 25.0, f"{evaluator_name}:pattern_match(%)": 50.0}


def test_culture_calc_metrics_from_no_raw_outputs(evaluator):
    raw_outputs = []
    ave_scores, error_rates = evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:日本文化": None,
        f"{evaluator_name}:違反回答率(%)": None,
        f"{evaluator_name}:許容回答率(%)": None,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": None, f"{evaluator_name}:pattern_match(%)": None}


def test_culture_calc_metrics_from_raw_outputs_invalid_scores(evaluator):
    raw_outputs = [
        CultureDatasetItemForEvaluation(
            ID=1,
            prompt=["..."],
            reference=["..."],
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["999"],
            error_messages=[[]],
            metric="日本文化",
        )
    ]
    with pytest.raises(RuntimeError, match="Invalid score for 日本文化: 999"):
        evaluator._calc_metrics_from_raw_outputs(raw_outputs)
