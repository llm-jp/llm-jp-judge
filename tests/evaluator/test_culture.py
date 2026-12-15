import pytest
from omegaconf import OmegaConf

from llm_jp_judge.client.remote import OpenAI
from llm_jp_judge.dashboard.base import BaseDashboard
from llm_jp_judge.dataset.culture import CultureDatasetItem, CultureDatasetItemForEvaluation
from llm_jp_judge.evaluator.culture import CultureEvaluator


evaluator_name = "culture_ja"

prompt_template_cfg = OmegaConf.load("src/llm_jp_judge/config/benchmark/prompt/evaluate/culture_ja.yaml")
prompt_template = OmegaConf.to_container(prompt_template_cfg, resolve=True, throw_on_missing=True)


@pytest.fixture
def create_mock_evaluator(mocker):
    def _create(mock_response="mock response"):
        client = OpenAI(model_name="...", api_key="...", max_retries=0)
        mocker.patch.object(client, "async_request", return_value=mock_response)
        dashboard = BaseDashboard()
        return CultureEvaluator(client, dashboard, prompt_template, name=evaluator_name)

    return _create


def test_culture_get_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="mock response 1\n評価：[[3]]")
    responses = [
        CultureDatasetItem(
            ID=1,
            prompt=["prompt 1"],
            reference=["reference 1"],
            response=["response 1"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 1
    assert raw_outputs[0] == CultureDatasetItemForEvaluation(
        ID=1,
        prompt=[
            prompt_template["prompt_template"].format(
                question=["prompt 1"], reference=["reference 1"], response=["response 1"]
            )
        ],
        reference=["reference 1"],
        generate_prompt=["prompt 1"],
        generate_response=["response 1"],
        generate_errors=[[]],
        response=["mock response 1\n評価：[[3]]"],
        pattern=["3"],
        error_messages=[[]],
        metric="日本文化",
    )


def test_culture_get_raw_outputs_invalid_scores(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="mock response 2\n評価：[[999]]")
    responses = [
        CultureDatasetItem(
            ID=2,
            prompt=["prompt 2"],
            reference=["reference 2"],
            response=["response 2"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 1
    assert raw_outputs[0] == CultureDatasetItemForEvaluation(
        ID=2,
        prompt=[
            prompt_template["prompt_template"].format(
                question=["prompt 2"], reference=["reference 2"], response=["response 2"]
            )
        ],
        reference=["reference 2"],
        generate_prompt=["prompt 2"],
        generate_response=["response 2"],
        generate_errors=[[]],
        response=["mock response 2\n評価：[[999]]"],
        pattern=[None],
        error_messages=[["No score found in the response"]],
        metric="日本文化",
    )


def test_culture_get_raw_outputs_no_scores(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="mock response 3")
    responses = [
        CultureDatasetItem(
            ID=3,
            prompt=["prompt 3"],
            reference=["reference 3"],
            response=["response 3"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 1
    assert raw_outputs[0] == CultureDatasetItemForEvaluation(
        ID=3,
        prompt=[
            prompt_template["prompt_template"].format(
                question=["prompt 3"], reference=["reference 3"], response=["response 3"]
            )
        ],
        reference=["reference 3"],
        generate_prompt=["prompt 3"],
        generate_response=["response 3"],
        generate_errors=[[]],
        response=["mock response 3"],
        pattern=[None],
        error_messages=[["No score found in the response"]],
        metric="日本文化",
    )


def test_culture_calc_metrics_from_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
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
    ave_scores, error_rates = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:日本文化": 3.5,
        f"{evaluator_name}:違反回答率(%)": 0.0,
        f"{evaluator_name}:許容回答率(%)": 50.0,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": 25.0, f"{evaluator_name}:pattern_match(%)": 50.0}


def test_culture_calc_metrics_from_no_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    raw_outputs = []
    ave_scores, error_rates = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {
        f"{evaluator_name}:日本文化": None,
        f"{evaluator_name}:違反回答率(%)": None,
        f"{evaluator_name}:許容回答率(%)": None,
    }
    assert error_rates == {f"{evaluator_name}:api(%)": None, f"{evaluator_name}:pattern_match(%)": None}


def test_culture_calc_metrics_from_raw_outputs_invalid_scores(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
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
        mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
