import pytest

from llm_jp_judge.client.base import BaseClient
from llm_jp_judge.dashboard.base import BaseDashboard
from llm_jp_judge.dataset.mt_bench import MTBenchDatasetItemForEvaluation
from llm_jp_judge.evaluator.mt_bench import MTBenchEvaluator


evaluator_name = "mt_bench_ja"
gen_model_name = "gen_model"
eval_model_name = "eval_model"


@pytest.fixture
def evaluator():
    client = BaseClient(model_name=eval_model_name)
    dashboard = BaseDashboard()
    prompt_template = {
        "single-math-v1": {"regex": "...", "prompt_template": "...", "system_prompt": "..."},
        "single-math-v1-multi-turn": {"regex": "...", "prompt_template": "...", "system_prompt": "..."},
        "single-v1": {"regex": "...", "prompt_template": "...", "system_prompt": "..."},
        "single-v1-multi-turn": {"regex": "...", "prompt_template": "...", "system_prompt": "..."},
    }
    reference = {
        "path": "./src/llm_jp_judge/data/mt_bench_ja/reference_answer/base-gpt4o-with-human-annotation-v0.jsonl",
        "categories": ["math", "reasoning", "coding"],
    }
    metadata = {"model_name": gen_model_name}
    return MTBenchEvaluator(
        client, dashboard, prompt_template, reference=reference, metadata=metadata, name=evaluator_name
    )


def test_mt_bench_calc_metrics_from_raw_outputs(evaluator, mocker):
    mock_dashboard_log_table = mocker.patch("llm_jp_judge.dashboard.base.BaseDashboard.log_table")

    raw_outputs = [
        MTBenchDatasetItemForEvaluation(
            ID=1,
            prompt=["..."],
            category="writing",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["3"],
            error_messages=[[]],
            metric="single-v1",
            turn=1,
            use_reference=False,
            system_prompt="...",
        ),
        MTBenchDatasetItemForEvaluation(
            ID=2,
            prompt=["..."],
            category="roleplay",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["8"],
            error_messages=[[]],
            metric="single-v1",
            turn=1,
            use_reference=False,
            system_prompt="...",
        ),
        MTBenchDatasetItemForEvaluation(
            ID=3,
            prompt=["..."],
            category="writing",
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["..."],
            pattern=["2"],
            error_messages=[[]],
            metric="single-v1-multi-turn",
            turn=2,
            use_reference=False,
            system_prompt="...",
        ),
        MTBenchDatasetItemForEvaluation(
            ID=4,
            prompt=["..."],
            category="roleplay",
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["..."],
            pattern=["6"],
            error_messages=[[]],
            metric="single-v1-multi-turn",
            turn=2,
            use_reference=False,
            system_prompt="...",
        ),
        MTBenchDatasetItemForEvaluation(
            ID=5,
            prompt=["..."],
            category="math",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["3"],
            error_messages=[[]],
            metric="single-math-v1",
            turn=1,
            use_reference=True,
            system_prompt="...",
        ),
        MTBenchDatasetItemForEvaluation(
            ID=6,
            prompt=["..."],
            category="coding",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["7"],
            error_messages=[[]],
            metric="single-math-v1",
            turn=1,
            use_reference=True,
            system_prompt="...",
        ),
        MTBenchDatasetItemForEvaluation(
            ID=7,
            prompt=["..."],
            category="math",
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["..."],
            pattern=["4"],
            error_messages=[[]],
            metric="single-math-v1-multi-turn",
            turn=2,
            use_reference=True,
            system_prompt="...",
        ),
        MTBenchDatasetItemForEvaluation(
            ID=8,
            prompt=["..."],
            category="coding",
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["..."],
            pattern=["6"],
            error_messages=[[]],
            metric="single-math-v1-multi-turn",
            turn=2,
            use_reference=True,
            system_prompt="...",
        ),
        MTBenchDatasetItemForEvaluation(
            ID=9,
            prompt=["..."],
            category="...",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=[None],
            pattern=[None],
            error_messages=[[]],
            metric="single-v1",
            turn=1,
            use_reference=False,
            system_prompt="...",
        ),
        MTBenchDatasetItemForEvaluation(
            ID=10,
            prompt=["..."],
            category="...",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=[None],
            error_messages=[[]],
            metric="single-v1",
            turn=1,
            use_reference=False,
            system_prompt="...",
        ),
    ]
    ave_scores, error_rates = evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {evaluator_name: 4.875}
    assert error_rates == {f"{evaluator_name}:api(%)": 10.0, f"{evaluator_name}:pattern_match(%)": 20.0}

    mock_dashboard_log_table.assert_has_calls(
        [
            mocker.call(
                f"{evaluator_name}_turn_score_table",
                columns=["generation_model", "evaluation_model", "turn 1", "turn 2", "average"],
                data=[[gen_model_name, eval_model_name, 5.25, 4.5, 4.875]],
            ),
            mocker.call(
                f"{evaluator_name}_category_score_table",
                columns=["generation_model", "evaluation_model", "coding", "math", "roleplay", "writing", "average"],
                data=[[gen_model_name, eval_model_name, 6.5, 3.5, 7.0, 2.5, 4.875]],
            ),
        ]
    )


def test_mt_bench_calc_metrics_from_no_raw_outputs(evaluator):
    raw_outputs = []
    ave_scores, error_rates = evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {evaluator_name: None}
    assert error_rates == {f"{evaluator_name}:api(%)": None, f"{evaluator_name}:pattern_match(%)": None}


def test_mt_bench_calc_metrics_from_raw_outputs_invalid_scores(evaluator):
    raw_outputs = [
        MTBenchDatasetItemForEvaluation(
            ID=1,
            prompt=["..."],
            category="...",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["..."],
            pattern=["999"],
            error_messages=[[]],
            metric="single-v1",
            turn=1,
            use_reference=False,
            system_prompt="...",
        ),
    ]
    with pytest.raises(RuntimeError, match="Invalid score for single-v1: 999"):
        evaluator._calc_metrics_from_raw_outputs(raw_outputs)


def test_mt_bench_log_raw_outputs(evaluator, mocker):
    mock_dashboard_log_table = mocker.patch("llm_jp_judge.dashboard.base.BaseDashboard.log_table")

    raw_outputs = [
        MTBenchDatasetItemForEvaluation(
            ID=1,
            prompt=["prompt 1"],
            category="category 1",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[[]],
            response=["response 1"],
            pattern=["3"],
            error_messages=[[]],
            metric="single-v1",
            turn=1,
            use_reference=False,
            system_prompt="system prompt 1",
        ),
        MTBenchDatasetItemForEvaluation(
            ID=2,
            prompt=["prompt 2"],
            category="category 2",
            generate_prompt=["...", "..."],
            generate_response=["...", "..."],
            generate_errors=[[], []],
            response=["response 2"],
            pattern=["4"],
            error_messages=[[]],
            metric="single-math-v1-multi-turn",
            turn=2,
            use_reference=True,
            system_prompt="system prompt 2",
        ),
        MTBenchDatasetItemForEvaluation(
            ID=3,
            prompt=["prompt 3"],
            category="category 3",
            generate_prompt=["..."],
            generate_response=["..."],
            generate_errors=[["generate error 3"]],
            response=[None],
            pattern=[None],
            error_messages=[["error 3"]],
            metric="single-v1",
            turn=1,
            use_reference=False,
            system_prompt="system prompt 3",
        ),
    ]

    evaluator.log_raw_outputs(raw_outputs)

    mock_dashboard_log_table.assert_called_with(
        f"{evaluator_name}_raw_output_table",
        columns=[
            "id",
            "category",
            "metric",
            "turn",
            "use reference",
            "system prompt",
            "prompt",
            "response",
            "score",
            "generate errors",
            "evaluation errors",
        ],
        data=[
            [
                1,
                "category 1",
                "single-v1",
                1,
                False,
                "system prompt 1",
                "prompt 1",
                "response 1",
                "3",
                "[[]]",
                "[]",
            ],
            [
                2,
                "category 2",
                "single-math-v1-multi-turn",
                2,
                True,
                "system prompt 2",
                "prompt 2",
                "response 2",
                "4",
                "[[], []]",
                "[]",
            ],
            [
                3,
                "category 3",
                "single-v1",
                1,
                False,
                "system prompt 3",
                "prompt 3",
                None,
                None,
                '[["generate error 3"]]',
                '["error 3"]',
            ],
        ],
    )
