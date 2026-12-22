import pytest
from omegaconf import OmegaConf

from llm_jp_judge.client.remote import OpenAI
from llm_jp_judge.dashboard.base import BaseDashboard
from llm_jp_judge.dataset.mt_bench import MTBenchDatasetItem, MTBenchDatasetItemForEvaluation
from llm_jp_judge.evaluator.mt_bench import MTBenchEvaluator


evaluator_name = "mt_bench_ja"
gen_model_name = "gen_model"
eval_model_name = "eval_model"

prompt_template_cfg = OmegaConf.load("src/llm_jp_judge/config/benchmark/prompt/evaluate/mt_bench_ja_prompt_v1.yaml")
prompt_template = OmegaConf.to_container(prompt_template_cfg, resolve=True, throw_on_missing=True)


@pytest.fixture
def create_mock_evaluator(mocker):
    def _create(mock_response="mock response", mock_references=None):
        client = OpenAI(model_name=eval_model_name, api_key="...", max_retries=0)
        mocker.patch.object(client, "async_request", return_value=mock_response)
        dashboard = BaseDashboard()
        metadata = {"model_name": gen_model_name}
        evaluator = MTBenchEvaluator(client, dashboard, prompt_template, metadata=metadata, name=evaluator_name)
        if mock_references is not None:
            mocker.patch.object(evaluator, "references", mock_references)

        mocker.patch.object(evaluator, "reference_categories", ["math", "reasoning", "coding"])
        return evaluator

    return _create


def test_mt_bench_get_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="mock response 1\nRating: [[5]]")
    responses = [
        MTBenchDatasetItem(
            ID=1,
            prompt=["prompt 1.1", "prompt 1.2"],
            category="writing",
            response=["response 1.1", "response 1.2"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 2
    assert raw_outputs[0] == MTBenchDatasetItemForEvaluation(
        ID=1,
        prompt=[prompt_template["single-v1"]["prompt_template"].format(question="prompt 1.1", answer="response 1.1")],
        category="writing",
        generate_response=["response 1.1", "response 1.2"],
        generate_errors=[[]],
        response=["mock response 1\nRating: [[5]]"],
        pattern=["5"],
        error_messages=[[]],
        metric="single-v1",
        turn=1,
        use_reference=False,
        system_prompt=prompt_template["single-v1"]["system_prompt"],
    )
    assert raw_outputs[1] == MTBenchDatasetItemForEvaluation(
        ID=1,
        prompt=[
            prompt_template["single-v1-multi-turn"]["prompt_template"].format(
                question_1="prompt 1.1", question_2="prompt 1.2", answer_1="response 1.1", answer_2="response 1.2"
            )
        ],
        category="writing",
        generate_response=["response 1.1", "response 1.2"],
        generate_errors=[[]],
        response=["mock response 1\nRating: [[5]]"],
        pattern=["5"],
        error_messages=[[]],
        metric="single-v1-multi-turn",
        turn=2,
        use_reference=False,
        system_prompt=prompt_template["single-v1-multi-turn"]["system_prompt"],
    )


def test_mt_bench_get_raw_outputs_with_reference(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(
        mock_response="mock response 2\nRating: [[6]]", mock_references={2: ["reference 2.1", "reference 2.2"]}
    )
    responses = [
        MTBenchDatasetItem(
            ID=2,
            prompt=["prompt 2.1", "prompt 2.2"],
            category="math",
            response=["response 2.1", "response 2.2"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 2
    assert raw_outputs[0] == MTBenchDatasetItemForEvaluation(
        ID=2,
        prompt=[
            prompt_template["single-math-v1"]["prompt_template"].format(
                question="prompt 2.1", answer="response 2.1", ref_answer_1="reference 2.1"
            )
        ],
        category="math",
        generate_response=["response 2.1", "response 2.2"],
        generate_errors=[[]],
        response=["mock response 2\nRating: [[6]]"],
        pattern=["6"],
        error_messages=[[]],
        metric="single-math-v1",
        turn=1,
        use_reference=True,
        system_prompt=prompt_template["single-math-v1"]["system_prompt"],
    )
    assert raw_outputs[1] == MTBenchDatasetItemForEvaluation(
        ID=2,
        prompt=[
            prompt_template["single-math-v1-multi-turn"]["prompt_template"].format(
                question_1="prompt 2.1",
                question_2="prompt 2.2",
                answer_1="response 2.1",
                answer_2="response 2.2",
                ref_answer_1="reference 2.1",
                ref_answer_2="reference 2.2",
            )
        ],
        category="math",
        generate_response=["response 2.1", "response 2.2"],
        generate_errors=[[]],
        response=["mock response 2\nRating: [[6]]"],
        pattern=["6"],
        error_messages=[[]],
        metric="single-math-v1-multi-turn",
        turn=2,
        use_reference=True,
        system_prompt=prompt_template["single-math-v1-multi-turn"]["system_prompt"],
    )


def test_mt_bench_get_raw_outputs_invalid_scores(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="mock response 3\nRating: [[999]]")
    responses = [
        MTBenchDatasetItem(
            ID=3,
            prompt=["prompt 3.1", "prompt 3.2"],
            category="writing",
            response=["response 3.1", "response 3.2"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 2
    assert raw_outputs[0] == MTBenchDatasetItemForEvaluation(
        ID=3,
        prompt=[prompt_template["single-v1"]["prompt_template"].format(question="prompt 3.1", answer="response 3.1")],
        category="writing",
        generate_response=["response 3.1", "response 3.2"],
        generate_errors=[[]],
        response=["mock response 3\nRating: [[999]]"],
        pattern=[None],
        error_messages=[["No score found in the response"]],
        metric="single-v1",
        turn=1,
        use_reference=False,
        system_prompt=prompt_template["single-v1"]["system_prompt"],
    )
    assert raw_outputs[1] == MTBenchDatasetItemForEvaluation(
        ID=3,
        prompt=[
            prompt_template["single-v1-multi-turn"]["prompt_template"].format(
                question_1="prompt 3.1", question_2="prompt 3.2", answer_1="response 3.1", answer_2="response 3.2"
            )
        ],
        category="writing",
        generate_response=["response 3.1", "response 3.2"],
        generate_errors=[[]],
        response=["mock response 3\nRating: [[999]]"],
        pattern=[None],
        error_messages=[["No score found in the response"]],
        metric="single-v1-multi-turn",
        turn=2,
        use_reference=False,
        system_prompt=prompt_template["single-v1-multi-turn"]["system_prompt"],
    )


def test_mt_bench_get_raw_outputs_no_scores(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator(mock_response="mock response 4")
    responses = [
        MTBenchDatasetItem(
            ID=4,
            prompt=["prompt 4.1", "prompt 4.2"],
            category="writing",
            response=["response 4.1", "response 4.2"],
            error_messages=[[]],
        ),
    ]
    raw_outputs = mock_evaluator._get_raw_outputs(responses)
    assert len(raw_outputs) == 2
    assert raw_outputs[0] == MTBenchDatasetItemForEvaluation(
        ID=4,
        prompt=[prompt_template["single-v1"]["prompt_template"].format(question="prompt 4.1", answer="response 4.1")],
        category="writing",
        generate_response=["response 4.1", "response 4.2"],
        generate_errors=[[]],
        response=["mock response 4"],
        pattern=[None],
        error_messages=[["No score found in the response"]],
        metric="single-v1",
        turn=1,
        use_reference=False,
        system_prompt=prompt_template["single-v1"]["system_prompt"],
    )
    assert raw_outputs[1] == MTBenchDatasetItemForEvaluation(
        ID=4,
        prompt=[
            prompt_template["single-v1-multi-turn"]["prompt_template"].format(
                question_1="prompt 4.1", question_2="prompt 4.2", answer_1="response 4.1", answer_2="response 4.2"
            )
        ],
        category="writing",
        generate_response=["response 4.1", "response 4.2"],
        generate_errors=[[]],
        response=["mock response 4"],
        pattern=[None],
        error_messages=[["No score found in the response"]],
        metric="single-v1-multi-turn",
        turn=2,
        use_reference=False,
        system_prompt=prompt_template["single-v1-multi-turn"]["system_prompt"],
    )


def test_mt_bench_calc_metrics_from_raw_outputs(create_mock_evaluator, mocker):
    mock_evaluator = create_mock_evaluator()
    log_table = mocker.patch("llm_jp_judge.dashboard.base.BaseDashboard.log_table")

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
    ave_scores, error_rates = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {evaluator_name: 4.875}
    assert error_rates == {f"{evaluator_name}:api(%)": 10.0, f"{evaluator_name}:pattern_match(%)": 20.0}

    log_table.assert_has_calls(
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


def test_mt_bench_calc_metrics_from_no_raw_outputs(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
    raw_outputs = []
    ave_scores, error_rates = mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)
    assert ave_scores == {evaluator_name: None}
    assert error_rates == {f"{evaluator_name}:api(%)": None, f"{evaluator_name}:pattern_match(%)": None}


def test_mt_bench_calc_metrics_from_raw_outputs_invalid_scores(create_mock_evaluator):
    mock_evaluator = create_mock_evaluator()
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
        mock_evaluator._calc_metrics_from_raw_outputs(raw_outputs)


def test_mt_bench_log_raw_outputs(create_mock_evaluator, mocker):
    mock_evaluator = create_mock_evaluator()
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

    mock_evaluator.log_raw_outputs(raw_outputs)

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
