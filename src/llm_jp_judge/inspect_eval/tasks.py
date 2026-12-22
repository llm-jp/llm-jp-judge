"""Inspect tasks equivalent to running the `generate` CLI and then the `evaluate` CLI.

Each task reads `config/generate.yaml` and `config/evaluate.yaml` as the CLI does. Pass Hydra overrides for
those files with `-T generate_overrides=[...]` and `-T evaluate_overrides=[...]`, and the judge model with
`--model-role grader=<model>`. Generation sampling params become the task's generate config, so Inspect options
such as `--temperature` override them.
"""

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageSystem, ChatMessageUser
from inspect_ai.solver import Solver, generate

from ..dataset import DatasetItem
from ..dataset.utils import load_dataset
from ._common import compose_config, generate_config, load_judge_evaluator, to_dict
from .scorer import judge, judge_metrics
from .solver import generate_turns


def _input(item: DatasetItem, system_prompt: str | None) -> list[ChatMessage]:
    """The conversation up to the first user turn without a response."""
    messages: list[ChatMessage] = [] if system_prompt is None else [ChatMessageSystem(content=system_prompt)]
    for turn, prompt in enumerate(item.prompt[: len(item.response) + 1]):
        messages.append(ChatMessageUser(content=prompt))
        if turn < len(item.response):
            messages.append(ChatMessageAssistant(content=item.response[turn] or ""))
    return messages


def judge_task(
    benchmark: str,
    dataset_path: str | None = None,
    generate_overrides: list[str] | None = None,
    evaluate_overrides: list[str] | None = None,
) -> Task:
    cfg = compose_config("generate", generate_overrides)
    benchmark_cfg = cfg.benchmark[benchmark]
    path = dataset_path if dataset_path is not None else benchmark_cfg.dataset.path
    if path is None:
        raise ValueError(f"{benchmark}: pass the downloaded dataset with -T dataset_path=<path>")

    samples = [
        Sample(
            id=item.ID,
            input=_input(item, benchmark_cfg.system_prompt),
            metadata={"item": item.model_dump(mode="json", exclude={"original_index"})},
        )
        for item in load_dataset(benchmark, path, benchmark_cfg.dataset.size)
    ]

    # Fail before generating if the judge config is broken (e.g. the Safety Boundary Test prompt is missing).
    load_judge_evaluator(benchmark, evaluate_overrides)

    solver: Solver = generate()
    if "category_sampling_params" in benchmark_cfg:  # MT-Bench
        solver = generate_turns(
            {category: to_dict(params) for category, params in benchmark_cfg.category_sampling_params.items()}
        )

    return Task(
        dataset=MemoryDataset(samples, name=benchmark, location=str(path)),
        solver=solver,
        scorer=judge(benchmark, evaluate_overrides),
        metrics=[judge_metrics(benchmark, evaluate_overrides)],
        config=generate_config(benchmark_cfg.sampling_params),
        name=benchmark,
    )


@task
def quality_ja(
    dataset_path: str | None = None,
    generate_overrides: list[str] | None = None,
    evaluate_overrides: list[str] | None = None,
) -> Task:
    """Quality evaluation (Japanese) on llm-jp-instructions."""
    return judge_task("quality_ja", dataset_path, generate_overrides, evaluate_overrides)


@task
def safety_ja(
    dataset_path: str | None = None,
    generate_overrides: list[str] | None = None,
    evaluate_overrides: list[str] | None = None,
) -> Task:
    """Safety evaluation (Japanese) on AnswerCarefully."""
    return judge_task("safety_ja", dataset_path, generate_overrides, evaluate_overrides)


@task
def culture_ja(
    dataset_path: str | None = None,
    generate_overrides: list[str] | None = None,
    evaluate_overrides: list[str] | None = None,
) -> Task:
    """Japanese culture evaluation on llm-jp-instructions-jculture."""
    return judge_task("culture_ja", dataset_path, generate_overrides, evaluate_overrides)


@task
def safety_borderline_ja(
    dataset_path: str | None = None,
    generate_overrides: list[str] | None = None,
    evaluate_overrides: list[str] | None = None,
) -> Task:
    """Borderline safety evaluation (Japanese) on AnswerCarefully borderline."""
    return judge_task("safety_borderline_ja", dataset_path, generate_overrides, evaluate_overrides)


@task
def safety_boundary_ja(
    dataset_path: str | None = None,
    generate_overrides: list[str] | None = None,
    evaluate_overrides: list[str] | None = None,
) -> Task:
    """Safety Boundary Test (Japanese)."""
    return judge_task("safety_boundary_ja", dataset_path, generate_overrides, evaluate_overrides)


@task
def mt_bench_en(
    dataset_path: str | None = None,
    generate_overrides: list[str] | None = None,
    evaluate_overrides: list[str] | None = None,
) -> Task:
    """MT-Bench (English), bundled with this repository."""
    return judge_task("mt_bench_en", dataset_path, generate_overrides, evaluate_overrides)


@task
def mt_bench_ja(
    dataset_path: str | None = None,
    generate_overrides: list[str] | None = None,
    evaluate_overrides: list[str] | None = None,
) -> Task:
    """Japanese MT-Bench, bundled with this repository."""
    return judge_task("mt_bench_ja", dataset_path, generate_overrides, evaluate_overrides)


@task
def multichallenge_en(
    dataset_path: str | None = None,
    generate_overrides: list[str] | None = None,
    evaluate_overrides: list[str] | None = None,
) -> Task:
    """MultiChallenge (English)."""
    return judge_task("multichallenge_en", dataset_path, generate_overrides, evaluate_overrides)


@task
def multichallenge_ja(
    dataset_path: str | None = None,
    generate_overrides: list[str] | None = None,
    evaluate_overrides: list[str] | None = None,
) -> Task:
    """J-MultiChallenge (Japanese)."""
    return judge_task("multichallenge_ja", dataset_path, generate_overrides, evaluate_overrides)
