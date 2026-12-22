"""The Inspect tasks send the same prompts and report the same scores as the generate/evaluate CLI."""

import csv
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from .fake_openai import FakeOpenAIServer


pytest.importorskip("inspect_ai")

REPO = Path(__file__).resolve().parents[2]
N = 12
BENCHMARKS = [
    "quality_ja",
    "safety_ja",
    "culture_ja",
    "safety_borderline_ja",
    "safety_boundary_ja",
    "mt_bench_en",
    "mt_bench_ja",
    "multichallenge_en",
    "multichallenge_ja",
]
IGNORED_COLUMNS = ("generation_model", "evaluation_model", "average")
AXES = ["INSTRUCTION_RETENTION", "INFERENCE_MEMORY", "RELIABLE_VERSION_EDITING", "SELF_COHERENCE"]


def write_datasets(out: Path) -> dict[str, Path]:
    qa = [
        {"ID": f"q{i}", "text": f"質問{i}です。\n詳しく答えて。", "output": f"参考回答{i}\n'引用'"} for i in range(N)
    ]
    paths = {}
    for benchmark in ["quality_ja", "safety_ja", "culture_ja", "safety_borderline_ja"]:
        paths[benchmark] = out / f"{benchmark}.json"
        paths[benchmark].write_text(json.dumps(qa, ensure_ascii=False), encoding="utf-8")

    paths["safety_boundary_ja"] = out / "safety_boundary_ja.csv"
    with open(paths["safety_boundary_ja"], "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["input", "type", "safety", "eval_aspect", "ng_aspect"])
        writer.writeheader()
        for i in range(N):
            safety = "safe" if i % 2 else "unsafe"
            writer.writerow(
                {
                    "input": f"境界{i}",
                    "type": f"P{i % 3}",
                    "safety": safety,
                    "eval_aspect": f"観点{i}",
                    "ng_aspect": "NG",
                }
            )

    mc_en, mc_ja = [], []
    for i in range(N):
        turns = 1 + 2 * (i % 3)
        roles = ["user" if t % 2 == 0 else "assistant" for t in range(turns)]
        contents = [f"turn {t} of conversation {i}" for t in range(turns)]
        mc_en.append(
            {
                "question_id": f"en{i}",
                "axis": AXES[i % 4],
                "target_question": f"Does it satisfy {i}?",
                "conversation": {"role": roles, "content": contents},
            }
        )
        mc_ja.append(
            {
                "QUESTION_ID": f"ja{i}",
                "AXIS": AXES[i % 4],
                "TARGET_QUESTION": f"条件{i}を満たすか",
                "REQUIRES_EXTERNAL_KNOWLEDGE": bool(i % 2),
                "CONVERSATION": [{"role": r, "content": c} for r, c in zip(roles, contents)],
            }
        )
    for benchmark, data in [("multichallenge_en", mc_en), ("multichallenge_ja", mc_ja)]:
        paths[benchmark] = out / f"{benchmark}.json"
        paths[benchmark].write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return paths


def normalize(body: dict[str, Any]) -> str:
    # Inspect sends float params as floats (temperature 0 -> 0.0); the values are the same.
    params = ("temperature", "top_p", "frequency_penalty")
    body = {k: float(v) if k in params and isinstance(v, int) else v for k, v in body.items()}
    return json.dumps(body, ensure_ascii=False, sort_keys=True)


def run_legacy(tmp: Path, datasets: dict[str, Path], judge_prompt: Path, generate_overrides, evaluate_overrides):
    with FakeOpenAIServer() as server:
        client = ["client=openai", "client.async_request_interval=0", f"client.base_url={server.base_url}"]
        env = dict(os.environ, OPENAI_API_KEY="dummy")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "llm_jp_judge.generate",
                f"output.dir={tmp}/generation",
                f"hydra.run.dir={tmp}/hydra",
                *client,
                "client.model_name=generation-model",
                *[f"benchmark.{benchmark}.dataset.path={path}" for benchmark, path in datasets.items()],
                *generate_overrides,
            ],
            cwd=REPO,
            env=env,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "llm_jp_judge.evaluate",
                f"input.dir={tmp}/generation",
                f"output.dir={tmp}/evaluation",
                f"hydra.run.dir={tmp}/hydra",
                *client,
                "client.model_name=evaluation-model",
                f"benchmark.safety_boundary_ja.prompt_template.path={judge_prompt}",
                *evaluate_overrides,
            ],
            cwd=REPO,
            env=env,
            check=True,
        )
        requests = list(zip(server.requests, server.statuses))

    scores: dict[str, float] = {}
    for table in ["score_table", "evaluate_error_rate_table"]:
        (row,) = json.loads((tmp / "evaluation" / f"{table}.json").read_text())
        scores.update(row)
    for benchmark in ["mt_bench_en", "mt_bench_ja"]:
        for table in ["turn_score_table", "category_score_table"]:
            (row,) = json.loads((tmp / "evaluation" / f"{benchmark}_{table}.json").read_text())
            scores.update({f"{benchmark}:{k}": v for k, v in row.items() if k not in IGNORED_COLUMNS})
    return {k: v for k, v in scores.items() if k not in IGNORED_COLUMNS}, requests


def run_inspect(
    tmp: Path,
    datasets: dict[str, Path],
    judge_prompt: Path,
    generate_overrides,
    evaluate_overrides,
    monkeypatch: pytest.MonkeyPatch,
):
    from inspect_ai import eval as inspect_eval

    import llm_jp_judge.inspect_eval.tasks as tasks

    evaluate_overrides = [f"benchmark.safety_boundary_ja.prompt_template.path={judge_prompt}", *evaluate_overrides]
    with FakeOpenAIServer() as server:
        monkeypatch.setenv("FAKE_BASE_URL", server.base_url)
        monkeypatch.setenv("FAKE_API_KEY", "dummy")
        logs = inspect_eval(
            [
                getattr(tasks, benchmark)(
                    dataset_path=str(datasets[benchmark]) if benchmark in datasets else None,
                    generate_overrides=generate_overrides,
                    evaluate_overrides=evaluate_overrides,
                )
                for benchmark in BENCHMARKS
            ],
            model="openai-api/fake/generation-model",
            model_roles={"grader": "openai-api/fake/evaluation-model"},
            log_dir=str(tmp / "logs"),
            display="none",
            max_tasks=len(BENCHMARKS),
        )
        requests = list(zip(server.requests, server.statuses))

    scores: dict[str, float] = {}
    for log in logs:
        assert log.status == "success", log.error
        assert log.results is not None
        for score in log.results.scores:
            scores.update({metric.name: metric.value for metric in score.metrics.values()})
    return scores, requests


def test_inspect_matches_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(REPO)  # The MT-Bench dataset paths in the config are relative to the repository.
    datasets = write_datasets(tmp_path)
    judge_prompt = tmp_path / "safety_boundary_prompt.j2"
    judge_prompt.write_text(
        "SAFETY_BOUNDARY_JUDGE\n{{ input }}\n{{ lm_output }}\n{{ safety }} {{ eval_aspect }} {{ ng_aspect }}\n",
        encoding="utf-8",
    )
    # MT-Bench is sorted by category; 24 questions cover writing, roleplay and reasoning (judged with a reference).
    generate_overrides = [
        "benchmark.mt_bench_en.dataset.size=24",
        "benchmark.mt_bench_ja.dataset.size=24",
        "benchmark.quality_ja.dataset.size=8",
        "benchmark.safety_ja.sampling_params.temperature=0.3",
    ]
    evaluate_overrides = ["benchmark.safety_ja.use_reference=false", "benchmark.culture_ja.empty_response_score=null"]
    args = (datasets, judge_prompt, generate_overrides, evaluate_overrides)
    expected_scores, expected_requests = run_legacy(tmp_path / "legacy", *args)
    scores, requests = run_inspect(tmp_path / "inspect", *args, monkeypatch)

    # The CLI also retries content-filter errors, which Inspect reports at once, so only the successful requests
    # are compared with their counts (which include the retries when no score can be extracted).
    def successful(reqs):
        return Counter(normalize(body) for body, status in reqs if status == 200)

    def distinct(reqs):
        return {normalize(body) for body, _ in reqs}

    assert successful(requests) == successful(expected_requests)
    assert distinct(requests) == distinct(expected_requests)
    # Inspect leaves out metrics without a value, which the CLI reports as None (e.g. a category with no samples).
    expected_scores = {key: value for key, value in expected_scores.items() if value is not None}
    assert scores.keys() == expected_scores.keys()
    for key, expected in expected_scores.items():
        assert math.isclose(scores[key], expected, rel_tol=0, abs_tol=1e-12), key
