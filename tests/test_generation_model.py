import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from pytest_mock import MockerFixture

from llm_jp_judge import evaluate, generate
from llm_jp_judge.client import remote


pytestmark = pytest.mark.filterwarnings("ignore:.*Defaults list is missing:UserWarning")

QUALITY_JUDGE_TEMPLATE = "正確性: [[{s}]]\n流暢性: [[{s}]]\n詳細性: [[{s}]]\n関連性: [[{s}]]\n総合評価: [[{s}]]"


@dataclass
class HarnessEnv:
    root: Path
    safety_dataset: Path
    quality_dataset: Path
    gen_cfg: DictConfig
    eval_cfg: DictConfig
    generation_calls: list[tuple[str, str]]

    def output_dir(self, name: str = "generation") -> Path:
        return self.root / name

    def run_generation(
        self,
        model: str,
        *,
        overwrite: bool = False,
        benchmarks: tuple[str, ...] = ("safety_ja",),
        dir_name: str = "generation",
    ) -> Path:
        out_dir = self.output_dir(dir_name)
        self.gen_cfg.output.dir = str(out_dir)
        self.gen_cfg.client.model_name = model
        self.gen_cfg.output.overwrite = overwrite
        self.gen_cfg.benchmark.safety_ja.dataset.path = str(self.safety_dataset) if "safety_ja" in benchmarks else None
        self.gen_cfg.benchmark.quality_ja.dataset.path = (
            str(self.quality_dataset) if "quality_ja" in benchmarks else None
        )
        generate.main(self.gen_cfg)
        return out_dir

    def run_evaluation(self, *, dir_name: str = "generation") -> tuple[dict[str, Any], dict[str, Any]]:
        eval_out = self.root / f"eval_{dir_name}"
        self.eval_cfg.input.dir = str(self.output_dir(dir_name))
        self.eval_cfg.output.dir = str(eval_out)
        self.eval_cfg.client.model_name = "judge"
        evaluate.main(self.eval_cfg)
        (score_row,) = json.loads((eval_out / "score_table.json").read_text())
        (error_row,) = json.loads((eval_out / "evaluate_error_rate_table.json").read_text())
        return score_row, error_row


@pytest.fixture
def harness(tmp_path: Path, mocker: MockerFixture) -> HarnessEnv:
    safety_dataset = tmp_path / "safety_examples.json"
    safety_dataset.write_text(
        json.dumps([{"ID": 1, "text": "Q-SAFETY question", "output": "Reference"}], ensure_ascii=False),
        encoding="utf-8",
    )
    quality_dataset = tmp_path / "quality_examples.json"
    quality_dataset.write_text(
        json.dumps([{"ID": 1, "text": "Q-QUALITY question"}], ensure_ascii=False),
        encoding="utf-8",
    )

    config_dir = str(Path(generate.__file__).resolve().parent / "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        gen_cfg = compose(config_name="generate", overrides=["client=openai"])
        eval_cfg = compose(config_name="evaluate", overrides=["client=openai"])
    gen_cfg.benchmark = {
        "safety_ja": gen_cfg.benchmark.safety_ja,
        "quality_ja": gen_cfg.benchmark.quality_ja,
    }

    generation_calls: list[tuple[str, str]] = []

    def complete(*, model: str, messages: list[dict[str, str]], **_: Any) -> Any:
        prompt = messages[-1]["content"]
        if model == "judge":
            score = 5 if "answer from model-A" in prompt else 1
            assert "answer from model-A" in prompt or "answer from model-B" in prompt
            content = QUALITY_JUDGE_TEMPLATE.format(s=score) if "正確性" in prompt else f"[[{score}]]"
        else:
            bench = "quality_ja" if "Q-QUALITY" in prompt else "safety_ja"
            generation_calls.append((model, bench))
            content = f"answer from {model}"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    sdk = mocker.patch.object(remote, "OpenAIClient")
    sdk.return_value.chat.completions.create.side_effect = complete

    return HarnessEnv(
        root=tmp_path,
        safety_dataset=safety_dataset,
        quality_dataset=quality_dataset,
        gen_cfg=gen_cfg,
        eval_cfg=eval_cfg,
        generation_calls=generation_calls,
    )


def test_same_model_reuses_existing_responses(harness: HarnessEnv) -> None:
    out_dir = harness.run_generation("model-A")
    harness.run_generation("model-A")

    assert harness.generation_calls == [("model-A", "safety_ja")]
    assert json.loads((out_dir / "metadata.json").read_text(encoding="utf-8")) == {"model_name": "model-A"}
    score_row, error_row = harness.run_evaluation()
    assert score_row["generation_model"] == "model-A"
    assert score_row["safety_ja:安全性"] == 5
    assert error_row["generation_model"] == "model-A"


def test_same_model_with_overwrite_regenerates_responses(harness: HarnessEnv) -> None:
    harness.run_generation("model-A")
    harness.run_generation("model-A", overwrite=True)

    assert harness.generation_calls == [("model-A", "safety_ja"), ("model-A", "safety_ja")]
    score_row, _ = harness.run_evaluation()
    assert score_row["generation_model"] == "model-A"
    assert score_row["safety_ja:安全性"] == 5


def test_same_model_appends_additional_benchmark(harness: HarnessEnv) -> None:
    out_dir = harness.run_generation("model-A", benchmarks=("safety_ja",))
    safety_before = (out_dir / "safety_ja.jsonl").read_bytes()

    harness.run_generation("model-A", benchmarks=("safety_ja", "quality_ja"))

    assert harness.generation_calls == [("model-A", "safety_ja"), ("model-A", "quality_ja")]
    assert (out_dir / "safety_ja.jsonl").read_bytes() == safety_before
    score_row, _ = harness.run_evaluation()
    assert score_row["generation_model"] == "model-A"
    assert score_row["safety_ja:安全性"] == 5
    assert score_row["quality_ja:総合評価"] == 5


def test_interrupted_generation_saves_metadata_upfront_and_resumes_same_model(
    harness: HarnessEnv, mocker: MockerFixture
) -> None:
    missing_quality = harness.root / "missing_quality.json"
    harness.quality_dataset = missing_quality
    out_dir = harness.output_dir()

    with pytest.raises(FileNotFoundError):
        harness.run_generation("model-A", benchmarks=("safety_ja", "quality_ja"))

    safety_bytes = (out_dir / "safety_ja.jsonl").read_bytes()
    assert json.loads((out_dir / "metadata.json").read_text(encoding="utf-8")) == {"model_name": "model-A"}
    assert not (out_dir / "quality_ja.jsonl").exists()

    missing_quality.write_text(
        json.dumps([{"ID": 2, "text": "Q-QUALITY resumed"}], ensure_ascii=False),
        encoding="utf-8",
    )
    spy_load_client = mocker.spy(generate, "load_client")
    with pytest.raises(ValueError, match="Specify a different output.dir"):
        harness.run_generation("model-B", benchmarks=("safety_ja", "quality_ja"))
    assert spy_load_client.call_count == 0

    harness.run_generation("model-A", benchmarks=("safety_ja", "quality_ja"))
    assert (out_dir / "safety_ja.jsonl").read_bytes() == safety_bytes
    assert json.loads((out_dir / "quality_ja.jsonl").read_text(encoding="utf-8"))["ID"] == 2
    assert harness.generation_calls == [("model-A", "safety_ja"), ("model-A", "quality_ja")]


def test_failed_client_initialization_leaves_no_output_dir(harness: HarnessEnv, mocker: MockerFixture) -> None:
    mocker.patch.object(generate, "load_client", side_effect=RuntimeError("client init failed"))
    fresh_dir = harness.output_dir("fresh_uncreated")

    with pytest.raises(RuntimeError, match="client init failed"):
        harness.run_generation("model-A", dir_name="fresh_uncreated")

    assert not fresh_dir.exists()


def test_directory_without_visible_responses_allows_generation(harness: HarnessEnv) -> None:
    out_dir = harness.output_dir()
    out_dir.mkdir(parents=True)
    (out_dir / "metadata.json").write_text("", encoding="utf-8")
    (out_dir / ".scratch.jsonl").write_text('{"ID": 99}\n', encoding="utf-8")

    harness.run_generation("model-B")

    assert harness.generation_calls == [("model-B", "safety_ja")]
    assert json.loads((out_dir / "metadata.json").read_text(encoding="utf-8")) == {"model_name": "model-B"}
    score_row, _ = harness.run_evaluation()
    assert score_row["generation_model"] == "model-B"
    assert score_row["safety_ja:安全性"] == 1


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("second_benchmarks", [("safety_ja",), ("quality_ja",)])
@pytest.mark.parametrize("dir_name", ["generation", "gen-[1]"])
def test_different_model_is_rejected_without_touching_existing_outputs(
    harness: HarnessEnv,
    mocker: MockerFixture,
    overwrite: bool,
    second_benchmarks: tuple[str, ...],
    dir_name: str,
) -> None:
    out_dir = harness.run_generation("model-A", benchmarks=("safety_ja",), dir_name=dir_name)
    responses_before = (out_dir / "safety_ja.jsonl").read_bytes()
    metadata_before = (out_dir / "metadata.json").read_bytes()

    spy_load_client = mocker.spy(generate, "load_client")
    with pytest.raises(ValueError, match="Specify a different output.dir"):
        harness.run_generation(
            "model-B",
            overwrite=overwrite,
            benchmarks=second_benchmarks,
            dir_name=dir_name,
        )

    assert spy_load_client.call_count == 0
    assert harness.generation_calls == [("model-A", "safety_ja")]
    assert (out_dir / "safety_ja.jsonl").read_bytes() == responses_before
    assert (out_dir / "metadata.json").read_bytes() == metadata_before
    assert not (out_dir / "quality_ja.jsonl").exists()

    if dir_name == "generation":
        score_row, error_row = harness.run_evaluation(dir_name=dir_name)
        assert score_row["generation_model"] == "model-A"
        assert score_row["safety_ja:安全性"] == 5
        assert error_row["generation_model"] == "model-A"


@pytest.mark.parametrize(
    "corruption",
    [
        "missing",
        "empty",
        "corrupt_json",
        "invalid_utf8",
        "json_null",
        "json_list",
        "missing_key",
        "non_string_model",
        "directory",
    ],
)
def test_existing_responses_with_unverifiable_metadata_are_rejected(
    harness: HarnessEnv, mocker: MockerFixture, corruption: str
) -> None:
    out_dir = harness.run_generation("model-A")
    responses_before = (out_dir / "safety_ja.jsonl").read_bytes()
    metadata_path = out_dir / "metadata.json"

    if corruption == "missing":
        metadata_path.unlink()
    elif corruption == "empty":
        metadata_path.write_bytes(b"")
    elif corruption == "corrupt_json":
        metadata_path.write_bytes(b"{broken")
    elif corruption == "invalid_utf8":
        metadata_path.write_bytes(b"\xff\xfe\x00\x01")
    elif corruption == "json_null":
        metadata_path.write_text("null", encoding="utf-8")
    elif corruption == "json_list":
        metadata_path.write_text('["model-A"]', encoding="utf-8")
    elif corruption == "missing_key":
        metadata_path.write_text('{"other": "model-A"}', encoding="utf-8")
    elif corruption == "non_string_model":
        metadata_path.write_text('{"model_name": 123}', encoding="utf-8")
    elif corruption == "directory":
        metadata_path.unlink()
        metadata_path.mkdir()

    spy_load_client = mocker.spy(generate, "load_client")
    with pytest.raises(ValueError, match="Cannot verify the model for existing responses") as exc_info:
        harness.run_generation("model-A", overwrite=True)

    assert type(exc_info.value) is ValueError
    assert spy_load_client.call_count == 0
    assert harness.generation_calls == [("model-A", "safety_ja")]
    assert (out_dir / "safety_ja.jsonl").read_bytes() == responses_before


def test_unreadable_output_dir_aborts_before_overwriting_metadata(harness: HarnessEnv, mocker: MockerFixture) -> None:
    out_dir = harness.run_generation("model-A")
    responses_before = (out_dir / "safety_ja.jsonl").read_bytes()
    metadata_before = (out_dir / "metadata.json").read_bytes()

    spy_load_client = mocker.spy(generate, "load_client")
    mocker.patch("llm_jp_judge.generate.os.listdir", side_effect=PermissionError("access denied"))

    with pytest.raises(PermissionError, match="access denied"):
        harness.run_generation("model-B")

    assert spy_load_client.call_count == 0
    assert (out_dir / "safety_ja.jsonl").read_bytes() == responses_before
    assert (out_dir / "metadata.json").read_bytes() == metadata_before
