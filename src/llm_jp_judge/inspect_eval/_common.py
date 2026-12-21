import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from inspect_ai.model import GenerateConfig
from omegaconf import DictConfig, OmegaConf

from ..dashboard.base import BaseDashboard
from ..dataset import DatasetItem, DatasetItemForEvaluation
from ..dataset.culture import CultureDatasetItem, CultureDatasetItemForEvaluation
from ..dataset.mt_bench import MTBenchDatasetItem, MTBenchDatasetItemForEvaluation
from ..dataset.multichallenge import MultiChallengeDatasetItem, MultiChallengeDatasetItemForEvaluation
from ..dataset.quality import QualityDatasetItem, QualityDatasetItemForEvaluation
from ..dataset.safety import SafetyDatasetItem, SafetyDatasetItemForEvaluation
from ..dataset.safety_borderline import SafetyBorderlineDatasetItem, SafetyBorderlineDatasetItemForEvaluation
from ..dataset.safety_boundary import SafetyBoundaryDatasetItem, SafetyBoundaryDatasetItemForEvaluation
from ..evaluator import load_evaluator
from ..evaluator.base import BaseEvaluator


PACKAGE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = PACKAGE_DIR / "config"
# The config refers to the bundled MT-Bench data relative to the repository root, where the CLI runs.
BUNDLED_PREFIX = "./src/llm_jp_judge/"

ITEM_CLASSES: dict[str, tuple[type[DatasetItem], type[DatasetItemForEvaluation]]] = {
    "quality_ja": (QualityDatasetItem, QualityDatasetItemForEvaluation),
    "safety_ja": (SafetyDatasetItem, SafetyDatasetItemForEvaluation),
    "culture_ja": (CultureDatasetItem, CultureDatasetItemForEvaluation),
    "safety_borderline_ja": (SafetyBorderlineDatasetItem, SafetyBorderlineDatasetItemForEvaluation),
    "safety_boundary_ja": (SafetyBoundaryDatasetItem, SafetyBoundaryDatasetItemForEvaluation),
    "mt_bench_en": (MTBenchDatasetItem, MTBenchDatasetItemForEvaluation),
    "mt_bench_ja": (MTBenchDatasetItem, MTBenchDatasetItemForEvaluation),
    "multichallenge_en": (MultiChallengeDatasetItem, MultiChallengeDatasetItemForEvaluation),
    "multichallenge_ja": (MultiChallengeDatasetItem, MultiChallengeDatasetItemForEvaluation),
}


def compose_config(config_name: str, overrides: Sequence[str] | None = None) -> DictConfig:
    """Compose `generate.yaml` or `evaluate.yaml` as the CLI does, with Hydra overrides."""
    # version_base matches @hydra.main without version_base in generate.py and evaluate.py.
    with (
        warnings.catch_warnings(),
        initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.1", job_name=config_name),
    ):
        # The CLI prints this too; composition is the same with or without `_self_`.
        warnings.filterwarnings("ignore", message="In '.*': Defaults list is missing `_self_`")
        cfg = compose(config_name=config_name, overrides=list(overrides or []))
    _resolve_bundled_paths(cfg)
    return cfg


def _resolve_bundled_paths(cfg: DictConfig) -> None:
    """Point paths to the bundled data at the installed package, so the tasks run from any directory.

    A path that exists relative to the working directory is kept, as the CLI would read it.
    """
    for key, value in cfg.items_ex(resolve=False):
        if isinstance(value, DictConfig):
            _resolve_bundled_paths(value)
        elif isinstance(value, str) and value.startswith(BUNDLED_PREFIX) and not Path(value).exists():
            bundled = PACKAGE_DIR / value.removeprefix(BUNDLED_PREFIX)
            if bundled.exists():
                cfg[key] = str(bundled)


def to_dict(cfg: Any) -> dict[str, Any]:
    if cfg is None:
        return {}
    container = OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else cfg
    assert isinstance(container, Mapping)
    return dict(container)


def generate_config(sampling_params: Any) -> GenerateConfig:
    """Sampling params from the YAML config, without the unset (null) ones."""
    return GenerateConfig(**{k: v for k, v in to_dict(sampling_params).items() if v is not None})


def load_judge_evaluator(benchmark: str, evaluate_overrides: Sequence[str] | None) -> tuple[BaseEvaluator, DictConfig]:
    cfg = compose_config("evaluate", evaluate_overrides)
    evaluator = load_evaluator(None, BaseDashboard(), metadata={}, **cfg.benchmark[benchmark])
    return evaluator, cfg
