import fnmatch
import logging
import os
from collections import defaultdict
from typing import Sequence

import hydra
from omegaconf import DictConfig, OmegaConf

from .client import load_client
from .client.base import BaseClient
from .dataset import DatasetItem
from .dataset.mt_bench import MTBenchDatasetItem
from .dataset.utils import load_dataset
from .utils.data import load_json, save_json, save_jsonl


def generate(cfg: DictConfig, client: BaseClient, benchmark_cfg: DictConfig):
    output_dir = hydra.utils.to_absolute_path(cfg.output.dir)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{benchmark_cfg.name}.jsonl")

    if not cfg.output.overwrite and os.path.exists(output_path):
        logging.info(f"Skipping generate for {benchmark_cfg.name} as output exists")
        return

    logging.info(f"Loading dataset: {benchmark_cfg.name}")
    data = load_dataset(benchmark_cfg.name, benchmark_cfg.dataset.path, benchmark_cfg.dataset.size)

    responses: Sequence[DatasetItem]
    if (
        "category_sampling_params" in benchmark_cfg
    ):  # データカテゴリー毎にサンプリングパラメータを設定する場合: MT-Bench用
        category_sampling_params = OmegaConf.to_container(benchmark_cfg.category_sampling_params, resolve=True)
        assert isinstance(category_sampling_params, dict)

        categorized_data: dict[str, list[DatasetItem]] = defaultdict(list)
        for i, d in enumerate(data):
            assert isinstance(d, MTBenchDatasetItem)
            d.original_index = i
            categorized_data[d.category].append(d)

        responses = []
        for category, category_data in categorized_data.items():
            sampling_params = OmegaConf.to_container(benchmark_cfg.sampling_params, resolve=True)
            assert isinstance(sampling_params, dict)
            sampling_params.update(category_sampling_params.get(category, {}))

            logging.info(f"Running generate on {len(category_data)} samples in category: {category}")
            responses += client(
                category_data,
                system_prompt=benchmark_cfg.system_prompt,
                sampling_params=sampling_params,
            )

        def sort_key(x: DatasetItem) -> int:
            assert x.original_index is not None
            return x.original_index

        responses = sorted(responses, key=sort_key)
        for res in responses:
            res.original_index = None

    else:
        logging.info(f"Running generate on {len(data)} samples")
        responses = client(
            data,
            system_prompt=benchmark_cfg.system_prompt,
            sampling_params=benchmark_cfg.sampling_params,
        )

    success = [all(response_text is not None for response_text in res.response) for res in responses]
    success_rate = sum(success) / len(success) * 100
    logging.info(f"Inference success rate: {success_rate:.2f}%")

    logging.info(f"Saving responses to {output_path}")
    save_jsonl(output_path, (res.model_dump(exclude={"original_index"}) for res in responses))


def save_metadata(cfg: DictConfig):
    output_dir = hydra.utils.to_absolute_path(cfg.output.dir)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "metadata.json")

    logging.info(f"Saving metadata to {output_path}")
    metadata = {
        "model_name": cfg.client.model_name,
    }
    save_json(output_path, metadata)


def check_output_dir(cfg: DictConfig) -> None:
    output_dir = hydra.utils.to_absolute_path(cfg.output.dir)
    try:
        # Not glob: it reports a directory that cannot be listed as empty.
        names = os.listdir(output_dir)
    except FileNotFoundError:
        return
    if all(name.startswith(".") for name in fnmatch.filter(names, "*.jsonl")):
        return

    metadata_path = os.path.join(output_dir, "metadata.json")
    try:
        metadata = load_json(metadata_path) if os.path.isfile(metadata_path) else None
    except ValueError:
        metadata = None
    recorded_model = metadata.get("model_name") if isinstance(metadata, dict) else None
    if not isinstance(recorded_model, str):
        raise ValueError(
            f"Cannot verify the model for existing responses in {output_dir} from metadata.json. "
            "Specify a different output.dir."
        )
    if recorded_model != cfg.client.model_name:
        raise ValueError(
            f"Cannot write responses for model {cfg.client.model_name!r} to {output_dir}: "
            f"existing responses were generated with {recorded_model!r}. Specify a different output.dir."
        )


@hydra.main(config_path="./config", config_name="generate")
def main(cfg: DictConfig):
    any_specified = any(benchmark_cfg.dataset.path for benchmark_cfg in cfg.benchmark.values())
    if not any_specified:
        logging.error("Must specify at least one dataset.path")
        return

    check_output_dir(cfg)

    logging.info(f"Loading client: {cfg.client.model_name}")
    client = load_client(**cfg.client)

    save_metadata(cfg)

    for benchmark_cfg in cfg.benchmark.values():
        if not benchmark_cfg.dataset.path:
            continue

        logging.info(f"Running generate on benchmark: {benchmark_cfg.name}")
        generate(cfg, client, benchmark_cfg)


if __name__ == "__main__":
    main()
