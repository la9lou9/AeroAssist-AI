
"""Model registry and configuration-based factories."""

import json
import os
from pathlib import Path

from src.nlu.interfaces.base import BaseModel
from src.nlu.adapters.huggingface import HuggingFaceAdapter
from src.nlu.adapters.gliner import GLiNERAdapter


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT_DIR / "configs" / "models.json"

CACHE_DIR = ROOT_DIR / "models" / "hf-cache"

TASKS = (
    "sentiment",
    "emotion",
    "intent",
    "topic",
    "slots"
)


class ModelRegistry:

    def __init__(self):

        self._models: dict[str, BaseModel] = {}

    def register(self, task: str, model: BaseModel):

        if task not in TASKS:

            raise ValueError(f"Unknown task: {task}")

        self._models[task] = model

    def get(self, task: str) -> BaseModel:

        if task not in self._models:

            raise KeyError(
                f"No model registered for task: {task}"
            )

        return self._models[task]

    def available_tasks(self):

        return list(self._models.keys())


def configure_runtime():

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    os.environ["HF_HOME"] = str(CACHE_DIR)

    os.environ["USE_TF"] = "0"
    os.environ["USE_TORCH"] = "1"

    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    import torch

    torch.set_num_threads(
        min(4, os.cpu_count() or 1)
    )


def build_registry(
    config_path: Path = CONFIG_PATH
) -> ModelRegistry:

    configure_runtime()

    with open(
        config_path,
        "r",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    registry = ModelRegistry()

    for task in TASKS:

        settings = config[task]

        provider = settings["provider"]

        if provider == "huggingface":

            templates = {
                "intent": (
                    "The passenger's intention is: {}."
                ),

                "topic": (
                    "This passenger is talking about {}."
                )
            }

            model = HuggingFaceAdapter(

                model_id=settings["model_id"],

                task=settings["task"],

                labels=settings.get("labels"),

                multi_label=settings.get(
                    "multi_label", False
                ),

                threshold=settings.get(
                    "threshold", 0.5
                ),

                thresholds=settings.get(
                    "thresholds", {}
                ),

                hypothesis_template=settings.get(
                    "hypothesis_template",

                    templates.get(
                        task,
                        "This text is about {}."
                    )
                )
            )

        elif provider == "gliner":

            model = GLiNERAdapter(

                model_id=settings["model_id"],

                labels=settings["labels"],

                threshold=settings.get(
                    "threshold", 0.4
                )
            )

        else:

            raise ValueError(
                f"Unsupported provider: {provider}"
            )

        registry.register(task, model)

    return registry
