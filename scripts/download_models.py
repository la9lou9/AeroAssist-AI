
"""Download and smoke-test the pretrained AeroAssist models."""

import argparse
import gc
import json
import os
from pathlib import Path


# Project paths

ROOT_DIR = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT_DIR / "configs" / "models.json"

CACHE_DIR = ROOT_DIR / "models" / "hf-cache"

CACHE_DIR.mkdir(parents=True, exist_ok=True)


# Configure Hugging Face cache before importing model libraries

os.environ["HF_HOME"] = str(CACHE_DIR)


import torch

from transformers import pipeline
from gliner import GLiNER


MODEL_NAMES = [
    "sentiment",
    "emotion",
    "intent",
    "topic",
    "slots",
]


TEST_TEXT = (
    "I am really frustrated. "
    "Is my flight TU720 to Paris delayed?"
)


def load_config():

    with CONFIG_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def download_transformer(name, config):

    model_id = config["model_id"]

    print(f"\nDownloading/loading: {model_id}")

    classifier = pipeline(
        task=config["task"],
        model=model_id,
        device=-1,
        trust_remote_code=False
    )

    # Disable training behavior
    classifier.model.eval()

    with torch.inference_mode():

        if name == "emotion":

            result = classifier(
                TEST_TEXT,
                top_k=3,
                function_to_apply="sigmoid",
                truncation=True
            )

        elif config["task"] == "zero-shot-classification":

            result = classifier(
                TEST_TEXT,
                candidate_labels=config["labels"],
                hypothesis_template=(
                    "This passenger request is about {}."
                ),
                multi_label=False
            )

        else:

            result = classifier(
                TEST_TEXT,
                top_k=None,
                truncation=True
            )

    print("\nArchitecture:")

    print(
        classifier.model.config.architectures
    )

    print("\nNumber of parameters:")

    parameters = sum(
        parameter.numel()
        for parameter in classifier.model.parameters()
    )

    print(f"{parameters:,}")

    print("\nPrediction:")

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )

    del classifier


def download_gliner(config):

    model_id = config["model_id"]

    print(f"\nDownloading/loading: {model_id}")

    model = GLiNER.from_pretrained(model_id)

    model = model.to("cpu")

    model.eval()

    with torch.inference_mode():

        entities = model.predict_entities(
            TEST_TEXT,
            config["labels"],
            threshold=config["threshold"]
        )

    print("\nExtracted entities:")

    print(
        json.dumps(
            entities,
            indent=4,
            ensure_ascii=False
        )
    )

    del model


def main():

    parser = argparse.ArgumentParser(
        description="Download AeroAssist AI models."
    )

    parser.add_argument(
        "--model",
        choices=MODEL_NAMES + ["all"],
        default="all"
    )

    args = parser.parse_args()

    config = load_config()

    torch.set_num_threads(
        min(4, os.cpu_count() or 1)
    )

    selected_models = (
        MODEL_NAMES
        if args.model == "all"
        else [args.model]
    )

    print("=" * 60)

    print("AeroAssist AI - Model Downloader")

    print("=" * 60)

    print(f"Device: CPU")

    print(f"Cache directory: {CACHE_DIR}")

    print(f"Test text: {TEST_TEXT}")

    failed_models = []

    for name in selected_models:

        print("\n" + "=" * 60)

        print(f"MODEL: {name.upper()}")

        print("=" * 60)

        try:

            model_config = config[name]

            if model_config["provider"] == "gliner":

                download_gliner(model_config)

            else:

                download_transformer(
                    name,
                    model_config
                )

            print(f"\nSUCCESS: {name}")

        except Exception as error:

            failed_models.append(name)

            print(f"\nFAILED: {name}")

            print(
                f"{type(error).__name__}: {error}"
            )

        finally:

            gc.collect()

    print("\n" + "=" * 60)

    print("DOWNLOAD SUMMARY")

    print("=" * 60)

    for name in selected_models:

        status = (
            "FAILED"
            if name in failed_models
            else "SUCCESS"
        )

        print(f"{name}: {status}")

    if failed_models:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
