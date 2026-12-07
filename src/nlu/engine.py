
"""Central Natural Language Understanding engine."""

import time
from dataclasses import asdict

from src.nlu.registry import ModelRegistry, TASKS
from src.nlu.schemas import (
    ClassificationPrediction,
    EntityPrediction
)


class NLUEngine:

    def __init__(self, registry: ModelRegistry):

        self.registry = registry

    def analyze(
        self,
        text: str,
        tasks: list[str] | None = None
    ) -> dict:

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        if not text.strip():
            raise ValueError("Input text is empty.")

        selected_tasks = (
            list(TASKS)
            if tasks is None
            else tasks
        )

        if not selected_tasks:
            raise ValueError("No tasks selected.")

        for task in selected_tasks:

            if task not in TASKS:
                raise ValueError(
                    f"Unknown NLU task: {task}"
                )

        results = {}

        total_start = time.perf_counter()

        for task in selected_tasks:

            model = self.registry.get(task)

            start = time.perf_counter()

            prediction = model.predict(text)

            latency = (
                time.perf_counter() - start
            ) * 1000

            expected_type = (
                EntityPrediction
                if task == "slots"
                else ClassificationPrediction
            )

            if not isinstance(
                prediction,
                expected_type
            ):

                raise TypeError(
                    f"Invalid prediction type for {task}"
                )

            results[task] = {
                **asdict(prediction),
                "model": model.model_id,
                "latency_ms": round(latency, 2)
            }

        total_latency = (
            time.perf_counter() - total_start
        ) * 1000

        return {
            "text": text,
            "tasks": results,
            "total_latency_ms": round(
                total_latency, 2
            )
        }
