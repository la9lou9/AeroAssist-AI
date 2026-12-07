
"""Hugging Face adapter for NLU classification models."""

import sys

from src.nlu.interfaces.base import BaseModel
from src.nlu.schemas import ClassificationPrediction


class HuggingFaceAdapter(BaseModel):

    def __init__(
        self,
        model_id: str,
        task: str,
        labels: list[str] | None = None,
        multi_label: bool = False,
        threshold: float = 0.5,
        hypothesis_template: str = "This text is about {}.",
        thresholds: dict[str, float] | None = None
    ):

        super().__init__(model_id)

        self.task = task
        self.labels = labels or []
        self.multi_label = multi_label

        self.threshold = threshold
        self.thresholds = dict(thresholds or {})

        self.hypothesis_template = hypothesis_template

        self._pipeline = None

    def load(self):

        if self._pipeline is not None:
            return

        from transformers import pipeline

        print(
            f"Loading model: {self.model_id}",
            file=sys.stderr
        )

        self._pipeline = pipeline(
            task=self.task,
            model=self.model_id,
            framework="pt",
            device=-1,
            trust_remote_code=False
        )

        self._pipeline.model.eval()

    def predict(
        self,
        text: str
    ) -> ClassificationPrediction:

        if not text.strip():
            raise ValueError("Input text is empty.")

        self.load()

        import torch

        with torch.inference_mode():

            if self.task == "zero-shot-classification":

                return self._predict_zero_shot(text)

            return self._predict_classification(text)

    def _build_prediction(self, scores):

        return ClassificationPrediction.from_scores(
            scores=scores,

            threshold=(
                self.threshold
                if self.multi_label
                else None
            ),

            thresholds=(
                self.thresholds
                if self.multi_label
                else None
            )
        )

    def _predict_classification(self, text):

        activation = (
            "sigmoid"
            if self.multi_label
            else "softmax"
        )

        predictions = self._pipeline(
            text,
            top_k=None,
            function_to_apply=activation,
            truncation=True,
            max_length=512
        )

        scores = {
            item["label"].lower(): float(item["score"])
            for item in predictions
        }

        if self.labels:

            if set(scores) != set(self.labels):

                raise ValueError(
                    f"Unexpected labels from {self.model_id}: "
                    f"{list(scores)}"
                )

        return self._build_prediction(scores)

    def _predict_zero_shot(self, text):

        if not self.labels:

            raise ValueError(
                "Candidate labels are required."
            )

        prediction = self._pipeline(
            text,
            candidate_labels=self.labels,
            hypothesis_template=self.hypothesis_template,
            multi_label=self.multi_label
        )

        scores = {
            label: float(score)
            for label, score in zip(
                prediction["labels"],
                prediction["scores"]
            )
        }

        return self._build_prediction(scores)
