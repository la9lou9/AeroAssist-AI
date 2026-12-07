
"""GLiNER adapter for named entity extraction."""

import sys

from src.nlu.interfaces.base import BaseModel
from src.nlu.schemas import Entity, EntityPrediction


class GLiNERAdapter(BaseModel):

    def __init__(
        self,
        model_id: str,
        labels: list[str],
        threshold: float = 0.4
    ):

        super().__init__(model_id)

        self.labels = labels
        self.threshold = threshold

        self._model = None

    def load(self):

        if self._model is not None:
            return

        from gliner import GLiNER

        print(
            f"Loading model: {self.model_id}",
            file=sys.stderr
        )

        self._model = GLiNER.from_pretrained(
            self.model_id
        )

        self._model = self._model.to("cpu")

        self._model.eval()

    def predict(self, text: str) -> EntityPrediction:

        if not text.strip():
            raise ValueError("Input text is empty.")

        self.load()

        import torch

        with torch.inference_mode():

            predictions = self._model.predict_entities(
                text,
                self.labels,
                threshold=self.threshold
            )

        entities = [
            Entity(
                text=item["text"],
                label=item["label"],
                start=int(item["start"]),
                end=int(item["end"]),
                score=float(item["score"])
            )
            for item in predictions
        ]

        entities.sort(
            key=lambda entity: entity.start
        )

        return EntityPrediction(
            entities=entities
        )
