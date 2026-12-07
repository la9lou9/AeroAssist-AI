
"""Common interface for all NLU models."""

from abc import ABC, abstractmethod

from src.nlu.schemas import (
    ClassificationPrediction,
    EntityPrediction
)


class BaseModel(ABC):

    def __init__(self, model_id: str):

        self.model_id = model_id

    @abstractmethod
    def predict(
        self,
        text: str
    ) -> ClassificationPrediction | EntityPrediction:

        raise NotImplementedError
