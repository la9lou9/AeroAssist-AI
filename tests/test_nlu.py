
"""Unit tests for the modular NLU engine."""

import pytest

from src.nlu.interfaces.base import BaseModel
from src.nlu.schemas import (
    ClassificationPrediction,
    Entity,
    EntityPrediction
)
from src.nlu.registry import ModelRegistry
from src.nlu.engine import NLUEngine


class FakeSentimentModel(BaseModel):

    def __init__(self):

        super().__init__("fake-sentiment")

    def predict(self, text):

        return ClassificationPrediction.from_scores(
            {
                "negative": 0.9,
                "positive": 0.05,
                "neutral": 0.05
            }
        )


class FakePositiveModel(BaseModel):

    def __init__(self):

        super().__init__("fake-positive")

    def predict(self, text):

        return ClassificationPrediction.from_scores(
            {"positive": 1.0}
        )


class FakeEntityModel(BaseModel):

    def __init__(self):

        super().__init__("fake-entities")

    def predict(self, text):

        start = text.index("TU720")

        return EntityPrediction(
            entities=[
                Entity(
                    text="TU720",
                    label="flight number",
                    start=start,
                    end=start + 5,
                    score=0.99
                )
            ]
        )


def test_classification():

    result = ClassificationPrediction.from_scores(
        {
            "neutral": 0.1,
            "negative": 0.8,
            "positive": 0.1
        }
    )

    assert result.label == "negative"


def test_multi_label():

    result = ClassificationPrediction.from_scores(
        {
            "anger": 0.9,
            "sadness": 0.7,
            "joy": 0.1
        },
        threshold=0.5
    )

    assert result.labels == ["anger", "sadness"]


def test_no_emotion_above_threshold():

    result = ClassificationPrediction.from_scores(
        {"anger": 0.2, "sadness": 0.3},
        threshold=0.5
    )

    assert result.label is None
    assert result.labels == []


def test_engine():

    registry = ModelRegistry()

    registry.register(
        "sentiment",
        FakeSentimentModel()
    )

    engine = NLUEngine(registry)

    result = engine.analyze(
        "My flight is delayed.",
        tasks=["sentiment"]
    )

    assert (
        result["tasks"]["sentiment"]["label"]
        == "negative"
    )


def test_model_replacement():

    registry = ModelRegistry()

    registry.register(
        "sentiment",
        FakeSentimentModel()
    )

    engine = NLUEngine(registry)

    before = engine.analyze(
        "Hello",
        tasks=["sentiment"]
    )

    registry.register(
        "sentiment",
        FakePositiveModel()
    )

    after = engine.analyze(
        "Hello",
        tasks=["sentiment"]
    )

    assert (
        before["tasks"]["sentiment"]["label"]
        == "negative"
    )

    assert (
        after["tasks"]["sentiment"]["label"]
        == "positive"
    )


def test_entity_extraction():

    registry = ModelRegistry()

    registry.register(
        "slots",
        FakeEntityModel()
    )

    engine = NLUEngine(registry)

    text = "My flight TU720"

    result = engine.analyze(
        text,
        tasks=["slots"]
    )

    entity = result["tasks"]["slots"]["entities"][0]

    assert entity["text"] == "TU720"

    assert (
        text[entity["start"]:entity["end"]]
        == "TU720"
    )


def test_empty_input():

    engine = NLUEngine(ModelRegistry())

    with pytest.raises(ValueError):

        engine.analyze("")


def test_unknown_task():

    engine = NLUEngine(ModelRegistry())

    with pytest.raises(ValueError):

        engine.analyze(
            "Hello",
            tasks=["unknown"]
        )
