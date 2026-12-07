
"""Standard prediction schemas for the NLU engine."""

from dataclasses import dataclass


@dataclass
class ClassificationPrediction:

    label: str | None
    labels: list[str]
    scores: dict[str, float]

    @classmethod
    def from_scores(
        cls,
        scores: dict[str, float],
        threshold: float | None = None
    ):

        if not scores:
            raise ValueError("Prediction scores are empty.")

        ranked_scores = dict(
            sorted(
                scores.items(),
                key=lambda item: item[1],
                reverse=True
            )
        )

        if threshold is None:

            labels = [next(iter(ranked_scores))]

        else:

            labels = [
                label
                for label, score in ranked_scores.items()
                if score >= threshold
            ]

        return cls(
            label=labels[0] if labels else None,
            labels=labels,
            scores=ranked_scores
        )


@dataclass
class Entity:

    text: str
    label: str
    start: int
    end: int
    score: float


@dataclass
class EntityPrediction:

    entities: list[Entity]
