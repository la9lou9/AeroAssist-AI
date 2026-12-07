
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
        threshold: float | None = None,
        thresholds: dict[str, float] | None = None
    ):

        if not scores:
            raise ValueError("Prediction scores are empty.")

        thresholds = thresholds or {}

        if threshold is not None:
            if not 0 <= threshold <= 1:
                raise ValueError(
                    "Global threshold must be between 0 and 1."
                )

        for name, value in thresholds.items():

            if not 0 <= value <= 1:
                raise ValueError(
                    f"Invalid threshold for {name}: {value}"
                )

            if name not in scores:
                raise ValueError(
                    f"Unknown threshold label: {name}"
                )

        ranked_scores = dict(
            sorted(
                scores.items(),
                key=lambda item: item[1],
                reverse=True
            )
        )

        # Single-label classification
        if threshold is None:

            if thresholds:
                raise ValueError(
                    "Per-class thresholds require "
                    "multi-label classification."
                )

            labels = [next(iter(ranked_scores))]

        # Multi-label classification
        else:

            labels = [
                label
                for label, score in ranked_scores.items()
                if score >= thresholds.get(
                    label,
                    threshold
                )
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
