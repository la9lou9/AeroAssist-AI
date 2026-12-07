
"""Prepare standardized NLU evaluation datasets."""

import csv
import json
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT_DIR / "data" / "raw"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

SENTIMENT_LABELS = {
    "negative",
    "neutral",
    "positive"
}


def save_records(records, filename):

    destination = PROCESSED_DIR / filename

    if not records:
        raise ValueError("Dataset is empty.")

    with destination.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    distribution = Counter(
        label
        for record in records
        for label in record["labels"]
    )

    duplicate_texts = len(records) - len({
        record["text"]
        for record in records
    })

    print(f"\nDataset: {filename}")
    print(f"Records: {len(records)}")
    print(f"Duplicate texts: {duplicate_texts}")
    print("Label distribution:")

    for label, count in distribution.most_common():

        print(f"  {label}: {count}")


def prepare_sentiment():

    df = pd.read_csv(
        RAW_DIR / "airline_sentiment.csv",
        dtype={"tweet_id": str}
    )

    records = []

    required = {"tweet_id", "text", "airline_sentiment"}

    if not required.issubset(df.columns):

        raise ValueError(
            "Missing airline dataset columns."
        )

    for row in df.itertuples(index=False):

        if pd.isna(row.text) or pd.isna(
            row.airline_sentiment
        ):
            continue

        text = str(row.text).strip()

        label = str(
            row.airline_sentiment
        ).strip().lower()

        if not text:
            continue

        if label not in SENTIMENT_LABELS:

            raise ValueError(
                f"Unexpected sentiment: {label}"
            )

        records.append({
            "id": str(row.tweet_id),
            "text": text,
            "labels": [label],
            "task": "sentiment",
            "source": "twitter-airline-sentiment"
        })

    save_records(records, "sentiment.jsonl")


def prepare_emotion(source_file, output_file):

    emotion_names = (
        RAW_DIR / "emotions.txt"
    ).read_text(
        encoding="utf-8"
    ).splitlines()

    emotion_names = [
        name.strip()
        for name in emotion_names
        if name.strip()
    ]

    if len(emotion_names) != 28:

        raise ValueError(
            "Expected 28 GoEmotions labels."
        )

    records = []

    with (RAW_DIR / source_file).open(
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.reader(
            file,
            delimiter="\t",
            quoting=csv.QUOTE_NONE
        )

        for text, label_ids, example_id in reader:

            if not text.strip():
                continue

            ids = [
                int(value)
                for value in label_ids.split(",")
            ]

            if any(
                i < 0 or i >= len(emotion_names)
                for i in ids
            ):

                raise ValueError(
                    f"Invalid emotion IDs: {ids}"
                )

            labels = [
                emotion_names[i]
                for i in ids
            ]

            records.append({
                "id": example_id,
                "text": text,
                "labels": labels,
                "task": "emotion",
                "source": "goemotions"
            })

    save_records(records, output_file)


def main():

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    prepare_sentiment()

    prepare_emotion(
        "goemotions_test.tsv",
        "emotion.jsonl"
    )

    prepare_emotion(
        "goemotions_dev.tsv",
        "emotion_validation.jsonl"
    )


if __name__ == "__main__":
    main()
