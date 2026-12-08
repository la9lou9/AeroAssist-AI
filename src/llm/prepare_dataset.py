
"""Prepare the AeroAssist Derja QA dataset for SFT."""

import json

from pathlib import Path

from src.rag.augmentation import PromptBuilder
from src.rag.schemas import RetrievalResult


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    ROOT / "data" / "training" / "derja_qa"
)

OUTPUT_DIR = DATA_DIR / "prepared"

SPLITS = [
    "train",
    "validation",
    "test"
]


def load_dataset(path):

    records = []

    with path.open(
        encoding="utf-8-sig"
    ) as file:

        for line in file:

            if line.strip():

                records.append(
                    json.loads(line)
                )

    return records


def validate_datasets(datasets):

    seen_ids = set()
    seen_questions = set()
    scenario_splits = {}

    for split, records in datasets.items():

        if not records:
            raise ValueError(f"Empty split: {split}")

        for record in records:

            required = {
                "id",
                "scenario_id",
                "context",
                "question",
                "answer",
                "category",
                "answerable"
            }

            if not required.issubset(record):

                raise ValueError(
                    f"Invalid record: {record}"
                )

            record_id = record["id"]

            if record_id in seen_ids:

                raise ValueError(
                    f"Duplicate ID: {record_id}"
                )

            seen_ids.add(record_id)

            question = " ".join(
                record["question"].casefold().split()
            )

            if not question or not record["answer"].strip():

                raise ValueError(
                    f"Empty question or answer: {record_id}"
                )

            if question in seen_questions:

                raise ValueError(
                    f"Duplicate question: {record_id}"
                )

            seen_questions.add(question)

            scenario = record["scenario_id"]

            previous_split = scenario_splits.get(
                scenario
            )

            if (
                previous_split is not None
                and previous_split != split
            ):

                raise ValueError(
                    f"Data leakage: {scenario}"
                )

            scenario_splits[scenario] = split

            if (
                record["answerable"]
                and not record["context"].strip()
            ):

                raise ValueError(
                    f"Missing context: {record_id}"
                )

    print("Dataset validation passed.")


def prepare_record(record, builder):

    context = record["context"]

    results = []

    if context.strip():

        results.append(
            RetrievalResult(
                chunk_id=record["scenario_id"],
                document_id=record["scenario_id"],
                title=record["category"],
                text=context,
                source_url="https://example.invalid",
                publisher="Synthetic training example",
                scope="general",
                retrieved_at="synthetic",
                score=1.0
            )
        )

    messages = builder.build(
        question=record["question"],
        results=results
    )

    messages.append({
        "role": "assistant",
        "content": record["answer"]
    })

    return {
        "id": record["id"],
        "scenario_id": record["scenario_id"],
        "answerable": record["answerable"],
        "messages": messages
    }


def main():

    datasets = {
        split: load_dataset(
            DATA_DIR / f"{split}.jsonl"
        )
        for split in SPLITS
    }

    validate_datasets(datasets)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    builder = PromptBuilder()

    for split, records in datasets.items():

        prepared = [
            prepare_record(record, builder)
            for record in records
        ]

        output = (
            OUTPUT_DIR / f"{split}.jsonl"
        )

        with output.open(
            "w",
            encoding="utf-8"
        ) as file:

            for record in prepared:

                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

        print(
            f"{split}: {len(prepared)} examples"
        )

    print("\nDataset preparation completed.")

    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":

    main()
