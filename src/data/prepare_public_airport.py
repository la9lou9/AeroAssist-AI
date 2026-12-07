
"""Download and prepare public airport evaluation datasets."""

import json
import re
import shutil
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CONFIG = ROOT / "configs" / "models.json"


BITEXT_URL = (
    "https://huggingface.co/datasets/"
    "bitext/Bitext-travel-llm-chatbot-training-dataset/"
    "resolve/main/"
    "bitext-travel-llm-chatbot-training-dataset.csv"
)

ATIS_URL = (
    "https://raw.githubusercontent.com/"
    "monologg/JointBERT/master/data/atis/"
)


# Source intent -> AeroAssist intent and topic

INTENT_MAPPING = {

    "check_flight_status": (
        "check flight status",
        "flight information"
    ),

    "check_baggage_allowance": (
        "check baggage allowance",
        "baggage"
    ),

    "check_in": (
        "request check-in assistance",
        "check-in"
    ),

    "human_agent": (
        "request human assistance",
        "customer support"
    )
}


# ATIS slot type -> AeroAssist entity type

SLOT_MAPPING = {

    "fromloc.city_name": "departure city",
    "toloc.city_name": "destination city",

    "airline_name": "airline",
    "airline_code": "airline",

    "flight_number": "flight number",

    "airport_name": "airport",
    "airport_code": "airport",

    "fromloc.airport_name": "airport",
    "fromloc.airport_code": "airport",

    "toloc.airport_name": "airport",
    "toloc.airport_code": "airport",

    "stoploc.airport_name": "airport",

    "day_name": "date",
    "day_number": "date",
    "month_name": "date",
    "today_relative": "date",

    "time": "time",
    "period_of_day": "time"
}


SUPPORTED_SLOT_LABELS = [
    "flight number",
    "airline",
    "airport",
    "departure city",
    "destination city",
    "date",
    "time"
]


def download(url, destination):

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if destination.exists() and destination.stat().st_size > 0:

        print(f"Already downloaded: {destination.name}")
        return

    temporary = destination.with_suffix(
        destination.suffix + ".part"
    )

    print(f"Downloading: {destination.name}")

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "AeroAssist-AI"}
    )

    try:

        with urllib.request.urlopen(
            request,
            timeout=120
        ) as response:

            with temporary.open("wb") as file:

                shutil.copyfileobj(response, file)

        temporary.replace(destination)

    finally:

        temporary.unlink(missing_ok=True)

    print(f"Saved: {destination}")


def save_jsonl(records, destination):

    if not records:
        raise ValueError("No evaluation records.")

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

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

    print(f"Saved {len(records)} records to {destination}")


def prepare_bitext(config):

    print("\n========== BITEXT TRAVEL ==========")

    path = RAW / "bitext_travel.csv"

    download(BITEXT_URL, path)

    df = pd.read_csv(path)

    required = {
        "instruction",
        "intent",
        "category"
    }

    if not required.issubset(df.columns):

        raise ValueError(
            f"Unexpected CSV columns: {list(df.columns)}"
        )

    records = []

    seen = set()

    for index, row in df.iterrows():

        if pd.isna(row["instruction"]):
            continue

        source_intent = str(
            row["intent"]
        ).strip()

        if source_intent not in INTENT_MAPPING:
            continue

        text = str(
            row["instruction"]
        ).strip()

        if not text:
            continue

        intent, topic = INTENT_MAPPING[source_intent]

        if intent not in config["intent"]["labels"]:

            raise ValueError(
                f"Unknown intent: {intent}"
            )

        if topic not in config["topic"]["labels"]:

            raise ValueError(
                f"Unknown topic: {topic}"
            )

        key = (
            text.casefold(),
            intent,
            topic
        )

        if key in seen:
            continue

        seen.add(key)

        records.append({
            "id": f"bitext-{index}",
            "text": text,
            "intent": intent,
            "topic": topic,
            "original_intent": source_intent,
            "original_category": str(row["category"]),
            "source": "bitext-travel"
        })

    save_jsonl(
        records,
        PROCESSED / "bitext_airport.jsonl"
    )

    print("\nIntent distribution:")

    for label, count in Counter(
        record["intent"] for record in records
    ).most_common():

        print(f"{label}: {count}")

    print("\nTopic distribution:")

    for label, count in Counter(
        record["topic"] for record in records
    ).most_common():

        print(f"{label}: {count}")


def map_slot(raw_label):

    if raw_label in SLOT_MAPPING:

        return SLOT_MAPPING[raw_label]

    # Arrival, departure and return dates

    if raw_label.startswith((
        "depart_date.",
        "arrive_date.",
        "return_date."
    )):

        return "date"

    # Time expressions, excluding modifiers
    # such as "before" and "after".

    if raw_label.startswith((
        "depart_time.",
        "arrive_time.",
        "return_time."
    )):

        suffix = raw_label.split(".", 1)[1]

        if suffix in {
            "time",
            "start_time",
            "end_time",
            "period_of_day"
        }:

            return "time"

    return None


def bio_to_entities(text, tags):

    tokens = list(
        re.finditer(r"\S+", text)
    )

    if len(tokens) != len(tags):

        raise ValueError(
            f"BIO alignment error: "
            f"{len(tokens)} tokens vs {len(tags)} tags"
        )

    entities = []

    current = None
    previous_raw = None

    for token, tag in zip(tokens, tags):

        if "-" not in tag:

            current = None
            previous_raw = None
            continue

        prefix, raw_label = tag.split("-", 1)

        mapped = map_slot(raw_label)

        if mapped is None:

            current = None
            previous_raw = None
            continue

        if prefix not in {"B", "I"}:

            raise ValueError(
                f"Invalid BIO prefix: {prefix}"
            )

        # Merge adjacent components belonging to
        # the same date or time expression.

        same_group = (
            previous_raw is not None
            and previous_raw.split(".")[0]
            == raw_label.split(".")[0]
        )

        continuation = (
            current is not None
            and current["label"] == mapped
            and (
                (
                    prefix == "I"
                    and raw_label == previous_raw
                )
                or (
                    mapped in {"date", "time"}
                    and same_group
                )
            )
        )

        if continuation:

            current["end"] = token.end()

            current["text"] = text[
                current["start"]:current["end"]
            ]

        else:

            current = {
                "text": token.group(),
                "label": mapped,
                "start": token.start(),
                "end": token.end()
            }

            entities.append(current)

        previous_raw = raw_label

    return entities


def prepare_atis(config):

    print("\n========== ATIS ==========")

    records = []

    supported = set(
        SUPPORTED_SLOT_LABELS
    )

    if not supported.issubset(
        config["slots"]["labels"]
    ):

        raise ValueError(
            "ATIS entity labels are incompatible "
            "with models.json."
        )

    for split in ["dev", "test"]:

        folder = RAW / "atis" / split

        for filename in ["seq.in", "seq.out"]:

            download(
                ATIS_URL + f"{split}/{filename}",
                folder / filename
            )

        texts = (
            folder / "seq.in"
        ).read_text(
            encoding="utf-8"
        ).splitlines()

        annotations = (
            folder / "seq.out"
        ).read_text(
            encoding="utf-8"
        ).splitlines()

        if len(texts) != len(annotations):

            raise ValueError(
                f"ATIS {split} file alignment error."
            )

        for index, (text, tags) in enumerate(
            zip(texts, annotations)
        ):

            text = text.strip()

            if not text:
                continue

            entities = bio_to_entities(
                text,
                tags.split()
            )

            records.append({
                "id": f"atis-{split}-{index}",
                "text": text,
                "entities": entities,
                "original_bio": tags,
                "source": "atis",
                "source_split": split
            })

    save_jsonl(
        records,
        PROCESSED / "atis_slots.jsonl"
    )

    distribution = Counter(

        entity["label"]

        for record in records

        for entity in record["entities"]
    )

    print("\nEntity distribution:")

    for label, count in distribution.most_common():

        print(f"{label}: {count}")

    print(
        "\nDuplicate texts:",
        len(records)
        - len({record["text"] for record in records})
    )


def main():

    config = json.loads(
        CONFIG.read_text(encoding="utf-8")
    )

    prepare_bitext(config)

    prepare_atis(config)

    metadata = {
        "bitext_source": BITEXT_URL,
        "atis_source": ATIS_URL,
        "atis_splits": ["dev", "test"],
        "intent_mapping": INTENT_MAPPING,
        "slot_mapping": SLOT_MAPPING,
        "supported_slot_labels": SUPPORTED_SLOT_LABELS
    }

    (PROCESSED / "airport_metadata.json").write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    print("\nAll public datasets are ready.")


if __name__ == "__main__":

    main()
