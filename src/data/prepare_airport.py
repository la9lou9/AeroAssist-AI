
"""Create a small annotated airport evaluation dataset."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

OUTPUT = ROOT / "data" / "processed" / "airport.jsonl"

CONFIG = ROOT / "configs" / "models.json"


# Format:
# (text, expected_intent, expected_topic, entities)
#
# Each entity:
# (entity_text, entity_label)

SCENARIOS = [

    # 1. CHECK FLIGHT STATUS

    (
        "Is my flight TU720 delayed?",
        "check flight status",
        "flight information",
        [("TU720", "flight number")]
    ),
    (
        "Has flight AF1185 been cancelled?",
        "check flight status",
        "flight information",
        [("AF1185", "flight number")]
    ),
    (
        "Is my flight from Tunis to Paris on time tomorrow?",
        "check flight status",
        "flight information",
        [
            ("Tunis", "departure city"),
            ("Paris", "destination city"),
            ("tomorrow", "date")
        ]
    ),

    # 2. FIND DEPARTURE GATE

    (
        "Which gate is assigned to flight TU720?",
        "find departure gate",
        "flight information",
        [("TU720", "flight number")]
    ),
    (
        "What is the boarding gate for LH1323?",
        "find departure gate",
        "flight information",
        [("LH1323", "flight number")]
    ),
    (
        "Could you tell me my departure gate?",
        "find departure gate",
        "flight information",
        []
    ),

    # 3. CHECK BAGGAGE ALLOWANCE

    (
        "How many suitcases can I take?",
        "check baggage allowance",
        "baggage",
        []
    ),
    (
        "What is the baggage allowance for Tunisair?",
        "check baggage allowance",
        "baggage",
        [("Tunisair", "airline")]
    ),
    (
        "How much does extra luggage cost?",
        "check baggage allowance",
        "baggage",
        []
    ),

    # 4. REPORT LOST BAGGAGE

    (
        "I lost my suitcase. Can you help me find it?",
        "report lost baggage",
        "baggage",
        []
    ),
    (
        "My luggage did not arrive after flight TU720.",
        "report lost baggage",
        "baggage",
        [("TU720", "flight number")]
    ),
    (
        "My suitcase is missing and my baggage reference is TUN12345.",
        "report lost baggage",
        "baggage",
        [("TUN12345", "baggage reference number")]
    ),

    # 5. REQUEST AIRPORT DIRECTIONS

    (
        "How do I get to gate B12?",
        "request airport directions",
        "airport navigation",
        [("B12", "gate number")]
    ),
    (
        "Can you show me the way to terminal 2?",
        "request airport directions",
        "airport navigation",
        [("2", "terminal number")]
    ),
    (
        "Where is the airport exit?",
        "request airport directions",
        "airport navigation",
        []
    ),

    # 6. REQUEST CHECK-IN ASSISTANCE

    (
        "How can I check in for my flight?",
        "request check-in assistance",
        "check-in",
        []
    ),
    (
        "I need help checking in with Tunisair.",
        "request check-in assistance",
        "check-in",
        [("Tunisair", "airline")]
    ),
    (
        "Can I check in at 08:30 for flight TU720?",
        "request check-in assistance",
        "check-in",
        [
            ("08:30", "time"),
            ("TU720", "flight number")
        ]
    ),

    # 7. REQUEST SPECIAL ASSISTANCE

    (
        "I need a wheelchair at the airport.",
        "request special assistance",
        "accessibility",
        []
    ),
    (
        "Can someone assist my elderly mother?",
        "request special assistance",
        "accessibility",
        []
    ),
    (
        "I have difficulty walking and need assistance.",
        "request special assistance",
        "accessibility",
        []
    ),

    # 8. REQUEST AIRPORT SERVICE INFORMATION

    (
        "Are there any restaurants inside the airport?",
        "request airport service information",
        "airport services",
        []
    ),
    (
        "Does Heathrow Airport offer free Wi-Fi?",
        "request airport service information",
        "airport services",
        [("Heathrow Airport", "airport")]
    ),
    (
        "Is there a currency exchange service?",
        "request airport service information",
        "airport services",
        []
    ),

    # 9. FILE A COMPLAINT

    (
        "I want to complain about the poor service.",
        "file a complaint",
        "customer support",
        []
    ),
    (
        "How can I submit an official complaint?",
        "file a complaint",
        "customer support",
        []
    ),
    (
        "I want to report rude behavior by an employee.",
        "file a complaint",
        "customer support",
        []
    ),

    # 10. REQUEST HUMAN ASSISTANCE

    (
        "I would like to speak with a human agent.",
        "request human assistance",
        "customer support",
        []
    ),
    (
        "Can you connect me with an airport employee?",
        "request human assistance",
        "customer support",
        []
    ),
    (
        "Please transfer me to customer support.",
        "request human assistance",
        "customer support",
        []
    ),

    # 11. GREETING

    (
        "Hello, good morning.",
        "greeting",
        "general conversation",
        []
    ),
    (
        "Hi there!",
        "greeting",
        "general conversation",
        []
    ),
    (
        "Good evening, how are you?",
        "greeting",
        "general conversation",
        []
    ),

    # 12. OTHER REQUEST

    (
        "Can I carry liquids through airport security?",
        "other request",
        "security regulations",
        []
    ),
    (
        "Do I need to remove my laptop at security?",
        "other request",
        "security regulations",
        []
    ),
    (
        "Are scissors allowed through security?",
        "other request",
        "security regulations",
        []
    )
]


def create_entities(text, annotations):

    entities = []

    for value, label in annotations:

        if text.count(value) != 1:
            raise ValueError(
                f"Entity must occur exactly once: {value}"
            )

        start = text.index(value)

        entities.append({
            "text": value,
            "label": label,
            "start": start,
            "end": start + len(value)
        })

    return sorted(
        entities,
        key=lambda item: item["start"]
    )


def main():

    config = json.loads(
        CONFIG.read_text(encoding="utf-8")
    )

    valid_intents = set(config["intent"]["labels"])
    valid_topics = set(config["topic"]["labels"])
    valid_entities = set(config["slots"]["labels"])

    records = []

    for index, scenario in enumerate(SCENARIOS, 1):

        text, intent, topic, annotations = scenario

        if intent not in valid_intents:
            raise ValueError(f"Invalid intent: {intent}")

        if topic not in valid_topics:
            raise ValueError(f"Invalid topic: {topic}")

        entities = create_entities(
            text,
            annotations
        )

        for entity in entities:

            if entity["label"] not in valid_entities:
                raise ValueError(
                    f"Invalid entity: {entity['label']}"
                )

        records.append({
            "id": f"airport-{index:03d}",
            "text": text,
            "intent": intent,
            "topic": topic,
            "entities": entities,
            "source": "synthetic-airport-scenarios"
        })

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT.open("w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    print("Airport evaluation dataset created.")

    print(f"Records: {len(records)}")

    print(
        "Intent coverage:",
        len({r["intent"] for r in records})
    )

    print(
        "Topic coverage:",
        len({r["topic"] for r in records})
    )

    print(
        "Entity type coverage:",
        len({
            e["label"]
            for r in records
            for e in r["entities"]
        })
    )

    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
