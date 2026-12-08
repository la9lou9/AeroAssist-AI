"""Rule-based dialogue manager with slot memory and tool routing.

The manager is intentionally transparent: it merges slots, asks for a missing
flight number, resumes a pending API action when the passenger provides it, and
routes static questions to RAG.  A LangGraph wrapper can call the same
``handle`` method, but the rules stay testable without an LLM.

Usage::

    python -m src.v2.dialogue --split test
"""

from __future__ import annotations

import argparse
import collections
import json
from dataclasses import dataclass, field
from pathlib import Path

from src.v2.data import PROCESSED_V2, REPORTS_V2, read_jsonl, write_json

INTENT_ACTIONS = {
    "annulation_vol": "check_cancellation",
    "annuler_billet": "search_cancel_ticket",
    "assistance_pmr": "search_accessibility",
    "bagage_cabine": "search_cabin_baggage",
    "bagage_perdu": "search_lost_baggage",
    "batterie_externe": "search_batteries",
    "bus": "search_bus",
    "carte_embarquement": "search_boarding_pass",
    "checkin_online": "search_online_checkin",
    "comptoir_checkin": "search_checkin_counter",
    "controle_documents": "search_document_control",
    "controle_securite": "search_security_screening",
    "correspondance": "search_connection",
    "feedback_positif": "acknowledge_feedback",
    "heure_arrivee": "get_arrival_time",
    "heure_checkin": "search_checkin_time",
    "heure_depart": "get_departure_time",
    "heure_embarquement": "get_boarding_time",
    "liquides_cabine": "search_liquids",
    "location_voiture": "search_car_rental",
    "modifier_billet": "search_change_ticket",
    "objet_trouve": "search_lost_property",
    "objets_interdits": "search_restricted_items",
    "parking": "search_parking",
    "passeport": "search_passport",
    "plainte_bagage": "search_baggage_complaint",
    "plainte_retard": "get_flight_status_and_search_delay_complaint",
    "plainte_service": "search_service_complaint",
    "poids_soute": "search_baggage_policy",
    "porte_embarquement": "get_gate",
    "provide_flight_number": None,
    "remboursement": "search_refund",
    "reserver_vol": "search_booking",
    "restauration": "search_food",
    "statut_vol": "get_flight_status",
    "supplement_bagage": "search_extra_baggage",
    "taxi": "search_taxi",
    "terminal_vol": "get_terminal",
    "visa": "search_visa",
    "voyage_enfant": "search_child_documents",
    "wifi": "search_wifi",
}

API_ACTIONS = {
    "check_cancellation",
    "get_arrival_time",
    "get_boarding_time",
    "get_departure_time",
    "get_flight_status",
    "get_gate",
    "get_terminal",
    "get_flight_status_and_search_delay_complaint",
}
DIRECT_ACTIONS = {"acknowledge_feedback", "ask_flight_number"}

SLOT_LABELS = {
    "FLIGHT_NUMBER": "flight_number",
    "AIRLINE": "airline",
    "AIRPORT": "airport",
    "DESTINATION": "destination",
    "DATE": "date",
    "TIME": "time",
    "GATE": "gate",
    "TERMINAL": "terminal",
    "BOOKING_REFERENCE": "booking_reference",
}


@dataclass
class DialogueState:
    slots: dict[str, list[str]] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    pending_action: str | None = None

    def add_entities(self, entities: list[dict]) -> None:
        for entity in entities:
            key = SLOT_LABELS.get(str(entity.get("label", "")).upper())
            if not key:
                continue
            value = str(entity.get("text", "")).strip()
            if not value:
                continue
            values = self.slots.setdefault(key, [])
            if value not in values:
                values.append(value)

    def first(self, key: str) -> str | None:
        values = self.slots.get(key) or []
        return values[-1] if values else None


@dataclass
class DialoguePlan:
    action: str
    intent: str
    source: str
    missing_slots: list[str]
    slots: dict[str, list[str]]
    clarification: bool


class RuleDialogueManager:
    """Merge slots, ask for missing information and select a tool."""

    def __init__(self) -> None:
        self.state = DialogueState()

    def reset(self) -> None:
        self.state = DialogueState()

    def handle(self, text: str, intent: str, entities: list[dict]) -> DialoguePlan:
        self.state.add_entities(entities)
        self.state.history.append({"role": "user", "text": text})

        if intent == "provide_flight_number":
            action = self.state.pending_action or "get_flight_status"
            self.state.pending_action = None
        else:
            action = INTENT_ACTIONS.get(intent, "search_unknown")

        missing: list[str] = []
        if action in API_ACTIONS and not self.state.first("flight_number"):
            self.state.pending_action = action
            action = "ask_flight_number"
            missing.append("flight_number")

        if action == "get_flight_status_and_search_delay_complaint":
            source = "hybrid"
        elif action in API_ACTIONS:
            source = "api"
        elif action in DIRECT_ACTIONS:
            source = "direct"
        else:
            source = "rag"

        plan = DialoguePlan(
            action=action,
            intent=intent,
            source=source,
            missing_slots=missing,
            slots={key: list(values) for key, values in self.state.slots.items()},
            clarification=action == "ask_flight_number",
        )
        self.state.history.append(
            {"role": "assistant", "action": action, "text": ""}
        )
        return plan


def gold_source(row: dict) -> str:
    if row["expected_action"] == "ask_flight_number":
        return "direct"
    if row["expected_action"] == "acknowledge_feedback":
        return "direct"
    if row["api_result"] and row["relevant_documents"]:
        return "hybrid"
    if row["api_result"]:
        return "api"
    if row["relevant_documents"]:
        return "rag"
    return "direct"


def evaluate(rows: list[dict], predicted_intents: dict[str, str] | None = None) -> dict:
    manager = RuleDialogueManager()
    by_dialogue: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        by_dialogue[row["dialogue_id"]].append(row)

    expected_actions: list[str] = []
    predicted_actions: list[str] = []
    expected_clarifications: list[bool] = []
    predicted_clarifications: list[bool] = []
    expected_sources: list[str] = []
    predicted_sources: list[str] = []
    dialogue_success = []
    multi_turn_success = []
    carryover_total = 0
    carryover_ok = 0
    errors = []

    for dialogue_id, dialogue in by_dialogue.items():
        dialogue.sort(key=lambda item: item["turn_id"])
        manager.reset()
        successes = []
        for row in dialogue:
            intent = (predicted_intents or {}).get(row["id"], row["gold_intent"])
            plan = manager.handle(row["text_raw"], intent, row["entities"])
            expected_actions.append(row["expected_action"])
            predicted_actions.append(plan.action)
            expected_clarifications.append(row["expected_action"] == "ask_flight_number")
            predicted_clarifications.append(plan.clarification)
            expected_sources.append(gold_source(row))
            predicted_sources.append(plan.source)
            successes.append(plan.action == row["expected_action"])

            # Slot carryover: the manager should reuse a flight number seen in
            # an earlier turn instead of asking again.
            if row["expected_action"] in API_ACTIONS:
                previous_flights = [
                    entity["text"]
                    for previous in dialogue
                    if previous["turn_id"] < row["turn_id"]
                    for entity in previous["entities"]
                    if entity["label"] == "FLIGHT_NUMBER"
                ]
                if previous_flights:
                    carryover_total += 1
                    if plan.action != "ask_flight_number":
                        carryover_ok += 1

            if plan.action != row["expected_action"] and len(errors) < 50:
                errors.append(
                    {
                        "id": row["id"],
                        "text": row["text_raw"],
                        "intent": intent,
                        "gold_action": row["expected_action"],
                        "predicted_action": plan.action,
                        "turn_id": row["turn_id"],
                    }
                )
        dialogue_success.append(all(successes))
        if len(dialogue) > 1:
            multi_turn_success.append(all(successes))

    action_labels = sorted(set(expected_actions) | set(predicted_actions))
    confusion = collections.Counter(zip(expected_actions, predicted_actions))
    per_action = {}
    for action in action_labels:
        tp = confusion[(action, action)]
        fp = sum(count for (gold, pred), count in confusion.items() if pred == action and gold != action)
        fn = sum(count for (gold, pred), count in confusion.items() if gold == action and pred != action)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per_action[action] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "support": tp + fn,
        }

    accuracy = sum(gold == pred for gold, pred in zip(expected_actions, predicted_actions)) / max(
        1, len(expected_actions)
    )
    clarification_tp = sum(
        gold and pred for gold, pred in zip(expected_clarifications, predicted_clarifications)
    )
    clarification_fp = sum(
        (not gold) and pred for gold, pred in zip(expected_clarifications, predicted_clarifications)
    )
    clarification_fn = sum(
        gold and (not pred) for gold, pred in zip(expected_clarifications, predicted_clarifications)
    )
    return {
        "turns": len(expected_actions),
        "dialogues": len(by_dialogue),
        "action_accuracy": accuracy,
        "macro_action_f1": sum(item["f1"] for item in per_action.values()) / max(1, len(per_action)),
        "clarification_precision": clarification_tp / (clarification_tp + clarification_fp)
        if clarification_tp + clarification_fp
        else 0.0,
        "clarification_recall": clarification_tp / (clarification_tp + clarification_fn)
        if clarification_tp + clarification_fn
        else 0.0,
        "source_accuracy": sum(gold == pred for gold, pred in zip(expected_sources, predicted_sources))
        / max(1, len(expected_sources)),
        "dialogue_success_rate": sum(dialogue_success) / max(1, len(dialogue_success)),
        "multi_turn_dialogue_success_rate": sum(multi_turn_success) / max(1, len(multi_turn_success))
        if multi_turn_success
        else 0.0,
        "slot_carryover_accuracy": carryover_ok / carryover_total if carryover_total else 0.0,
        "slot_carryover_turns": carryover_total,
        "per_action": per_action,
        "action_confusion": {
            f"{gold}->{pred}": count for (gold, pred), count in confusion.most_common()
        },
        "errors": errors,
    }


def predict_intents(rows: list[dict], model_path: Path) -> dict[str, str]:
    import joblib

    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    processor = __import__("src.v2.preprocess", fromlist=["Preprocessor"]).Preprocessor(
        artifact.get("preprocessing", "norm")
    )
    texts = [processor(row["text_raw"]) for row in rows]
    predictions = pipeline.predict(texts).tolist()
    return {row["id"]: label for row, label in zip(rows, predictions)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--processed", type=Path, default=PROCESSED_V2)
    parser.add_argument("--reports", type=Path, default=REPORTS_V2)
    parser.add_argument("--intent-model", type=Path, default=None)
    args = parser.parse_args()

    rows = read_jsonl(args.processed / args.split / "dialogue.jsonl")
    predicted_intents = None
    if args.intent_model:
        predicted_intents = predict_intents(rows, args.intent_model)
    result = evaluate(rows, predicted_intents)
    result["split"] = args.split
    result["intent_source"] = "predicted" if predicted_intents else "gold"
    result["note"] = (
        "Gold entities are used for slot merging. End-to-end evaluation with predicted "
        "NER remains to be run; synthetic test only."
    )
    suffix = "predicted" if predicted_intents else "gold"
    output = args.reports / f"dialogue_{args.split}_{suffix}.json"
    write_json(output, result)
    print(json.dumps({key: value for key, value in result.items() if key not in ("per_action", "action_confusion", "errors")}, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
