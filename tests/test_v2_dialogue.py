from src.v2.dialogue import RuleDialogueManager
from src.v2.nlg import factual_metrics, template_response


def test_manager_asks_for_missing_flight_then_resumes():
    manager = RuleDialogueManager()
    plan = manager.handle("وقتاش تقلع الرحلة؟", "heure_depart", [])
    assert plan.action == "ask_flight_number"
    assert plan.clarification is True
    assert plan.missing_slots == ["flight_number"]

    plan = manager.handle(
        "TU720",
        "provide_flight_number",
        [{"text": "TU720", "label": "FLIGHT_NUMBER", "start": 0, "end": 5}],
    )
    assert plan.action == "get_departure_time"
    assert plan.source == "api"
    assert plan.slots["flight_number"] == ["TU720"]


def test_manager_reuses_slot_across_turns():
    manager = RuleDialogueManager()
    entities = [{"text": "TU720", "label": "FLIGHT_NUMBER", "start": 0, "end": 5}]
    manager.handle("TU720", "statut_vol", entities)
    plan = manager.handle("وبابها وين؟", "porte_embarquement", [])
    assert plan.action == "get_gate"
    assert plan.clarification is False


def test_rag_action_routing():
    manager = RuleDialogueManager()
    plan = manager.handle("ويفي موجود؟", "wifi", [])
    assert plan.action == "search_wifi"
    assert plan.source == "rag"


def test_delay_complaint_is_hybrid():
    manager = RuleDialogueManager()
    plan = manager.handle(
        "الرحلة TU720 تأخرت برشة",
        "plainte_retard",
        [{"text": "TU720", "label": "FLIGHT_NUMBER", "start": 7, "end": 12}],
    )
    assert plan.action == "get_flight_status_and_search_delay_complaint"
    assert plan.source == "hybrid"


def test_template_gate_answer_is_grounded():
    api_result = {"flight_number": "TU720", "gate": "A12"}
    answer = template_response(
        action="get_gate",
        intent="porte_embarquement",
        api_result=api_result,
        documents=[],
        include_simulation_notice=True,
    )
    assert "A12" in answer
    assert "TU720" in answer
    assert factual_metrics(answer, {"api_result": api_result})["grounded"] is True


def test_template_blocks_invented_numbers():
    answer = template_response(
        action="get_gate",
        intent="porte_embarquement",
        api_result=None,
        documents=None,
    )
    assert "A12" not in answer
