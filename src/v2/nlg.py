"""Grounded response generation and NLG evaluation.

The template generator is the deterministic baseline: it only states values
present in the API result or in retrieved passages.  It is also the fallback
used by the demo when no fine-tuned generator is available.

Usage::

    python -m src.v2.nlg --limit 500
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import unicodedata
from pathlib import Path

import httpx

from src.v2.data import PROCESSED_V2, REPORTS_V2, ROOT, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "google/gemini-4-hydrogen"

STATUS_AR = {
    "scheduled": "مقررة",
    "delayed": "متأخرة",
    "cancelled": "ملغاة",
    "landed": "وصلت",
    "boarding": "في طور الركوب",
    "departed": "قلعت",
}


def status_sentence(api_result: dict) -> str:
    flight = api_result.get("flight_number", "")
    status = STATUS_AR.get(api_result.get("status"), api_result.get("status", ""))
    sentence = f"الرحلة {flight} {status}"
    if api_result.get("status") == "delayed":
        sentence += f" بـ {api_result.get('delay_minutes', 0)} دقيقة"
    if api_result.get("estimated_departure"):
        sentence += f"، والإقلاع المتوقع {api_result['estimated_departure']}"
    return sentence + "."


def first_sentences(text: str, count: int = 2) -> str:
    parts = re.split(r"(?<=[.!؟])\s+", text.strip())
    selected = [part.strip() for part in parts if part.strip()][:count]
    return " ".join(selected)


def template_response(
    action: str,
    intent: str,
    api_result: dict | None,
    documents: list[dict] | None,
    missing_slots: list[str] | None = None,
    *,
    include_simulation_notice: bool = False,
) -> str:
    """Render a short Tunisian-Darija answer from grounded context."""

    documents = documents or []
    missing_slots = missing_slots or []
    notice = " (المعلومة محاكاة للتدريب)" if include_simulation_notice else ""

    if action == "ask_flight_number" or "flight_number" in missing_slots:
        return "بالله أعطيني نومرو الفول باش نتثبتلك."

    if action == "acknowledge_feedback":
        return "يعيشك على رأيك، فرحانين بيه ونتعلمو منو."

    if action == "get_flight_status_and_search_delay_complaint":
        parts = []
        if api_result:
            parts.append(status_sentence(api_result))
        if documents:
            parts.append(first_sentences(documents[0]["text"], 1))
        if parts:
            return " ".join(parts) + notice

    if api_result:
        flight = api_result.get("flight_number", "")
        if action == "get_gate" and api_result.get("gate"):
            return f"حسب المعلومة المتوفرة، باب الركوب للرحلة {flight} هو {api_result['gate']}.{notice}"
        if action == "get_terminal" and api_result.get("terminal"):
            return f"بالنسبة للفول {flight}، الترمينال: {api_result['terminal']}.{notice}"
        if action == "get_departure_time" and api_result.get("estimated_departure"):
            return (
                f"وقت الإقلاع المتوقع متاع {flight} هو "
                f"{api_result['estimated_departure']}.{notice}"
            )
        if action == "get_arrival_time" and api_result.get("estimated_arrival"):
            return (
                f"وقت الوصول المتوقع متاع {flight} هو "
                f"{api_result['estimated_arrival']}.{notice}"
            )
        if action == "get_boarding_time" and api_result.get("boarding_time"):
            return (
                f"بالنسبة للفول {flight}، وقت بداية الركوب: "
                f"{api_result['boarding_time']}.{notice}"
            )
        if action == "get_flight_status":
            return status_sentence(api_result) + notice
        if action == "check_cancellation":
            if api_result.get("status") == "cancelled":
                return f"الرحلة {flight} ملغاة حسب المعلومة المتوفرة.{notice}"
            return f"الرحلة {flight} ماشية في وقتها حسب المعلومة المتوفرة.{notice}"

    if documents:
        answer = first_sentences(documents[0]["text"], 2)
        if answer:
            return answer + notice

    return (
        "ما عنديش المعلومة المؤكدة على هالحكاية. "
        "ننصحك تسأل مكتب الاستعلامات أو الشركة مباشرة."
    )


def _load_dotenv(env_path: Path | None = None) -> None:
    """Populate os.environ from .env without overriding already-set variables."""

    path = env_path or (ROOT / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _build_rag_prompt(
    user_message: str,
    action: str,
    intent: str,
    api_result: dict | None,
    documents: list[dict] | None,
    missing_slots: list[str] | None,
    include_simulation_notice: bool,
) -> list[dict[str, str]]:
    system_prompt = (
        "أنت مساعد مطار تونسي (AeroAssist-TN). جاوب بالدارجة التونسية الطبيعية والواضحة "
        "(بالحروف العربية، أو بالعربيزي/الفرنسية كان المستخدم كتب بيهم).\n"
        "قواعد صارمة:\n"
        "1. استعمل كان المعلومات الموجودة في السياق المرفق (نتيجة API أو فقرات RAG). "
        "ما تخترع حتى رقم رحلة، باب ركوب، توقيت، أو قاعدة غير مذكورة.\n"
        "2. كان slot 'flight_number' ناقص أو action == 'ask_flight_number'، اطلب رقم الرحلة بلطف بالدارجة.\n"
        "3. كان ما فماش معلومة مؤكدة في السياق، قول بصراحة ما عندكش المعلومة المؤكدة وانصح بسؤال مكتب الاستعلامات.\n"
        "4. خلي الإجابة قصيرة، عملية ومباشرة (جملتين إلى 4 جمل)."
    )
    if include_simulation_notice:
        system_prompt += "\n5. في آخر الجواب، زيد ملاحظة قصيرة: (المعلومة محاكاة للتدريب)."

    doc_snippets = [
        {
            "title": doc.get("title"),
            "text": doc.get("text", "")[:600],
            "source_type": doc.get("source_type", "synthetic"),
        }
        for doc in (documents or [])
    ]
    context_payload = {
        "user_message": user_message,
        "intent": intent,
        "dialogue_action": action,
        "missing_slots": missing_slots or [],
        "api_result": api_result,
        "rag_documents": doc_snippets,
    }
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                "السياق المرجعي (JSON):\n"
                + json.dumps(context_payload, ensure_ascii=False, indent=2)
                + "\n\nاكتب الرد النهائي للمسافر بالدارجة التونسية:"
            ),
        },
    ]


def openrouter_response(
    user_message: str,
    action: str,
    intent: str,
    api_result: dict | None,
    documents: list[dict] | None,
    missing_slots: list[str] | None = None,
    *,
    include_simulation_notice: bool = False,
    model: str | None = None,
    timeout: float = 20.0,
) -> str:
    """Generate a Tunisian-Darija response via OpenRouter grounded in RAG/API context."""

    _load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not configured")

    base_url = os.environ.get("OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL).rstrip("/")
    chosen_model = model or os.environ.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)
    messages = _build_rag_prompt(
        user_message=user_message,
        action=action,
        intent=intent,
        api_result=api_result,
        documents=documents,
        missing_slots=missing_slots,
        include_simulation_notice=include_simulation_notice,
    )

    response = httpx.post(
        f"{base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://aeroassist-tn.local",
            "X-Title": "AeroAssist-TN V2",
        },
        json={
            "model": chosen_model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 600,
            "reasoning": {"effort": "minimal"},
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    content = (
        (payload.get("choices", [{}])[0].get("message", {}).get("content") or "")
        .strip()
    )
    if not content:
        raise ValueError("OpenRouter returned an empty response")
    return content


def generate_darija_response(
    user_message: str,
    action: str,
    intent: str,
    api_result: dict | None,
    documents: list[dict] | None,
    missing_slots: list[str] | None = None,
    *,
    include_simulation_notice: bool = False,
    use_llm: bool = True,
) -> str:
    """Use OpenRouter NLG when configured, falling back to grounded templates."""

    if use_llm:
        try:
            return openrouter_response(
                user_message=user_message,
                action=action,
                intent=intent,
                api_result=api_result,
                documents=documents,
                missing_slots=missing_slots,
                include_simulation_notice=include_simulation_notice,
            )
        except Exception as error:
            LOGGER.warning("OpenRouter NLG fallback to templates: %s", error)

    return template_response(
        action=action,
        intent=intent,
        api_result=api_result,
        documents=documents,
        missing_slots=missing_slots,
        include_simulation_notice=include_simulation_notice,
    )


def run_darija_agent(
    user_message: str,
    history: list[dict[str, str]],
    nlu: dict,
    entities: list[dict],
    *,
    rag_tool,
    flights_tool,
    airport_db_tool=None,
    model: str | None = None,
    timeout: float = 25.0,
) -> dict:
    """LangChain OpenAI-tools agent guided by NLU/NER with RAG and SQLite tools."""

    from langchain.agents import AgentExecutor, create_openai_tools_agent
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.pydantic_v1 import BaseModel, Field
    from langchain_core.tools import StructuredTool
    from langchain_openai import ChatOpenAI

    _load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not configured")

    base_url = os.environ.get("OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL).rstrip("/")
    chosen_model = model or os.environ.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)

    nlu_summary = {
        task: {
            "label": info.get("label"),
            "score": round(info["score"], 3) if info.get("score") is not None else None,
        }
        for task, info in nlu.items()
    }
    ent_summary = [{"label": e.get("label"), "text": e.get("text")} for e in entities]

    used_tools: list[str] = []
    collected_docs: list[dict] = []
    collected_flights: list[dict] = []

    class SearchRagInput(BaseModel):
        query: str = Field(description="Requête de recherche concise (arabe, français ou darija).")
        top_k: int = Field(default=3, description="Nombre de passages à récupérer (1 à 4).")

    class QueryFlightsInput(BaseModel):
        flight_number: str | None = Field(default=None, description="Numéro de vol exact (ex: TU720).")
        destination: str | None = Field(default=None, description="Ville ou aéroport de destination.")
        status: str | None = Field(
            default=None,
            description="Statut (scheduled, delayed, cancelled, boarding, departed, landed).",
        )

    def _search_rag(query: str, top_k: int = 3) -> str:
        k = max(1, min(4, int(top_k)))
        docs = rag_tool(query, top_k=k)
        used_tools.append("search_rag")
        collected_docs.extend(docs)
        return json.dumps(
            [
                {
                    "document_id": d.get("document_id"),
                    "title": d.get("title"),
                    "source_type": d.get("source_type", "synthetic"),
                    "text": d.get("text", "")[:500],
                }
                for d in docs
            ],
            ensure_ascii=False,
        )

    def _query_flights(
        flight_number: str | None = None,
        destination: str | None = None,
        status: str | None = None,
    ) -> str:
        flights = flights_tool(
            flight_number=flight_number,
            destination=destination,
            status=status,
        )
        used_tools.append("query_flights")
        collected_flights.extend(flights)
        return json.dumps(flights, ensure_ascii=False)

    tools = [
        StructuredTool.from_function(
            func=_search_rag,
            name="search_rag",
            description=(
                "Recherche hybride (BM25 + E5) dans la base de connaissances aéroportuaire "
                "(bagages, liquides, batteries, wifi, taxi, bus, parking, enregistrement, documents)."
            ),
            args_schema=SearchRagInput,
        ),
        StructuredTool.from_function(
            func=_query_flights,
            name="query_flights",
            description=(
                "Interroge la base SQLite des vols simulés (is_simulated=true) par numéro "
                "de vol (ex: TU720, AF1185), destination ou statut."
            ),
            args_schema=QueryFlightsInput,
        ),
    ]

    if airport_db_tool is not None:
        class QueryAirportDbInput(BaseModel):
            table: str = Field(
                description=(
                    "Nom de la table SQLite: 'baggage_policies', 'airport_services', "
                    "'transport_options', 'checkin_counters', ou 'lost_and_found_tickets'."
                )
            )
            query: str | None = Field(
                default=None,
                description="Mot-clé de recherche (ex: 'TU', 'wifi', 'taxi', ou 'CREATE: description' pour créer un ticket objet perdu).",
            )
            flight_number: str | None = Field(default=None, description="Numéro de vol optionnel.")
            passenger_name: str | None = Field(default=None, description="Nom du passager optionnel.")

        def _query_airport_db(
            table: str,
            query: str | None = None,
            flight_number: str | None = None,
            passenger_name: str | None = None,
        ) -> str:
            used_tools.append("query_airport_db")
            rows = airport_db_tool(
                table=table,
                query=query,
                flight_number=flight_number,
                passenger_name=passenger_name,
            )
            return json.dumps(rows, ensure_ascii=False)

        tools.append(
            StructuredTool.from_function(
                func=_query_airport_db,
                name="query_airport_db",
                description=(
                    "Interroge les tables métier SQLite de l'aéroport: baggage_policies, "
                    "airport_services, transport_options, checkin_counters, lost_and_found_tickets."
                ),
                args_schema=QueryAirportDbInput,
            )
        )

    system_prompt = (
        "أنت مساعد مطار تونسي ذكي (AeroAssist-TN). جاوب ديما بالدارجة التونسية الطبيعية والواضحة.\n"
        "قواعد اللغة والكتابة الصارمة:\n"
        "- استعمل الدارجة التونسية فقط (كلمات مثل: 'باش'، 'توا'، 'موش'، 'شنوة'، 'امشي'، 'كلم'، 'تثبت من'). ممنوع تستعمل العربية الفصحى الرسمية.\n"
        "- كان المستخدم كتب بالحروف العربية، جاوب بالحروف العربية فقط.\n"
        "- كان المستخدم كتب بالعربيزي (حروف لاتينية)، جاوب بالعربيزي فقط.\n"
        "- ممنوع تخلط الحروف العربية واللاتينية في نفس الكلمة (مثلاً: ممنوع تكتب 'mبرمج' أو 'el مطار').\n\n"
        "عندك الأدوات (tools) التالية:\n"
        "1) query_flights: للتثبت من حالة الرحلات، باب الركوب، الترمينال، والتوقيت في قاعدة البيانات.\n"
        "2) query_airport_db: للتثبت من قوانين الباجاج (baggage_policies)، خدمات المطار (airport_services)، النقل والباركينغ (transport_options)، كونتوارات التسجيل (checkin_counters)، وتذاكر الأمتعة المفقودة (lost_and_found_tickets).\n"
        "3) search_rag: للبحث في دليل وإجراءات المطار العامة.\n\n"
        "قواعد صارمة:\n"
        "- كان نية NLU هي out_of_scope أو سؤال عام/على المزاج (chitchat)، جاوب بطريقة طبيعية ولطيفة بلا ما تفرض إجراءات المطار.\n"
        "- استعمل الأدوات قبل ما تجاوب على أي سؤال يخص رحلة معينة أو قوانين/خدمات المطار.\n"
        "- ما تخترع حتى رقم رحلة، باب ركوب، توقيت، أو قاعدة غير موجودة في نتائج الأدوات.\n"
        "- إذا سأل المستخدم على رحلة بلا ما يعطي رقم الرحلة (ولم يظهر في تاريخ المحادثة)، اطلب رقم الرحلة بلطف بالدارجة.\n"
        "- إذا استعملت نتيجة من query_flights، زيد في آخر الجواب: (المعلومة محاكاة للتدريب).\n"
        "- راعي حالة المستخدم (sentiment/emotion) وخلّي الجواب مختصر ومفيد (2 إلى 4 جمل).\n\n"
        "تحليل NLU المساعد للرسالة الحالية:\n{nlu_context}"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    llm = ChatOpenAI(
        model=chosen_model,
        openai_api_key=api_key,
        openai_api_base=base_url,
        temperature=0.2,
        max_tokens=600,
        request_timeout=timeout,
        default_headers={
            "HTTP-Referer": "https://aeroassist-tn.local",
            "X-Title": "AeroAssist-TN V2 LangChain Agent",
        },
        model_kwargs={"extra_body": {"reasoning": {"effort": "minimal"}}},
    )

    agent = create_openai_tools_agent(llm, tools, prompt)
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        max_iterations=4,
        handle_parsing_errors=True,
        verbose=False,
    )

    chat_history = []
    for turn in history[-8:]:
        if turn.get("role") == "user" and turn.get("content"):
            chat_history.append(HumanMessage(content=turn["content"]))
        elif turn.get("role") == "assistant" and turn.get("content"):
            chat_history.append(AIMessage(content=turn["content"]))

    result = executor.invoke(
        {
            "input": user_message,
            "chat_history": chat_history,
            "nlu_context": json.dumps(
                {"nlu": nlu_summary, "entities": ent_summary}, ensure_ascii=False
            ),
        }
    )
    content = str(result.get("output") or "").strip()
    if not content:
        raise ValueError("LangChain agent returned an empty response")
    return {
        "response": content,
        "tools_used": used_tools,
        "documents": collected_docs,
        "flights": collected_flights,
    }


def normalize_answer(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    value = re.sub(r"[^\w\s\u0600-\u06ff]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,:]\d+)*", text))


def factual_metrics(response: str, context: dict) -> dict:
    """Check that numbers in the answer are supported by the context."""

    context_text = json.dumps(context, ensure_ascii=False)
    answer_numbers = numbers(response)
    context_numbers = numbers(context_text)
    unsupported = answer_numbers - context_numbers
    return {
        "unsupported_number_count": len(unsupported),
        "unsupported_numbers": sorted(unsupported),
        "grounded": len(unsupported) == 0,
    }


def evaluate_templates(rows: list[dict], limit: int | None = None) -> dict:
    if limit:
        rows = rows[:limit]
    predictions = []
    for row in rows:
        context = row["context"]
        answer = template_response(
            action=_action_from_row(row),
            intent=row["gold_intent"],
            api_result=context.get("api_result"),
            documents=context.get("documents", []),
            missing_slots=[],
        )
        predictions.append(
            {
                "id": row["id"],
                "question": row["question"],
                "response": answer,
                "reference": row["response"],
                **factual_metrics(answer, context),
            }
        )

    try:
        from sacrebleu.metrics import BLEU, CHRF
        from rouge_score import rouge_scorer

        bleu = BLEU()
        chrf = CHRF()
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        references = [[row["response"] for row in rows]]
        hypotheses = [row["response"] for row in predictions]
        corpus_bleu = bleu.corpus_score(hypotheses, references).score
        corpus_chrf = chrf.corpus_score(hypotheses, references).score
        rouge_l = [
            scorer.score(row["reference"], row["response"])["rougeL"].fmeasure
            for row in predictions
        ]
    except Exception as error:  # pragma: no cover - optional metric dependency
        corpus_bleu = corpus_chrf = None
        rouge_l = []
        print(f"Metric warning: {error}")

    exact = sum(
        normalize_answer(row["response"]) == normalize_answer(row["reference"])
        for row in predictions
    ) / max(1, len(predictions))
    grounded = sum(row["grounded"] for row in predictions) / max(1, len(predictions))
    return {
        "rows": len(predictions),
        "exact_match_normalized": exact,
        "grounded_rate": grounded,
        "bleu": corpus_bleu,
        "chrf": corpus_chrf,
        "rouge_l_mean": sum(rouge_l) / len(rouge_l) if rouge_l else None,
        "examples": predictions[:40],
        "note": "Template baseline; BLEU/ROUGE compare wording, not factuality.",
    }


def _action_from_row(row: dict) -> str:
    action = row.get("dialogue_action") or ""
    if action:
        return action
    intent = row.get("gold_intent", "")
    mapping = {
        "statut_vol": "get_flight_status",
        "porte_embarquement": "get_gate",
        "terminal_vol": "get_terminal",
        "heure_depart": "get_departure_time",
        "heure_arrivee": "get_arrival_time",
        "heure_embarquement": "get_boarding_time",
        "annulation_vol": "check_cancellation",
    }
    return mapping.get(intent, "search_unknown")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--processed", type=Path, default=PROCESSED_V2)
    parser.add_argument("--reports", type=Path, default=REPORTS_V2)
    args = parser.parse_args()

    rows = read_jsonl(args.processed / args.split / "nlg.jsonl")
    result = evaluate_templates(rows, args.limit)
    write_json(args.reports / "nlg_templates.json", result)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "examples"},
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Saved: {args.reports / 'nlg_templates.json'}")


if __name__ == "__main__":
    main()
