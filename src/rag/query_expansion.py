import re
from dataclasses import replace


def is_cabin_baggage(question):

    q = question.casefold()

    cabin_terms = (
        "كابينة", "كابين", "باقاج اليد",
        "bagage cabine", "cabine", "cabin",
        "hand luggage", "hand baggage", "carry-on",
        "bagage a main", "bagage à main"
    )

    excluded_terms = (
        "pet", "animal", "chien", "chat domestique",
        "قطوس", "كلب", "حيوان"
    )

    return (
        any(term in q for term in cabin_terms)
        and not any(term in q for term in excluded_terms)
    )


def retrieve_for_question(rag, question, top_k=3, scopes=None):

    if not is_cabin_baggage(question):

        return rag.retrieve(
            question,
            top_k=top_k,
            scopes=scopes
        )

    expanded_query = "Hand luggage allowance carry-on baggage"

    results = rag.retrieve(
        expanded_query,
        top_k=max(top_k, 5),
        scopes=scopes
    )

    for result in results:

        match = re.search(
            r"(?im)^\s*HAND BAGGAGE\s*$",
            result.text
        )

        if match is None:
            continue

        section = result.text[match.start():]

        section = re.split(
            r"(?im)^\s*BAGGAGE EXCEPTIONS.*$",
            section,
            maxsplit=1
        )[0].strip()

        return [
            replace(result, text=section)
        ]

    return []
