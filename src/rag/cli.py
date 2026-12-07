
"""Interactive RAG retrieval test."""

import argparse
import json

from dataclasses import asdict

from src.rag.engine import RAGEngine


def display_results(engine, question, top_k):

    results = engine.retrieve(
        question,
        top_k=top_k
    )

    print(
        json.dumps(
            {
                "query": question,
                "results": [
                    asdict(result)
                    for result in results
                ]
            },
            indent=4,
            ensure_ascii=False
        )
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        type=str
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3
    )

    args = parser.parse_args()

    engine = RAGEngine()

    engine.build_index()

    if args.query:

        display_results(
            engine,
            args.query,
            args.top_k
        )

        return

    print("\nAeroAssist RAG Engine")

    print("Type 'exit' to quit.\n")

    while True:

        question = input("Passenger: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        display_results(
            engine,
            question,
            args.top_k
        )


if __name__ == "__main__":

    main()
