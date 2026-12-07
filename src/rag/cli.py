
"""Command-line interface for the RAG engine."""

import argparse
import json

from dataclasses import asdict

from src.rag.settings import (
    RAW_DIR,
    CLEANED_DIR,
    APPROVED_DIR,
    INDEX_DIR
)


def show_status():

    raw = list(
        RAW_DIR.glob("*.html")
    )

    cleaned = list(
        CLEANED_DIR.glob("*.json")
    )

    approved = list(
        APPROVED_DIR.glob("*.json")
    )

    index_path = (
        INDEX_DIR / "airport_index.npz"
    )

    print("===== RAG STATUS =====")

    print(f"Raw documents: {len(raw)}")

    print(f"Cleaned documents: {len(cleaned)}")

    print(f"Approved documents: {len(approved)}")

    print(f"Index exists: {index_path.exists()}")

    if index_path.exists():

        print(
            f"Index size: "
            f"{index_path.stat().st_size:,} bytes"
        )


def display_results(
    engine,
    query,
    top_k,
    scopes=None
):

    results = engine.retrieve(
        query,
        top_k=top_k,
        scopes=scopes
    )

    output = {
        "query": query,
        "retrieved_chunks": len(results),
        "results": [
            asdict(result)
            for result in results
        ]
    }

    print(
        json.dumps(
            output,
            indent=4,
            ensure_ascii=False
        )
    )


def main():

    parser = argparse.ArgumentParser(
        description="AeroAssist RAG Engine"
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True
    )

    commands.add_parser("status")

    commands.add_parser("build")

    query_parser = commands.add_parser("query")

    query_parser.add_argument("text")

    query_parser.add_argument(
        "--top-k",
        type=int,
        default=None
    )

    query_parser.add_argument(
        "--scope",
        action="append"
    )

    interactive_parser = commands.add_parser(
        "interactive"
    )

    interactive_parser.add_argument(
        "--top-k",
        type=int,
        default=None
    )

    interactive_parser.add_argument(
        "--scope",
        action="append"
    )

    args = parser.parse_args()

    if args.command == "status":

        show_status()

        return

    # Import the engine only when needed.

    from src.rag.engine import RAGEngine

    engine = RAGEngine()

    if args.command == "build":

        engine.build_index()

        return

    if args.command == "query":

        display_results(
            engine,
            args.text,
            args.top_k,
            args.scope
        )

        return

    engine.load_index()

    print("\n===== AEROASSIST RAG =====")

    print("Type 'exit' to quit.\n")

    while True:

        try:

            query = input(
                "Passenger: "
            ).strip()

        except (KeyboardInterrupt, EOFError):

            print("\nExiting.")

            break

        if query.lower() in {
            "exit",
            "quit"
        }:

            break

        if not query:

            continue

        display_results(
            engine,
            query,
            args.top_k,
            args.scope
        )


if __name__ == "__main__":

    main()
