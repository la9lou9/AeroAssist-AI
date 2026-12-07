
"""Command-line interface for the NLU engine."""

import argparse
import json

from src.nlu.registry import build_registry, TASKS
from src.nlu.engine import NLUEngine


def main():

    parser = argparse.ArgumentParser(
        description="AeroAssist AI - NLU Engine"
    )

    parser.add_argument(
        "--text",
        type=str,
        default=None
    )

    parser.add_argument(
        "--task",
        choices=[*TASKS, "all"],
        default="all"
    )

    args = parser.parse_args()

    registry = build_registry()

    engine = NLUEngine(registry)

    selected_tasks = (
        None
        if args.task == "all"
        else [args.task]
    )

    def analyze(text):

        result = engine.analyze(
            text,
            tasks=selected_tasks
        )

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )

    if args.text is not None:

        analyze(args.text)
        return

    print("=" * 50)
    print("AEROASSIST AI - NLU ENGINE")
    print("=" * 50)

    print("Type 'exit' to quit.")

    while True:

        try:

            text = input("\nPassenger: ")

        except (KeyboardInterrupt, EOFError):

            print("\nGoodbye.")
            break

        if text.strip().lower() == "exit":
            break

        if not text.strip():
            continue

        analyze(text)


if __name__ == "__main__":

    main()
