
"""RAG pipeline using our custom Derja Transformer."""

import argparse
from src.rag.query_expansion import retrieve_for_question
import json
import time

from src.transformer.inference import (
    TransformerGenerator,
    DEFAULT_MODEL_DIR
)

from src.transformer.evaluate import extract_fact_values


class TransformerRAG:

    def __init__(self, rag=None, generator=None):

        if rag is None:

            from src.rag.engine import RAGEngine

            rag = RAGEngine()

        self.rag = rag

        self.generator = (
            generator
            if generator is not None
            else TransformerGenerator()
        )

    def build_context(self, question, results):

        selected = []
        passages = []

        for result in results:

            candidate = "\n\n".join(
                passages + [result.text]
            )

            if self.generator.fits(
                question,
                candidate
            ):

                passages.append(result.text)
                selected.append(result)

        return "\n\n".join(passages), selected

    def answer(self, question, top_k=3, scopes=None):

        question = question.strip()

        if not question:

            raise ValueError(
                "Question cannot be empty."
            )

        if top_k < 1:

            raise ValueError(
                "top_k must be positive."
            )

        start = time.perf_counter()

        # 1. Retrieval

        results = retrieve_for_question(self.rag,
            question,
            top_k=top_k,
            scopes=scopes
        )

        # 2. Augmentation

        context, selected = self.build_context(
            question,
            results
        )

        if not selected:

            return {
                "question": question,
                "answer": (
                    "سامحني، ما عنديش معلومات "
                    "كافية باش نجاوبك."
                ),
                "status": "no_usable_context",
                "experimental": True,
                "sources": []
            }

        # 3. Generation

        generated = self.generator.generate(
            question,
            context
        )

        prediction = generated["text"]

        # 4. Basic factual consistency check.
        # This is a heuristic, not full fact verification.

        available_values = extract_fact_values(
            question + "\n" + context
        )

        generated_values = extract_fact_values(
            prediction
        )

        unsupported_values = sorted(
            generated_values - available_values
        )

        if unsupported_values or not prediction.strip():

            status = "rejected"

            answer = (
                "سامحني، ما نجمتش نثبّت "
                "المعلومات باش نجاوبك."
            )

        else:

            status = "experimental_unverified"

            answer = prediction

        sources = [
            {
                "chunk_id": result.chunk_id,
                "title": result.title,
                "publisher": result.publisher,
                "url": result.source_url,
                "scope": result.scope,
                "score": result.score
            }
            for result in selected
        ]

        return {
            "question": question,
            "answer": answer,
            "raw_prediction": prediction,
            "status": status,
            "experimental": True,
            "context": context,
            "retrieved_chunks": len(results),
            "selected_chunks": len(selected),
            "unsupported_values": unsupported_values,
            "sources": sources,
            "generation": generated,
            "total_latency_ms": round(
                (time.perf_counter() - start) * 1000,
                2
            )
        }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "question",
        nargs="?",
        default=None
    )

    parser.add_argument(
        "--model-dir",
        default=str(DEFAULT_MODEL_DIR)
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3
    )

    parser.add_argument(
        "--scope",
        action="append",
        default=None
    )

    parser.add_argument(
        "--interactive",
        action="store_true"
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be positive.")

    if not args.interactive and not args.question:
        parser.error("Provide a question or --interactive.")

    generator = TransformerGenerator(
        model_dir=args.model_dir
    )

    pipeline = TransformerRAG(
        generator=generator
    )

    def process(question):

        result = pipeline.answer(
            question,
            top_k=args.top_k,
            scopes=args.scope
        )

        print(json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ))

    if args.interactive:

        print("Experimental AeroAssist RAG")
        print("Type 'exit' to quit.")

        while True:

            try:

                question = input(
                    "\nPassenger: "
                ).strip()

            except (KeyboardInterrupt, EOFError):

                break

            if question.lower() in {"exit", "quit"}:

                break

            if question:

                process(question)

    else:

        process(args.question)


if __name__ == "__main__":

    main()
