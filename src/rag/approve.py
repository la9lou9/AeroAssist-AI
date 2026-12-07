
"""Human validation of extracted knowledge documents."""

import argparse
import json

from src.rag.settings import (
    CLEANED_DIR,
    APPROVED_DIR,
    ensure_directories,
    load_config
)

from src.rag.schemas import Document


def list_documents():

    approved = {
        path.stem
        for path in APPROVED_DIR.glob("*.json")
    }

    for path in sorted(CLEANED_DIR.glob("*.json")):

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        if path.stem in approved:

            target = APPROVED_DIR / path.name

            if target.read_bytes() == path.read_bytes():

                status = "APPROVED"

            else:

                status = "CHANGED - REVIEW REQUIRED"

        else:

            status = "PENDING"

        print(
            f"{path.stem} | "
            f"{status} | "
            f"{len(data['text'])} characters"
        )


def get_document(source_id):

    valid_ids = {
        source["id"]
        for source in load_config()["sources"]
    }

    if source_id not in valid_ids:

        raise ValueError("Unknown source ID.")

    path = CLEANED_DIR / f"{source_id}.json"

    if not path.exists():

        raise FileNotFoundError(path)

    document = Document(
        **json.loads(
            path.read_text(encoding="utf-8")
        )
    )

    return document, path


def show_document(source_id):

    document, _ = get_document(source_id)

    print(f"Title: {document.title}")

    print(f"Publisher: {document.publisher}")

    print(f"URL: {document.source_url}")

    print(f"Scope: {document.scope}")

    print(f"Retrieved at: {document.retrieved_at}")

    print("\n" + "=" * 60 + "\n")

    print(document.text)


def approve_document(source_id):

    document, path = get_document(source_id)

    if not document.text.strip():

        raise ValueError("Cannot approve empty document.")

    destination = APPROVED_DIR / path.name

    destination.write_bytes(
        path.read_bytes()
    )

    print(f"Approved: {document.id}")

    print("Rebuild the vector index after approval.")


def main():

    parser = argparse.ArgumentParser()

    actions = parser.add_mutually_exclusive_group(
        required=True
    )

    actions.add_argument(
        "--list",
        action="store_true"
    )

    actions.add_argument("--show")

    actions.add_argument("--approve")

    actions.add_argument("--revoke")

    args = parser.parse_args()

    ensure_directories()

    if args.list:

        list_documents()

    elif args.show:

        show_document(args.show)

    elif args.approve:

        approve_document(args.approve)

    elif args.revoke:

        valid_ids = {
            source["id"]
            for source in load_config()["sources"]
        }

        if args.revoke not in valid_ids:

            parser.error("Unknown source ID.")

        path = APPROVED_DIR / f"{args.revoke}.json"

        path.unlink(missing_ok=True)

        print(f"Approval revoked: {args.revoke}")

        print("Rebuild the vector index.")


if __name__ == "__main__":

    main()
