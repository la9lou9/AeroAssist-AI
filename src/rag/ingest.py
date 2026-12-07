
"""Download and extract official knowledge documents."""

import argparse
import json
import ssl
import urllib.request

from datetime import datetime, timezone
from dataclasses import asdict

from src.rag.settings import (
    RAW_DIR,
    CLEANED_DIR,
    load_config,
    ensure_directories
)

from src.rag.schemas import Document


def create_ssl_context():

    try:

        import truststore

        return truststore.SSLContext(
            ssl.PROTOCOL_TLS_CLIENT
        )

    except ImportError:

        return ssl.create_default_context()


def download_document(source, config, force=False):

    path = RAW_DIR / f"{source['id']}.html"

    if path.exists() and not force:

        print(f"Using cached HTML: {path.name}")

        return path

    request = urllib.request.Request(
        source["url"],
        headers={
            "User-Agent": "AeroAssist-AI/1.0",
            "Accept": "text/html"
        }
    )

    timeout = config["ingestion"]["timeout_seconds"]

    max_bytes = config["ingestion"]["max_download_bytes"]

    print(
        f"Downloading: {source['url']}",
        flush=True
    )

    with urllib.request.urlopen(
        request,
        timeout=timeout,
        context=create_ssl_context()
    ) as response:

        content_type = response.headers.get_content_type()

        if content_type not in {
            "text/html",
            "application/xhtml+xml"
        }:

            raise ValueError(
                f"Unsupported content type: {content_type}"
            )

        content = response.read(max_bytes + 1)

        if len(content) > max_bytes:

            raise ValueError(
                "Document exceeds download size limit."
            )

    temporary = path.with_suffix(".part")

    temporary.write_bytes(content)

    temporary.replace(path)

    print(f"Downloaded: {path.name}")

    return path


def extract_text(path, url):

    import trafilatura

    text = trafilatura.extract(
        path.read_bytes(),
        url=url,
        include_comments=False,
        include_tables=True,
        output_format="txt"
    )

    if not text or len(text.strip()) < 100:

        raise ValueError(
            "No sufficient document content extracted."
        )

    return text.strip()


def process_source(source, config, local=False, force=False):

    source_id = source["id"]

    if local:

        path = RAW_DIR / f"{source_id}.html"

        if not path.exists():

            raise FileNotFoundError(
                f"Missing local HTML: {path}"
            )

    else:

        path = download_document(
            source,
            config,
            force=force
        )

    print("Extracting document content...", flush=True)

    text = extract_text(
        path,
        source["url"]
    )

    retrieved_at = datetime.fromtimestamp(
        path.stat().st_mtime,
        tz=timezone.utc
    ).isoformat()

    document = Document(
        id=source_id,
        title=source["title"],
        text=text,
        source_url=source["url"],
        publisher=source["publisher"],
        scope=source["scope"],
        retrieved_at=retrieved_at
    )

    destination = CLEANED_DIR / f"{source_id}.json"

    destination.write_text(
        json.dumps(
            asdict(document),
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(f"Extracted characters: {len(text)}")

    print(f"Saved: {destination.name}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--source")

    parser.add_argument(
        "--local",
        action="store_true"
    )

    parser.add_argument(
        "--force",
        action="store_true"
    )

    parser.add_argument(
        "--list",
        action="store_true"
    )

    args = parser.parse_args()

    config = load_config()

    sources = config["sources"]

    if args.list:

        for source in sources:

            print(
                f"{source['id']}: {source['title']}"
            )

        return

    ensure_directories()

    if args.source:

        sources = [
            source
            for source in sources
            if source["id"] == args.source
        ]

        if not sources:

            parser.error("Unknown source ID.")

    successes = 0

    failures = []

    for source in sources:

        print(
            f"\nProcessing: {source['id']}",
            flush=True
        )

        try:

            process_source(
                source,
                config,
                local=args.local,
                force=args.force
            )

            successes += 1

        except Exception as error:

            failures.append(source["id"])

            print(
                f"FAILED: {error}",
                flush=True
            )

    print("\n===== INGESTION SUMMARY =====")

    print(f"Successful: {successes}")

    print(f"Failed: {len(failures)}")

    for source_id in failures:

        print(f" - {source_id}")


if __name__ == "__main__":

    main()
