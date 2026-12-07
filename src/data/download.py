
"""Download original datasets for AeroAssist AI."""

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT_DIR / "data" / "raw"

GOEMOTIONS_URL = (
    "https://raw.githubusercontent.com/"
    "google-research/google-research/"
    "master/goemotions/data/"
)

SOURCES = {
    "airline_sentiment.csv": (
        "https://huggingface.co/datasets/"
        "osanseviero/twitter-airline-sentiment/"
        "resolve/ce726d52d5186c4f63ceb57581750ca709c7baaf/"
        "Tweets.csv"
    ),

    "goemotions_test.tsv": (
        GOEMOTIONS_URL + "test.tsv"
    ),

    "goemotions_dev.tsv": (
        GOEMOTIONS_URL + "dev.tsv"
    ),

    "emotions.txt": (
        GOEMOTIONS_URL + "emotions.txt"
    )
}


def download_file(url, destination):

    if destination.exists():

        print(f"Already downloaded: {destination.name}")

        return

    print(f"Downloading: {destination.name}")

    temporary_file = destination.with_suffix(
        destination.suffix + ".part"
    )

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "AeroAssist-AI"}
    )

    try:

        with urllib.request.urlopen(
            request,
            timeout=60
        ) as response:

            with temporary_file.open("wb") as file:

                shutil.copyfileobj(response, file)

        temporary_file.replace(destination)

    finally:

        temporary_file.unlink(missing_ok=True)

    print(
        f"Saved: {destination.name} "
        f"({destination.stat().st_size:,} bytes)"
    )


def main():

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest = {}

    for filename, url in SOURCES.items():

        destination = RAW_DIR / filename

        download_file(url, destination)

        manifest[filename] = {
            "source": url,
            "size_bytes": destination.stat().st_size,
            "sha256": hashlib.sha256(
                destination.read_bytes()
            ).hexdigest()
        }

    with (RAW_DIR / "manifest.json").open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(manifest, file, indent=4)

    print("\nAll datasets are available.")


if __name__ == "__main__":
    main()
