
"""Command-line interface for Tunisian Derja ASR."""

import argparse
import json

from pathlib import Path

from src.asr.whisper_adapter import (
    WhisperAdapter,
    DERJA_MODEL
)


def main():

    parser = argparse.ArgumentParser(
        description="AeroAssist Tunisian Derja ASR"
    )

    parser.add_argument(
        "--model",
        choices=["derja", "base"],
        default="derja"
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=5
    )

    parser.add_argument(
        "--file",
        type=str
    )

    parser.add_argument(
        "--language",
        choices=["ar", "fr", "en", "auto"],
        default=None
    )

    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Microphone device index"
    )

    parser.add_argument(
        "--list-devices",
        action="store_true"
    )

    parser.add_argument(
        "--offline",
        action="store_true"
    )

    parser.add_argument(
        "--download-only",
        action="store_true"
    )

    args = parser.parse_args()

    if args.list_devices:

        import sounddevice as sd

        print(sd.query_devices())

        return

    model_id = (
        DERJA_MODEL
        if args.model == "derja"
        else "base"
    )

    language = args.language

    if args.model == "derja":

        if language not in {None, "ar"}:

            parser.error(
                "Use --language ar for the Derja model."
            )

        language = "ar"

    elif language == "auto":

        language = None

    adapter = WhisperAdapter(
        model_size=model_id,
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
        local_files_only=args.offline
    )

    if args.file:

        path = Path(args.file)

        if not path.is_file():

            parser.error(
                f"Audio file not found: {path}"
            )

    adapter.load()

    if args.download_only:

        return

    if args.file:

        audio = str(path)

    else:

        from src.asr.recorder import AudioRecorder

        recorder = AudioRecorder(
            device=args.device
        )

        audio = recorder.record(
            duration=args.duration
        )

    result = adapter.transcribe(
        audio,
        language=language
    )

    print("\n===== ASR RESULT =====")

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )

    if not result["text"]:

        print(
            "No speech detected. Please try again."
        )


if __name__ == "__main__":

    main()
