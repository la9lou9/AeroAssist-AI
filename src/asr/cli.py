
"""Command-line interface for speech recognition."""

import argparse
import json
import time
from pathlib import Path


def main():

    parser = argparse.ArgumentParser(
        description="AeroAssist Speech-to-Text"
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=8
    )

    parser.add_argument(
        "--model",
        choices=["tiny", "base", "small", "medium"],
        default="base"
    )

    parser.add_argument(
        "--language",
        default=None
    )

    parser.add_argument(
        "--device",
        type=int,
        default=None
    )

    parser.add_argument(
        "--file",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--list-devices",
        action="store_true"
    )

    args = parser.parse_args()

    if args.list_devices:

        import sounddevice as sd

        print(sd.query_devices())
        return

    from src.asr.whisper_adapter import WhisperAdapter

    recognizer = WhisperAdapter(
        model_size=args.model
    )

    if args.file is not None:

        if not args.file.is_file():
            parser.error("Audio file not found.")

        audio = str(args.file)

    else:

        from src.asr.recorder import AudioRecorder

        recorder = AudioRecorder(
            device=args.device
        )

        input("\nPress ENTER to start recording...")

        audio = recorder.record(
            duration=args.duration
        )

    print("\nTranscribing audio...")

    start = time.perf_counter()

    result = recognizer.transcribe(
        audio,
        language=args.language
    )

    result["latency_seconds"] = round(
        time.perf_counter() - start,
        3
    )

    print("\n========== ASR RESULT ==========\n")

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )

    if not result["text"]:
        print("\nNo speech detected.")


if __name__ == "__main__":
    main()
