
"""Microphone recording with a bounded recording session."""

import io
import wave
import threading

import numpy as np
import sounddevice as sd


class AudioRecorder:

    def __init__(
        self,
        sample_rate=None,
        device=None
    ):

        self.device = device

        if sample_rate is None:

            info = sd.query_devices(
                device,
                "input"
            )

            sample_rate = int(
                info["default_samplerate"]
            )

        self.sample_rate = sample_rate

    def record(self, duration=5):

        if not 0 < duration <= 30:

            raise ValueError(
                "Duration must be between 0 and 30 seconds."
            )

        target_frames = int(
            duration * self.sample_rate
        )

        chunks = []

        recorded_frames = 0

        finished = threading.Event()

        def callback(
            indata,
            frames,
            time_info,
            status
        ):

            nonlocal recorded_frames

            remaining = (
                target_frames - recorded_frames
            )

            take = min(frames, remaining)

            if take > 0:

                chunks.append(
                    indata[:take].copy()
                )

                recorded_frames += take

            if recorded_frames >= target_frames:

                finished.set()

                raise sd.CallbackStop

        print(
            f"Recording for {duration} seconds...",
            flush=True
        )

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=callback
        ):

            completed = finished.wait(
                timeout=duration + 5
            )

        if not completed:

            raise TimeoutError(
                "Microphone recording timed out."
            )

        if not chunks:

            raise RuntimeError(
                "No audio was recorded."
            )

        audio = np.concatenate(
            chunks,
            axis=0
        ).reshape(-1)

        peak = float(
            np.max(np.abs(audio))
        )

        rms = float(
            np.sqrt(np.mean(audio ** 2))
        )

        print("Recording completed.")

        print(f"Peak: {peak:.4f}")

        print(f"RMS: {rms:.4f}")

        if peak < 0.001:

            raise RuntimeError(
                "Recording is nearly silent. "
                "Check your microphone."
            )

        pcm = (
            np.clip(audio, -1.0, 1.0)
            * 32767
        ).astype("<i2")

        buffer = io.BytesIO()

        with wave.open(buffer, "wb") as wav:

            wav.setnchannels(1)

            wav.setsampwidth(2)

            wav.setframerate(self.sample_rate)

            wav.writeframes(
                pcm.tobytes()
            )

        buffer.seek(0)

        return buffer
