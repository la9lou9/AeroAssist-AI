
"""Microphone audio capture module."""

import io
import wave

import sounddevice as sd


class AudioRecorder:

    def __init__(self, device=None):

        self.device = device
        self.channels = 1

        device_info = sd.query_devices(
            device,
            kind="input"
        )

        self.sample_rate = int(
            device_info["default_samplerate"]
        )

    def record(self, duration=8):

        if duration <= 0:
            raise ValueError(
                "Duration must be positive."
            )

        print(f"\nRecording for {duration} seconds...")
        print("Speak now.")

        audio = sd.rec(
            frames=int(duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            device=self.device
        )

        sd.wait()

        print("Recording completed.")

        # Create a WAV file in memory
        buffer = io.BytesIO()

        with wave.open(buffer, "wb") as wav_file:

            wav_file.setnchannels(self.channels)

            wav_file.setsampwidth(2)

            wav_file.setframerate(self.sample_rate)

            wav_file.writeframes(audio.tobytes())

        buffer.seek(0)

        return buffer
