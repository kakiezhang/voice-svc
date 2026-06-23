from __future__ import annotations

import io
import math
import wave

import pytest

from xboard_voice.audio import AudioDecodeError, AudioDecoder
from xboard_voice.config import Settings


def make_wav(duration_seconds: float = 1.0, frequency: float = 440.0) -> bytes:
    sample_rate = 16_000
    sample_count = round(duration_seconds * sample_rate)
    frames = bytearray()
    for index in range(sample_count):
        value = round(math.sin(2 * math.pi * frequency * index / sample_rate) * 12_000)
        frames.extend(int(value).to_bytes(2, byteorder="little", signed=True))

    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(frames)
    return output.getvalue()


def make_silent_wav(duration_seconds: float = 1.0) -> bytes:
    sample_rate = 16_000
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(bytes(round(duration_seconds * sample_rate) * 2))
    return output.getvalue()


def test_decode_normalizes_audio_and_reports_metrics() -> None:
    decoder = AudioDecoder(Settings())
    decoded = decoder.decode(make_wav(), "audio/wav")

    assert decoded.sample_rate == 16_000
    assert decoded.waveform.shape == (16_000,)
    assert decoded.audio_duration_ms == 1_000
    assert decoded.speech_duration_ms > 900
    assert decoded.snr_db >= 0


def test_decode_rejects_invalid_audio() -> None:
    decoder = AudioDecoder(Settings())
    with pytest.raises(AudioDecodeError, match="cannot be decoded"):
        decoder.decode(b"not audio", "audio/webm")


def test_decode_reports_no_speech_for_silence() -> None:
    decoder = AudioDecoder(Settings())
    decoded = decoder.decode(make_silent_wav(), "audio/wav")

    assert decoded.audio_duration_ms == 1_000
    assert decoded.speech_duration_ms == 0


def test_decode_rejects_oversized_audio_before_ffmpeg() -> None:
    decoder = AudioDecoder(Settings(max_audio_bytes=8))
    with pytest.raises(AudioDecodeError, match="size limit"):
        decoder.decode(b"123456789", "application/octet-stream")
