from __future__ import annotations

import math
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Settings
from .types import DecodedAudio


class AudioDecodeError(ValueError):
    pass


@dataclass(frozen=True)
class AudioDecoder:
    settings: Settings

    def decode(self, data: bytes, content_type: str) -> DecodedAudio:
        if not data:
            raise AudioDecodeError("audio is empty")
        if len(data) > self.settings.max_audio_bytes:
            raise AudioDecodeError("audio exceeds size limit")

        suffix = _suffix_for(content_type)
        with tempfile.TemporaryDirectory(prefix="xboard-voice-") as temp_dir:
            source = Path(temp_dir) / f"input{suffix}"
            output = Path(temp_dir) / "output.wav"
            source.write_bytes(data)
            command = [
                self.settings.ffmpeg_path,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(self.settings.sample_rate),
                "-c:a",
                "pcm_s16le",
                str(output),
            ]
            try:
                subprocess.run(
                    command,
                    check=True,
                    capture_output=True,
                    timeout=self.settings.ffmpeg_timeout_seconds,
                )
            except FileNotFoundError as exc:
                raise AudioDecodeError("ffmpeg is not installed") from exc
            except subprocess.TimeoutExpired as exc:
                raise AudioDecodeError("audio decoding timed out") from exc
            except subprocess.CalledProcessError as exc:
                raise AudioDecodeError("audio cannot be decoded") from exc

            waveform, sample_rate = _read_pcm16_wav(output)

        duration_seconds = waveform.size / sample_rate
        if duration_seconds <= 0:
            raise AudioDecodeError("audio contains no samples")
        if duration_seconds > self.settings.max_audio_duration_seconds:
            raise AudioDecodeError("audio duration exceeds limit")

        speech_duration_ms, snr_db = _estimate_speech(waveform, sample_rate)
        return DecodedAudio(
            waveform=waveform,
            sample_rate=sample_rate,
            audio_duration_ms=round(duration_seconds * 1000),
            speech_duration_ms=speech_duration_ms,
            snr_db=snr_db,
        )


def _suffix_for(content_type: str) -> str:
    normalized = content_type.split(";", 1)[0].strip().lower()
    return {
        "audio/webm": ".webm",
        "audio/wav": ".wav",
        "audio/x-wav": ".wav",
        "application/octet-stream": ".bin",
    }.get(normalized, ".bin")


def _read_pcm16_wav(path: Path) -> tuple[np.ndarray, int]:
    try:
        with wave.open(str(path), "rb") as reader:
            channels = reader.getnchannels()
            sample_width = reader.getsampwidth()
            sample_rate = reader.getframerate()
            frames = reader.readframes(reader.getnframes())
    except (wave.Error, OSError) as exc:
        raise AudioDecodeError("normalized audio is invalid") from exc

    if channels != 1 or sample_width != 2:
        raise AudioDecodeError("normalized audio has unexpected format")
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32)
    return samples / 32768.0, sample_rate


def _estimate_speech(waveform: np.ndarray, sample_rate: int) -> tuple[int, float]:
    """Return a Phase 0 energy-based speech-duration and SNR estimate."""
    frame_size = max(1, round(sample_rate * 0.03))
    frame_db: list[float] = []
    for start in range(0, waveform.size, frame_size):
        frame = waveform[start : start + frame_size]
        if frame.size == 0:
            continue
        rms = float(np.sqrt(np.mean(np.square(frame), dtype=np.float64)))
        frame_db.append(20 * math.log10(max(rms, 1e-6)))

    if not frame_db:
        return 0, 0.0

    levels = np.asarray(frame_db, dtype=np.float64)
    noise_floor = float(np.percentile(levels, 20))
    signal_level = float(np.percentile(levels, 90))
    # When the whole clip has a stable level (for example, one continuous
    # utterance), the 20th and 90th percentiles are almost identical. Keep the
    # threshold below the signal peak while retaining an absolute silence
    # floor for truly quiet clips.
    speech_threshold = max(-50.0, min(noise_floor + 8.0, signal_level - 3.0))
    speech_frames = int(np.count_nonzero(levels >= speech_threshold))
    speech_duration_ms = round(speech_frames * frame_size / sample_rate * 1000)
    snr_db = max(0.0, signal_level - noise_floor)
    return speech_duration_ms, round(snr_db, 2)
