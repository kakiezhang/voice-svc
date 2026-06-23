from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8000
    ffmpeg_path: str = "ffmpeg"
    ffmpeg_timeout_seconds: float = 15.0
    max_audio_bytes: int = 4 * 1024 * 1024
    max_audio_duration_seconds: float = 15.0
    sample_rate: int = 16_000
    fake_mode: bool = False
    model_dir: Path = Path("models")
    speaker_model_dir: Path = Path("models/speaker")
    asr_model_dir: Path = Path("models/asr")
    device: str = "cpu"
    asr_compute_type: str = "int8"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            host=os.getenv("XBOARD_VOICE_HOST", "127.0.0.1"),
            port=int(os.getenv("XBOARD_VOICE_PORT", "8000")),
            ffmpeg_path=os.getenv("XBOARD_VOICE_FFMPEG", "ffmpeg"),
            fake_mode=_env_bool("XBOARD_VOICE_FAKE_MODE", False),
            model_dir=Path(os.getenv("XBOARD_VOICE_MODEL_DIR", "models")),
            speaker_model_dir=Path(
                os.getenv("XBOARD_VOICE_SPEAKER_MODEL_DIR", "models/speaker")
            ),
            asr_model_dir=Path(
                os.getenv("XBOARD_VOICE_ASR_MODEL_DIR", "models/asr")
            ),
            device=os.getenv("XBOARD_VOICE_DEVICE", "cpu"),
            asr_compute_type=os.getenv("XBOARD_VOICE_ASR_COMPUTE_TYPE", "int8"),
        )
