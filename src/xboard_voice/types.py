from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict


def _to_camel(value: str) -> str:
    first, *rest = value.split("_")
    return first + "".join(part.capitalize() for part in rest)


@dataclass(frozen=True)
class DecodedAudio:
    waveform: np.ndarray
    sample_rate: int
    audio_duration_ms: int
    speech_duration_ms: int
    snr_db: float


@dataclass(frozen=True)
class AnalysisResult:
    embedding: list[float]
    transcript: str
    model_name: str
    model_version: str
    preprocessing_version: str = "audio-v1"


class AnalyzeResponse(BaseModel):
    model_config = ConfigDict(alias_generator=_to_camel, populate_by_name=True)

    embedding: list[float]
    embedding_dim: int
    transcript: str
    audio_duration_ms: int
    speech_duration_ms: int
    snr_db: float
    model_name: str
    model_version: str
    preprocessing_version: str
