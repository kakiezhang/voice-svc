from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import Settings
from .types import AnalysisResult, DecodedAudio


class Analyzer(Protocol):
    mode: str

    def analyze(self, audio: DecodedAudio) -> AnalysisResult:
        ...


class FakeAnalyzer:
    """Deterministic analyzer for HTTP integration tests and UI development."""

    mode = "fake"

    def __init__(self, transcript: str = "验证码五八二七三零九六") -> None:
        self.transcript = transcript

    def analyze(self, audio: DecodedAudio) -> AnalysisResult:
        digest = hashlib.sha256(audio.waveform.tobytes()).digest()
        vector = np.frombuffer(digest, dtype=np.uint8).astype(np.float32)[:16]
        vector -= float(np.mean(vector))
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            vector[0] = 1.0
            norm = 1.0
        vector /= norm
        return AnalysisResult(
            embedding=[round(float(value), 7) for value in vector],
            transcript=self.transcript,
            model_name="fake-analyzer",
            model_version="phase0-fake-v1",
        )


class RealAnalyzer:
    mode = "real"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        speaker_source = settings.speaker_model_dir.resolve()
        asr_source = settings.asr_model_dir.resolve()
        _require_model_files(speaker_source, ("hyperparams.yaml",))
        _require_model_files(asr_source, ("config.json", "model.bin"))

        # Both model sources are local directories. Offline mode plus
        # local_files_only ensures startup never downloads model data.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self._torch, classifier_type = _load_speechbrain()
        whisper_model_type = _load_faster_whisper()

        runtime_dir = settings.model_dir / ".runtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)

        self.speaker = classifier_type.from_hparams(
            source=str(speaker_source),
            savedir=str(runtime_dir / "speaker"),
            run_opts={"device": settings.device},
            overrides={"pretrained_path": str(speaker_source)},
        )
        self.asr = whisper_model_type(
            str(asr_source),
            device=settings.device,
            compute_type=settings.asr_compute_type,
            local_files_only=True,
        )

    def analyze(self, audio: DecodedAudio) -> AnalysisResult:
        waveform = self._torch.from_numpy(audio.waveform).float().unsqueeze(0)
        with self._torch.inference_mode():
            encoded = self.speaker.encode_batch(waveform)
        embedding = encoded.detach().cpu().numpy().reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(embedding))
        if norm == 0:
            raise RuntimeError("speaker model returned an empty embedding")
        embedding /= norm

        segments, _ = self.asr.transcribe(
            audio.waveform,
            language="zh",
            beam_size=1,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        transcript = "".join(segment.text for segment in segments).strip()
        return AnalysisResult(
            embedding=[float(value) for value in embedding],
            transcript=transcript,
            model_name="speechbrain-ecapa+faster-whisper",
            model_version="phase0-local-unpinned",
        )


def build_analyzer(settings: Settings) -> Analyzer:
    if settings.fake_mode:
        return FakeAnalyzer()
    return RealAnalyzer(settings)


def _load_speechbrain():
    try:
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError as exc:
        raise RuntimeError(
            "model dependencies are missing; install with `pip install -e '.[models]'`"
        ) from exc
    return torch, EncoderClassifier


def _load_faster_whisper():
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "model dependencies are missing; install with `pip install -e '.[models]'`"
        ) from exc
    return WhisperModel


def _require_model_files(directory: Path, names: tuple[str, ...]) -> None:
    missing = [name for name in names if not (directory / name).is_file()]
    if missing:
        formatted = ", ".join(missing)
        raise RuntimeError(
            f"local model is incomplete at {directory}; missing: {formatted}. "
            "Download models manually before starting real mode."
        )
