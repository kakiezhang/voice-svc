from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from xboard_voice.analyzer import FakeAnalyzer
from xboard_voice.app import create_app
from xboard_voice.config import Settings

from .test_audio import make_wav


def test_health_and_analyze_with_fake_models() -> None:
    app = create_app(settings=Settings(), analyzer=FakeAnalyzer())
    with TestClient(app) as client:
        live = client.get("/health/live")
        ready = client.get("/health/ready")
        response = client.post(
            "/v1/analyze",
            files={"audio": ("sample.wav", make_wav(), "audio/wav")},
        )

    assert live.status_code == 200
    assert live.json()["status"] == "live"
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "mode": "fake"}
    assert response.status_code == 200
    payload = response.json()
    assert payload["embeddingDim"] == 16
    assert len(payload["embedding"]) == 16
    assert payload["transcript"] == "验证码五八二七三零九六"
    assert payload["audioDurationMs"] == 1_000
    assert payload["speechDurationMs"] > 900
    assert payload["modelVersion"] == "phase0-fake-v1"


def test_analyze_rejects_large_upload() -> None:
    app = create_app(
        settings=Settings(max_audio_bytes=8),
        analyzer=FakeAnalyzer(),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/analyze",
            files={"audio": ("sample.webm", b"123456789", "audio/webm")},
        )

    assert response.status_code == 400
    assert response.json()["code"] == "invalidAudio"


def test_real_mode_stays_not_ready_when_local_models_are_missing(tmp_path: Path) -> None:
    settings = Settings(
        model_dir=tmp_path,
        speaker_model_dir=tmp_path / "speaker",
        asr_model_dir=tmp_path / "asr",
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        ready = client.get("/health/ready")
        analyze = client.post(
            "/v1/analyze",
            files={"audio": ("sample.wav", make_wav(), "audio/wav")},
        )

    assert ready.status_code == 503
    assert ready.json()["reason"] == "modelInitializationFailed"
    assert analyze.status_code == 503
    assert analyze.json()["code"] == "modelUnavailable"
