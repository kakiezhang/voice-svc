from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from . import __version__
from .analyzer import Analyzer, build_analyzer
from .audio import AudioDecodeError, AudioDecoder
from .config import Settings
from .types import AnalyzeResponse

logger = logging.getLogger("xboard_voice")


def create_app(
    settings: Settings | None = None,
    analyzer: Analyzer | None = None,
) -> FastAPI:
    config = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = config
        app.state.decoder = AudioDecoder(config)
        app.state.analyzer = analyzer
        app.state.startup_error = None
        if app.state.analyzer is None:
            try:
                app.state.analyzer = await asyncio.to_thread(build_analyzer, config)
            except Exception as exc:  # readiness reports failure; liveness remains healthy
                logger.error("voice models failed to initialize: %s", exc)
                app.state.startup_error = exc
        yield

    app = FastAPI(
        title="X-Board Voice Service",
        version=__version__,
        lifespan=lifespan,
    )

    @app.exception_handler(AudioDecodeError)
    async def handle_audio_error(_: Request, exc: AudioDecodeError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": str(exc), "code": "invalidAudio"},
        )

    @app.get("/health/live")
    async def live() -> dict[str, str]:
        return {"status": "live", "version": __version__}

    @app.get("/health/ready")
    async def ready(request: Request) -> JSONResponse:
        service = request.app.state.analyzer
        if service is None:
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "reason": "modelInitializationFailed"},
            )
        return JSONResponse(
            status_code=200,
            content={"status": "ready", "mode": service.mode},
        )

    @app.post("/v1/analyze", response_model=AnalyzeResponse)
    async def analyze(request: Request, audio: UploadFile = File(...)) -> AnalyzeResponse | JSONResponse:
        service: Analyzer | None = request.app.state.analyzer
        if service is None:
            return JSONResponse(
                status_code=503,
                content={"error": "voice models are not ready", "code": "modelUnavailable"},
            )

        data = await _read_limited(audio, config.max_audio_bytes)
        decoded = await run_in_threadpool(
            request.app.state.decoder.decode,
            data,
            audio.content_type or "application/octet-stream",
        )
        result = await run_in_threadpool(service.analyze, decoded)
        return AnalyzeResponse(
            embedding=result.embedding,
            embedding_dim=len(result.embedding),
            transcript=result.transcript,
            audio_duration_ms=decoded.audio_duration_ms,
            speech_duration_ms=decoded.speech_duration_ms,
            snr_db=decoded.snr_db,
            model_name=result.model_name,
            model_version=result.model_version,
            preprocessing_version=result.preprocessing_version,
        )

    return app


async def _read_limited(upload: UploadFile, limit: int) -> bytes:
    chunks: list[bytes] = []
    size = 0
    while chunk := await upload.read(64 * 1024):
        size += len(chunk)
        if size > limit:
            raise AudioDecodeError("audio exceeds size limit")
        chunks.append(chunk)
    return b"".join(chunks)


app = create_app()
