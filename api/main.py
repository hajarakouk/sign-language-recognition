"""Local FastAPI adapter for the existing ASL landmark and DTW pipeline."""

from __future__ import annotations

import logging
import math
import os
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api.translation import OutputLanguage, translate_label
from pipeline.build_landmarks import MODEL_PATH, VIDEO_EXTENSIONS, create_hand_landmarker, extract_video
from pipeline.normalize_landmarks import normalize_sequence, video_aspect_ratio
from pipeline.recognize_dtw import PROJECT_DIR, Template, load_templates, recognize


MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_VIDEO_FRAMES = 360
LOGGER = logging.getLogger(__name__)


class PredictionResponse(BaseModel):
    label: str
    text: str
    output_language: OutputLanguage
    distance: float | None


@lru_cache(maxsize=1)
def get_templates() -> list[Template]:
    return load_templates(PROJECT_DIR / "normalized")


def get_max_distance() -> float | None:
    raw = os.getenv("ASL_MAX_DISTANCE")
    if not raw:
        return None
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError("ASL_MAX_DISTANCE must be finite and nonnegative")
    return value


app = FastAPI(title="SignAI ASL")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if origin.strip()
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def ready_templates() -> tuple[list[Template], float | None]:
    try:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(MODEL_PATH)
        return get_templates(), get_max_distance()
    except (OSError, ValueError):
        LOGGER.exception("Recognition setup is unavailable")
        raise HTTPException(503, "ASL recognition is unavailable. Check the local model and templates.") from None


@app.get("/health")
def health() -> dict[str, str]:
    ready_templates()
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(
    video: Annotated[UploadFile, File()],
    output_language: Annotated[OutputLanguage, Form()] = "en",
) -> PredictionResponse:
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        raise HTTPException(415, "Use an MP4, WebM, MOV, AVI, or MKV video.")
    if video.size is not None and video.size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The video must be 12 MB or smaller.")
    contents = video.file.read(MAX_UPLOAD_BYTES + 1)
    if not contents:
        raise HTTPException(422, "The video is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The video must be 12 MB or smaller.")

    templates, max_distance = ready_templates()
    with TemporaryDirectory(prefix="signai-") as directory:
        path = Path(directory) / f"clip{suffix}"
        path.write_bytes(contents)
        try:
            aspect_ratio = video_aspect_ratio(path)
        except ValueError:
            raise HTTPException(422, "The server could not read this video.") from None
        with create_hand_landmarker() as detector:
            try:
                landmarks = extract_video(path, detector, max_frames=MAX_VIDEO_FRAMES)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error

    features = normalize_sequence(landmarks, aspect_ratio=aspect_ratio)
    result = recognize(features, templates, max_distance=max_distance)
    return PredictionResponse(
        label=result.label,
        text=translate_label(result.label, output_language),
        output_language=output_language,
        distance=result.distance if math.isfinite(result.distance) else None,
    )
