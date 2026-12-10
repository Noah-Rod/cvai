"""FastAPI prediction service.

Run locally:  uvicorn jass_cv.api.main:app --reload
Docs:         http://localhost:8000/docs
"""

from __future__ import annotations

import io
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from PIL import Image, ImageOps, UnidentifiedImageError

from jass_cv import __version__
from jass_cv.cards import CARDS
from jass_cv.config import get_settings
from jass_cv.detector import CardNotFoundError, Detector, load_detector
from jass_cv.hand import HandDiff, diff_hands
from jass_cv.schemas import CardPrediction, HandDiffRequest, HealthResponse, PredictionResponse

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.detector = load_detector(settings)
    logging.getLogger(__name__).info("Loaded detector: %s", app.state.detector.name)
    yield


app = FastAPI(title="Jass Card Detection API", version=__version__, lifespan=lifespan)

async def _read_image(file: UploadFile, max_mb: int) -> Image.Image:
    data = await file.read()
    if len(data) > max_mb * 1024 * 1024:
        raise HTTPException(413, f"File larger than {max_mb} MB")
    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image)  # phone photos carry rotation in EXIF
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, "Could not decode image") from e


async def _predict(
    request: Request, file: UploadFile
) -> tuple[Image.Image, tuple[str, float], float]:
    settings = request.app.state.settings
    detector: Detector = request.app.state.detector
    image = await _read_image(file, settings.max_upload_mb)
    start = time.perf_counter()
    try:
        prediction = await run_in_threadpool(detector.predict, image)
    except CardNotFoundError as e:
        raise HTTPException(422, str(e)) from e
    elapsed_ms = (time.perf_counter() - start) * 1000
    return image, prediction, elapsed_ms


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    detector = request.app.state.detector
    return HealthResponse(
        status="ok",
        model=detector.name,
        backend=type(detector).__name__,
        version=__version__,
    )


@app.get("/classes")
def classes() -> list[dict]:
    return [
        {
            "class_id": c.class_id,
            "label": c.label,
            "display_name": c.display_name,
            "suit": c.suit,
            "rank": c.rank,
        }
        for c in CARDS
    ]


@app.post("/predict", response_model=PredictionResponse, response_model_exclude_none=True)
async def predict(
    request: Request,
    file: Annotated[UploadFile, File(description="Image (jpg/png/...)")],
) -> PredictionResponse:
    image, (label, confidence), ms = await _predict(request, file)
    card = next(c for c in CARDS if c.label == label)
    score_type = getattr(request.app.state.detector, "score_type", "confidence")
    score = round(confidence, 4)
    card_prediction = CardPrediction(
        card=card.label,
        display_name=card.display_name,
        **{score_type: score},
    )
    return PredictionResponse(
        model=request.app.state.detector.name,
        image_width=image.width,
        image_height=image.height,
        inference_ms=round(ms, 1),
        prediction=card_prediction,
    )


@app.post(
    "/predict/annotated", response_class=Response, responses={200: {"content": {"image/jpeg": {}}}}
)
async def predict_annotated(
    request: Request,
    file: Annotated[UploadFile, File()],
) -> Response:
    image, (label, confidence), _ = await _predict(request, file)
    card = next(c for c in CARDS if c.label == label)
    from PIL import ImageDraw

    score_type = getattr(request.app.state.detector, "score_type", "confidence")
    score_label = "Similarity" if score_type == "similarity" else "Confidence"
    ImageDraw.Draw(image).text(
        (12, 12), f"{card.display_name} {score_label.lower()} {confidence:.1%}", fill="red"
    )
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return Response(buf.getvalue(), media_type="image/jpeg")


@app.post("/hand/diff")
def hand_diff(body: HandDiffRequest) -> HandDiff:
    """Compare two hands, e.g. photos before and after playing a card."""
    return diff_hands(body.before, body.after)
