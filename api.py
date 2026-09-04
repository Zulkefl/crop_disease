import io
import json
import os
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

import gradio as gr

from app import demo as gradio_demo
from core import (
    ALL_CROPS,
    CROP_NAME_UR,
    CROP_SEASON,
    DiagnosisSchema,
    build_pdf_report,
    build_summary_text,
    create_tts_audio,
    diagnose_crop_image,
    log_diagnosis,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Every request that costs Gemini quota or CPU (diagnose, PDF, audio) requires
# this header. Unset in dev so local testing keeps working without a key --
# but that also means auth is OFF if you forget to set it in production.
API_KEY = os.environ.get("API_KEY")
if not API_KEY:
    print(
        "WARNING: API_KEY is not set. /api/diagnose, /api/report/pdf and "
        "/api/audio are UNAUTHENTICATED and callable by anyone with the URL. "
        "Set the API_KEY environment variable before sharing this API "
        "outside your own testing."
    )

# CORS matters only for browser-based clients (a web frontend calling this
# API from JS). A native Android/iOS app does not send an Origin header and
# is not subject to CORS at all -- so for a purely native mobile app, the
# API_KEY check above is the real access control, not this setting. Set
# ALLOWED_ORIGINS (comma-separated) if you later add a web frontend.
_allowed_origins_raw = os.environ.get("ALLOWED_ORIGINS", "*")
ALLOWED_ORIGINS = (
    ["*"] if _allowed_origins_raw == "*"
    else [o.strip() for o in _allowed_origins_raw.split(",") if o.strip()]
)

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB


async def require_api_key(x_api_key: Optional[str] = Header(None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------
# Reusing core.DiagnosisSchema here (instead of returning a bare dict) means
# FastAPI's auto-generated /docs shows the app developer the exact shape of
# every field instead of just "object" -- this is the actual contract you're
# handing them, not something you have to explain separately.

class CropInfo(BaseModel):
    name_en: str
    name_ur: str
    season: str  # "Kharif" or "Rabi"


class CropsResponse(BaseModel):
    crops: list[CropInfo]


class DiagnosisResult(DiagnosisSchema):
    detected_crop: str


class DiagnoseResponse(BaseModel):
    success: bool
    crop: CropInfo
    result: DiagnosisResult


class AudioRequest(BaseModel):
    result: dict
    crop_name: str
    lang: str  # "en" or "ur"


class HealthResponse(BaseModel):
    status: str
    service: str
    gemini_configured: bool


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Crop Health Diagnoser API",
    description="API for bilingual crop disease detection from crop images.",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serves the existing Gradio farmer-facing form at /ui, on this same process
# and port -- so the REST API (for the mobile app) and the web UI (for
# farmers using a browser) both stay reachable from one deployed container.
# app.py's own CUSTOM_CSS font-face rules use relative URLs
# ("gradio_api/file=fonts/..."), which resolve correctly under this /ui
# prefix without any change on that end.
app = gr.mount_gradio_app(app, gradio_demo, path="/ui")


def _crop_info(name: str) -> CropInfo:
    return CropInfo(
        name_en=name,
        name_ur=CROP_NAME_UR.get(name, name),
        season=CROP_SEASON.get(name, "Unknown"),
    )


def _read_and_validate_image_bytes(image_bytes: bytes) -> Image.Image:
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Image exceeds the maximum allowed size ({MAX_IMAGE_BYTES // (1024 * 1024)} MB).",
        )
    try:
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read the image: {str(e)}")


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health():
    configured = bool(os.environ.get("GEMINI_API_KEY"))
    return HealthResponse(
        status="ok" if configured else "degraded",
        service="crop-health-diagnoser",
        gemini_configured=configured,
    )


# ---------------------------------------------------------------------------
# Crop list (now includes season, matching the Gradio app's Kharif/Rabi tabs)
# ---------------------------------------------------------------------------
@app.get("/api/crops", response_model=CropsResponse)
def get_crops():
    return CropsResponse(crops=[_crop_info(crop) for crop in sorted(ALL_CROPS)])


# ---------------------------------------------------------------------------
# Main prediction endpoint
# ---------------------------------------------------------------------------
@app.post("/api/diagnose", response_model=DiagnoseResponse, dependencies=[Depends(require_api_key)])
async def diagnose(
    image: UploadFile = File(...),
    crop_name: str = Form(...),
):
    """
    Send:
      image     = crop photo
      crop_name = selected crop name (see /api/crops for valid values)

    Returns the diagnosis as JSON. To get the PDF report or audio narration
    for this same diagnosis, pass the returned `result` object to
    /api/report/pdf or /api/audio -- they are not included here so this
    endpoint stays fast and lightweight.
    """
    if crop_name not in ALL_CROPS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid crop_name. Choose one of: {sorted(ALL_CROPS)}",
        )

    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="The uploaded file must be an image.")

    image_bytes = await image.read()
    pil_image = _read_and_validate_image_bytes(image_bytes)

    # diagnose_crop_image is a synchronous, network-bound call (it blocks
    # for the full duration of the Gemini request). Running it directly in
    # this async route would freeze the event loop and serialize every
    # concurrent user behind whoever's request started first. run_in_threadpool
    # offloads it to a worker thread so other requests keep being served
    # while this one waits on Gemini.
    try:
        result = await run_in_threadpool(diagnose_crop_image, pil_image, crop_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {str(e)}")

    if "error" in result:
        # diagnose_crop_image() returns {"error": ..., "raw_output": ...}
        # when Gemini's response couldn't be parsed as valid JSON. Treat
        # this as a real failure (502: upstream/model problem) instead of
        # returning success=True with a payload that doesn't match
        # DiagnosisResult -- a client trusting `success` would otherwise
        # try to read fields that were never populated.
        raise HTTPException(status_code=502, detail=result.get("error", "Diagnosis failed."))

    log_diagnosis(crop_name, result)

    return DiagnoseResponse(
        success=True,
        crop=_crop_info(crop_name),
        result=DiagnosisResult(**result),
    )


# ---------------------------------------------------------------------------
# PDF report
# ---------------------------------------------------------------------------
@app.post("/api/report/pdf", dependencies=[Depends(require_api_key)])
async def report_pdf(
    result: str = Form(..., description="JSON-encoded `result` object exactly as returned by /api/diagnose."),
    crop_name: str = Form(...),
    image: Optional[UploadFile] = File(
        None, description="Optional: the original crop photo, embedded in the report if provided."
    ),
):
    """
    Regenerates the same PDF report the Gradio app offers as a download.
    Takes the diagnosis `result` back (rather than a report ID) so the API
    stays stateless -- nothing needs to be kept in server memory between
    /api/diagnose and this call.
    """
    if crop_name not in ALL_CROPS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid crop_name. Choose one of: {sorted(ALL_CROPS)}",
        )

    try:
        result_dict = json.loads(result)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="`result` must be a valid JSON-encoded object.")

    pil_image = None
    if image is not None:
        image_bytes = await image.read()
        pil_image = _read_and_validate_image_bytes(image_bytes)

    crop_name_ur = CROP_NAME_UR.get(crop_name, crop_name)

    # build_pdf_report does synchronous file/font work -- offload it the
    # same way as diagnose_crop_image, for the same reason.
    pdf_path = await run_in_threadpool(build_pdf_report, result_dict, pil_image, crop_name, crop_name_ur)

    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=os.path.basename(pdf_path),
    )


# ---------------------------------------------------------------------------
# Audio narration
# ---------------------------------------------------------------------------
@app.post("/api/audio", dependencies=[Depends(require_api_key)])
async def audio(payload: AudioRequest):
    """
    Returns a single-language MP3 narration of a diagnosis result, built
    from the same core.build_summary_text() the Gradio app uses -- so the
    spoken summary always matches what /api/diagnose returned. Call this
    twice (lang="en" and lang="ur") to get both, mirroring the two separate
    audio players in the Gradio app.
    """
    if payload.crop_name not in ALL_CROPS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid crop_name. Choose one of: {sorted(ALL_CROPS)}",
        )
    if payload.lang not in ("en", "ur"):
        raise HTTPException(status_code=400, detail="`lang` must be 'en' or 'ur'.")

    crop_name_ur = CROP_NAME_UR.get(payload.crop_name, payload.crop_name)
    en_text, ur_text = build_summary_text(payload.result, payload.crop_name, crop_name_ur)
    text = en_text if payload.lang == "en" else ur_text

    audio_path = await run_in_threadpool(create_tts_audio, text, payload.lang)
    if not audio_path or not os.path.isfile(audio_path):
        raise HTTPException(status_code=502, detail="Audio generation failed.")

    return FileResponse(
        audio_path,
        media_type="audio/mpeg",
        filename=os.path.basename(audio_path),
    )


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "message": "Crop Health Diagnoser API is running.",
        "app": "/ui",
        "docs": "/docs",
        "health": "/health",
        "crops": "/api/crops",
        "diagnose": "/api/diagnose",
        "report_pdf": "/api/report/pdf",
        "audio": "/api/audio",
    }


# ---------------------------------------------------------------------------
# Run locally
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)