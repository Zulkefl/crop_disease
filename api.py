"""
api.py -- REST API for the mobile / web app.

Everything now goes through ONE endpoint: POST /api
The caller tells it what to do via an `action` field (form field), and
every response, success or failure, comes back in the same envelope:

  Success: { "success": true,  "data": ...,  "meta": ... (optional) }
  Failure: { "success": false, "message": "...", "errors": ... (optional) }

HTTP status codes are still meaningful (200 for success, 400/401/500/502
for errors) -- the envelope is layered on top, it does not replace them.
Branch on `success` (or the status code), never on the wording of
`message`.

One exception: `report_pdf` and `audio` return a raw file (PDF / MP3
bytes), not JSON -- a binary file can't be embedded in a JSON envelope
without base64-encoding it, which this project does not currently do.
Tell your app developer this explicitly: those two actions return a raw
downloadable file, same as before, everything else returns the envelope
above.
"""
import io
import json
import os
from typing import Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from starlette.concurrency import run_in_threadpool

import gradio as gr

from app import demo as gradio_demo
from core import (
    ALL_CROPS,
    CROP_NAME_UR,
    CROP_SEASON,
    build_pdf_report,
    build_summary_text,
    create_tts_audio,
    diagnose_crop_image,
    log_diagnosis,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Actions that cost Gemini quota or CPU (diagnose, report_pdf, audio) require
# this header. `health` and `crops` don't. Unset in dev so local testing
# keeps working without a key -- but that also means auth is OFF if you
# forget to set it in production.
API_KEY = os.environ.get("API_KEY")
if not API_KEY:
    print(
        "WARNING: API_KEY is not set. The 'diagnose', 'report_pdf' and "
        "'audio' actions are UNAUTHENTICATED and callable by anyone with "
        "the URL. Set the API_KEY environment variable before sharing this "
        "API outside your own testing."
    )

# CORS matters only for browser-based clients (a web frontend calling this
# API from JS). A native Android/iOS app does not send an Origin header and
# is not subject to CORS at all -- so for a purely native mobile app, the
# API_KEY check above is the real access control, not this setting. Set
# ALLOWED_ORIGINS (comma-separated) if a web frontend calls this API
# directly from the browser.
_allowed_origins_raw = os.environ.get("ALLOWED_ORIGINS", "*")
ALLOWED_ORIGINS = (
    ["*"] if _allowed_origins_raw == "*"
    else [o.strip() for o in _allowed_origins_raw.split(",") if o.strip()]
)

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB

VALID_ACTIONS = {"health", "crops", "diagnose", "report_pdf", "audio"}
# Actions that don't require the API key.
NO_AUTH_ACTIONS = {"health", "crops"}


def check_api_key(action: str, x_api_key: Optional[str]):
    if action not in NO_AUTH_ACTIONS:
        if API_KEY and x_api_key != API_KEY:
            raise HTTPException(status_code=401, detail="Missing or invalid API key.")


# ---------------------------------------------------------------------------
# Response envelope helpers
# ---------------------------------------------------------------------------

def success_response(data, meta: Optional[dict] = None, status_code: int = 200) -> JSONResponse:
    body = {"success": True, "data": data}
    if meta is not None:
        body["meta"] = meta
    return JSONResponse(status_code=status_code, content=body)


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Crop Health Diagnoser API",
    description=(
        "Single-endpoint API for bilingual crop disease detection. "
        "POST /api with an `action` field. See /docs and the handover doc "
        "for the full contract."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Every HTTPException raised anywhere below (in this file or in core.py's
# callers) is automatically reformatted into the {success:false, message}
# envelope here, in one place -- so the individual action handlers below
# just `raise HTTPException(...)` like before and never build the failure
# envelope by hand.
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    body = {"success": False, "message": exc.detail}
    return JSONResponse(status_code=exc.status_code, content=body)


# Serves the existing Gradio farmer-facing form at /ui, on this same process
# and port -- so the API (for the mobile/web app) and the web UI (for
# farmers using a browser) both stay reachable from one deployed container.
app = gr.mount_gradio_app(app, gradio_demo, path="/ui")


def _crop_info(name: str) -> dict:
    return {
        "name_en": name,
        "name_ur": CROP_NAME_UR.get(name, name),
        "season": CROP_SEASON.get(name, "Unknown"),
    }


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


def _require_crop_name(crop_name: Optional[str], action: str) -> str:
    if not crop_name:
        raise HTTPException(status_code=400, detail=f"`crop_name` is required for action '{action}'.")
    if crop_name not in ALL_CROPS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid crop_name. Choose one of: {sorted(ALL_CROPS)}",
        )
    return crop_name


def _parse_result_json(result_raw: Optional[str], action: str) -> dict:
    if not result_raw:
        raise HTTPException(status_code=400, detail=f"`result` is required for action '{action}'.")
    try:
        return json.loads(result_raw)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="`result` must be a valid JSON-encoded object.")


# ---------------------------------------------------------------------------
# Per-action handlers
# ---------------------------------------------------------------------------

def _handle_health() -> JSONResponse:
    configured = bool(os.environ.get("GEMINI_API_KEY"))
    data = {
        "status": "ok" if configured else "degraded",
        "service": "crop-health-diagnoser",
        "gemini_configured": configured,
    }
    return success_response(data)


def _handle_crops() -> JSONResponse:
    crops = [_crop_info(c) for c in sorted(ALL_CROPS)]
    return success_response(crops, meta={"count": len(crops), "total": len(crops)})


async def _handle_diagnose(image: Optional[UploadFile], crop_name: Optional[str]) -> JSONResponse:
    crop_name = _require_crop_name(crop_name, "diagnose")

    if image is None:
        raise HTTPException(status_code=400, detail="`image` is required for action 'diagnose'.")
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="The uploaded file must be an image.")

    image_bytes = await image.read()
    pil_image = _read_and_validate_image_bytes(image_bytes)

    # diagnose_crop_image is a synchronous, network-bound call (it blocks for
    # the full duration of the Gemini request). run_in_threadpool offloads
    # it to a worker thread so other requests keep being served while this
    # one waits on Gemini.
    try:
        result = await run_in_threadpool(diagnose_crop_image, pil_image, crop_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {str(e)}")

    if "error" in result:
        # diagnose_crop_image() returns {"error": ..., "raw_output": ...}
        # when Gemini's response couldn't be parsed as valid JSON -- treat
        # this as a real failure (502: upstream/model problem).
        raise HTTPException(status_code=502, detail=result.get("error", "Diagnosis failed."))

    log_diagnosis(crop_name, result)

    data = {
        "crop": _crop_info(crop_name),
        "result": result,
    }
    return success_response(data)


async def _handle_report_pdf(result_raw: Optional[str], crop_name: Optional[str], image: Optional[UploadFile]) -> FileResponse:
    crop_name = _require_crop_name(crop_name, "report_pdf")
    result_dict = _parse_result_json(result_raw, "report_pdf")

    pil_image = None
    if image is not None:
        image_bytes = await image.read()
        pil_image = _read_and_validate_image_bytes(image_bytes)

    crop_name_ur = CROP_NAME_UR.get(crop_name, crop_name)

    # build_pdf_report does synchronous file/font work -- offload it the
    # same way as diagnose_crop_image, for the same reason.
    pdf_path = await run_in_threadpool(build_pdf_report, result_dict, pil_image, crop_name, crop_name_ur)

    # NOTE: this returns raw PDF bytes, NOT the {success, data} envelope --
    # a binary file can't be embedded in JSON without base64-encoding it.
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=os.path.basename(pdf_path),
    )


async def _handle_audio(result_raw: Optional[str], crop_name: Optional[str], lang: Optional[str]) -> FileResponse:
    crop_name = _require_crop_name(crop_name, "audio")
    result_dict = _parse_result_json(result_raw, "audio")

    if lang not in ("en", "ur"):
        raise HTTPException(status_code=400, detail="`lang` must be 'en' or 'ur'.")

    crop_name_ur = CROP_NAME_UR.get(crop_name, crop_name)
    en_text, ur_text = build_summary_text(result_dict, crop_name, crop_name_ur)
    text = en_text if lang == "en" else ur_text

    audio_path = await run_in_threadpool(create_tts_audio, text, lang)
    if not audio_path or not os.path.isfile(audio_path):
        raise HTTPException(status_code=502, detail="Audio generation failed.")

    # Same note as report_pdf: raw MP3 bytes, not the JSON envelope.
    return FileResponse(
        audio_path,
        media_type="audio/mpeg",
        filename=os.path.basename(audio_path),
    )


# ---------------------------------------------------------------------------
# The single endpoint
# ---------------------------------------------------------------------------
@app.post("/api")
async def api_root(
    action: str = Form(..., description="One of: health, crops, diagnose, report_pdf, audio"),
    crop_name: Optional[str] = Form(None, description="Required for diagnose, report_pdf, audio"),
    result: Optional[str] = Form(None, description="JSON-encoded diagnosis result. Required for report_pdf, audio"),
    lang: Optional[str] = Form(None, description="'en' or 'ur'. Required for audio"),
    image: Optional[UploadFile] = File(None, description="Crop photo. Required for diagnose, optional for report_pdf"),
    x_api_key: Optional[str] = Header(None),
):
    """
    One endpoint for everything. Always sent as multipart/form-data with an
    `action` field. Only the fields that action needs are read, the rest are
    ignored.

    action=health      -> no other fields
    action=crops        -> no other fields
    action=diagnose     -> image, crop_name
    action=report_pdf   -> result, crop_name, image (optional)
    action=audio         -> result, crop_name, lang
    """
    if action not in VALID_ACTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown action '{action}'. Must be one of: {sorted(VALID_ACTIONS)}",
        )

    check_api_key(action, x_api_key)

    if action == "health":
        return _handle_health()
    if action == "crops":
        return _handle_crops()
    if action == "diagnose":
        return await _handle_diagnose(image, crop_name)
    if action == "report_pdf":
        return await _handle_report_pdf(result, crop_name, image)
    if action == "audio":
        return await _handle_audio(result, crop_name, lang)


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "message": "Crop Health Diagnoser API is running.",
        "app": "/ui",
        "docs": "/docs",
        "api": "POST /api  (send an `action` form field: health, crops, diagnose, report_pdf, audio)",
    }


# ---------------------------------------------------------------------------
# Run locally
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)