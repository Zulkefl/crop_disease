"""
api.py -- REST API for the mobile app, built on top of core.py.

Endpoints
---------
GET  /health                    liveness check (no auth)
GET  /crops                     list of crops for the app's picker
POST /diagnose                  submit crop_name + photo -> {job_id, status_url}
GET  /diagnose/{job_id}         poll status; once done, full result + file URLs
GET  /files/{job_id}/{filename} download report.pdf / audio_en.mp3 / audio_ur.mp3
GET  /ui                        the existing Gradio web demo, unchanged

Why a job queue instead of one big request
-------------------------------------------
A single diagnosis chains a Gemini vision call, PDF report generation, and two
TTS renders -- 10-20+ seconds is normal, and Gemini rate-limit backoff can push
that higher. Mobile networks handle a long-held HTTP connection badly, so the
app submits a job and gets a job_id back immediately (HTTP 202), then polls a
cheap status endpoint and shows its own native progress UI in the meantime.

Auth & cost control
--------------------
Every request must include header  X-API-Key: <your key>  matching the API_KEY
environment variable. /diagnose additionally enforces a simple per-key rate
limit, since each call spends real Gemini quota. Swap in something stronger
(per-user auth, a real rate-limit store) once this has real users -- see the
notes inline below.
"""
import asyncio
import io
import os
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from gradio import mount_gradio_app
from PIL import Image
from pydantic import BaseModel

import core
from app import demo as gradio_demo  # the existing Gradio web UI, unchanged

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
API_KEY = os.environ.get("API_KEY")  # set this as a secret on your host; see README
JOB_DIR = "/tmp/api_jobs"
os.makedirs(JOB_DIR, exist_ok=True)

JOB_TTL_HOURS = 6                 # finished jobs + their files are purged after this
MAX_IMAGE_MB = 8
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}

RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_MAX_REQUESTS = 10      # per API key, per window -- protects paid Gemini quota

_executor_workers = 4

# ---------------------------------------------------------------------------
# Background cleanup of old jobs, wired into FastAPI's lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(_cleanup_loop())
    yield
    task.cancel()

app = FastAPI(title="Crop Health Diagnostic API", version="1.0", lifespan=lifespan)

# Mobile apps calling directly don't need CORS, but it's cheap to allow and
# saves you a headache if you ever test from a browser, Postman "app", or a
# Flutter web build. Tighten allow_origins once you know your app's origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Auth + rate limiting
# ---------------------------------------------------------------------------
_rate_state: dict[str, list[float]] = {}
_rate_lock = threading.Lock()


def check_api_key(x_api_key: Optional[str] = Header(default=None)) -> str:
    """Require X-API-Key when API_KEY is configured on the server.

    If you don't set the API_KEY environment variable at all, auth is
    skipped entirely -- handy while developing, but set it before you ship.
    """
    if API_KEY:
        if not x_api_key or x_api_key != API_KEY:
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")
        return x_api_key
    return "anonymous"


def check_rate_limit(key: str) -> None:
    now = time.time()
    with _rate_lock:
        window = _rate_state.setdefault(key, [])
        window[:] = [t for t in window if now - t < RATE_LIMIT_WINDOW_SECONDS]
        if len(window) >= RATE_LIMIT_MAX_REQUESTS:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Rate limit exceeded: max {RATE_LIMIT_MAX_REQUESTS} "
                    f"requests per {RATE_LIMIT_WINDOW_SECONDS}s."
                ),
            )
        window.append(now)


# ---------------------------------------------------------------------------
# Job store -- in-memory, fine for a single-process deployment.
# Swap for Redis (or a DB table) if you ever run more than one worker
# process, since separate processes would each have their own empty dict.
# ---------------------------------------------------------------------------
class Job:
    __slots__ = ("job_id", "crop_name", "status", "result", "error", "created_at")

    def __init__(self, job_id: str, crop_name: str):
        self.job_id = job_id
        self.crop_name = crop_name
        self.status = "pending"  # pending -> processing -> done | error
        self.result: Optional[dict] = None
        self.error: Optional[str] = None
        self.created_at = datetime.now(timezone.utc)


_jobs: dict[str, Job] = {}
_jobs_lock = threading.Lock()


def _set_job(job: Job) -> None:
    with _jobs_lock:
        _jobs[job.job_id] = job


def _get_job(job_id: str) -> Optional[Job]:
    with _jobs_lock:
        return _jobs.get(job_id)


async def _cleanup_loop():
    while True:
        await asyncio.sleep(3600)
        cutoff = datetime.now(timezone.utc) - timedelta(hours=JOB_TTL_HOURS)
        with _jobs_lock:
            stale_ids = [jid for jid, j in _jobs.items() if j.created_at < cutoff]
            for jid in stale_ids:
                _jobs.pop(jid, None)
        for jid in stale_ids:
            shutil.rmtree(os.path.join(JOB_DIR, jid), ignore_errors=True)


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------
class CropInfo(BaseModel):
    name_en: str
    name_ur: str
    season: str


class DiagnosisResultOut(BaseModel):
    image_matches_selected_crop: bool
    likely_actual_crop_en: Optional[str] = None
    likely_actual_crop_ur: Optional[str] = None
    has_disease: bool = False
    disease_name_en: Optional[str] = None
    disease_name_ur: Optional[str] = None
    symptoms_en: Optional[str] = None
    symptoms_ur: Optional[str] = None
    diagnosis_en: Optional[str] = None
    diagnosis_ur: Optional[str] = None
    management_en: Optional[str] = None
    management_ur: Optional[str] = None
    pdf_url: Optional[str] = None
    audio_url_en: Optional[str] = None
    audio_url_ur: Optional[str] = None


class JobSubmitted(BaseModel):
    job_id: str
    status_url: str


class JobStatusOut(BaseModel):
    job_id: str
    status: str
    result: Optional[DiagnosisResultOut] = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Narration text for TTS (mirrors the wording app.py speaks in the web UI)
# ---------------------------------------------------------------------------
def _narration_text(result: dict, crop_name: str, crop_name_ur: str, lang: str) -> str:
    if not result.get("image_matches_selected_crop", True):
        likely_en = result.get("likely_actual_crop_en") or "another crop"
        likely_ur = result.get("likely_actual_crop_ur") or "کسی اور فصل"
        if lang == "en":
            return f"This photo does not look like {crop_name}. It may be {likely_en} instead."
        return f"یہ تصویر {crop_name_ur} کی نہیں لگتی۔ یہ غالباً {likely_ur} ہے۔"

    if not result.get("has_disease"):
        if lang == "en":
            return f"Your {crop_name} plant looks healthy. No disease was detected."
        return f"آپ کی {crop_name_ur} کی فصل صحت مند دکھائی دیتی ہے۔ کوئی بیماری نہیں ملی۔"

    if lang == "en":
        return (
            f"Disease: {result.get('disease_name_en', 'N/A')}. "
            f"Symptoms: {result.get('symptoms_en', 'N/A')}. "
            f"Diagnosis: {result.get('diagnosis_en', 'N/A')}. "
            f"Management: {result.get('management_en', 'N/A')}"
        )
    return (
        f"بیماری: {result.get('disease_name_ur', 'N/A')}۔ "
        f"علامات: {result.get('symptoms_ur', 'N/A')}۔ "
        f"تشخیص: {result.get('diagnosis_ur', 'N/A')}۔ "
        f"انتظام و علاج: {result.get('management_ur', 'N/A')}"
    )


# ---------------------------------------------------------------------------
# The actual pipeline, run in a worker thread per job
# ---------------------------------------------------------------------------
def _run_job(job_id: str, pil_image: Image.Image, crop_name: str) -> None:
    job = _get_job(job_id)
    if job is None:
        return
    job.status = "processing"
    job_folder = os.path.join(JOB_DIR, job_id)
    os.makedirs(job_folder, exist_ok=True)

    try:
        result = core.diagnose_crop_image(pil_image, crop_name)

        if isinstance(result, dict) and result.get("error"):
            job.status = "error"
            job.error = str(result.get("error"))
            return

        core.log_diagnosis(crop_name, result)
        crop_ur = core.CROP_NAME_UR.get(crop_name, crop_name)

        # PDF report
        pdf_path = core.build_pdf_report(result, pil_image, crop_name, crop_ur)
        pdf_dest = os.path.join(job_folder, "report.pdf")
        shutil.copy(pdf_path, pdf_dest)
        result["pdf_url"] = f"/files/{job_id}/report.pdf"

        # Bilingual audio narration
        en_text = _narration_text(result, crop_name, crop_ur, "en")
        ur_text = _narration_text(result, crop_name, crop_ur, "ur")
        en_audio = core.create_tts_audio(en_text, lang="en")
        ur_audio = core.create_tts_audio(ur_text, lang="ur")

        if en_audio and os.path.isfile(en_audio):
            shutil.copy(en_audio, os.path.join(job_folder, "audio_en.mp3"))
            result["audio_url_en"] = f"/files/{job_id}/audio_en.mp3"
        else:
            result["audio_url_en"] = None

        if ur_audio and os.path.isfile(ur_audio):
            shutil.copy(ur_audio, os.path.join(job_folder, "audio_ur.mp3"))
            result["audio_url_ur"] = f"/files/{job_id}/audio_ur.mp3"
        else:
            result["audio_url_ur"] = None

        job.result = result
        job.status = "done"

    except Exception as e:  # noqa: BLE001 -- surface any failure to the client, don't crash the worker
        job.status = "error"
        job.error = str(e)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/crops", response_model=List[CropInfo])
def get_crops(_: str = Depends(check_api_key)):
    return [
        CropInfo(
            name_en=c,
            name_ur=core.CROP_NAME_UR.get(c, c),
            season=core.CROP_SEASON.get(c, "Unknown"),
        )
        for c in core.ALL_CROPS
    ]


@app.post("/diagnose", response_model=JobSubmitted, status_code=status.HTTP_202_ACCEPTED)
async def diagnose(
    crop_name: str = Form(..., description="Must exactly match a name_en from GET /crops"),
    image: UploadFile = File(...),
    api_key: str = Depends(check_api_key),
):
    check_rate_limit(api_key)

    if crop_name not in core.ALL_CROPS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown crop_name '{crop_name}'. See GET /crops for valid values.",
        )

    if image.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=400, detail="Image must be JPEG, PNG, or WEBP.")

    raw = await image.read()
    if len(raw) > MAX_IMAGE_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"Image exceeds the {MAX_IMAGE_MB}MB limit.")

    try:
        pil_image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image file -- is it a valid photo?")

    job_id = uuid.uuid4().hex
    _set_job(Job(job_id, crop_name))

    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, _run_job, job_id, pil_image, crop_name)

    return JobSubmitted(job_id=job_id, status_url=f"/diagnose/{job_id}")


@app.get("/diagnose/{job_id}", response_model=JobStatusOut)
def get_diagnosis(job_id: str, _: str = Depends(check_api_key)):
    job = _get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job_id.")
    return JobStatusOut(job_id=job.job_id, status=job.status, result=job.result, error=job.error)


@app.get("/files/{job_id}/{filename}")
def get_file(job_id: str, filename: str, _: str = Depends(check_api_key)):
    if filename not in {"report.pdf", "audio_en.mp3", "audio_ur.mp3"}:
        raise HTTPException(status_code=404, detail="Not found.")
    path = os.path.join(JOB_DIR, job_id, filename)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="File not found (job may not be finished yet).")
    media_type = "application/pdf" if filename.endswith(".pdf") else "audio/mpeg"
    return FileResponse(path, media_type=media_type, filename=filename)


# Existing Gradio web demo, unchanged, now served at /ui on the same host.
mount_gradio_app(app, gradio_demo, path="/ui")