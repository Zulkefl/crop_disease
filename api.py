import io
import os
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from core import ALL_CROPS, CROP_NAME_UR, diagnose_crop_image


# ---------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------
app = FastAPI(
    title="Crop Health Diagnoser API",
    description="API for bilingual crop disease detection from crop images.",
    version="1.0.0",
)

# Allow your Android/web application to call this API.
# For production, replace "*" with your application's domain(s).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Health check
# ---------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "crop-health-diagnoser",
    }


# ---------------------------------------------------------
# Crop list
# ---------------------------------------------------------
@app.get("/api/crops")
def get_crops():
    return {
        "crops": [
            {
                "name_en": crop,
                "name_ur": CROP_NAME_UR.get(crop, crop),
            }
            for crop in sorted(ALL_CROPS)
        ]
    }


# ---------------------------------------------------------
# Main prediction endpoint
# ---------------------------------------------------------
@app.post("/api/diagnose")
async def diagnose(
    image: UploadFile = File(...),
    crop_name: str = Form(...),
):
    """
    Send:
      image     = crop photo
      crop_name = selected crop name

    Returns the diagnosis as JSON.
    """

    # Validate crop
    if crop_name not in ALL_CROPS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid crop_name. Choose one of: {sorted(ALL_CROPS)}",
        )

    # Validate image type
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file must be an image.",
        )

    try:
        # Read uploaded image
        image_bytes = await image.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty.",
            )

        # Convert bytes -> PIL Image
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read the image: {str(e)}",
        )

    # Run your existing ML pipeline.
    # Nothing inside diagnose_crop_image needs to be rewritten.
    try:
        result = diagnose_crop_image(pil_image, crop_name)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Model inference failed: {str(e)}",
        )

    # Add selected crop information to make the response
    # easier for the mobile/web application to consume.
    return {
        "success": True,
        "crop": {
            "name_en": crop_name,
            "name_ur": CROP_NAME_UR.get(crop_name, crop_name),
        },
        "result": result,
    }


# ---------------------------------------------------------
# Optional root endpoint
# ---------------------------------------------------------
@app.get("/")
def root():
    return {
        "message": "Crop Health Diagnoser API is running.",
        "docs": "/docs",
        "health": "/health",
        "diagnose": "/api/diagnose",
    }


# ---------------------------------------------------------
# Run locally
# ---------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
