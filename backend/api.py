"""
api.py — FastAPI Application for Face Recognition

- Loads known-face encodings into memory once at startup (HOG model).
- Exposes POST /scan-image/ that accepts an uploaded image, runs
  detection + annotation in-memory, and returns the annotated image
  as a base64-encoded JPEG string.
"""

import io
import os
import base64
from typing import Optional
from contextlib import asynccontextmanager

import cv2
import numpy as np
import face_recognition
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.encoder import load_known_faces


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------
KNOWN_FACES_DIR = "data/known_faces"
TOLERANCE = 0.45
KNOWN_COLOR = (0, 255, 0)       # Green (BGR)
UNKNOWN_COLOR = (0, 0, 255)     # Red   (BGR)
BOX_THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 2
LABEL_PAD = 6

# In-memory store for encodings (populated at startup)
known_encodings: dict = {}


# -------------------------------------------------------------------
# Lifespan — load encodings once on startup
# -------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load known-face encodings into memory when the server starts."""
    global known_encodings
    print("\n🔄  Loading known-face encodings (HOG model) ...")

    if os.path.isdir(KNOWN_FACES_DIR) and os.listdir(KNOWN_FACES_DIR):
        known_encodings = load_known_faces(KNOWN_FACES_DIR)
        print(f"✅  Loaded {len(known_encodings)} known face(s) into memory.\n")
    else:
        print("⚠   No known faces found. Detection will label everyone as Unknown.\n")

    yield  # ← app runs here

    # Shutdown cleanup (if needed in the future)
    known_encodings.clear()


# -------------------------------------------------------------------
# FastAPI App
# -------------------------------------------------------------------
app = FastAPI(
    title="Imperial Face Scanner API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------------------------------------------------
# Helper — run detection in-memory (no disk writes)
# -------------------------------------------------------------------
def _process_image(file_bytes: bytes) -> Optional[str]:
    """
    Detect faces in the uploaded image bytes, draw bounding boxes,
    and return the annotated image as a base64-encoded JPEG string.
    """
    # Decode uploaded bytes → numpy array
    np_arr = np.frombuffer(file_bytes, dtype=np.uint8)
    bgr_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if bgr_image is None:
        return None

    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

    # Detect faces (HOG)
    face_locations = face_recognition.face_locations(rgb_image, model="hog")
    face_encs = face_recognition.face_encodings(rgb_image, face_locations)

    if not face_locations:
        return None

    known_names = list(known_encodings.keys())
    known_vecs = list(known_encodings.values())

    for (top, right, bottom, left), face_enc in zip(face_locations, face_encs):
        name = "Unknown"
        color = UNKNOWN_COLOR

        if known_vecs:
            distances = face_recognition.face_distance(known_vecs, face_enc)
            best_idx = int(np.argmin(distances))
            if distances[best_idx] <= TOLERANCE:
                name = known_names[best_idx]
                color = KNOWN_COLOR

        # Bounding box
        cv2.rectangle(bgr_image, (left, top), (right, bottom), color, BOX_THICKNESS)

        # Label background + text
        (tw, th), baseline = cv2.getTextSize(name, FONT, FONT_SCALE, FONT_THICKNESS)
        label_top = max(top - th - LABEL_PAD, 0)
        cv2.rectangle(
            bgr_image,
            (left, label_top),
            (left + tw + 4, label_top + th + baseline + 4),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            bgr_image, name, (left + 2, label_top + th + 2),
            FONT, FONT_SCALE, (255, 255, 255), FONT_THICKNESS,
        )

    # Encode annotated image → base64 JPEG
    _, buffer = cv2.imencode(".jpg", bgr_image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    b64_str = base64.b64encode(buffer.tobytes()).decode("utf-8")
    return b64_str


# -------------------------------------------------------------------
# Endpoints
# -------------------------------------------------------------------
@app.post("/scan-image/")
async def scan_image(file: UploadFile = File(...)):
    """
    Accept an uploaded image, run face detection + recognition,
    and return the annotated image as a base64-encoded JPEG.
    """
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a JPG, PNG, or WebP image.",
        )

    contents = await file.read()
    result_b64 = _process_image(contents)

    if result_b64 is None:
        return JSONResponse(content={
            "status": "no_faces",
            "faces_scanned": False,
            "image_base64": None,
            "detail": "No faces were detected in the uploaded image.",
        })

    return JSONResponse(content={
        "status": "success",
        "faces_scanned": True,
        "image_base64": result_b64,
    })


@app.get("/health")
async def health():
    return {
        "status": "online",
        "known_faces_loaded": len(known_encodings),
    }
