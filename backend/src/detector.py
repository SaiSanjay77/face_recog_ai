"""
detector.py — Face Detection & Recognition Module

Takes a target image path and a dictionary of known encodings, detects all
faces in the image using the HOG model, compares them against known encodings
with a strict distance tolerance, draws annotated bounding boxes via OpenCV,
and saves the result to `data/output/`.
"""

import os
import cv2
import numpy as np
import face_recognition


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------
TOLERANCE = 0.45                 # Strict distance threshold (lower = stricter)
KNOWN_COLOR = (0, 255, 0)       # Green  — BGR for OpenCV
UNKNOWN_COLOR = (0, 0, 255)     # Red    — BGR for OpenCV
BOX_THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 2
LABEL_PAD = 6                   # Pixels of padding above the label
OUTPUT_DIR = "data/output"


def detect_and_annotate(
    image_path: str,
    known_encodings: dict,
    output_dir: str = OUTPUT_DIR,
    tolerance: float = TOLERANCE,
) -> str | None:
    """
    Detect faces in *image_path*, compare with *known_encodings*, draw
    bounding boxes + labels, and save the annotated image.

    Parameters
    ----------
    image_path : str
        Path to the input image to analyse.
    known_encodings : dict[str, numpy.ndarray]
        Mapping of person name → 128-d face encoding (from encoder.py).
    output_dir : str
        Directory where the annotated image will be saved.
    tolerance : float
        Maximum face-distance to consider a match (lower = stricter).

    Returns
    -------
    str | None
        Path to the saved annotated image, or ``None`` if the source
        image could not be loaded.
    """
    # ------ Load image ------
    rgb_image = face_recognition.load_image_file(image_path)
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

    # ------ Detect faces (HOG for speed) ------
    face_locations = face_recognition.face_locations(rgb_image, model="hog")
    face_encs = face_recognition.face_encodings(rgb_image, face_locations)

    if not face_locations:
        print("  [DETECTOR] No faces detected in the image.")
        return None

    print(f"  [DETECTOR] Found {len(face_locations)} face(s). Comparing ...")

    known_names = list(known_encodings.keys())
    known_vecs = list(known_encodings.values())

    for (top, right, bottom, left), face_enc in zip(face_locations, face_encs):
        name = "Unknown"
        color = UNKNOWN_COLOR

        if known_vecs:
            distances = face_recognition.face_distance(known_vecs, face_enc)
            best_idx = int(np.argmin(distances))

            if distances[best_idx] <= tolerance:
                name = known_names[best_idx]
                color = KNOWN_COLOR

        # ------ Draw bounding box ------
        cv2.rectangle(bgr_image, (left, top), (right, bottom), color, BOX_THICKNESS)

        # ------ Draw label background + text ------
        label = name
        (text_w, text_h), baseline = cv2.getTextSize(
            label, FONT, FONT_SCALE, FONT_THICKNESS
        )
        label_top = max(top - text_h - LABEL_PAD, 0)
        cv2.rectangle(
            bgr_image,
            (left, label_top),
            (left + text_w + 4, label_top + text_h + baseline + 4),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            bgr_image,
            label,
            (left + 2, label_top + text_h + 2),
            FONT,
            FONT_SCALE,
            (255, 255, 255),
            FONT_THICKNESS,
        )

        status = "KNOWN" if name != "Unknown" else "UNKNOWN"
        print(f"    → {name} [{status}]  (dist: {distances[best_idx]:.4f})"
              if known_vecs else f"    → Unknown [NO KNOWN FACES]")

    # ------ Save output ------
    os.makedirs(output_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(image_path))[0]
    output_path = os.path.join(output_dir, f"{base}_result.jpg")
    cv2.imwrite(output_path, bgr_image)

    print(f"  [DETECTOR] Saved annotated image → {output_path}")
    return output_path
