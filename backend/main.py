"""
main.py — Face Recognition Pipeline Entry Point

Orchestrates the full pipeline:
  1. Validate that known faces exist in data/known_faces/.
  2. Encode every known face using the HOG model (encoder.py).
  3. Run detection + annotation on the target image (detector.py).
  4. Report success / failure to the terminal.
"""

import os
import sys

from src.encoder import load_known_faces
from src.detector import detect_and_annotate


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------
KNOWN_FACES_DIR = "data/known_faces"
TARGET_IMAGE = "data/input/grp3.jpeg"


def main() -> None:
    print("=" * 55)
    print("  FACE RECOGNITION PIPELINE")
    print("=" * 55)

    # ── Step 0: Pre-flight checks ──────────────────────────
    if not os.path.isdir(KNOWN_FACES_DIR):
        print(f"\n⚠  Directory '{KNOWN_FACES_DIR}' does not exist.")
        print("   Please create it and add reference face images.")
        sys.exit(1)

    known_images = [
        f for f in os.listdir(KNOWN_FACES_DIR)
        if os.path.splitext(f)[1].lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ]
    if not known_images:
        print(f"\n⚠  No images found in '{KNOWN_FACES_DIR}'.")
        print("   Add at least one face image (jpg/png) and re-run.")
        sys.exit(1)

    if not os.path.isfile(TARGET_IMAGE):
        print(f"\n⚠  Target image not found: '{TARGET_IMAGE}'")
        print("   Place your test image at the path above and re-run.")
        sys.exit(1)

    # ── Step 1: Encode known faces ─────────────────────────
    print(f"\n[1/2] Encoding known faces from '{KNOWN_FACES_DIR}' ...")
    encodings = load_known_faces(KNOWN_FACES_DIR)
    print(f"       Total encoded: {len(encodings)} face(s)\n")

    # ── Step 2: Detect & annotate ──────────────────────────
    print(f"[2/2] Running detection on '{TARGET_IMAGE}' ...")
    result_path = detect_and_annotate(TARGET_IMAGE, encodings)

    # ── Done ───────────────────────────────────────────────
    print()
    if result_path:
        print("✅  Pipeline completed successfully.")
        print(f"    Output saved → {result_path}")
    else:
        print("❌  Pipeline finished but no faces were detected in the target image.")

    print("=" * 55)


if __name__ == "__main__":
    main()
