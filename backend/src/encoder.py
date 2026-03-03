"""
encoder.py — Known Face Encoding Module

Scans `data/known_faces/` for images and extracts 128-dimensional face
encodings using the HOG model (optimized for CPU-bound hardware).
Returns a dictionary mapping each filename (without extension) to its encoding.
"""

import os
import face_recognition


# Supported image extensions
_SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_known_faces(known_faces_dir: str = "data/known_faces") -> dict:
    """
    Scan the given directory for images and build an encoding map.

    Parameters
    ----------
    known_faces_dir : str
        Path to the directory containing one image per known person.
        The filename (minus extension) is used as the person's name.

    Returns
    -------
    dict[str, numpy.ndarray]
        Mapping of person name → 128-d face encoding.

    Notes
    -----
    - Uses the **hog** model for face detection (fast on CPU).
    - If an image contains multiple faces, only the first detected
      encoding is used.
    - Images with no detectable face are skipped with a warning.
    """
    encodings: dict = {}
    files = sorted(os.listdir(known_faces_dir))

    for filename in files:
        ext = os.path.splitext(filename)[1].lower()
        if ext not in _SUPPORTED_EXTENSIONS:
            continue

        filepath = os.path.join(known_faces_dir, filename)
        name = os.path.splitext(filename)[0]

        print(f"  [ENCODER] Processing: {filename} ...", end=" ")

        image = face_recognition.load_image_file(filepath)
        face_encs = face_recognition.face_encodings(
            image,
            model="small",                      # 128-d encoding
            known_face_locations=face_recognition.face_locations(
                image, model="hog"              # HOG — optimised for CPU
            ),
        )

        if face_encs:
            encodings[name] = face_encs[0]      # take the first face
            print("✓ encoded")
        else:
            print("✗ no face detected — skipped")

    return encodings
