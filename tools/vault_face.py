"""Vault face presence / lock tools for NEXUS v5 (Windows).

A lightweight, dependency-light face presence and best-effort identity check
built on plain OpenCV (no dlib, no face_recognition). Detection uses the Haar
cascade classifier that ships *inside* ``opencv-python`` itself
(``cv2.data.haarcascades``), so the only third-party dependency is OpenCV.

Exposed tools:

* ``face_enroll``          - capture a few frames from the webcam and save
  cropped reference face images under ``known_faces/<name>/``.
* ``face_verify``          - capture a frame, report whether a face is present,
  and (if references exist) do a simple grayscale-histogram comparison as a
  best-effort identity guess.
* ``face_lock_on_absence`` - returns guidance only; it intentionally does NOT
  run a blocking loop or lock the machine itself.

Contract notes:
    * Decorated with ``@tool(...)`` so each function auto-registers at import.
    * Heavy / optional imports (``cv2``, ``numpy``) are done lazily *inside* the
      functions, so a missing dependency only disables these tools and never
      breaks NEXUS startup.
    * Every function wraps its work in try/except and returns a short,
      spoken-friendly string. Nothing ever raises out of a tool.
"""
from __future__ import annotations

import time
from pathlib import Path

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
_SETUP_MSG = (
    "Face vault needs OpenCV. Please install it with 'pip install opencv-python' "
    "and make sure a webcam is connected, then try again."
)
_NO_WEBCAM_MSG = (
    "I couldn't open the webcam. Please check that a camera is connected and not "
    "in use by another app."
)

_VALID_IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")

# Default number of reference frames to grab during enrollment.
_DEFAULT_ENROLL_SHOTS = 5
# How long (seconds) to keep trying to grab good frames before giving up.
_ENROLL_TIMEOUT = 20.0
_VERIFY_TIMEOUT = 8.0
# Histogram-correlation threshold above which we call it a probable match.
_MATCH_THRESHOLD = 0.55
# Size every saved/compared face crop is normalised to.
_CROP_SIZE = (160, 160)


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _import_cv2():
    """Lazily import cv2, returning the module or ``None`` if unavailable."""
    try:
        import cv2  # type: ignore
        return cv2
    except Exception:
        return None


def _faces_root() -> Path:
    """Return (and create) the root directory that holds known faces."""
    base = None
    try:
        if ctx.settings is not None:
            base = ctx.settings.get("KNOWN_FACES_DIR", None)
    except Exception:
        base = None
    if base is None:
        # Fall back to <project root>/known_faces relative to this file.
        base = Path(__file__).resolve().parent.parent / "known_faces"
    root = Path(base)
    try:
        root.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        log.warning("Could not create known_faces dir %s: %s", root, e)
    return root


def _safe_person_name(name) -> str:
    """Sanitise a person's name into a filesystem-safe folder name."""
    raw = str(name or "").strip()
    if not raw:
        return ""
    # Keep letters, digits, spaces, dash and underscore; collapse the rest.
    cleaned = []
    for ch in raw:
        if ch.isalnum() or ch in (" ", "-", "_"):
            cleaned.append(ch)
        else:
            cleaned.append("_")
    out = "".join(cleaned).strip().strip(".")
    # Collapse internal whitespace runs to single underscores.
    out = "_".join(part for part in out.split())
    return out[:64]


def _load_cascade(cv2):
    """Load the frontal-face Haar cascade bundled with OpenCV.

    Returns the cascade or raises RuntimeError with a friendly message.
    """
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    except Exception as e:
        raise RuntimeError("OpenCV Haar cascade data is unavailable.") from e
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        raise RuntimeError("Could not load the face detection model.")
    return cascade


def _open_camera(cv2, index: int = 0):
    """Open the default webcam, preferring the DirectShow backend on Windows.

    Returns an opened ``VideoCapture`` or ``None`` if the camera won't open.
    """
    cap = None
    # CAP_DSHOW avoids the slow MSMF warm-up on Windows; fall back if missing.
    backends = []
    dshow = getattr(cv2, "CAP_DSHOW", None)
    if dshow is not None:
        backends.append(dshow)
    backends.append(None)  # default backend

    for backend in backends:
        try:
            cap = cv2.VideoCapture(index) if backend is None else cv2.VideoCapture(index, backend)
        except Exception:
            cap = None
        if cap is not None and cap.isOpened():
            return cap
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
    return None


def _detect_largest_face(cv2, cascade, frame):
    """Detect faces in a BGR frame and return the largest as a normalised
    grayscale crop, or ``None`` if no face is found.
    """
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
    except Exception:
        return None

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80),
    )
    if faces is None or len(faces) == 0:
        return None

    # Pick the largest detected face (closest / most prominent person).
    x, y, w, h = max(faces, key=lambda r: int(r[2]) * int(r[3]))
    crop = gray[y:y + h, x:x + w]
    if crop is None or crop.size == 0:
        return None
    try:
        crop = cv2.resize(crop, _CROP_SIZE)
    except Exception:
        return None
    return crop


def _crop_histogram(cv2, crop):
    """Compute a normalised grayscale histogram for a face crop."""
    hist = cv2.calcHist([crop], [0], None, [256], [0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def _enrolled_people(root: Path) -> list[str]:
    """Return the names of people that have a reference folder with images."""
    people: list[str] = []
    try:
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            has_img = any(
                p.suffix.lower() in _VALID_IMG_EXT for p in child.iterdir() if p.is_file()
            )
            if has_img:
                people.append(child.name)
    except Exception:
        pass
    return people


def _best_identity(cv2, cascade, probe_crop, root: Path):
    """Compare a probe face crop against all enrolled people.

    Returns ``(best_name, best_score)`` where score is a 0..1 histogram
    correlation, or ``(None, 0.0)`` if there is nothing to compare against.
    """
    import numpy as np  # noqa: F401  (cv2 reads numpy arrays; ensures it's present)

    probe_hist = _crop_histogram(cv2, probe_crop)

    best_name = None
    best_score = -1.0
    for person in _enrolled_people(root):
        person_dir = root / person
        scores: list[float] = []
        for img_path in person_dir.iterdir():
            if not img_path.is_file() or img_path.suffix.lower() not in _VALID_IMG_EXT:
                continue
            try:
                ref = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if ref is None:
                    continue
                ref = cv2.resize(ref, _CROP_SIZE)
                ref_hist = _crop_histogram(cv2, ref)
                score = float(cv2.compareHist(probe_hist, ref_hist, cv2.HISTCMP_CORREL))
                scores.append(score)
            except Exception:
                continue
        if scores:
            # Use the strongest match among that person's reference images.
            person_score = max(scores)
            if person_score > best_score:
                best_score = person_score
                best_name = person

    if best_name is None:
        return None, 0.0
    return best_name, max(0.0, best_score)


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="face_enroll",
    description=(
        "Enroll a person's face for the vault. Captures a few frames from the "
        "webcam, detects the face, and saves cropped reference images under "
        "known_faces/<name>/ for later best-effort identity checks. Ask the "
        "person to look at the camera in good lighting."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Who is being enrolled, e.g. 'Rahul'. Used as the folder name.",
            },
            "shots": {
                "type": "integer",
                "description": "How many reference frames to capture (1-10, default 5).",
            },
        },
        "required": ["name"],
    },
)
def face_enroll(name, shots=None):
    cap = None
    try:
        cv2 = _import_cv2()
        if cv2 is None:
            return _SETUP_MSG

        person = _safe_person_name(name)
        if not person:
            return "Please tell me the name of the person to enroll."

        try:
            want = int(shots) if shots is not None else _DEFAULT_ENROLL_SHOTS
        except (TypeError, ValueError):
            want = _DEFAULT_ENROLL_SHOTS
        want = max(1, min(want, 10))

        try:
            cascade = _load_cascade(cv2)
        except RuntimeError as e:
            log.error("face_enroll cascade error: %s", e)
            return f"Sorry, face detection isn't ready. {e}"

        cap = _open_camera(cv2)
        if cap is None:
            return _NO_WEBCAM_MSG

        person_dir = _faces_root() / person
        try:
            person_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            log.error("face_enroll could not create %s: %s", person_dir, e)
            return "Sorry, I couldn't create a folder to save the face."

        stamp = time.strftime("%Y%m%d_%H%M%S")
        saved = 0
        start = time.time()
        # Warm the camera up so the first frames aren't black.
        for _ in range(5):
            cap.read()

        while saved < want and (time.time() - start) < _ENROLL_TIMEOUT:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue
            crop = _detect_largest_face(cv2, cascade, frame)
            if crop is None:
                time.sleep(0.1)
                continue
            out_path = person_dir / f"{person}_{stamp}_{saved + 1}.png"
            try:
                if cv2.imwrite(str(out_path), crop):
                    saved += 1
                    # Brief pause so successive shots aren't identical frames.
                    time.sleep(0.4)
            except Exception as e:
                log.warning("face_enroll could not write %s: %s", out_path, e)

        if saved == 0:
            return (
                f"I couldn't capture a clear face for {person}. Please face the "
                "camera in good lighting and try again."
            )
        log.info("face_enroll saved %d image(s) for %s", saved, person)
        plural = "image" if saved == 1 else "images"
        return f"Enrolled {person} with {saved} reference {plural}."
    except Exception as e:
        log.error("face_enroll failed: %s", e)
        return "Sorry, I couldn't enroll that face right now."
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


@tool(
    name="face_verify",
    description=(
        "Check whether a face is currently visible to the webcam. Captures one "
        "frame and reports if a person is present. If reference faces have been "
        "enrolled, it also makes a best-effort guess at who it is using a simple "
        "image comparison (not high-security recognition)."
    ),
    parameters={"type": "object", "properties": {}, "required": []},
)
def face_verify():
    cap = None
    try:
        cv2 = _import_cv2()
        if cv2 is None:
            return _SETUP_MSG

        try:
            cascade = _load_cascade(cv2)
        except RuntimeError as e:
            log.error("face_verify cascade error: %s", e)
            return f"Sorry, face detection isn't ready. {e}"

        cap = _open_camera(cv2)
        if cap is None:
            return _NO_WEBCAM_MSG

        # Warm up, then try for a short while to find a face.
        for _ in range(5):
            cap.read()

        probe = None
        start = time.time()
        while (time.time() - start) < _VERIFY_TIMEOUT:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue
            probe = _detect_largest_face(cv2, cascade, frame)
            if probe is not None:
                break
            time.sleep(0.1)

        if probe is None:
            log.info("face_verify: no face detected")
            return "No face is in front of the camera right now."

        root = _faces_root()
        people = _enrolled_people(root)
        if not people:
            return (
                "I can see a face, but no one is enrolled yet. Say 'enroll my "
                "face' to register a reference."
            )

        try:
            best_name, best_score = _best_identity(cv2, cascade, probe, root)
        except Exception as e:
            log.error("face_verify match error: %s", e)
            return "I can see a face, but I couldn't compare it to enrolled faces."

        pct = int(round(max(0.0, best_score) * 100))
        if best_name and best_score >= _MATCH_THRESHOLD:
            log.info("face_verify: matched %s (%.2f)", best_name, best_score)
            return f"A face is present and it looks like {best_name} (about {pct} percent match)."
        log.info("face_verify: face present but unrecognised (best %.2f)", best_score)
        return (
            "A face is present, but I don't recognise it as an enrolled person "
            f"(closest match about {pct} percent)."
        )
    except Exception as e:
        log.error("face_verify failed: %s", e)
        return "Sorry, I couldn't check for a face right now."
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


@tool(
    name="face_lock_on_absence",
    description=(
        "Explain how presence-based auto-lock would work and return guidance. "
        "This does NOT start a background loop or lock the machine; it only "
        "describes the behaviour, since continuous webcam monitoring should be "
        "run by a dedicated background service, not a one-shot tool."
    ),
    parameters={
        "type": "object",
        "properties": {
            "seconds": {
                "type": "integer",
                "description": "Absence grace period in seconds before a lock would trigger (default 30).",
            }
        },
        "required": [],
    },
)
def face_lock_on_absence(seconds=None):
    try:
        try:
            grace = int(seconds) if seconds is not None else 30
        except (TypeError, ValueError):
            grace = 30
        grace = max(5, min(grace, 3600))

        cv2 = _import_cv2()
        availability = (
            "Webcam face detection is available."
            if cv2 is not None
            else "Note: install opencv-python first ('pip install opencv-python')."
        )
        log.info("face_lock_on_absence guidance requested (grace=%ds)", grace)
        return (
            f"Auto-lock guidance: I would watch the webcam and, if no face is seen "
            f"for {grace} seconds, lock the screen with the lock command. I won't "
            f"start that watch loop here, since continuous monitoring belongs in a "
            f"background service rather than a single tool call. {availability}"
        )
    except Exception as e:
        log.error("face_lock_on_absence failed: %s", e)
        return "Sorry, I couldn't prepare the auto-lock guidance."
