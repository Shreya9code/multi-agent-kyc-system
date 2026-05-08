# backend/agents/face_agent.py
import os
import logging
import cv2
import numpy as np
from pathlib import Path
from functools import lru_cache
from typing import Dict, Optional
from deepface import DeepFace

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Config
MAX_SCAN_SIZE = 640
FACE_SIZE = (96, 96)
VIDEO_SAMPLE_FRAMES = 12
LIVENESS_THRESHOLD = 0.35
FACE_MATCH_THRESHOLD = 0.4  # FaceNet cosine distance threshold

class FaceMatchAgent:
    def __init__(self, model_name: str = "Facenet"):
        self.model_name = model_name
        self.face_threshold = FACE_MATCH_THRESHOLD
        # Warm-up model to avoid cold-start latency
        try:
            DeepFace.build_model(model_name)
            logger.info(f"Face model '{model_name}' warmed up")
        except Exception as e:
            logger.warning(f"Model warm-up failed (will load on first use): {e}")

    def _validate_image(self, path: str) -> bool:
        return os.path.exists(path) and cv2.imread(path) is not None

    def extract_face_from_document(self, document_path: str, output_path: str = "temp_id_face.jpg") -> Optional[str]:
        img = cv2.imread(document_path)

        if img is None:
            return None

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = _face_cascade().detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        if len(faces) == 0:
            return None

        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

        face = img[y:y+h, x:x+w]

        cv2.imwrite(output_path, face)

        return output_path

    def verify_faces(self, id_image_path: str, selfie_path: str) -> Dict:
        """Primary: DeepFace-based 1:1 face verification"""
        if not self._validate_image(id_image_path) or not self._validate_image(selfie_path):
            return {"match": False, "error": "Invalid or missing image files", "confidence_score": 0.0}

        try:
            result = DeepFace.verify(
                img1_path=id_image_path,
                img2_path=selfie_path,  # Fixed typo from original
                model_name=self.model_name,
                detector_backend="opencv",
                enforce_detection=False,
                silent=True
            )
            distance = result["distance"]
            is_match = distance <= self.face_threshold
            # Normalize FaceNet cosine distance [0,2] → confidence [0,100]
            confidence = max(0.0, min(100.0, (1 - (distance / 2.0)) * 100))

            return {
                "match": is_match,
                "distance": round(distance, 4),
                "threshold": self.face_threshold,
                "model": self.model_name,
                "confidence_score": round(confidence, 2)
            }
        except Exception as e:
            logger.error(f"DeepFace verification failed: {e}")
            return {"match": False, "error": str(e), "confidence_score": 0.0}

    def check_liveness(self, selfie_path: str) -> Dict:
        """Optional: OpenCV-based anti-spoofing (photo/video replay detection)"""
        try:
            score = _compute_liveness_score(selfie_path)
            is_live = score >= LIVENESS_THRESHOLD
            return {
                "liveness": "LIVE" if is_live else "SPOOF",
                "score": round(score, 3),
                "threshold": LIVENESS_THRESHOLD
            }
        except Exception as e:
            logger.error(f"Liveness check failed: {e}")
            return {"liveness": "ERROR", "error": str(e), "score": 0.0}

    def verify_with_liveness(self, id_image_path: str, selfie_path: str) -> Dict:
        """Combined flow: face match + liveness check"""
        face_result = self.verify_faces(id_image_path, selfie_path)
        if not face_result.get("match"):
            return {**face_result, "liveness": "SKIPPED", "final_decision": "REJECTED"}

        liveness_result = self.check_liveness(selfie_path)
        final = face_result["match"] and liveness_result.get("liveness") == "LIVE"

        return {
            **face_result,
            **liveness_result,
            "final_decision": "APPROVED" if final else "REJECTED"
        }

# Liveness Detection Helpers (OpenCV-based) 

@lru_cache(maxsize=1)
def _face_cascade() -> cv2.CascadeClassifier:
    cascade = cv2.CascadeClassifier(
        str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    )
    if cascade.empty():
        raise RuntimeError("OpenCV face cascade could not be loaded")
    return cascade


def _compute_liveness_score(path: str) -> float:
    """Heuristic liveness score based on blur, texture, motion, eye blink cues"""
    if _is_video(path):
        return _video_liveness_score(path)
    
    frame = cv2.imread(path)
    if frame is None:
        return 0.0
    face = _crop_largest_face(frame)
    if face is None:
        return 0.0
    return _image_liveness_score(frame, face)

def _image_liveness_score(frame: np.ndarray, face: np.ndarray) -> float:
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)

    blur_score = _clamp((cv2.Laplacian(gray, cv2.CV_64F).var() - 35.0) / 115.0)
    contrast_score = _clamp((gray.std() - 22.0) / 42.0)
    exposure_score = _clamp(1.0 - (abs(float(gray.mean()) - 128.0) / 118.0))
    saturation_score = _clamp((float(hsv[:, :, 1].mean()) - 18.0) / 45.0)

    edges = cv2.Canny(gray, 80, 160)
    edge_ratio = float(np.count_nonzero(edges)) / edges.size
    texture_score = _range_score(edge_ratio, 0.025, 0.19)

    face_ratio = (face.shape[0] * face.shape[1]) / (frame.shape[0] * frame.shape[1])
    size_score = _range_score(face_ratio, 0.035, 0.7)

    return float(
        (0.24 * blur_score) + (0.2 * contrast_score) + (0.18 * exposure_score) +
        (0.14 * texture_score) + (0.14 * saturation_score) + (0.1 * size_score)
    )


def _video_liveness_score(path: str) -> float:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return 0.0
    faces, eye_counts = [], []
    try:
        for frame in _sample_frames(cap):
            face_box = _largest_face_box(frame)
            if not face_box:
                continue
            x, y, w, h = face_box
            face = frame[y:y+h, x:x+w]
            faces.append((x + w/2, y + h/2, w*h, _image_liveness_score(frame, face)))
            eye_counts.append(_count_eyes(face))
    finally:
        cap.release()

    if not faces:
        return 0.0
    image_score = float(np.mean([f[3] for f in faces]))
    if len(faces) < 3:
        return image_score

    centers = np.array([(f[0], f[1]) for f in faces], dtype=np.float32)
    areas = np.array([f[2] for f in faces], dtype=np.float32)
    motion = float(np.linalg.norm(np.std(centers, axis=0))) / 12.0
    area_motion = float(np.std(areas) / max(np.mean(areas), 1.0)) * 5.0
    motion_score = _clamp(max(motion, area_motion))
    eye_variation = 1.0 if len(set(eye_counts)) > 1 else 0.35

    return float((0.68 * image_score) + (0.22 * motion_score) + (0.1 * eye_variation))


# Utilities 
def _crop_largest_face(frame: np.ndarray) -> Optional[np.ndarray]:
    small, scale = _resize_for_scan(frame)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(45, 45))
    if not faces:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2]*b[3])
    x, y, w, h = int(x/scale), int(y/scale), int(w/scale), int(h/scale)
    pad = int(max(w, h) * 0.18)
    y1, y2 = max(0, y-pad), min(frame.shape[0], y+h+pad)
    x1, x2 = max(0, x-pad), min(frame.shape[1], x+w+pad)
    return frame[y1:y2, x1:x2]

def _largest_face_box(frame: np.ndarray) -> Optional[tuple]:
    small, scale = _resize_for_scan(frame)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(45, 45))
    if not faces:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2]*b[3])
    return int(x/scale), int(y/scale), int(w/scale), int(h/scale)


def _count_eyes(face: np.ndarray) -> int:
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    upper = gray[:gray.shape[0]//2, :]
    eyes = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_eye.xml")).detectMultiScale(
        upper, scaleFactor=1.1, minNeighbors=4, minSize=(12, 12)
    )
    return min(len(eyes), 2)


def _sample_frames(cap: cv2.VideoCapture, count: int = VIDEO_SAMPLE_FRAMES):
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or count
    step = max(1, total // count)
    idx = 0
    for _ in range(count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
        idx += step


def _resize_for_scan(frame: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= MAX_SCAN_SIZE:
        return frame, 1.0
    scale = MAX_SCAN_SIZE / longest
    return cv2.resize(frame, (int(w*scale), int(h*scale)), cv2.INTER_AREA), scale


def _is_video(path: str) -> bool:
    return Path(path).suffix.lower() in {".avi", ".mov", ".mp4", ".m4v", ".mkv", ".webm"}


def _clamp(v: float) -> float:
    return float(max(0.0, min(1.0, v)))

def _range_score(val: float, low: float, high: float) -> float:
    if val < low:
        return _clamp(val / low)
    if val > high:
        return _clamp(1.0 - ((val - high) / high))
    return 1.0


# Example Usage 
if __name__ == "__main__":
    agent = FaceMatchAgent()
    
    # Test 1: Face match only
    result = agent.verify_faces("aadhaar_face.jpg", "selfie.jpg")
    print("\n===== FACE MATCH =====\n", result)
    
    # Test 2: With liveness
    result = agent.verify_with_liveness("aadhaar_face.jpg", "selfie.mp4")
    print("\n===== WITH LIVENESS =====\n", result)