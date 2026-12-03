import json
import cv2
import numpy as np
from deepface import DeepFace

MODEL_NAME = "ArcFace"
DETECTOR_BACKEND = "yunet"     # Much faster than retinaface on CPU with strong accuracy
STRICT_THRESHOLD = 0.48        # Stricter ArcFace distance cutoff (prevents wrong matches)
MIN_ACCURACY = 80.0            # Minimum accuracy (%) required to mark attendance

# Fast real-time face detector for live video registration preview
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def bytes_to_bgr(file_bytes: bytes, max_width: int = 640) -> np.ndarray:
    """Decodes image bytes and resizes large frames to speed up detection."""
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image file.")
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        img = cv2.resize(img, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    return img

def cosine_distance(vec1: np.ndarray, vec2: np.ndarray) -> float:
    denom = np.linalg.norm(vec1) * np.linalg.norm(vec2)
    if denom == 0:
        return 1.0
    return float(1.0 - np.dot(vec1, vec2) / denom)

def distance_to_accuracy(dist: float, threshold: float = STRICT_THRESHOLD) -> float:
    """
    Maps ArcFace cosine distance to a 0-100% accuracy score:
    - dist <= threshold -> 80% to 100% (Accepted)
    - dist >  threshold -> below 80%   (Rejected)
    """
    if dist <= threshold:
        return round(100.0 - (dist / threshold) * 20.0, 2)
    return round(max(0.0, 80.0 - ((dist - threshold) / (1.0 - threshold)) * 80.0), 2)

def detect_face_live(frame_bgr: np.ndarray):
    """Detects face in a live webcam frame and draws a green rectangle."""
    annotated = frame_bgr.copy()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(annotated, "Face Detected", (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        ok, buf = cv2.imencode(".jpg", frame_bgr)
        jpg_bytes = buf.tobytes() if ok else None
        return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), True, jpg_bytes

    cv2.putText(annotated, "No Face Detected - Look at Camera", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), False, None

def extract_student_embedding(image_bytes_list: list) -> str:
    """Extracts and averages ArcFace embeddings from registration photos."""
    embeddings = []
    for b in image_bytes_list:
        img = bytes_to_bgr(b)
        reps = DeepFace.represent(
            img_path=img,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True,
        )
        if reps:
            embeddings.append(np.array(reps[0]["embedding"], dtype=np.float32))
    if not embeddings:
        raise ValueError("No face detected in the provided image(s).")
    mean_emb = np.mean(embeddings, axis=0)
    return json.dumps(mean_emb.tolist())

def verify_single_student(image_bytes: bytes, stored_embedding_json: str, min_accuracy: float = MIN_ACCURACY):
    """
    Verifies a student's live photo against their registered ArcFace embedding.
    Strictly rejects any match with accuracy < 80%.
    """
    img_bgr = bytes_to_bgr(image_bytes)
    annotated = img_bgr.copy()
    known_emb = np.array(json.loads(stored_embedding_json), dtype=np.float32)

    try:
        reps = DeepFace.represent(
            img_path=img_bgr,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True,
        )
    except Exception:
        return False, 0.0, cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), "No face detected. Look directly at the camera in good lighting."

    if not reps:
        return False, 0.0, cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), "No face detected."

    # Use the largest detected face in the frame
    face_obj = max(reps, key=lambda r: r.get("facial_area", {}).get("w", 0) * r.get("facial_area", {}).get("h", 0))
    area = face_obj.get("facial_area", {})
    x, y, w, h = area.get("x", 0), area.get("y", 0), area.get("w", 0), area.get("h", 0)
    emb = np.array(face_obj["embedding"], dtype=np.float32)

    dist = cosine_distance(emb, known_emb)
    accuracy = distance_to_accuracy(dist)

    if accuracy >= min_accuracy:
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 0), 3)
        cv2.putText(annotated, f"Verified ({accuracy:.1f}%)", (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
        return True, accuracy, cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), f"Face verified ({accuracy:.1f}% accuracy)!"

    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 3)
    cv2.putText(annotated, f"Rejected ({accuracy:.1f}%)", (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return False, accuracy, cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), (
        f"Accuracy is {accuracy:.1f}% (below 80%). Attendance NOT marked."
    )