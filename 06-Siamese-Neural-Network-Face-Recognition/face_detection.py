"""
face_detection.py
Viola-Jones (Haar cascade) face detection, cropping and preprocessing (Task 6).
This module does NOT need TensorFlow, so it starts instantly.

Run the webcam demo:  python face_detection.py      (q = quit, s = save cropped face)
"""
import os
import cv2
import numpy as np

from config import IMG_HEIGHT, IMG_WIDTH, CAMERA_INDEX, OUTPUT_DIR

_CASCADE = None


def load_cascade():
    """Load the pretrained Haar cascade that ships with OpenCV (cached after first call)."""
    global _CASCADE
    if _CASCADE is None:
        path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        cascade = cv2.CascadeClassifier(path)
        if cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade from {path}")
        _CASCADE = cascade
    return _CASCADE


def open_camera(index=CAMERA_INDEX):
    """Open the webcam (uses DirectShow on Windows, which opens faster and more reliably)."""
    if os.name == "nt":
        return cv2.VideoCapture(index, cv2.CAP_DSHOW)
    return cv2.VideoCapture(index)


def to_gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def detect_faces(frame, scale_factor=1.1, min_neighbors=5, min_size=(80, 80)):
    """Return a list of face boxes (x, y, w, h), largest face first. Empty list = no face."""
    gray = cv2.equalizeHist(to_gray(frame))     # equalisation is used for detection only
    boxes = load_cascade().detectMultiScale(gray, scaleFactor=scale_factor,
                                            minNeighbors=min_neighbors, minSize=min_size)
    boxes = [tuple(int(v) for v in b) for b in boxes]
    return sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)


def crop_face(frame, box, margin=0.15):
    """Crop around a detected box using the 92:112 aspect ratio of the training images,
    then resize to the model input size. Returns a uint8 grayscale (112, 92) image."""
    gray = to_gray(frame)
    H, W = gray.shape
    x, y, w, h = box
    cx, cy = x + w / 2.0, y + h / 2.0
    crop_w = w * (1 + 2 * margin)
    crop_h = crop_w * IMG_HEIGHT / IMG_WIDTH
    x1, x2 = int(max(0, cx - crop_w / 2)), int(min(W, cx + crop_w / 2))
    y1, y2 = int(max(0, cy - crop_h / 2)), int(min(H, cy + crop_h / 2))
    crop = gray[y1:y2, x1:x2]
    return cv2.resize(crop, (IMG_WIDTH, IMG_HEIGHT))


def detect_and_crop(frame):
    """Convenience: returns a list of (box, cropped_face) for every face in the frame."""
    return [(b, crop_face(frame, b)) for b in detect_faces(frame)]


def preprocess_face(face):
    """uint8 (112, 92) face -> float32 (112, 92, 1) in [0, 1] (same as training data)."""
    return (face.astype("float32") / 255.0).reshape(IMG_HEIGHT, IMG_WIDTH, 1)


def draw_label(frame, box, text, color=(0, 200, 0)):
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(frame, text, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def main():
    cap = open_camera()
    if not cap.isOpened():
        print("Could not open the webcam. Check CAMERA_INDEX in config.py.")
        return
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        boxes = detect_faces(frame)
        for b in boxes:
            draw_label(frame, b, "face")
        msg = "No face detected" if not boxes else f"{len(boxes)} face(s) detected"
        cv2.putText(frame, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        face = crop_face(frame, boxes[0]) if boxes else None
        if face is not None:
            cv2.imshow("Cropped face (112x92)", cv2.resize(face, None, fx=2, fy=2))
        cv2.imshow("Face detection - q: quit, s: save crop", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s") and face is not None:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            cv2.imwrite(os.path.join(OUTPUT_DIR, "cropped_face.png"), face)
            print("Saved outputs/cropped_face.png")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
