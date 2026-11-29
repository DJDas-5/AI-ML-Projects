"""
face_recognition_system.py
Loads the trained Siamese model, extracts embeddings and authenticates faces (Task 8).

Decision rule: for every registered user take the SMALLEST Euclidean distance between the
live face embedding and that user's stored reference embeddings. The user with the smallest
distance is accepted if that distance is below the threshold, otherwise "Unknown User".

Run:  python face_recognition_system.py     (q = quit, + / - = change threshold)
"""
import cv2
import numpy as np

import database
from config import MODEL_PATH
from face_detection import (open_camera, detect_faces, crop_face, preprocess_face, draw_label)
from utils import load_embedding_model, load_threshold

GREEN, RED, YELLOW = (0, 200, 0), (0, 0, 255), (0, 255, 255)


class FaceRecognizer:
    def __init__(self, model_path=MODEL_PATH, threshold=None):
        self.embedder = load_embedding_model(model_path)        # shared CNN of the Siamese model
        self.threshold = load_threshold() if threshold is None else float(threshold)
        self.users = {}
        self.reload_users()

    def reload_users(self):
        """Re-read registered users' embeddings from the database."""
        self.users = database.get_all_embeddings()

    def embed_faces(self, faces):
        """List of uint8 (112, 92) faces -> array (n, 128) of embeddings."""
        batch = np.stack([preprocess_face(f) for f in faces])
        return np.asarray(self.embedder(batch, training=False))

    def identify(self, face):
        """Returns (name or None, best_distance, {name: distance})."""
        if not self.users:
            return None, float("inf"), {}
        emb = self.embed_faces([face])[0]
        dists = {name: float(np.linalg.norm(refs - emb, axis=1).min())
                 for name, refs in self.users.items()}
        best = min(dists, key=dists.get)
        return (best if dists[best] < self.threshold else None), dists[best], dists

    def process_frame(self, frame):
        """Detect, recognise and annotate every face in a BGR frame.
        Returns (annotated_frame, results, message)."""
        annotated = frame.copy()
        boxes = detect_faces(frame)
        if not boxes:
            return annotated, [], "No face detected"
        results = []
        for box in boxes:
            name, dist, _ = self.identify(crop_face(frame, box))
            results.append({"box": box, "name": name, "distance": dist})
            if not self.users:
                draw_label(annotated, box, "No registered users", YELLOW)
            elif name:
                draw_label(annotated, box, f"{name} ({dist:.2f})", GREEN)
            else:
                draw_label(annotated, box, f"Unknown User ({dist:.2f})", RED)

        if not self.users:
            return annotated, results, "No registered users - please register first"
        if len(results) == 1:
            r = results[0]
            msg = (f"Authenticated: {r['name']} (distance {r['distance']:.2f})" if r["name"]
                   else f"Unknown User (distance {r['distance']:.2f})")
        else:
            who = ", ".join(r["name"] or "Unknown" for r in results)
            msg = f"{len(results)} faces detected: {who}"
        return annotated, results, msg


def main():
    recognizer = FaceRecognizer()
    cap = open_camera()
    if not cap.isOpened():
        print("Could not open the webcam. Check CAMERA_INDEX in config.py.")
        return
    print(f"Registered users: {list(recognizer.users) or 'none'} | threshold = {recognizer.threshold:.2f}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        annotated, results, msg = recognizer.process_frame(frame)
        ok_auth = any(r["name"] for r in results)
        cv2.putText(annotated, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    GREEN if ok_auth else (RED if results else YELLOW), 2)
        cv2.putText(annotated, f"threshold {recognizer.threshold:.2f}  (+/- to change, q to quit)",
                    (10, annotated.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("Face Recognition", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in (ord("+"), ord("=")):
            recognizer.threshold += 0.05
        if key in (ord("-"), ord("_")):
            recognizer.threshold = max(0.05, recognizer.threshold - 0.05)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
