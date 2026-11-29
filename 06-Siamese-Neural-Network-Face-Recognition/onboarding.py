"""
onboarding.py
Registers a new user: captures several face images from the webcam, creates a 128-d
embedding for each with the trained shared CNN, and stores them (Task 7).

Run:  python onboarding.py --name Alice
"""
import os
import time
import argparse

import cv2

import database
from config import NUM_ENROLL_IMAGES, REGISTERED_DIR
from face_detection import open_camera, detect_faces, crop_face, draw_label


class Enroller:
    """Frame-by-frame face capture. Used by the command line below AND by the GUI (app.py)."""

    def __init__(self, name, num_images=NUM_ENROLL_IMAGES, interval=0.6):
        self.name = name.strip()
        self.num_images = num_images
        self.interval = interval
        self.faces = []
        self._last = 0.0

    @property
    def done(self):
        return len(self.faces) >= self.num_images

    def process_frame(self, frame):
        """Returns (annotated_frame, status_message). Captures a face when exactly one is visible."""
        annotated = frame.copy()
        boxes = detect_faces(frame)
        if not boxes:
            status = "No face detected - look at the camera"
        elif len(boxes) > 1:
            for b in boxes:
                draw_label(annotated, b, "multiple faces", (0, 0, 255))
            status = "Multiple faces - only one person please"
        else:
            draw_label(annotated, boxes[0], self.name, (0, 200, 0))
            status = f"Captured {len(self.faces)}/{self.num_images} - move your head slightly"
            now = time.time()
            if now - self._last >= self.interval and not self.done:
                self.faces.append(crop_face(frame, boxes[0]))
                self._last = now
                status = f"Captured {len(self.faces)}/{self.num_images} - move your head slightly"
        cv2.putText(annotated, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        return annotated, status


def register_user(name, faces, recognizer):
    """Create embeddings for the captured faces, save the images and store the user.
    `recognizer` is a FaceRecognizer. Returns the new user id."""
    name = name.strip()
    if not name:
        raise ValueError("Please enter a name or ID")
    if database.user_exists(name):
        raise ValueError(f"A user named '{name}' is already registered")
    if not faces:
        raise ValueError("No face images were captured")
    embeddings = recognizer.embed_faces(faces)
    folder = database.user_dir(name)
    os.makedirs(folder, exist_ok=True)
    for i, face in enumerate(faces, 1):
        cv2.imwrite(os.path.join(folder, f"face_{i:02d}.png"), face)
    user_id = database.add_user(name, embeddings)
    recognizer.reload_users()
    return user_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="name or ID of the new user")
    parser.add_argument("--num", type=int, default=NUM_ENROLL_IMAGES)
    args = parser.parse_args()

    from face_recognition_system import FaceRecognizer      # loads TensorFlow
    recognizer = FaceRecognizer()
    if database.user_exists(args.name):
        print(f"'{args.name}' is already registered. Delete the user first or choose another name.")
        return
    cap = open_camera()
    if not cap.isOpened():
        print("Could not open the webcam. Check CAMERA_INDEX in config.py.")
        return
    enroller = Enroller(args.name, args.num)
    while not enroller.done:
        ok, frame = cap.read()
        if not ok:
            break
        annotated, _ = enroller.process_frame(cv2.flip(frame, 1))
        cv2.imshow("Registration - press q to cancel", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    if enroller.done:
        uid = register_user(args.name, enroller.faces, recognizer)
        print(f"User '{args.name}' registered successfully (id {uid}, {len(enroller.faces)} face images).")
        print(f"Images saved in {REGISTERED_DIR}")
    else:
        print("Registration cancelled - nothing was saved.")


if __name__ == "__main__":
    main()
