"""check_setup.py - run this first:  python check_setup.py
Verifies that libraries, dataset and webcam are ready."""
import os
import sys

print("Python", sys.version.split()[0])
ok = True
for mod in ["numpy", "cv2", "tensorflow", "matplotlib", "sklearn", "PIL", "tkinter"]:
    try:
        m = __import__(mod)
        print(f"  [OK] {mod} {getattr(m, '__version__', '')}")
    except Exception as e:                       # noqa: BLE001
        ok = False
        print(f"  [MISSING] {mod}: {e}")

from config import DATASET_DIR, MODEL_PATH
try:
    from utils import find_dataset_root
    print("  [OK] dataset found at", find_dataset_root(DATASET_DIR))
except Exception as e:                           # noqa: BLE001
    ok = False
    print("  [MISSING] dataset:", e)
print("  [OK] trained model exists" if os.path.exists(MODEL_PATH)
      else "  [..] trained model not created yet (run: python siamese_nn.py)")

try:
    import cv2
    from face_detection import open_camera, load_cascade
    load_cascade()
    print("  [OK] Haar cascade loaded")
    cap = open_camera()
    print("  [OK] webcam opens" if cap.isOpened() else "  [WARN] webcam could not be opened (try CAMERA_INDEX = 1)")
    cap.release()
except Exception as e:                           # noqa: BLE001
    ok = False
    print("  [ERROR]", e)
print("\nAll good!" if ok else "\nFix the items above, then run again.")
