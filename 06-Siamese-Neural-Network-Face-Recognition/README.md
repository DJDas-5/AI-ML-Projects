# Siamese Neural Network Face Recognition (Lab Assignment 06)

## 1. Setup (once)
1. Install **Python 3.10 or 3.11** (tick "Add Python to PATH"). Python 3.12+ will NOT work with TensorFlow 2.15.
2. Open this folder in VS Code (File > Open Folder), then open a terminal (Ctrl+`).
3. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate          # Windows
   source venv/bin/activate       # Mac / Linux
   ```
   (Windows PowerShell error about scripts? run `Set-ExecutionPolicy -Scope Process Bypass` once.)
4. `pip install -r requirements.txt`
   (Linux only: `sudo apt install python3-tk` for the GUI.)
5. In VS Code: Ctrl+Shift+P > **Python: Select Interpreter** > choose the `venv` one.
6. Download the **AT&T / ORL Database of Faces** and extract it so you have
   `dataset/att_faces/s1 ... s40` (each folder = one person, 10 images).
7. `python check_setup.py` - every line should say [OK].

## 2. Run order
| Step | Command | What it does |
|---|---|---|
| 1 | `python visualize_data.py` | Figures for report: pre-processed images, positive/negative pairs -> `outputs/` |
| 2 | `python siamese_nn.py` | Trains 10 epochs (batch 128), saves `models/siamese_nn.h5`, `models/threshold.json`, plots in `outputs/` |
| 3 | `python face_detection.py` | Webcam Viola-Jones demo (q quit, s save crop) |
| 4 | `python onboarding.py --name Alice` | Register a user from the command line (optional, GUI does the same) |
| 5 | `python face_recognition_system.py` | Live recognition (+/- change threshold, q quit) |
| 6 | `python app.py` | **Full GUI**: register, recognise, view, delete users |
| 7 | `python test_cases/run_tests.py` | Automated tests -> `test_cases/test_results.md` |

Options: `python siamese_nn.py --epochs 20`. Training takes a few minutes on CPU.

## 3. Module map
| File | Role |
|---|---|
| `config.py` | paths and constants (image size, camera index, ...) |
| `utils.py` | dataset loading, pair creation, shared CNN, Euclidean distance, contrastive loss, accuracy |
| `siamese_nn.py` | builds/trains/saves the Siamese model, chooses the threshold on validation pairs |
| `face_detection.py` | Haar cascade detection, cropping to 112x92 |
| `onboarding.py` | captures 10 faces, makes embeddings, stores user |
| `face_recognition_system.py` | loads model, compares live face to stored embeddings |
| `database.py` | SQLite storage (`registered_users/users.db`) |
| `app.py` | Tkinter GUI |

## 4. Design notes (useful for the report)
- Identity split: 30 people train, 5 validation (threshold selection), 5 test (never seen).
- Pairs: all same-person combinations are positives (label 1); the same number of random different-person pairs are negatives (label 0).
- Decision rule: distance < threshold means same person. Threshold is chosen on validation pairs, saved in `models/threshold.json`.
- Webcam vs dataset: AT&T images have dark backgrounds and fixed lighting, so webcam distances can be larger. If genuine users are rejected, raise the threshold slider in the GUI (or press `+` in the OpenCV window); if strangers are accepted, lower it. Register in the same lighting you will test in.
- Report screenshots: training plots and summaries are in `outputs/`; take webcam/GUI screenshots yourself (the assignment requires your own). 

## 5. Troubleshooting
- `No module named tensorflow`: wrong interpreter or Python 3.12+. Recreate the venv with 3.10/3.11.
- Webcam not opening: set `CAMERA_INDEX = 1` in `config.py`; close Zoom/Teams/browser tabs using the camera. On macOS allow camera access for VS Code / Terminal.
- `Dataset folder not found`: check `dataset/att_faces/s1/1.pgm` exists.
- `siamese_nn.h5` is ~75 MB because the Dense layer has ~18.7M weights (this follows the layer table in the assignment).
