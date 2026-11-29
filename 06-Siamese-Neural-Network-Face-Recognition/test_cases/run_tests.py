"""
run_tests.py - automated functional tests (no webcam needed).
Run from the project folder:   python test_cases/run_tests.py
Writes test_cases/test_results.md (paste it into your report) and prints a summary.

TC09/TC10 need the trained model (run python siamese_nn.py first).
Webcam-only tests (TC11 live, TC12, demo with real users) are in manual_test_cases.md.
"""
import os
import sys
import shutil
import tempfile
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2

from config import MODEL_PATH, TEST_DIR
from utils import (get_data, create_pairs, create_shared_network,
                   load_threshold)
import database
import face_detection

RESULTS = []
CTX = {}


def case(tc, desc, expected):
    def deco(fn):
        try:
            actual = fn()
            RESULTS.append((tc, desc, expected, actual or "as expected", "Pass"))
        except Exception as e:                      # noqa: BLE001
            if os.environ.get("TEST_DEBUG"):
                traceback.print_exc()
            RESULTS.append((tc, desc, expected, f"{type(e).__name__}: {e}", "Fail"))
        return fn
    return deco


@case("TC01", "Load face dataset", "Images and labels loaded; shape (N,112,92,1); values in [0,1]")
def _():
    (xtr, ytr), (xv, yv), (xte, yte) = get_data(verbose=False)
    CTX.update(xtr=xtr, ytr=ytr, xte=xte, yte=yte, xv=xv, yv=yv)
    assert xtr.ndim == 4 and xtr.shape[1:] == (112, 92, 1) and len(xtr) == len(ytr) > 0
    assert 0.0 <= xtr.min() and xtr.max() <= 1.0
    assert not set(np.unique(ytr)) & set(np.unique(yte)), "train/test identities overlap"
    return f"{len(xtr)} train / {len(xv)} val / {len(xte)} test images, shape {xtr.shape[1:]}"


@case("TC02", "Generate positive pairs", "Both images of every label-1 pair belong to the same person")
def _():
    pairs, labels, idx = create_pairs(CTX["xte"], CTX["yte"], return_indices=True)
    y = CTX["yte"]
    pos = labels == 1
    assert pos.any() and (y[idx[pos, 0]] == y[idx[pos, 1]]).all()
    return f"{int(pos.sum())} positive pairs, all same identity"


@case("TC03", "Generate negative pairs", "Images of every label-0 pair belong to different people")
def _():
    pairs, labels, idx = create_pairs(CTX["xte"], CTX["yte"], return_indices=True)
    y = CTX["yte"]
    neg = labels == 0
    assert neg.any() and (y[idx[neg, 0]] != y[idx[neg, 1]]).all()
    assert int((labels == 1).sum()) == int(neg.sum()), "pairs not balanced"
    return f"{int(neg.sum())} negative pairs, all different identity; balanced with positives"


@case("TC04", "Generate feature vectors", "128-dimensional vector for an input face")
def _():
    net = create_shared_network()
    vec = net.predict(CTX["xte"][:1], verbose=0)
    assert vec.shape == (1, 128)
    return f"vector shape {vec.shape[1:]}"


@case("TC05", "Calculate Euclidean distance", "One distance score per image pair")
def _():
    from siamese_nn import build_siamese_model
    model = build_siamese_model()
    pairs, _ = create_pairs(CTX["xte"], CTX["yte"])
    d = model.predict([pairs[:6, 0], pairs[:6, 1]], verbose=0)
    assert d.shape == (6, 1) and (d >= 0).all()
    CTX["model"] = model
    return f"6 pairs -> output shape {d.shape}"


@case("TC06", "Train Siamese model (1 quick epoch on 128 pairs)", "Loss and accuracy recorded")
def _():
    from tensorflow.keras.optimizers import Adam
    from utils import contrastive_loss, accuracy
    model = CTX["model"]
    model.compile(loss=contrastive_loss, optimizer=Adam(), metrics=[accuracy])
    pairs, labels = create_pairs(CTX["xtr"], CTX["ytr"])
    h = model.fit([pairs[:128, 0], pairs[:128, 1]], labels[:128], batch_size=64, epochs=1, verbose=0)
    assert "loss" in h.history and "accuracy" in h.history
    return f"loss={h.history['loss'][0]:.4f}, accuracy={h.history['accuracy'][0]:.3f}"


@case("TC07", "Detect a face (AT&T image enlarged 3x)", "Face bounding box generated")
def _():
    img = (CTX["xte"][0].squeeze() * 255).astype("uint8")
    big = cv2.resize(img, None, fx=3, fy=3)
    boxes = face_detection.detect_faces(big, min_size=(60, 60))
    assert len(boxes) >= 1, "Haar cascade found no face in this sample image (try webcam test)"
    face = face_detection.crop_face(big, boxes[0])
    assert face.shape == (112, 92)
    return f"{len(boxes)} box(es); crop shape {face.shape}"


@case("TC08", "Register a new user (database + embeddings)", "Reference representation stored and retrievable")
def _():
    tmp = tempfile.mkdtemp()
    database.DB_PATH = os.path.join(tmp, "t.db")
    database.REGISTERED_DIR = tmp
    CTX["tmp"] = tmp
    emb = np.random.rand(5, 128).astype("float32")
    uid = database.add_user("TestUser", emb)
    stored = database.get_all_embeddings()["TestUser"]
    assert stored.shape == (5, 128) and np.allclose(stored, emb, atol=1e-6)
    try:
        database.add_user("testuser", emb)
        raise AssertionError("duplicate name was accepted")
    except ValueError:
        pass
    assert database.delete_user("TestUser") and not database.user_exists("TestUser")
    return f"user id {uid} stored, duplicate rejected, deleted"


def _recognizer_with_two_users():
    from face_recognition_system import FaceRecognizer
    rec = FaceRecognizer()
    tmp = tempfile.mkdtemp()
    database.DB_PATH = os.path.join(tmp, "r.db")
    database.REGISTERED_DIR = tmp
    CTX["tmp2"] = tmp
    uint8 = lambda a: (a.squeeze() * 255).astype("uint8")
    xte, yte = CTX["xte"], CTX["yte"]
    ids = np.unique(yte)
    for k, name in ((0, "PersonA"), (1, "PersonB")):
        imgs = [uint8(xte[i]) for i in np.where(yte == ids[k])[0][:5]]
        database.add_user(name, rec.embed_faces(imgs))
    rec.reload_users()
    return rec, ids, uint8


@case("TC09", "Recognise registered user (unseen test images of PersonA/PersonB)", "User recognised successfully")
def _():
    assert os.path.exists(MODEL_PATH), "train the model first: python siamese_nn.py"
    rec, ids, uint8 = _recognizer_with_two_users()
    CTX["rec"], CTX["ids"], CTX["u8"] = rec, ids, uint8
    xte, yte = CTX["xte"], CTX["yte"]
    out = []
    for k, name in ((0, "PersonA"), (1, "PersonB")):
        img = uint8(xte[np.where(yte == ids[k])[0][7]])        # 8th image: not used for registration
        got, dist, _ = rec.identify(img)
        out.append(f"{name}->{got} (d={dist:.2f})")
        assert got == name, f"expected {name}, got {got} (d={dist:.2f}, threshold={rec.threshold:.2f})"
    return "; ".join(out) + f"; threshold={rec.threshold:.2f}"


@case("TC10", "Test an unknown user (a different, unregistered person)", "Unknown user displayed")
def _():
    rec, ids, uint8 = CTX["rec"], CTX["ids"], CTX["u8"]
    xte, yte = CTX["xte"], CTX["yte"]
    img = uint8(xte[np.where(yte == ids[-1])[0][0]])
    got, dist, _ = rec.identify(img)
    assert got is None, f"unknown person was accepted as {got} (d={dist:.2f})"
    return f"Unknown User (nearest distance {dist:.2f} >= threshold {rec.threshold:.2f})"


@case("TC11", "No face in frame (blank image)", "No face detected / empty result")
def _():
    blank = np.full((480, 640, 3), 127, dtype="uint8")
    assert face_detection.detect_faces(blank) == []
    return "detect_faces returned []"


def main():
    lines = ["| Test Case ID | Test Description | Expected Output | Actual Output | Status |",
             "|---|---|---|---|---|"]
    for r in RESULTS:
        lines.append("| " + " | ".join(str(c).replace("|", "/") for c in r) + " |")
    lines.append("")
    lines.append("TC12 (multiple faces) and live-webcam tests: see manual_test_cases.md")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(TEST_DIR, "test_results.md"), "w") as f:
        f.write(text + "\n")
    for k in ("tmp", "tmp2"):
        if k in CTX:
            shutil.rmtree(CTX[k], ignore_errors=True)
    passed = sum(1 for r in RESULTS if r[-1] == "Pass")
    print(f"\n{passed}/{len(RESULTS)} passed. Saved test_cases/test_results.md")


if __name__ == "__main__":
    main()
