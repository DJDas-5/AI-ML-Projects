"""
streamlit_app.py - browser version of the face recognition system (live demo).
Local test:  streamlit run streamlit_app.py
Uses the browser webcam (st.camera_input), the same face_detection / database /
onboarding modules and the trained shared CNN (models/embedding_model.h5).
"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"      # must be set before TensorFlow is imported

import numpy as np
import cv2
import streamlit as st

import database
from config import MODEL_PATH, EMBEDDING_MODEL_PATH
from face_detection import detect_faces, crop_face
from onboarding import register_user
from utils import load_threshold

MIN_PHOTOS = 5
st.set_page_config(page_title="Siamese Face Recognition", page_icon="🙂", layout="centered")


@st.cache_resource(show_spinner="Loading trained model (first run takes a while)...")
def get_recognizer():
    from face_recognition_system import FaceRecognizer
    if os.path.exists(EMBEDDING_MODEL_PATH):
        # load the plain shared CNN directly (no Lambda layer -> most reliable)
        from tensorflow.keras.models import load_model
        rec = FaceRecognizer.__new__(FaceRecognizer)
        rec.embedder = load_model(EMBEDDING_MODEL_PATH, compile=False)
        rec.threshold = load_threshold()
        rec.users = {}
        rec.reload_users()
        return rec
    return FaceRecognizer()


def decode(upload):
    return cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def model_available():
    return os.path.exists(EMBEDDING_MODEL_PATH) or os.path.exists(MODEL_PATH)


# --------------------------------------------------------------------------
st.sidebar.title("Face Recognition")
page = st.sidebar.radio("Menu", ["Home", "Register New User", "Start Face Recognition",
                                 "View Registered Users", "Delete Registered User"])

if not model_available():
    st.error("Trained model not found in models/. Train it with `python siamese_nn.py` and commit "
             "models/embedding_model.h5 and models/threshold.json.")
    st.stop()

# ---------------------------------------------------------------- Home
if page == "Home":
    st.title("Siamese Neural Network Face Recognition")
    st.write("Register your face with your webcam, then verify your identity. "
             "A Siamese CNN turns each face into a 128-number embedding; two faces match when the "
             "Euclidean distance between their embeddings is below a threshold.")
    st.info("Privacy: this is a demo. Your photos are processed on the server and the registered face "
            "crops are kept only until the app restarts. Please register only yourself or people who agree.")
    st.write(f"Registered users: **{len(database.get_all_users())}**")

# ---------------------------------------------------------------- Register
elif page == "Register New User":
    st.header("Register New User")
    ss = st.session_state
    ss.setdefault("reg_faces", [])
    ss.setdefault("reg_n", 0)

    name = st.text_input("Name / ID")
    st.caption(f"Take at least {MIN_PHOTOS} photos. Turn your head slightly between photos.")
    cam = st.camera_input("Take photo", key=f"reg_cam_{ss.reg_n}")
    if cam is not None:
        frame = decode(cam)
        boxes = detect_faces(frame)
        if not boxes:
            st.warning("No face detected - clear the photo and try again (face the camera, good light).")
        elif len(boxes) > 1:
            st.warning("Multiple faces detected - only one person please.")
        else:
            ss.reg_faces.append(crop_face(frame, boxes[0]))
            ss.reg_n += 1
            st.rerun()

    st.write(f"Photos captured: **{len(ss.reg_faces)}**")
    if ss.reg_faces:
        st.image(ss.reg_faces, width=70)
    c1, c2 = st.columns(2)
    if c1.button("Register user", disabled=len(ss.reg_faces) < MIN_PHOTOS or not name.strip()):
        try:
            register_user(name, ss.reg_faces, get_recognizer())
            st.success(f"User '{name.strip()}' registered successfully!")
            ss.reg_faces, ss.reg_n = [], ss.reg_n + 1
        except ValueError as err:
            st.error(str(err))
    if c2.button("Clear photos"):
        ss.reg_faces, ss.reg_n = [], ss.reg_n + 1
        st.rerun()

# ---------------------------------------------------------------- Recognise
elif page == "Start Face Recognition":
    st.header("Face Recognition")
    rec = get_recognizer()
    rec.reload_users()
    rec.threshold = st.sidebar.slider("Distance threshold", 0.05, 3.0, float(load_threshold()), 0.05,
                                      help="Lower = stricter. Raise it if the real user is rejected, "
                                           "lower it if strangers are accepted.")
    cam = st.camera_input("Look at the camera and take a photo", key="rec_cam")
    if cam is not None:
        annotated, results, msg = rec.process_frame(decode(cam))
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        if not results:
            st.warning(msg)
        elif any(r["name"] for r in results):
            st.success(msg)
        else:
            st.error(msg)

# ---------------------------------------------------------------- Users
elif page == "View Registered Users":
    st.header("Registered Users")
    users = database.get_all_users()
    if users:
        st.dataframe([{"ID": u["id"], "Name": u["name"], "Face samples": u["num_embeddings"],
                       "Registered on": u["created_at"]} for u in users], use_container_width=True)
    else:
        st.info("No users registered yet.")

# ---------------------------------------------------------------- Delete
else:
    st.header("Delete Registered User")
    names = [u["name"] for u in database.get_all_users()]
    if not names:
        st.info("No users to delete.")
    else:
        who = st.selectbox("Select user", names)
        if st.button("Delete selected user"):
            database.delete_user(who)
            if "rec" in st.session_state:
                pass
            get_recognizer().reload_users()
            st.success(f"User '{who}' deleted.")
            st.rerun()