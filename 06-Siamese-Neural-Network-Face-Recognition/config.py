"""
config.py
Central place for paths and constants shared by every module.
Change values here (e.g. CAMERA_INDEX) instead of editing several files.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- folders -------------------------------------------------------------
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "att_faces")
REGISTERED_DIR = os.path.join(BASE_DIR, "registered_users")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")        # plots / summaries for the report
TEST_DIR = os.path.join(BASE_DIR, "test_cases")

# ---- files ---------------------------------------------------------------
MODEL_PATH = os.path.join(MODELS_DIR, "siamese_nn.h5")
EMBEDDING_MODEL_PATH = os.path.join(MODELS_DIR, "embedding_model.h5")  # backup copy of shared CNN
THRESHOLD_PATH = os.path.join(MODELS_DIR, "threshold.json")
DB_PATH = os.path.join(REGISTERED_DIR, "users.db")

# ---- model / image settings ---------------------------------------------
IMG_HEIGHT = 112
IMG_WIDTH = 92
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 1)
EMBEDDING_DIM = 128
MARGIN = 1.0                 # contrastive-loss margin
DEFAULT_THRESHOLD = 0.5      # used only if models/threshold.json does not exist
RANDOM_SEED = 42

# ---- application settings ------------------------------------------------
CAMERA_INDEX = 0             # try 1 if the wrong / no camera opens
NUM_ENROLL_IMAGES = 10       # face images captured per user
