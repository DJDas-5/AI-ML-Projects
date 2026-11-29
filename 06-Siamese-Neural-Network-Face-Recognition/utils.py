"""
utils.py
Dataset loading, preprocessing, pair generation, CNN construction,
Euclidean distance, contrastive loss and accuracy metric.
(Tasks 1, 2, 3 and the loss/metric functions of Task 5)
"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import re
import json
import itertools

import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense

from config import (DATASET_DIR, MODEL_PATH, EMBEDDING_MODEL_PATH, THRESHOLD_PATH,
                    IMG_HEIGHT, IMG_WIDTH, INPUT_SHAPE, EMBEDDING_DIM, MARGIN,
                    DEFAULT_THRESHOLD, RANDOM_SEED)

IMG_EXTENSIONS = (".pgm", ".png", ".jpg", ".jpeg", ".bmp")


# =========================================================================
# Task 1 - Dataset preparation and preprocessing
# =========================================================================
def find_dataset_root(path=DATASET_DIR):
    """Return the folder that directly contains the person folders (s1, s2, ...).

    Works even if the zip was extracted with an extra parent folder."""
    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"Dataset folder not found: {path}\n"
            "Download the AT&T (ORL) faces dataset and extract it so that you have "
            "dataset/att_faces/s1, s2, ... s40")
    for root, dirs, _ in os.walk(path):
        if any(re.fullmatch(r"s\d+", d, re.IGNORECASE) for d in dirs):
            return root
    raise FileNotFoundError(f"No person folders (s1, s2, ...) found inside {path}")


def load_img(path):
    """Load one image as grayscale and resize to (IMG_HEIGHT x IMG_WIDTH). Returns uint8."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Could not read image: {path}")
    return cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))


def img_to_array(img):
    """uint8 (H, W) image -> float32 (H, W, 1) array scaled to [0, 1]."""
    arr = img.astype("float32") / 255.0
    return arr.reshape(IMG_HEIGHT, IMG_WIDTH, 1)


def get_data(data_dir=DATASET_DIR, n_train=30, n_val=5, verbose=True):
    """Load the whole dataset and split it BY IDENTITY.

    Identities 0..n_train-1            -> training set
    next n_val identities              -> validation set (used to choose the threshold)
    remaining identities               -> test set (never seen during training)

    Returns ((x_train, y_train), (x_val, y_val), (x_test, y_test)),
    x has shape (N, 112, 92, 1) in [0, 1], y holds the integer identity label.
    """
    root = find_dataset_root(data_dir)
    folders = sorted([d for d in os.listdir(root)
                      if os.path.isdir(os.path.join(root, d)) and re.fullmatch(r"s\d+", d, re.IGNORECASE)],
                     key=lambda d: int(d[1:]))
    images, labels = [], []
    per_person = []
    for label, folder in enumerate(folders):
        files = sorted(f for f in os.listdir(os.path.join(root, folder))
                       if f.lower().endswith(IMG_EXTENSIONS))
        per_person.append(len(files))
        for f in files:
            images.append(img_to_array(load_img(os.path.join(root, folder, f))))
            labels.append(label)

    x = np.array(images, dtype="float32")
    y = np.array(labels, dtype="int32")
    if verbose:
        print(f"Dataset root          : {root}")
        print(f"Number of individuals : {len(folders)}")
        print(f"Images per individual : min={min(per_person)}, max={max(per_person)}")
        print(f"Total images          : {len(x)}   array shape: {x.shape}")
        print(f"Pixel range           : {x.min():.2f} - {x.max():.2f}")

    if n_train + n_val >= len(folders):
        raise ValueError("n_train + n_val must be smaller than the number of identities")
    train_m = y < n_train
    val_m = (y >= n_train) & (y < n_train + n_val)
    test_m = y >= n_train + n_val
    if verbose:
        print(f"Train: {len(np.unique(y[train_m]))} people / {train_m.sum()} images | "
              f"Val: {len(np.unique(y[val_m]))} people / {val_m.sum()} images | "
              f"Test: {len(np.unique(y[test_m]))} people / {test_m.sum()} images")
    return (x[train_m], y[train_m]), (x[val_m], y[val_m]), (x[test_m], y[test_m])


# =========================================================================
# Task 2 - Positive / negative pair generation
# =========================================================================
def create_pairs(x, y, seed=RANDOM_SEED, return_indices=False):
    """Create a balanced, shuffled set of image pairs.

    Positive pairs (label 1): every combination of two images of the same person.
    Negative pairs (label 0): random images of two different people, same number as positives.

    Returns pairs of shape (N, 2, H, W, 1) and labels of shape (N,) (float32).
    If return_indices=True also returns the (N, 2) array of image indices (for testing).
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("Need at least two identities to create negative pairs")
    by_class = {int(c): np.where(y == c)[0] for c in classes}

    positives = [(int(i), int(j)) for c in by_class
                 for i, j in itertools.combinations(by_class[c], 2)]
    n_pos = len(positives)

    negatives = set()
    while len(negatives) < n_pos:
        c1, c2 = rng.choice(classes, size=2, replace=False)
        i = int(rng.choice(by_class[int(c1)]))
        j = int(rng.choice(by_class[int(c2)]))
        negatives.add((i, j))
    negatives = sorted(negatives)

    idx = np.array(positives + negatives)
    labels = np.array([1] * n_pos + [0] * n_pos, dtype="float32")
    perm = rng.permutation(len(idx))                      # shuffle
    idx, labels = idx[perm], labels[perm]

    pairs = np.stack([x[idx[:, 0]], x[idx[:, 1]]], axis=1)
    if return_indices:
        return pairs, labels, idx
    return pairs, labels


# =========================================================================
# Task 3 - Shared CNN feature extractor
# =========================================================================
def create_shared_network(input_shape=INPUT_SHAPE):
    """CNN used by both branches of the Siamese network -> 128-d embedding."""
    return Sequential([
        Input(shape=input_shape),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D(),
        Conv2D(64, (3, 3), activation="relu"),
        Flatten(),
        Dense(EMBEDDING_DIM, activation="sigmoid"),
    ], name="shared_cnn")


# =========================================================================
# Task 4 / 5 - Distance, loss and accuracy
# =========================================================================
def euclidean_distance(vects):
    """Euclidean distance between two batches of embeddings -> shape (batch, 1)."""
    x, y = vects
    sum_square = tf.reduce_sum(tf.square(x - y), axis=1, keepdims=True)
    return tf.sqrt(tf.maximum(sum_square, K.epsilon()))


def contrastive_loss(y_true, y_pred):
    """L = y * d^2 + (1 - y) * max(margin - d, 0)^2     (y = 1 for same person)"""
    y_true = tf.cast(tf.reshape(y_true, tf.shape(y_pred)), y_pred.dtype)
    positive_term = y_true * tf.square(y_pred)
    negative_term = (1.0 - y_true) * tf.square(tf.maximum(MARGIN - y_pred, 0.0))
    return tf.reduce_mean(positive_term + negative_term)


def accuracy(y_true, y_pred):
    """Pair accuracy: distance < 0.5 is predicted as 'same person'."""
    y_true = tf.cast(tf.reshape(y_true, tf.shape(y_pred)), y_pred.dtype)
    predicted_same = tf.cast(y_pred < 0.5, y_pred.dtype)
    return tf.reduce_mean(tf.cast(tf.equal(y_true, predicted_same), tf.float32))


# =========================================================================
# Model loading helpers (used by recognition / enrolment)
# =========================================================================
def get_custom_objects():
    """Objects Keras needs to re-create the saved Siamese model (it contains a Lambda layer)."""
    return {"euclidean_distance": euclidean_distance, "contrastive_loss": contrastive_loss,
            "accuracy": accuracy, "K": K, "tf": tf}


def load_siamese_model(path=MODEL_PATH):
    return load_model(path, custom_objects=get_custom_objects(), compile=False)


def load_embedding_model(path=MODEL_PATH):
    """Return the trained shared CNN (image -> 128-d vector).

    Primary source: the shared CNN inside siamese_nn.h5.
    Fallback: models/embedding_model.h5 (saved at the end of training)."""
    try:
        return load_siamese_model(path).get_layer("shared_cnn")
    except Exception as err:                              # noqa: BLE001
        if os.path.exists(EMBEDDING_MODEL_PATH):
            print(f"[warn] Could not read shared CNN from {path} ({err}); using embedding_model.h5")
            return load_model(EMBEDDING_MODEL_PATH, compile=False)
        raise


def load_threshold(path=THRESHOLD_PATH):
    if os.path.exists(path):
        with open(path) as f:
            return float(json.load(f)["threshold"])
    return DEFAULT_THRESHOLD
