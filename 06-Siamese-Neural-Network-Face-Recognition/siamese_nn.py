"""
siamese_nn.py
Builds, trains, evaluates and saves the Siamese Neural Network (Tasks 4 and 5).

Run:   python siamese_nn.py                (10 epochs, batch size 128)
       python siamese_nn.py --epochs 20
Outputs (models/ and outputs/):
  models/siamese_nn.h5        trained Siamese model
  models/embedding_model.h5   shared CNN only (backup)
  models/threshold.json       decision threshold chosen on the VALIDATION pairs
  outputs/*.png, *.txt        training curves, threshold sweep, distance histogram, model summary
"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # save figures to files, no pop-up windows
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Lambda
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import confusion_matrix, classification_report

from config import (MODEL_PATH, EMBEDDING_MODEL_PATH, THRESHOLD_PATH, MODELS_DIR, OUTPUT_DIR,
                    INPUT_SHAPE, RANDOM_SEED, MARGIN)
from utils import (get_data, create_pairs, create_shared_network, euclidean_distance,
                   contrastive_loss, accuracy)


def build_siamese_model(input_shape=INPUT_SHAPE):
    """Two inputs -> the SAME CNN (shared weights) -> two embeddings -> Euclidean distance."""
    base_network = create_shared_network(input_shape)
    input_a = Input(shape=input_shape, name="input_a")
    input_b = Input(shape=input_shape, name="input_b")
    feat_a = base_network(input_a)
    feat_b = base_network(input_b)
    distance = Lambda(euclidean_distance, output_shape=(1,), name="distance")([feat_a, feat_b])
    return Model(inputs=[input_a, input_b], outputs=distance, name="siamese_network")


def count_trainable(model):
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


def select_threshold(distances, labels, grid=None):
    """Pick the distance threshold (distance < t  => same person) with the best accuracy."""
    grid = np.arange(0.0, 2.001, 0.01) if grid is None else grid
    accs = np.array([np.mean((distances < t).astype(int) == labels) for t in grid])
    best = np.where(accs == accs.max())[0]
    k = best[len(best) // 2]                      # middle of the best plateau
    return float(grid[k]), float(accs[k]), grid, accs


def plot_history(history, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history.history["loss"], label="train")
    ax[0].plot(history.history["val_loss"], label="validation")
    ax[0].set_title("Contrastive loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history.history["accuracy"], label="train")
    ax[1].plot(history.history["val_accuracy"], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--n-train", type=int, default=30, help="identities used for training")
    parser.add_argument("--n-val", type=int, default=5, help="identities used for validation")
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    # ---- data -----------------------------------------------------------
    (x_tr, y_tr), (x_val, y_val), (x_te, y_te) = get_data(n_train=args.n_train, n_val=args.n_val)
    tr_pairs, tr_labels = create_pairs(x_tr, y_tr, seed=1)
    val_pairs, val_labels = create_pairs(x_val, y_val, seed=2)
    te_pairs, te_labels = create_pairs(x_te, y_te, seed=3)
    print(f"Pairs -> train {len(tr_pairs)}, validation {len(val_pairs)}, test {len(te_pairs)} "
          f"(positives = negatives)")

    # ---- model ----------------------------------------------------------
    shared = create_shared_network()
    shared.summary()
    print("Shared CNN trainable parameters:", f"{count_trainable(shared):,}")

    model = build_siamese_model()
    model.compile(loss=contrastive_loss, optimizer=Adam(), metrics=[accuracy])
    lines = []
    model.summary(print_fn=lines.append)
    print("\n".join(lines))
    print("Siamese model trainable parameters:", f"{count_trainable(model):,}")
    with open(os.path.join(OUTPUT_DIR, "model_summary.txt"), "w") as f:
        f.write("\n".join(lines) + f"\n\nTrainable parameters: {count_trainable(model):,}\n")

    # ---- training -------------------------------------------------------
    history = model.fit([tr_pairs[:, 0], tr_pairs[:, 1]], tr_labels,
                        batch_size=args.batch_size, epochs=args.epochs,
                        validation_data=([val_pairs[:, 0], val_pairs[:, 1]], val_labels))
    with open(os.path.join(OUTPUT_DIR, "training_history.json"), "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)
    plot_history(history, os.path.join(OUTPUT_DIR, "training_curves.png"))

    # ---- save -----------------------------------------------------------
    model.save(MODEL_PATH, include_optimizer=False)
    model.get_layer("shared_cnn").save(EMBEDDING_MODEL_PATH, include_optimizer=False)
    print(f"Saved model -> {MODEL_PATH}")

    # ---- threshold selection on VALIDATION pairs ------------------------
    d_val = model.predict([val_pairs[:, 0], val_pairs[:, 1]], verbose=0).ravel()
    threshold, val_acc, grid, accs = select_threshold(d_val, val_labels)
    print(f"Chosen threshold = {threshold:.2f}  (validation accuracy {val_acc:.3f})")

    plt.figure(figsize=(6, 4))
    plt.plot(grid, accs); plt.axvline(threshold, color="r", linestyle="--", label=f"chosen = {threshold:.2f}")
    plt.xlabel("distance threshold"); plt.ylabel("validation accuracy")
    plt.title("Effect of the similarity threshold"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "threshold_sweep.png"), dpi=150); plt.close()

    # ---- final evaluation on TEST pairs (unseen identities) -------------
    d_te = model.predict([te_pairs[:, 0], te_pairs[:, 1]], verbose=0).ravel()
    pred = (d_te < threshold).astype(int)
    test_acc = float(np.mean(pred == te_labels))
    print(f"\nTEST accuracy (unseen people) at threshold {threshold:.2f}: {test_acc:.3f}")
    print("Confusion matrix [rows=true 0/1, cols=pred 0/1]:\n", confusion_matrix(te_labels, pred))
    print(classification_report(te_labels, pred, target_names=["different", "same"], zero_division=0))

    plt.figure(figsize=(6, 4))
    plt.hist(d_te[te_labels == 1], bins=30, alpha=0.6, label="same person")
    plt.hist(d_te[te_labels == 0], bins=30, alpha=0.6, label="different people")
    plt.axvline(threshold, color="r", linestyle="--", label="threshold")
    plt.xlabel("Euclidean distance"); plt.ylabel("pairs"); plt.title("Test-pair distance distribution")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "distance_histogram.png"), dpi=150); plt.close()

    with open(THRESHOLD_PATH, "w") as f:
        json.dump({"threshold": threshold, "validation_accuracy": val_acc,
                   "test_accuracy": test_acc, "margin": MARGIN, "epochs": args.epochs}, f, indent=2)
    print(f"Saved threshold -> {THRESHOLD_PATH}")


if __name__ == "__main__":
    main()
