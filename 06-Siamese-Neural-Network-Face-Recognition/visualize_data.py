"""
visualize_data.py
Creates the figures required for the report (Tasks 1 and 2):
  outputs/preprocessed_samples.png   - pre-processed face images
  outputs/pairs.png                  - 5 positive and 5 negative pairs
Run:  python visualize_data.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUTPUT_DIR
from utils import get_data, create_pairs


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    (x_tr, y_tr), _, _ = get_data()

    # --- pre-processed samples: first image of 10 different people ---
    fig, axes = plt.subplots(2, 5, figsize=(10, 5))
    for ax, label in zip(axes.ravel(), np.unique(y_tr)[:10]):
        ax.imshow(x_tr[np.where(y_tr == label)[0][0]].squeeze(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"person {label}"); ax.axis("off")
    fig.suptitle("Pre-processed images (grayscale, 112x92, normalised)")
    fig.tight_layout(); fig.savefig(os.path.join(OUTPUT_DIR, "preprocessed_samples.png"), dpi=150)
    plt.close(fig)

    # --- positive / negative pairs ---
    pairs, labels = create_pairs(x_tr, y_tr)
    pos = np.where(labels == 1)[0][:5]
    neg = np.where(labels == 0)[0][:5]
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.5))
    for row, (idxs, title) in enumerate([(pos, "Positive (label 1)"), (neg, "Negative (label 0)")]):
        for col, i in enumerate(idxs):
            side_by_side = np.hstack([pairs[i, 0].squeeze(), np.ones((112, 4)), pairs[i, 1].squeeze()])
            axes[row, col].imshow(side_by_side, cmap="gray", vmin=0, vmax=1)
            axes[row, col].set_title(title, fontsize=9); axes[row, col].axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(OUTPUT_DIR, "pairs.png"), dpi=150)
    plt.close(fig)
    print(f"Saved figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
