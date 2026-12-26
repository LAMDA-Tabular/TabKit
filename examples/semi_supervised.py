"""One round of pseudo-labeling with a small labeled set and an untouched test split."""

import argparse

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

import tabkit as tk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Kumo-Small")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float, default=0.95)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1]")

    x, y = load_wine(return_X_y=True, as_frame=True)
    pool, test, targets, truth = train_test_split(x, y, stratify=y, random_state=42)
    labeled, unlabeled, labels, _ = train_test_split(
        pool, targets, train_size=24, stratify=targets, random_state=7
    )
    model = tk.AutoModel.from_name(args.model, task="classification", random_state=42, device=args.device)
    model.fit(labeled, labels)
    probabilities = model.predict_proba(unlabeled)
    keep = probabilities.max(axis=1) >= args.threshold
    pseudo = model.classes_[probabilities[keep].argmax(axis=1)]
    print(f"{args.model} accepted {len(pseudo)}/{len(unlabeled)} unlabeled rows")
    print(f"Labeled only  accuracy={model.score(test, truth):.3f}")
    if len(pseudo):
        # Refit preprocessing and context with the expanded set. Weights stay frozen.
        expanded = pd.concat([labeled, unlabeled.loc[keep]], ignore_index=True)
        model.fit(expanded, np.concatenate([labels.to_numpy(), pseudo]))
        print(f"Pseudo-labels accuracy={model.score(test, truth):.3f}")


if __name__ == "__main__":
    main()
