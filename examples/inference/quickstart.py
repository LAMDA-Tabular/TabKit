"""Switch classifiers on the same held-out rows with AutoModel."""

import argparse

from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

import tabkit as tk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["Kumo-Small", "Lattice-tiny"])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    iris = load_iris(as_frame=True)
    labels = iris.target_names[iris.target]
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data, labels, stratify=labels, random_state=42
    )

    for name in args.models:
        # Keep each model's default preprocessing, ensemble and output aggregation.
        model = tk.AutoModel.from_name(name, task="classification", device=args.device)
        model.fit(x_train, y_train)
        # For labels alone, use model.predict(x_test). Here we want both in one pass.
        probabilities = model.predict_proba(x_test)
        predictions = model.classes_[probabilities.argmax(axis=1)]
        print(f"{name}  accuracy={accuracy_score(y_test, predictions):.3f}")

        row = probabilities.max(axis=1).argmin()
        print(f"Least confident row {x_test.index[row]}, prediction={predictions[row]}")
        for label, probability in zip(model.classes_, probabilities[row], strict=True):
            print(f"  {label:12} {probability:.2%}")
        model.clear()


if __name__ == "__main__":
    main()
