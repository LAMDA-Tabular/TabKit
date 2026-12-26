"""Compare clean, shifted and gradient-perturbed queries with the same fitted context."""

import argparse

import numpy as np
import torch
from sklearn.datasets import load_wine
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import tabkit as tk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Kumo-Small")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epsilon", type=float, default=0.15, help="In training standard deviations")
    args = parser.parse_args()
    if not np.isfinite(args.epsilon) or args.epsilon < 0:
        parser.error("--epsilon must be finite and nonnegative")

    info = tk.model_info(args.model)
    if "tensor_query" not in info["capabilities_by_task"].get("classification", ()):
        parser.error(f"{args.model} needs differentiable classification queries")
    options = info["native"]["tensor_query_requires"].get("classification", {})
    model = tk.AutoModel.from_name(args.model, task="classification", device=args.device, **options)
    x, y = load_wine(return_X_y=True, as_frame=True)
    train, test, labels, truth = train_test_split(x, y, stratify=y, random_state=42)
    scale = StandardScaler().fit(train)
    model.fit(scale.transform(train), labels)
    clean = torch.tensor(scale.transform(test), dtype=torch.float32)

    # Simulate a fixed upward bias in one sensor, independent of the test labels.
    shifted = clean.clone()
    shifted[:, x.columns.get_loc("alcohol")] += 0.5

    # Use the held-out labels to form one FGSM step on continuous query values.
    query = clean.clone().requires_grad_()
    probabilities = model.predict_tensor(query).probabilities
    indices = np.searchsorted(model.classes_, truth.to_numpy())
    targets = torch.as_tensor(indices, device=probabilities.device)
    loss = -probabilities.gather(1, targets[:, None]).clamp_min(1e-12).log().mean()
    gradient, = torch.autograd.grad(loss, query)
    perturbed = clean + args.epsilon * gradient.sign()
    print(args.model, "view source", model.recipe.processing["view_source"])
    for name, values in [("clean", clean), ("sensor shift", shifted), ("FGSM", perturbed)]:
        scores = model.predict_proba(values)
        accuracy = np.mean(model.classes_[scores.argmax(axis=1)] == truth.to_numpy())
        error = log_loss(truth, scores, labels=model.classes_)
        print(f"{name:14} accuracy={accuracy:.3f}  log loss={error:.4f}")


if __name__ == "__main__":
    main()
