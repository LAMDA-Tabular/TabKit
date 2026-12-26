"""Differentiate a predicted class probability with respect to query features."""

import argparse

import pandas as pd
import torch
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import tabkit as tk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Kumo-Small")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    base = tk.AutoModel.from_name(args.model, task="classification", device=args.device)
    model = base.recipe.for_tensor_query().build()

    x, y = load_wine(return_X_y=True, as_frame=True)
    x_train, x_test, y_train, _ = train_test_split(x, y, stratify=y, random_state=42)
    # Derivatives are per training-set standard deviation of each feature.
    scaler = StandardScaler().fit(x_train)
    model.fit(scaler.transform(x_train), y_train)
    query = torch.tensor(scaler.transform(x_test), dtype=torch.float32, requires_grad=True)

    # Examine the least confident prediction while holding the fitted context fixed.
    result = model.predict_tensor(query)
    confidence, classes = result.scores.max(dim=1)
    row = confidence.argmin().item()
    (gradient,) = torch.autograd.grad(confidence[row], query)
    sensitivity = pd.Series(gradient[row].detach().cpu().numpy(), index=x.columns)
    label = result.classes[classes[row].item()]
    print(f"Row {x_test.index[row]}, class {label}, p={confidence[row].item():.3f}")
    print(sensitivity.sort_values(key=abs, ascending=False).head())


if __name__ == "__main__":
    main()
