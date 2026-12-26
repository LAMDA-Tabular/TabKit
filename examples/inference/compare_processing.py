"""Change one preprocessing or pooling choice at a time across model families."""

import argparse

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

import tabkit as tk


def smooth(values, *, kind):
    """Mix 1% uniform probability into each row after pooling."""
    if kind == "probabilities":
        return 0.99 * values + 0.01 / values.shape[1]
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["Kumo-Small", "TabICLv2"])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    # Turn a numeric measurement into a category and simulate missing readings.
    x, y = load_wine(return_X_y=True, as_frame=True)
    x["color"] = pd.cut(
        x.pop("color_intensity"), [0, 3, 6, float("inf")], labels=["pale", "medium", "deep"]
    )
    x.loc[x.index[::7], "alcohol"] = float("nan")
    x_train, x_val, y_train, y_val = train_test_split(x, y, stratify=y, random_state=42)

    tk.register_output_transform("smooth", smooth)
    family = tk.ProcessingRecipe(
        feature_steps=tk.Dispatch(numerical="impute_median", categorical="one_hot"),
        output=tk.PostprocessingConfig(average_logits=True, temperature=1.0),
    )
    base = family.with_transforms("identity", "power", source="shared")
    variants = {
        "family views": family,
        "shared baseline": base,
        "power → rank Gaussian": base.with_transforms("identity", "rank_gaussian"),
        "average probabilities": base.with_output(average_logits=False),
        "temperature 1.5": base.with_output(temperature=1.5),
        "custom smoothing": base.append("output", "smooth"),
    }

    # Every fit selects the same support rows and learns its own statistics on them.
    selector = tk.StratifiedContext(size=96, seed=42)
    for name in args.models:
        for label, recipe in variants.items():
            model = tk.AutoModel.from_name(
                name,
                task="classification",
                processing=recipe,
                context_selector=selector,
                num_estimators=2,
                seed=42,
                device=args.device,
            )
            model.fit(x_train, y_train)
            probabilities = model.predict_proba(x_val)
            loss = log_loss(y_val, probabilities, labels=model.classes_)
            source = model.recipe.processing["view_source"]
            print(f"{name:16} {label:24} views={source}  validation log loss={loss:.4f}")
            model.clear()


if __name__ == "__main__":
    main()
