"""Predict a numeric target and measure the coverage of its central 80% interval."""

import argparse

import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

import tabkit as tk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Kumo-Small")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    x, y = load_diabetes(return_X_y=True, as_frame=True, scaled=False)
    x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=42)
    # Only the support targets are transformed. Predictions use the original units.
    model = tk.AutoModel.from_name(
        args.model, task="regression", device=args.device, target_transform="log1p"
    )
    model.fit(x_train, y_train, categorical_columns=["sex"])
    if not tk.model_info(args.model)["estimator"]["distribution"]:
        print(f"MAE={mean_absolute_error(y_test, model.predict(x_test)):.2f}")
        return

    result = model.predict_distribution(x_test, levels=(0.1, 0.5, 0.9))
    lower, median, upper = result.quantiles.T
    covered = (lower <= y_test) & (y_test <= upper)
    print(
        f"MAE={mean_absolute_error(y_test, result.mean):.2f}  observed coverage={covered.mean():.1%}"
    )
    print(
        pd.DataFrame({"actual": y_test, "q10": lower, "q50": median, "q90": upper}).head().round(1)
    )


if __name__ == "__main__":
    main()
