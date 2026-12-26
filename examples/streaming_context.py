"""Forecast a synthetic stream with fixed, recent and query-specific support rows."""

import argparse

import numpy as np

import tabkit as tk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Kumo-Small")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    # The first feature's effect reverses halfway through the observed stream.
    rng = np.random.default_rng(42)
    x = rng.normal(size=(96, 4))
    slope = np.where(np.arange(len(x)) < 48, 2.0, -2.0)
    y = slope * x[:, 0] + x[:, 1] + rng.normal(scale=0.1, size=len(x))
    window, batch = 24, 6
    options = dict(task="regression", device=args.device, random_state=42, num_estimators=2)
    fixed = tk.AutoModel.from_name(args.model, **options).fit(x[:window], y[:window])
    recent = tk.AutoModel.from_name(args.model, context_selector=tk.RecentContext(window), **options)
    nearest = tk.NearestContext(size=window)
    print("First query    Fixed MAE    Recent MAE    Nearest MAE")
    for start in range(window, len(x), batch):
        query = x[start:start + batch]
        # Only earlier batches have labels. Each distinct neighborhood gets a temporary fit.
        history = tk.TabTask(x[:start], y[:start], query)
        predictions = (
            fixed.predict(query),
            recent.fit(x[:start], y[:start]).predict(query),
            fixed.predict_with_context(history, selector=nearest),
        )
        truth = y[start:start + batch]
        errors = [np.mean(np.abs(p - truth)) for p in predictions]
        print(f"{start:11d} {errors[0]:12.3f} {errors[1]:13.3f} {errors[2]:14.3f}")


if __name__ == "__main__":
    main()
