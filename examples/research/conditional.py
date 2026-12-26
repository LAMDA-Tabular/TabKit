"""Switch target columns and sample a missing value on held-out Wine rows."""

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
    args = parser.parse_args()
    tasks = tk.model_info(args.model)["estimator"]["distribution_tasks"]
    if not {"classification", "regression"}.issubset(tasks):
        parser.error("Choose a model with both classification and regression distributions")

    wine = load_wine(as_frame=True)
    columns = ["alcohol", "malic_acid", "color_intensity"]
    data = wine.data[columns].assign(cultivar=wine.target_names[wine.target])
    reference, test = train_test_split(data, test_size=12, stratify=data.cultivar, random_state=42)
    table = tk.TabConditionalPredictor.from_name(args.model, reference, device=args.device)

    # Score the real cultivar, then hide the color intensity and impute it
    # from two sets of observed features. Neither fit sees the test rows.
    observed = test.drop(columns="color_intensity")
    cultivar = table.predict_distribution(observed, target="cultivar", given=columns[:2])
    by_measurements = table.predict_distribution(
        observed, target="color_intensity", given=columns[:2]
    )
    by_cultivar = table.predict_distribution(
        observed, target="color_intensity", given=["alcohol", "cultivar"]
    )
    mixture = tk.mix_distributions([by_measurements, by_cultivar], weights=[0.5, 0.5])
    print(
        pd.DataFrame(
            {
                "cultivar": test.cultivar,
                "class_probability": np.exp(cultivar.log_prob(test.cultivar)),
                "observed_color": test.color_intensity,
                "imputed_mean": mixture.mean(),
                "imputed_draw": mixture.sample(1, temperature=0.8, random_state=42)[0],
            }
        )
        .round(3)
        .head()
    )


if __name__ == "__main__":
    main()
