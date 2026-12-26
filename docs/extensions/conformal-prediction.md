# Conformal prediction

Split conformal prediction turns a fitted classifier's probabilities into
a set of plausible labels for each row. For regression, it returns a
prediction interval for each target value.

Use three disjoint sets of labeled rows. Fit the estimator on the training
set, choose the conformal threshold on the calibration set, and measure
coverage on the test set. Recalibrate whenever you refit the estimator.

## Classification and regression examples

Follow the [setup instructions](README.md#run-the-examples) to install
Kumo-Small. The examples use Iris for classification and Diabetes for
regression. Each example reserves about 60% of the rows for training,
20% for calibration, and 20% for testing.

```python
import tabkit as tk
from sklearn.datasets import load_diabetes, load_iris
from sklearn.model_selection import train_test_split
from tabkit.uncertainty import (
    ConformalClassifier,
    ConformalRegressor,
    interval_metrics,
    prediction_set_metrics,
)


def split(X, y, *, classification=False):
    X_fit, X_hold, y_fit, y_hold = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y if classification else None
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_hold, y_hold, test_size=0.5, random_state=42,
        stratify=y_hold if classification else None,
    )
    return X_fit, X_cal, X_test, y_fit, y_cal, y_test


X, y = load_iris(return_X_y=True, as_frame=True)
X_fit, X_cal, X_test, y_fit, y_cal, y_test = split(X, y, classification=True)
clf = tk.AutoModelForTabClassification.from_name(
    "Kumo-Small", device="cpu", num_estimators=1, random_state=42
)
clf.fit(X_fit, y_fit)
sets = ConformalClassifier(clf, coverage=0.9).calibrate(X_cal, y_cal)
print("Classification", prediction_set_metrics(y_test, sets.predict_sets(X_test)))

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_fit, X_cal, X_test, y_fit, y_cal, y_test = split(X, y)
reg = tk.AutoModelForTabRegression.from_name(
    "Kumo-Small", device="cpu", num_estimators=1, random_state=42
)
reg.fit(X_fit, y_fit)
for method in ("residual", "quantile"):
    intervals = ConformalRegressor(reg, coverage=0.9, method=method).calibrate(X_cal, y_cal)
    print(method, interval_metrics(y_test, intervals.predict_interval(X_test)))
```

## Interpret the results

### Classification

`predict_sets` returns the original class labels for each row. A set can
be empty. For a Boolean matrix, use `predict_mask`. Its columns follow
the order of the calibrator's `classes_`.

`prediction_set_metrics` reports how often the set contains the true label,
the mean set size, and the fractions of empty sets and singletons.

### Regression

| Method | Required estimator output | How the interval is calibrated |
|---|---|---|
| `residual` (default) | Point predictions from `predict`, available even for point-only models such as TabFM | Use absolute residuals to set the radius around each prediction. |
| `quantile` | Quantiles from `predict_distribution` | Widen the equal-tailed interval on the original target scale as needed. |

`predict_interval` returns an array of shape `(n_rows, 2)` with the lower
bound first. `interval_metrics` reports empirical coverage and mean width.

## Coverage assumptions

With `coverage=0.9`, the target is 90% marginal coverage. The observed
fraction on a particular test set can be higher or lower.

The guarantee assumes a fixed model context and row-wise scoring rule,
with exchangeable scores across calibration and future rows. For
classification, future labels must also belong to the fitted classes.
If other queries in the same batch affect a row's prediction, check
whether the resulting scores remain exchangeable.

If the calibration set is too small to reach the requested coverage at a
finite cutoff, the classifier returns all fitted classes and the regressor
raises a `ValueError`.

[All extensions](README.md)
