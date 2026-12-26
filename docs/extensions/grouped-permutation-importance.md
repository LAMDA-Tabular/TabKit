# Grouped permutation importance

How much does a model rely on a group of related features? The function
`grouped_permutation_importance` measures the drop in a held-out score
when you shuffle those features together. Each column in the group uses
the same row permutation, so values that occurred together stay together.

## Define groups and scores

- For a DataFrame, specify column labels. If the targets are a pandas Series
  or DataFrame, their index must match the feature index in the same order.
- For an array, use zero-based column positions.
- Pass a function `scoring(estimator, X, y)` that returns a finite scalar.
  Higher scores must indicate better performance. Treat the inputs as read-only.

## Classification and regression examples

Follow the [setup instructions](README.md#run-the-examples) to install
Kumo-Small. The examples negate log loss for classification and mean
squared error for regression so that higher scores are better.

```python
import tabkit as tk
from sklearn.datasets import load_diabetes, load_iris
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import train_test_split
from tabkit.explain import grouped_permutation_importance


def classification_score(model, X, y):
    return -log_loss(y, model.predict_proba(X), labels=model.classes_)


def regression_score(model, X, y):
    return -mean_squared_error(y, model.predict(X))


X, y = load_iris(return_X_y=True, as_frame=True)
X_fit, X_eval, y_fit, y_eval = train_test_split(X, y, stratify=y, random_state=42)
clf = tk.AutoModelForTabClassification.from_name("Kumo-Small", device="cpu", num_estimators=1, random_state=42)
clf.fit(X_fit, y_fit)
importance = grouped_permutation_importance(
    clf, X_eval, y_eval,
    groups={
        "sepal": ["sepal length (cm)", "sepal width (cm)"],
        "petal": ["petal length (cm)", "petal width (cm)"],
    },
    scoring=classification_score, n_repeats=5, random_state=42,
)
print(dict(zip(importance.group_names, importance.importances_mean)))

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_fit, X_eval, y_fit, y_eval = train_test_split(X, y, random_state=42)
reg = tk.AutoModelForTabRegression.from_name("Kumo-Small", device="cpu", num_estimators=1, random_state=42)
reg.fit(X_fit, y_fit)
importance = grouped_permutation_importance(
    reg, X_eval, y_eval,
    groups={"body": ["bmi", "bp"], "serum": ["s1", "s2", "s3", "s4", "s5", "s6"]},
    scoring=regression_score, n_repeats=5, random_state=42,
)
print(dict(zip(importance.group_names, importance.importances_mean)))
```

## Interpret the results

A larger positive score drop indicates greater reliance on that group for
the evaluation rows. A negative value means the score improved after
shuffling.

| Result | Meaning |
|---|---|
| `group_names` | Group names in input order |
| `baseline_score` | Score on the original evaluation rows |
| `importances` | Baseline score minus shuffled score, with shape `(n_groups, n_repeats)` |
| `importances_mean` | Mean score drop for each group |
| `importances_std` | Standard deviation across permutations of the same evaluation rows |

Each group starts from the original table. All groups use the same row
permutation within a repeat. Groups can overlap, so avoid adding their
importance scores together. Set `random_state` to reproduce the permutations.

## Scoring cost

The function reuses the fitted model and calls the scorer
`1 + n_groups * n_repeats` times. Each example above makes 11 calls.
For large tables, consider starting with a representative subset of the
held-out rows.

[All extensions](README.md)
