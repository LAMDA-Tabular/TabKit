# Binary decision threshold

Use `BinaryDecisionThreshold` when a binary classifier's default cutoff
misses too many positives or triggers too many false alarms. Set a cutoff
directly or choose one on a held-out validation set. The rule changes only
the predicted labels. It preserves class probabilities and their ranking.
For three or more classes, use [multiclass decision thresholds](multiclass-decision-threshold.md).

## Choose a cutoff on validation data

This CPU example uses scikit-learn and needs no downloads. The same rule
accepts a fitted TabKit classifier or a
[fitted classifier ensemble](fitted-ensemble.md) with two classes.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from tabkit.decisions import BinaryDecisionThreshold

X, target = make_classification(
    n_samples=3000, weights=[0.92, 0.08], random_state=42
)
y = np.where(target == 1, "alert", "normal")
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_fit, X_val, y_fit, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42
)
model = LogisticRegression(max_iter=500).fit(X_fit, y_fit)

# "alert" is the first class here. Select it by label.
manual = BinaryDecisionThreshold(model, threshold=0.3, positive_label="alert")
tuned = BinaryDecisionThreshold(model, positive_label="alert").tune(X_val, y_val)
print("Selected cutoff and validation F1", tuned.threshold_, tuned.best_score_)
for name, rule in [("manual", manual), ("tuned", tuned)]:
    print(name, "test F1", f1_score(y_test, rule.predict(X_test), pos_label="alert"))
np.testing.assert_array_equal(tuned.predict_proba(X_test), model.predict_proba(X_test))
```

Choose the objective before evaluating the test set. For example, replace
the `.tune(X_val, y_val)` call with `.tune(X_val, y_val, beta=2)` to favor
recall, or `.tune(X_val, y_val, metric="balanced_accuracy")` to give both
class recalls equal weight. Use fresh validation rows if you have already
used labels to fit ensemble weights or calibrate probabilities.

## Decision and tuning rules

- The default positive label is `classifier.classes_[1]`. A probability
  **greater than or equal to** the cutoff predicts `positive_label_`.
  At exactly 0.5 this can differ from a classifier that breaks an argmax
  tie in favor of the first class. Predictions use the original labels.
- The default cutoff is 0.5. Set `rule.threshold` to any number in [0, 1]
  to change it manually. `threshold_` reports the active cutoff.
  `best_score_` is the selected validation score, or `None` before tuning
  and after a manual change.
- `tune` returns the same rule. Its default objective is F1, equivalent to
  `metric="f1"` or `metric="fbeta", beta=1`. For F-beta, positive values
  below 1 favor precision and values above 1 favor recall.
- Include both fitted classes in the validation labels. Pass one label per
  row in validation order. Indexed labels must match the input and probability
  indices when available. Exclude test rows before tuning. The rule rejects
  a joint `TabTensor` with a query suffix and masked labels or probabilities.
  It cannot detect training or test rows in an ordinary array.
- Tuning calls `predict_proba` once and evaluates each distinct observed
  positive probability after sorting. Equal probabilities stay together.
  The highest observed cutoff wins a tie. Time is O(n log n) with O(n)
  additional memory for n validation rows.
- The wrapper never refits the classifier. Rebuild it after a refit and
  recheck the cutoff when the model or class balance changes. Evaluate on
  untouched test data. A validation gain may not carry over to new rows.

[All extensions](README.md)
