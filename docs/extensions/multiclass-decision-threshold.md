# Multiclass decision thresholds

Use `MulticlassDecisionThreshold` with a fitted classifier that exposes
`classes_` and `predict_proba` for three or more classes. This includes
TabKit classifiers, [fitted ensembles](fitted-ensemble.md) and compatible
scikit-learn estimators. For two classes, use the
[binary decision threshold](binary-decision-threshold.md).

The rule divides each probability by its class threshold and picks the
largest score. Smaller thresholds favor a class. For example, probabilities
`[0.55, 0.30, 0.15]` with thresholds `[1, 0.5, 1]` select the second class.
A tie goes to the first class in fitted order among the winners.
`predict_proba` still returns the original probabilities. Use those
probabilities for log loss or [calibration](oof.md).

## Tune on validation rows

This CPU example runs offline. Keep training, validation and test rows
separate. Choose a strategy before evaluating on the test rows.

```python
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from tabkit.decisions import MulticlassDecisionThreshold

X, y = make_classification(
    n_samples=1200, n_classes=3, n_informative=5,
    weights=[0.7, 0.2, 0.1], random_state=7,
)
dev, test, labels, truth = train_test_split(X, y, stratify=y, random_state=7)
train, val, target, valid = train_test_split(
    dev, labels, stratify=labels, random_state=8
)
model = LogisticRegression(max_iter=500).fit(train, target)
rule = MulticlassDecisionThreshold(model)
rule.tune(val, valid, strategy="constrained", max_accuracy_drop=0.005)
print(rule.classes_, rule.thresholds_, rule.best_score_)
print(f1_score(truth, rule.predict(test), average="macro"))
```

| Strategy | Validation objective |
|---|---|
| `ovr` (default) | Tune binary F1 for each class against all other classes. The resulting decisions can lower multiclass macro F1. |
| `joint` | Maximize macro F1 on the final multiclass decisions. |
| `regularized` | Maximize macro F1 minus `regularization` times the mean squared natural log of the thresholds. The default strength is 0.02. Zero gives the joint objective. |
| `constrained` | Maximize macro F1 while limiting the accuracy loss relative to ordinary probability argmax. The default `max_accuracy_drop=0.005` allows half a percentage point on validation rows. The bound need not hold on new rows. |

The one-vs-rest search uses 198 evenly spaced cutoffs from 0.01 to 0.99.
It takes the midpoint of the contiguous region within 0.002 of the first
maximum, favoring an interior point at the edge. The other methods start
from all ones on every call. Each step tries 65 log-spaced divisors from
0.25 to 4 per class and makes the best improving single-class change.
Ties favor higher accuracy, then smaller squared log adjustments. Search
stops after 64 moves or when no single change improves the objective.
A global optimum is not guaranteed.

## Reuse out-of-fold probabilities

As an alternative to the preceding fit, pass a complete classification
[OOFResult](oof.md). This example uses the same development split. The
refitted estimator serves future predictions. Tuning reads the stored
fold predictions without querying that estimator.

```python
import tabkit as tk

oof = tk.oof_predict(
    LogisticRegression(max_iter=500), dev, labels, cv=4, random_state=7, refit=True
)
rule = MulticlassDecisionThreshold(oof.estimator)
rule.tune(oof, labels, strategy="regularized", regularization=0.02)
print(rule.thresholds_)
```

- Supply every fitted class and one label per row, in the same order.
  Named probability columns are aligned by class. Pandas indices must match.
  Partial OOF predictions, masked labels, masked fold IDs and masked
  probabilities are rejected. For validation with a `TabTensor`, pass
  validation rows alone. A joint table with a query suffix is rejected.
- Keep preprocessing, resampling and calibration inside each training fold.
  Split repeated entities together and respect time order when applicable.
  Neither raw arrays nor stored fold IDs prove that training excluded the
  validation rows. Never tune on final test labels or in-sample predictions.
  Use an independent outer split when comparing strategies.
- `tune` returns the rule. `best_score_` is the resulting validation macro F1
  before any penalty. It is a tuning score. Rebuild the rule after refitting
  the classifier or changing its class order.
- To set thresholds manually, pass `thresholds=[1, 0.5, 1]` at construction
  or assign `rule.thresholds`. Use positive finite normal float64 values
  in fitted order or a Series indexed by class. All ones reproduce argmax.
  `thresholds_` returns a copy. Manual assignment clears `best_score_`.

## References

The [one-vs-rest threshold search](https://github.com/PriorLabs/TabPFN/blob/cb5e1aa85d0f94b176b45a9a616809e137bb5b4f/src/tabpfn/inference_tuning.py#L313-L466)
and [class score adjustment](https://github.com/PriorLabs/TabPFN/blob/cb5e1aa85d0f94b176b45a9a616809e137bb5b4f/src/tabpfn/classifier.py)
in TabPFN inspired the `ovr` strategy. TabKit implements the search using
sorted counts. The three joint objectives and their coordinate search are
TabKit implementations.

[All extensions](README.md)
