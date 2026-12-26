# Label quality, uncertainty reports and knowledge distillation

A single set of [out-of-fold predictions](oof.md) can help you prioritize rows
for review and train a smaller student. Use independent test rows to evaluate
the resulting model. These examples run together on CPU without downloads.

## Review labels

`tk.label_quality`, `tk.uncertainty_report` and `tk.paired_comparison` also accept the objects returned by `model.predict_distribution(X)`. Classification probabilities carry their class order. Regression metrics use the reported point prediction. For a fitted model, [`tk.analyze(model, X)`](interpretability.md#from-a-batch-to-one-prediction) shares one set of predictions across reports.

```python
import tabkit as tk
from sklearn.datasets import load_iris
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True, as_frame=True)
train, test, labels, truth = train_test_split(
    X, y, stratify=y, test_size=0.25, random_state=17
)
teacher = ExtraTreesClassifier(n_estimators=50, random_state=7)
oof = tk.oof_predict(teacher, train, labels, cv=3)
review = tk.label_quality(labels, oof)
print(review.nsmallest(5, "quality"))
```

Any TabKit classifier or regressor supported by `oof_predict` can replace
the teacher. The result keeps the original row order. With a DataFrame it
also keeps the index. Inspect low scores first. Rare cases, noisy features
and weak models can all produce low scores even for correctly labeled rows.
Review the source data before changing any labels.

| Task | Method | Meaning of `quality` |
|---|---|---|
| Classification | `margin` (default) | Half of one plus the observed class probability minus the largest competing probability |
| Classification | `self_confidence` | Probability assigned to the observed class |
| Regression | `residual` (default) | For absolute error e and median positive error s, s / (s + e). Exact matches score one. |

These scores rank rows within a table. They do not estimate the probability
that an annotator was correct. The regression result includes `absolute_error`
in the original target units.

## Train a standalone student

```python
from sklearn.linear_model import LogisticRegression

student = tk.distill(LogisticRegression(max_iter=500), train, labels, oof, alpha=0.5)
print(student.predict(test.iloc[:3]))
```

The returned estimator is a fitted clone of the student. Only the student
and its preprocessing are needed for inference. The teacher weight `alpha`
ranges from zero (observed labels) to one (teacher only). Always compare
against the same student fitted on the original targets and check the
teacher checkpoint terms before distributing a student.

For classification, TabKit mixes each one-hot label with its teacher
probabilities. Each positive entry becomes a training example for that class
with the corresponding weight. For weighted cross-entropy this gives the
soft-target loss. Other objectives, bootstrapping, class weights, internal
validation splits and row-count constraints can change the effect of
expansion. Use a student whose `fit` explicitly accepts `sample_weight`.
Fit any student preprocessing on the training rows before expansion.
Set `max_expanded_rows` to limit the number of examples (default one million).
Check memory for up to rows times classes, especially for wide inputs.

For regression the student fits one convex combination of the observed and
predicted target per row. A point regressor only needs a cloneable estimator
with `fit` and `predict`. Keep both targets in the same units.

## Measure uncertainty on held-out rows

```python
report = tk.uncertainty_report(
    truth, student.predict_proba(test), classes=student.classes_, n_bins=5
)
print(report.metrics)
print(report.reliability)
```

Classification reports accuracy, natural log loss with a float64 epsilon
floor, and Brier score summed over classes and averaged over rows.
Reliability bins group the largest predicted probability into equal-width
intervals. Each bin includes its left edge and the final bin includes one.
The absolute difference between mean confidence and accuracy gives the
bin gap. ECE weights each gap by the fraction of rows in its bin. MCE is
the largest gap over occupied bins. Empty bins have count zero and undefined
averages. Compare models using the same rows and bin definitions.

Pass `prediction_sets=` from a [conformal classifier](conformal-prediction.md)
to get coverage, mean size, empty and singleton rates, and a `coverage`
table by set size. Pass the output of `predict_sets()`. A Boolean matrix from
`predict_mask()` encodes membership by column and cannot be used as label sets.
For Boolean classes, pass a list of label collections, one per row.

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from tabkit.uncertainty import ConformalRegressor

Xr, yr = load_diabetes(return_X_y=True)
fit, cal, query = Xr[:300], Xr[300:370], Xr[370:]
targets = yr[:300]
scores = tk.oof_predict(Ridge(alpha=0.1), fit, targets, cv=3)
reg = tk.distill(Ridge(alpha=0.5), fit, targets, scores)
interval = ConformalRegressor(reg, coverage=0.9).calibrate(cal, yr[300:370])
summary = tk.uncertainty_report(
    yr[370:], reg.predict(query), intervals=interval.predict_interval(query)
)
print(summary.metrics, summary.coverage)
```

Regression reports MAE and RMSE. Optional intervals add empirical coverage
with inclusive endpoints and mean width. Width quantiles define at most
`n_bins` groups. Ties stay together. Widths that are constant within endpoint
rounding precision form a single group. Group coverage describes observed rows
and carries no guarantee for future subgroups. Use disjoint rows for fitting,
calibration and final evaluation.

## Supply cached predictions

All three functions accept a complete `OOFResult`, a one-dimensional array
of regression predictions, a probability DataFrame with labeled columns or
a probability matrix with explicit `classes=` in column order. A single
vector always means regression. Supply both probability columns for binary
classification. Keep rows in order. Indexed inputs must match and arrays are
positional. Complete OOF results must cover every row across at least two
folds. For time splits, subset every input to the same covered rows before
passing arrays.

The functions cannot establish how cached predictions were produced.
Use teachers that did not see the corresponding target during fitting,
preprocessing or model selection. Never review or distill in-sample scores
from a teacher fitted on the same labels. If you learn a blend or calibrator
from OOF targets, cross-fit the whole procedure again before using those
outputs to review the same targets.

## References

- [Cleanlab classification](https://github.com/cleanlab/cleanlab/blob/750625747de1b26d8530954f51f0530bd0b51d3c/cleanlab/rank.py#L464-L544)
  motivates self-confidence and normalized margin.
  [Cleanlab regression](https://github.com/cleanlab/cleanlab/blob/750625747de1b26d8530954f51f0530bd0b51d3c/cleanlab/regression/rank.py#L90) motivates ranking by absolute residual.
  TabKit uses its own median-based scaling and leaves review decisions to the caller.
- [TabTune calibration metrics](https://github.com/Lexsi-Labs/TabTune/blob/b784028c95f66d8d6ba28986a67854f527d1559a/tabtune/evaluation/metrics.py#L245) and the
  [TabTune uncertainty report](https://github.com/Lexsi-Labs/TabTune/blob/b784028c95f66d8d6ba28986a67854f527d1559a/tabtune/uncertainty/report.py#L30)
  motivate calibration errors and coverage by prediction set size. TabKit
  evaluates supplied outputs and also groups regression intervals by width.
- [TabTune](https://github.com/Lexsi-Labs/TabTune/blob/b784028c95f66d8d6ba28986a67854f527d1559a/tabtune/distillation/distiller.py#L380) uses
  out-of-fold teacher predictions. [AutoGluon](https://github.com/autogluon/autogluon/blob/2de1564fdd094bdbc2cd168f54608863aa0fe7c3/tabular/src/autogluon/tabular/predictor/predictor.py#L5739)
  supports soft teacher outputs. TabKit accepts predictions directly and uses
  weighted class examples or blended regression targets to train a fresh student.

[All extensions](README.md)
