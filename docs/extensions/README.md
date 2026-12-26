# Extensions

Choose an application below. Each guide includes a runnable example and explains which data and model outputs it needs.

## Prediction and uncertainty

| Goal | Guide | Start with |
|---|---|---|
| Generate out-of-fold predictions, calibrate or blend models | [Out-of-fold learning](oof.md) | Cloneable classifiers or regressors |
| Review labels, report uncertainty or distill a student | [Prediction tools](prediction-tools.md) | Held-out probabilities or point predictions |
| Sample support, explain deletions or compare predictions | [Context tools](context-tools.md) | Training rows, a cloneable estimator or paired outputs |
| Balance a context and restore training class priors | [Imbalanced classification](imbalanced-classification.md) | A labeled training table and a cloneable probability classifier |
| Enforce monotone feature effects | [Monotone prediction](monotone.md) | A cloneable binary probability classifier or point regressor |
| Construct prediction sets or intervals | [Conformal prediction](conformal-prediction.md) | A fitted model and separate calibration rows |
| Test a feature given the other columns | [Conditional randomization](conditional-prediction.md#conditional-randomization) | Held-out rows, a conditional sampler and a fixed statistic |
| Rank the next experiments to run | [Bayesian optimization](../predictions.md#bayesian-optimization) | A regression distribution and candidate rows |
| Adjust a binary decision threshold | [Binary classification](binary-decision-threshold.md) | A fitted classifier and a fixed cutoff or validation labels |
| Tune per-class decisions for macro F1 | [Multiclass classification](multiclass-decision-threshold.md) | A fitted probability classifier and validation rows or out-of-fold predictions |
| Predict more classes than a model supports | [Many-class classification](many-class.md) | A cloneable classifier with `predict_proba` |
| Predict multiple labels or numerical targets | [Multi-output classification and regression](multioutput.md) | A classifier or TabKit regressor and a two-dimensional target table |
| Predict one column given others | [Conditional prediction](conditional-prediction.md) | A reference table and the names of the observed columns |

## Interpretation and data generation

| Goal | Guide | Start with |
|---|---|---|
| Analyze a batch or explain a single prediction | [Interpretability](interpretability.md) | A fitted estimator and query rows, plus background rows for Shapley values |
| Measure reliance on related features | [Grouped permutation importance](grouped-permutation-importance.md) | Feature groups and labeled evaluation rows |
| Impute values, rank outliers or generate mixed data | [Unsupervised learning](unsupervised.md) | A reference table and column predictors |
| Generate numerical rows for each class | [TabEBM](tabebm.md) | A classifier with differentiable binary logits |

## Model ensembles

Combine [fitted classifiers or regressors](fitted-ensemble.md) for the same task. Use a separate validation set to [learn the weights](ensemble-weights.md). At prediction time, [measure disagreement](ensemble-disagreement.md) or [run additional models on selected rows](adaptive-ensemble.md).

## Run the examples

Install the [model extras](../models.md) named in each guide. For the Kumo CPU examples, run `python -m pip install 'tfmkit[kumo]'`. Weights download on first use unless you supply [local files](../inference.md#weights-and-inputs). The [ensemble examples](fitted-ensemble.md#run-the-examples) use the Quickstart installation.

To build a new extension, start with [query embeddings](../predictions.md#query-embeddings), [member scores](../predictions.md#inspect-ensemble-members) or [predictive distributions](../predictions.md#regression-distributions).
