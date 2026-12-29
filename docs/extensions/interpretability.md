# Interpretability

Use `tk.analyze` to explore one fitted model and a batch of queries. The individual functions live in [`tabkit.explain`](../../src/tabkit/explain/).

Follow the [Explain a prediction notebook](../../examples/notebooks/interpretability.ipynb) to investigate an Iris misclassification. Read a SHAP waterfall and test whether the training flower with the most attention has the largest effect when removed.

To run the Kumo-Small examples with plotting, shapiq and SHAP, install from the repository root with `python -m pip install -e '.[kumo,interpretability]'`. Feature selection and decoder weight extraction only require the base package and the model's dependencies.

## From a batch to one prediction

This example uses [Kumo-Small](README.md#run-the-examples) on CPU. Which feature group matters most on the held-out rows? How does the probability of class 2 change for one flower?

```python
import tabkit as tk
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True, as_frame=True)
train, query, labels, truth = train_test_split(X, y, stratify=y, random_state=42)
model = tk.AutoModel.from_name(
    "Kumo-Small", task="classification", device="cpu", num_estimators=2, cache_context=True
).fit(train, labels)

batch = tk.analyze(model, query, class_label=2)
print(batch.uncertainty(truth).metrics)
print(batch.label_quality(truth).nsmallest(3, "quality"))
groups = {"sepal": X.columns[:2], "petal": X.columns[2:]}
print(batch.feature_importance(truth, groups=groups, random_state=7).to_frame())

row = batch.row(0)
print(row.predictions.probabilities)
curve = row.feature_response("petal length (cm)", values=[2.5, 4.0, 5.5])
print(curve.to_frame())
print(row.support_attention(top_k=3))
```

`row(i)` uses zero-based positions. In support rankings and deletion reports, `query_position` refers to the original batch and `context_position` to the fit table. Address features by label for DataFrames and by position for arrays. Use the original `class_label` for curves, Shapley values and support deletions. Binary classifiers default to `classes_[1]`. Select a label for multiclass effects and omit it for regression. Metrics and permutation importance evaluate the whole prediction.

| Request | Result and cost |
|---|---|
| `batch.predictions`, `batch.uncertainty(truth)`, `batch.label_quality(truth)` | Share one prediction. Point-only regressors return a vector. [Reports](prediction-tools.md) use original target units. |
| `batch.members()`, `batch.member_disagreement()` | Share a member readout. Call `members()` first to reuse its final class probabilities. See [member scales](../predictions.md#inspect-ensemble-members). |
| `batch.embeddings(layer=-1)`, `batch.attention(layer="last_icl")` | Each distinct readout can require a forward pass. Attention has one column per support row. Use a small query batch. |
| `batch.feature_importance(truth)` | [Permutation score drops](grouped-permutation-importance.md) for individual columns or groups. Defaults to negative log loss or negative MAE. Each repeat scores one shuffled batch per group. |
| `batch.partial_dependence(feature)` | One prediction request per grid value. Inspect `.average` and `.individual` or call `.plot(individual=True)`. |
| `row.feature_effects(background=train, budget=16)` | First-order Shapley values via shapiq. Use `.to_frame()` or `.to_shap()`. `shapley()` is an alias. |
| `row.context_influence(train, labels, positions=[0, 2])` | [Support deletions](context-tools.md#explain-individual-support-rows) fit fresh clones for the baseline and each valid deletion. Attention weights alone do not measure this change. |

Creating the analysis copies the query table. It computes predictions and readouts on demand. Selecting a row reuses available batch results. Perturbations and refits run each time. Keep the model fixed, treat returned arrays as read-only and call `batch.clear_cache()` to release cached results. Start a new analysis after refitting.

## Feature selection, partial dependence and Shapley values

This CPU example uses the optional dependencies. Use development data for feature selection and representative background rows for Shapley values. Keep final evaluation data separate.

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from tabkit.explain import (
    feature_selection, partial_dependence_plots,
    get_shapiq_explainer, shapiq_to_shap_explanation,
)

X, y = load_iris(return_X_y=True, as_frame=True)
dev, query, labels, _ = train_test_split(X, y, stratify=y, random_state=42)
base = LogisticRegression(max_iter=500)
selected = feature_selection(base, dev, labels, 2, cv=3)
print(selected.selected_names, selected.baseline_score_mean, selected.selected_score_mean)

model = base.fit(dev, labels)
display = partial_dependence_plots(model, dev, [2], class_label=1, kind="both")
explainer = get_shapiq_explainer(model, dev, class_label=1)
explanation = shapiq_to_shap_explanation(explainer, query.iloc[:2], budget=16)
print(explanation.values, explanation.base_values)

interactions = get_shapiq_explainer(
    model, dev, index="k-SII", max_order=2, class_label=1,
)
print(interactions.explain(x=query.iloc[0].to_numpy(), budget=16)[(2, 3)])
```

| Method | How to read the result |
|---|---|
| Feature selection | The same folds select features and report scores. Use a separate holdout or nested cross-validation to estimate performance. For custom folds, use disjoint nonnegative positions or full-length Boolean masks. |
| Partial dependence | The sklearn plotting helper uses the second fitted binary label. Use `tabkit.explain.partial_dependence` for numerical results or either binary label. |
| Shapley values | Keep finite numerical columns in fitted order. Pass a label from `model.classes_` as `class_label`, including for integer labels. |

Feature selection fits many clones on column subsets. Start with one ensemble member. Exact Shapley enumeration costs 2ⁿ evaluations for n features. Use the SHAP bridge for first-order values and shapiq for higher-order interactions.

Choose how to replace omitted features. The default uses a fixed background value. `imputer="marginal"` samples background rows. Use `"infinity"` only if the model treats positive infinity as missing. With `imputer="refit", labels=labels`, each subset gets a new fit and the empty subset uses the mean background prediction of the full model. These choices affect attribution and do not establish causality.

## Training-row votes with TabPFN 3 and 3.5

Use a fitted TabPFN-3 or TabPFN-3.5 classifier with a cached context, the original training labels and a small query batch.

```python
from tabkit.explain import (
    get_decoder_readout, class_vote, plot_decoder_readout,
)

weights, rows = get_decoder_readout(classifier, X_query)
votes, labels = class_vote(weights, y_train[rows], classifier.classes_)
figure = plot_decoder_readout(
    weights, [0], X_train[rows], X_query, y_train[rows], top_k=10,
)
```

The example uses NumPy arrays. For pandas, select rows with `.iloc[rows]`. The plot projects numeric features onto two principal components. Votes can differ from final probabilities because the readout precedes clamping, temperature scaling and pooling.

`classifier.get_attention_readout(X_query, layer="decoder")` returns the same pair across batches. All members must share the same support rows. Keep queries small because extraction materializes each head's attention over the support set.

## Attention to support rows

This example uses [Kumo-Small](README.md#run-the-examples) on CPU. Each column of `weights` corresponds to the training row at the same offset in `positions`.

```python
import tabkit as tk
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True)
model = tk.AutoModel.from_name("Kumo-Small", task="regression", device="cpu")
model.fit(X[:-3], y[:-3])
weights, positions = model.get_attention_readout(X[-3:])
print(positions[weights.argmax(axis=1)])
```

Omit `layer` to select `decoder` when available or `last_icl` otherwise. Use `requires="decoder_readout"` or `requires="last_icl_readout"` to select one interpretation. Inspect `tk.model_info(name)["native"]["attention_readouts"]` for the supported tasks.

| Site | Families | Interpretation |
|---|---|---|
| `decoder` | TabPFN-3, TabPFN-3.5, LightPFN, LightPFN-2 and TabSil-1.5 classifiers | Support weights used for label voting |
| `last_icl` | Causilo, Causilo-1.5, EXAONE-Tabular-1.5, Inpriora, Kumo, Lattice, LightPFN, Seldon, TabAbax, TabDPT, TabFM, TabH2O, TabICL, TabICLv2, TabPFN-3, TabPFN-3.5, TabSil-1.5, TabSwift and Xiaomi-TabLDM | Final ICL attention, averaged over query heads after the layer's scaling |

For models with `last_icl`, pass `layer=0` for the first ICL block or `layer=-1` for the last. The positions always refer to labeled rows in the fit table. For LightPFN, TabSwift and TabDPT variants with learned prefix tokens, each head's weights are conditional on attending to a labeled row. TabKit excludes the prefix before normalizing and averaging the heads.

For `last_icl`, use unmasked SDPA with a cached fit and aligned support rows. The readout recomputes attention probabilities in float32. TabPFN-3 and 3.5 expose both sites for classification and `last_icl` for regression. They use the query and key tensors passed to SDPA, including any folded cache scales. Other families may require unquantized keys.

Only decoder weights represent label votes. LightPFN-2 reports the primary multiclass ensemble before its binary calibration heads. Set `average_over_estimators=False` to keep the member axis. The result size grows with both table lengths, so select a small query sample for large contexts.

[All extensions](README.md)
