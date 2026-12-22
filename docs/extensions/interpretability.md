# Interpretability

Use [`tabkit.explain`](../../src/tabkit/explain/) for feature selection, partial dependence, Shapley values and [grouped permutation importance](grouped-permutation-importance.md). Use [attention readouts](#attention-to-support-rows) to inspect the relationship between queries and support rows.

For plotting, shapiq and SHAP, run `python -m pip install 'tfmkit[interpretability]'`. Feature selection and decoder weight extraction work with the base package and the model's dependencies.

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
display = partial_dependence_plots(model, dev, [2], target_class=1, kind="both")
explainer = get_shapiq_explainer(model, dev, class_index=1)
explanation = shapiq_to_shap_explanation(explainer, query.iloc[:2], budget=16)
print(explanation.values, explanation.base_values)

interactions = get_shapiq_explainer(
    model, dev, index="k-SII", max_order=2, class_index=1,
)
print(interactions.explain(x=query.iloc[0].to_numpy(), budget=16)[(2, 3)])
```

| Method | How to read the result |
|---|---|
| Feature selection | The same folds select features and report scores. Use a separate holdout or nested cross-validation to estimate performance. For custom folds, use disjoint nonnegative positions or full-length Boolean masks. |
| Partial dependence | Curves average over rows. Use `kind="both"` to include individual curves. For multiclass plots, `target_class` is a label. Binary plots use the second fitted label. |
| Shapley values | Keep numerical columns in fitted order. `class_index` is a position in `classes_`. It defaults to 1 for binary tasks. Supply it for multiclass tasks and omit it for regression. |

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
