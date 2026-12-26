# Conditional prediction

`TabConditionalPredictor` treats one column as the target and fits on rows where
that target is observed. Select the other columns with `given`. Keep evaluation
rows out of the reference table, even when you plan to hide the target at query time.

## Predict two columns on Wine

Install the [Kumo extra](README.md#run-the-examples) and run this example on CPU.
The classifier predicts the cultivar and the regressor estimates color intensity.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import tabkit as tk

wine = load_wine(as_frame=True)
data = wine.data.assign(cultivar=wine.target_names[wine.target])
reference, test = train_test_split(data, test_size=12, random_state=42, stratify=data.cultivar)
table = tk.TabConditionalPredictor.from_name("Kumo-Small", reference, device="cpu")
observed = test[["alcohol", "malic_acid", "cultivar"]]

features = ["alcohol", "malic_acid"]
classes = table.predict_distribution(observed, target="cultivar", given=features)
print(classes.labels, classes.log_prob(test.cultivar))

a = table.predict_distribution(observed, target="color_intensity", given=features)
b = table.predict_distribution(observed, target="color_intensity", given=["alcohol", "cultivar"])
pool = tk.mix_distributions([a, b], weights=[0.5, 0.5])
print(pool.mean(), pool.sample(5, random_state=42).shape)  # Five draws for each of 12 rows.
```

## Inputs and outputs

- Named queries need only the conditioning columns. For an array, use the
  reference column order and width. Supply at least one conditioning column.
- By default, nonnumeric and boolean targets use classification. If you specify
  `categorical_columns`, include all categorical columns, including integer codes.
- Use `predict` for labels or point estimates. Check
  `tk.model_info(name)["estimator"]["distribution_tasks"]` before requesting a predictive distribution.
  Unknown class labels have log probability `-inf`. Numerical log densities depend
  on the target units, so compare scores within the same target.
- Mix predictions for the same target and query row order. Class probabilities
  align by label. Numerical mixtures retain the individual distributions.
  Samples have shape `(draws, rows)`.

## Conditional randomization

Does alcohol content help predict the cultivar after accounting for the other measurements?
Continue with the Wine split above. Fit the classifier on the training rows and
estimate the conditional distribution of alcohol using only the measurements.

```python
X = reference.drop(columns="cultivar")
query = test.drop(columns="cultivar")
model = tk.AutoModel.from_name("Kumo-Small", task="classification", device="cpu")
model.fit(X, reference.cultivar)
features = tk.TabConditionalPredictor.from_name("Kumo-Small", X, device="cpu")
law = features.predict_distribution(query, target="alcohol")

def statistic(alcohol):
    pred = model.predict_distribution(query.assign(alcohol=alcohol))
    return pred.log_prob(test.cultivar).mean()

result = tk.conditional_randomization_test(
    query.alcohol, law, statistic, n_resamples=99, random_state=42
)
print(result.statistic, result.pvalue, result.null_distribution.shape)
```

The statistic receives a one-dimensional array in evaluation row order. Keep
other columns, labels and the fitted predictor fixed. Use `alternative="greater"`
for a score or `"less"` for a loss. With B draws the p-value is
`(1 + number of equally or more extreme draws) / (B + 1)`.

This test is approximate with a learned feature distribution. Its calibration
depends on whether the observed and resampled columns are exchangeable under
the null. TabKit distributions draw independently across rows. For a known
conditional law or dependent rows, pass a function `sampler(rng)` in place of
`law` that draws the entire column jointly. Use a separate evaluation split.

## Reuse a context

When the target and conditioning columns stay fixed, prepare the context once and reuse it for later batches. Continue with the Wine data above.

```python
cached = tk.TabConditionalPredictor.from_name("Kumo-Small", reference, cache_context=True, device="cpu")
with cached.prepare_context("color_intensity", given=features) as ctx:
    first = ctx.predict(test[features].iloc[:5])
    second = ctx.predict(test[features].iloc[5:])
```

For details on weighting, quantiles and temperature, see [sampling and mixtures](../predictions.md#sampling-and-mixtures).

[Runnable example](../../examples/research/conditional.py) | [Extensions](README.md)
