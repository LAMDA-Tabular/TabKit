# Analyze predictions

Start with a [fitted estimator](inference.md) and [check model support](models.md#find-a-model). Choose the output that matches your question.

| Goal | Method |
|---|---|
| Explore a batch, then inspect a single query | [`tk.analyze`](extensions/interpretability.md#from-a-batch-to-one-prediction) |
| Extract features for a downstream model | [`get_embeddings`](#query-embeddings) |
| See how ensemble members contributed | [`predict_members`](#inspect-ensemble-members) |
| Estimate quantiles, probabilities or densities | [`predict_distribution`](#regression-distributions) |
| Rank experiments by expected improvement or uncertainty | [`acquisition_scores`](#bayesian-optimization) |
| Test a feature given the other columns | [`conditional_randomization_test`](extensions/conditional-prediction.md#conditional-randomization) |
| Predict different columns from one table | [`TabConditionalPredictor`](#conditional-prediction) |
| Change temperature or pooling without a new forward pass | [Classification logits](#classification-logits) |
| Differentiate scores with respect to inputs | [PyTorch interface](pytorch.md) |

## Query embeddings

The example uses the [Wine split](inference.md). For downstream training, extract embeddings **out of fold** so each row's label stays out of its context.

```python
model = tk.AutoModel.from_name("Kumo-Small", task="classification").fit(X_train, y_train)
query = X_val.head()
rows = model.get_embeddings(query)                         # [queries, width]
members = model.get_embeddings(query, return_members=True)  # [members, queries, width]
hidden = model.get_embeddings(query, layer=-2)              # Penultimate ICL block
```

Each call runs a query against the fitted context. By default, `get_embeddings` averages the inputs to the prediction head over members and returns a float32 NumPy array. Set `layer` to a zero-based ICL layer index or count back from −1. Prepared contexts support the same method.

All built-in families expose query rows and ICL hidden states on dense inputs. Fitted SAP-RPT-OSS models use the target token for each row. LightPFN-2 returns its primary ensemble. Constant or hierarchical predictors can raise `NotImplementedError` when the model cannot align members. See [structured outputs](pytorch.md#structured-outputs) for per-feature representations.

## Training embeddings

To inspect labeled support rows, choose one ICL block at fit time. This example saves the last block's outputs on CPU, including the support computations that a cache-only fit can usually skip.

```python
model.check_capabilities("support_embeddings", strict=True)
model.fit(X_train, y_train, support_layer=-1)
states = model.get_embeddings(data_source="train", return_members=True)
print(states.shape)  # [members, support rows, width]
print(model.member_context_indices_[0][:5])
```

The saved float32 array costs `4 × members × rows × width` bytes and is included in fitted snapshots. Ordinary fits skip recording. If support rows or their order differ across members, use `return_members=True`. These states include labels. Use out-of-fold query embeddings to train a downstream predictor.

## Classification logits

Use the full member axis to tune temperature or compare pooling rules on a validation set. The arrays follow `model.classes_`. Missing classes have score `-inf`.

```python
model.check_capabilities("logits", strict=True)
raw = model.predict_raw_logits(X_val)  # [members, queries, classes]
baseline = model.logits_to_probabilities(raw)
adjusted = model.logits_to_probabilities(raw, temperature=0.8, average_logits=False)
```

`predict_logits(X)` returns the mean pre-temperature score for each row and class, equivalent to `raw.mean(0)`. For gradients use `predict_logits_tensor`. The decoder accepts either shape and uses the fitted recipe's temperature, reducer and output transforms by default. With `average_logits=False`, each member gets its own softmax before averaging. Keep the three-dimensional array for that comparison.

The scores cover the primary ensemble. LightPFN-2 can also combine separate binary predictions for multiclass tasks. Use `predict_proba` or `predict_members(X).prediction` for the full result. To study its primary scores alone, set `multiclass="native"` when constructing the classifier. Hierarchical heads and views that expose only normalized probabilities can lack a raw logit axis.

## Inspect ensemble members

Use the classifier above to collect scores before pooling and the final prediction in one pass.

```python
members = model.predict_members(X_val.head())
print(members.kind, members.values.shape, members.classes)
print(members.prediction)  # Final prediction from the same pass

def inspect(event):
    if event.stage == "members":
        print(event.phase, event.value.kind, event.value.values.shape)

with tk.inference_callback(inspect, stages="members"):
    probabilities = model.predict_proba(X_val.head())
```

- `members.prediction` includes final transforms and matches `predict_proba` or `predict` for the task. Prepared contexts also support `predict_members`.
- `members.values` is a NumPy array shaped `[members, queries, ...]`. Classification follows `members.classes`. A missing class gets zero probability or negative infinity for logits and log probabilities.
- Regression may add a quantile or bucket axis. Check `kind` before comparing values. TabICLv2's `standardized_quantiles` use its internal scale.
- For gradients, use [`predict_tensor(X, return_members=True)`](pytorch.md#differentiate-an-ensemble-prediction).

Use `tk.member_disagreement(members)` to summarize internal members with equal weights. For classification, `.disagreement` is the Jensen–Shannon divergence in nats. Logits use a unit-temperature softmax. Its average probabilities can differ from the final prediction after pooling and calibration. For regression, `.standard_deviation` measures spread across member points. TabKit uses reported means when available and integrates quantile or bucket grids otherwise. Check `.metadata.target_space` before comparing scales. For example, Kumo-Small can expose original units while TabICLv2 exposes standardized coordinates.

For a [fitted ensemble](extensions/ensemble-disagreement.md), `tk.analyze(ensemble, X).member_disagreement()` compares the fitted models with their configured weights.

### Regression metadata

Regression snapshots and raw task outputs carry `tk.OutputMetadata`. Classification metadata is `None`.

| Field | Meaning |
|---|---|
| `target_space` | Raw network output (`model`), family scale (`standardized`), table transform (`transformed`) or original units (`original`) |
| `target_transforms` | Table transforms still to invert |
| `levels` | Quantile coordinates. For `mean_and_quantiles` and its standardized version, column zero is the mean. |
| `borders` | Bucket edges, one more than the number of buckets |

Raw coordinates live on the score device. Member snapshots use NumPy.

### Inference callbacks

A callback sees one local batch, so `event.value.prediction` is `None` at the member stage.

| Callback stage | `event.value` |
|---|---|
| `context` | Transformed support table and encoded labels |
| `query` | Current transformed query batch |
| `members` | Local `MemberOutput` window. The estimator restores class names in `predict_members`. |
| `forward` | Prediction pooled by the family's task head |
| `output` | Prediction after target restoration and final transforms |

Callbacks are scoped to the context manager. Subscribe only to the stages you need and disable observation during timing. Constant predictions, hierarchical classifiers and encoded subtasks may lack a single member axis. In that case `predict_members` raises an error.

## Regression distributions

```python
import numpy as np
import tabkit as tk

X = np.random.default_rng(42).normal(size=(80, 4))
y = X[:, 0] - X[:, 1] ** 2
model = tk.AutoModel.from_name("Kumo-Small", task="regression", device="cpu")
model.fit(X[:72], y[:72])
d = model.predict_distribution(X[72:], levels=(0.1, 0.5, 0.9))
print(d.distribution_kind, d.mean, d.median(), d.mode(), d.std())
print(d.cdf(0.0), d.log_prob(y[72:]))
samples = d.sample(100, random_state=42)  # [100, 8]
gain = d.expected_improvement(y[:72].min(), maximize=False)
```

`predict_distribution` returns a `RegressionPrediction`. Its `distribution_kind` describes the source.

| Kind | Interpretation |
|---|---|
| `buckets` | The default bucket paths in TabPFN and Inpriora keep pooled probabilities and restored boundaries. Interior buckets are uniform, with half-normal tails. |
| `quantile_grid` | Fits a distribution on the output scale. The same query obtains up to 99 evenly spaced levels by default, subject to the head's range. Adjust `grid_size` as needed. Crossed quantiles are reordered, with linear interpolation inside and exponential tails based on neighboring slopes. |
| `mixture` | Multiple sampled contexts retain their individual distributions. Probabilities and expected improvements average over the contexts. |

`d.mean` is the model's point prediction. `d.quantiles` preserves the requested order. Quantile heads, pooling member statistics and extra target or output transforms often lead to `quantile_grid`. The integrated mean `d.as_distribution().mean()` can differ from the point prediction. Interpolation affects tail probabilities and density estimates.

`d.median()` returns the 0.5 quantile and `d.std()` is the square root of the predictive variance. `d.mode()` picks the largest point mass when present. Otherwise it uses the densest interval's midpoint or a tail peak. For mixtures the mode is an estimate over the combined knots and interval midpoints.

`cdf` and `log_prob` accept a scalar, a value per row, a `[rows, points]` array or a shared `[1, points]` grid. At repeated quantiles with discrete mass, `log_prob` reports log mass. Variance and expected improvement are row-wise. The default improvement objective maximizes the target.

For a threshold `t`, `d.cdf(t)` includes ties and `d.cdf(t, side="left")` excludes them. Their difference is the probability mass at `t`.

### Bayesian optimization

Reuse one prediction to rank candidates by different acquisition functions. Here the goal is to minimize the target. All three scores use `argmax` to select the next row.

```python
best = y[:72].min()
ei = tk.acquisition_scores(d, kind="ei", best_f=best, maximize=False)
pi = tk.acquisition_scores(d, kind="pi", best_f=best, maximize=False)
ucb = tk.acquisition_scores(d, kind="ucb", kappa=2.0, maximize=False)
next_row = X[72:][ei.argmax()]
```

- **EI** integrates the positive improvement over `best_f`. **PI** measures the probability of strictly improving on it. Both accept a scalar or one threshold per candidate, in target units.
- **UCB** adds `kappa` standard deviations to the distribution mean for maximization or its negative for minimization. It ignores `best_f`. The predictive spread can include observation noise.

These scores also accept a numerical law or a [mixture](#sampling-and-mixtures). They use the full predictive distribution on CPU. See the [five-round example](../examples/research/bayesian_optimization.py) for a fixed budget and candidate pool.

## Conditional prediction

Use [`TabConditionalPredictor`](extensions/conditional-prediction.md) to predict one column given others. The [Wine example](../examples/research/conditional.py) predicts a categorical and a numerical column, then combines distributions. Keep test rows out of the reference table.

- `tk.TabConditionalPredictor.from_name` copies the reference table and defaults to `cache_context=False`. Each target uses only rows with an observed target. Eligible models reuse frozen weights.
- `given` defaults to all other columns. Use `predict` for a point estimate and `predict_distribution` for sampling or scoring.
- You can also supply separate estimators with `tk.TabConditionalPredictor(reference, classifier=clf, regressor=reg)`. Their existing fits remain intact.
- For repeated queries with the same target and features, [prepare a reusable context](extensions/conditional-prediction.md#reuse-a-context). For sequential generation, supply the first column's marginal distribution.

### Sampling and mixtures

Classification `log_prob(y)` accepts original labels and returns `-inf` for unknown classes. `sample(n, random_state=...)` returns labels or numbers shaped `[draws, queries]`.

Pass predictions in identical row order to `tk.mix_distributions`. Classification aligns by label, filling absent classes with zero. Regression can mix buckets and quantiles in the same target units. Use `pool.mean()`, `pool.cdf(y)`, `pool.log_prob(y)` or `pool.quantile(0.9)`. Quantiles invert the mixture CDF. At point masses only discrete mass contributes. Each row and draw independently chooses a component according to its weight.

Sampling temperature must be positive and defaults to one. Classification and buckets renormalize `p ** (1 / temperature)`. Quantile models map a uniform level `u` to `sigmoid(temperature * logit(u))`. Lower values draw closer to the median. Numeric mixtures apply temperature within the selected component. Scoring and mixture weights stay fixed.

See [extensions](extensions/README.md) for conformal prediction, feature importance, calibration and ensembles.
