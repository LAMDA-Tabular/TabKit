# Predict on a table

Use `tk.AutoModel.from_name` to select a [model and task](models.md). For the Kumo-Small examples, [install from source](installation.md#install-from-source) with `python -m pip install -e '.[kumo]'` in the repository root. The first fit downloads the weights if needed.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import tabkit as tk

X, y = load_wine(return_X_y=True, as_frame=True)
X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, random_state=42)

model = tk.AutoModel.from_name("Kumo-Small", task="classification")
model.fit(X_train, y_train)
print(model.predict(X_val.head()))
print(model.classes_, model.predict_proba(X_val.head()))
```

`fit` prepares the labeled rows for in-context learning and keeps the weights fixed. Reuse the fitted model for more queries or [save it](checkpoints.md). To switch models, install the corresponding extra and change the name. To update weights, see [fine-tuning](finetuning.md).

Use `help(tk.AutoModel.from_name)` to see common options for classification and regression. Omitted options keep the model's defaults. Inspect `model.recipe.execution` for the resolved settings, including the [random state](#reproduce-an-experiment).

To inspect a configuration without loading weights, use the same model name with `AutoConfig`. Names are case-insensitive. Both factories use the model's default task when you omit `task` or pass `task=None`. Choose the interface explicitly when working with a [PyTorch network](pytorch.md).

```python
table = tk.AutoConfig.for_model("Lattice")                       # TabEstimatorConfig
network = tk.AutoConfig.for_model("Lattice", interface="native")  # LatticeConfig
```

## Predict one task

Use `predict_task` when the support and query rows travel together. It creates a temporary context and leaves any previous fit available. Only the support labels enter prediction. You can keep evaluation labels in `task.y_query`.

```python
task = tk.TabTask(X_train, y_train, X_val, y_query=y_val)
result = model.predict_task(task)
print(result.point[:5], result.probabilities[:5])
```

`result.point` gives class labels or numerical predictions. A classifier also returns `classes` and `probabilities`. A regressor with [distribution support](predictions.md#regression-distributions) accepts `levels` and `grid_size`. Point-only regressors return `distribution_kind=None`. For repeated queries on the same support, use `fit` once.

## Single-member and ensemble inference

Kumo-Small combines predictions from eight members by default. They share the same weights but can use different numerical transforms and column orders. To compare the ensemble above with a single member, set `num_estimators=1` before fitting.

```python
single = tk.AutoModel.from_name("Kumo-Small", task="classification", num_estimators=1)
single.fit(X_train, y_train)
print(single.predict_proba(X_val.head()))
```

To run all eight members one at a time, set [`member_batch_size=1`](runtime.md#batching) and leave `num_estimators` at its default. Check `model.inference_info()["effective_members"]` after fitting to see how many members contributed.

Use `query_batch_size` to limit query rows per batch. Set `cache_context=False` to disable context caching or choose a supported [cache placement](runtime.md#cache-contents-and-placement) with `cache_device`.

TabKit benchmarks keep each model's default ensemble and use a [shared timing protocol](../benchmarks/README.md#compare-models-under-one-protocol) for fit and prediction.

## Weights and inputs

- **Features.** Pass a DataFrame, array or [TabTensor](pytorch.md#table-tensors-and-representations). Keep the target separate. DataFrames need unique column names. TabKit aligns named columns to the training order and reads arrays by position. Mark integer-coded categories with `fit(X, y, categorical_columns=["city"])`.
- **Classification.** `predict` returns the original labels. The columns of `predict_proba` follow `model.classes_`.
- **Regression.** Set `task="regression"` for a numerical target. `predict` returns a vector in the original units. [Check distribution support](models.md#find-a-model) for quantiles and intervals.

For local weights, pass `weights=path` to `from_name`. Check the [family notes](models.md#checkpoint-notes) for file names, task-specific weights and access requirements. Supported Hub models accept `weights=tk.HubWeights(revision=..., cache_dir=..., local_files_only=True)` for a cached revision.

## Choose the context

Pass `context_selector` to select the **support set** once, before fitting shared feature and target transforms. This replaces the family's table-level sampling. Internal retrieval or subsampling may still apply.

```python
selector = tk.StratifiedContext(size=96, seed=7)
model = tk.AutoModel.from_name("Kumo-Small", task="classification", context_selector=selector)
model.fit(X_train, y_train)
print(model.context_indices_[:10], model.inference_info()["context_rows"])
probabilities = model.predict_proba(X_val)
```

| Selector | Behavior |
|---|---|
| `RandomContext(size, seed=None)` | Samples without replacement and preserves input order. Defaults to the model seed. |
| `StratifiedContext(size, seed=None)` | Allocates rows in proportion to class frequencies, with at least one per class. Raises if the budget is too small. |
| [`BalancedContext(size, seed=None)`](extensions/imbalanced-classification.md) | Splits the budget as evenly as possible across classes without replacement. Requires room for every class. |
| [`QuantileContext(size, seed=None, bins=10)`](extensions/context-tools.md) | Samples regression rows proportionally across target quantile bins. |
| [`KMeansContext(size, seed=None)`](extensions/context-tools.md) | Samples real rows from feature clusters on CPU, within each class for classification. |
| `IndexContext([5, 1, 8])` | Takes unique zero-based positions in the order given. |
| `RecentContext(size, time_column=None)` | Takes the last rows. With a time column, sorts stably by time first and keeps that column. Missing times are invalid. |

`size` caps the row count. Replay the same selection with `tk.IndexContext(model.context_indices_)`. Positions refer to the table passed to `fit`, regardless of its index labels. For time series, exclude future rows before calling `fit`.

For [large training tables](runtime.md#large-training-tables), Kumo, RefineICL-2, Seldon, Causilo-1.5 and TabSil-1.5 also accept `max_context`. This gives **each existing ensemble member** an independent sample from the selected rows. It defaults to 200,000 and keeps the ensemble size fixed.

To compare models on exactly the same rows, fit the selector independently and keep its size within each model's row limit. Pass the resulting `IndexContext` to each estimator and keep training rows in the same order.

```python
frozen = tk.StratifiedContext(96, seed=7).fit(X_train, y_train)
print(frozen.select()[:5])
model = tk.AutoModel.from_name("TabICLv2", context_selector=frozen)
```

### Choose rows for each member

Pass one array of positions per member to `fit` or `predict_task`. This controls the support of each member **within one ensemble**. The number of arrays sets the ensemble size unless you specified `num_estimators`, in which case the counts must match.

```python
model = tk.AutoModel.from_name("Kumo-Small", task="classification")
model.check_capabilities("member_contexts", strict=True)
rows = [tk.StratifiedContext(96, seed=i).fit(X_train, y_train).select() for i in (1, 2)]
model.fit(X_train, y_train, member_contexts=rows)
print(model.member_context_indices_[0][:5])
```

Use equally long, nonempty arrays of distinct positions within the row budget. Each member must see every class. Shared transforms fit on the union of the selected rows. Each member receives its rows in the specified order. This option requires one cached context and excludes a separate `context_selector` or shared sampling.

For models with per-member sampling, `member_context_indices_` also reports the positions drawn by `max_context`. The positions refer to the original fit table. [Training embeddings](predictions.md#training-embeddings) use the same ordering.

### Combine several contexts

`num_contexts` controls how many support sets to sample. Each context fits its own preprocessing and runs the family's `num_estimators` members. TabKit averages class probabilities in the original class order or regression predictions in the original target units.

```python
model = tk.AutoModel.from_name(
    "Kumo-Small", task="classification",
    context_selector=tk.StratifiedContext(size=64, seed=7),
    num_contexts=3, num_estimators=2,
)
model.fit(X_train, y_train)
print(model.inference_info()["context_rows"])  # (64, 64, 64)
probabilities = model.predict_proba(X_val)
```

The sampling seeds are 7, 8 and 9. Support sets can overlap. The model seed stays fixed. Use a random, stratified, quantile, k-means or custom sampling policy with `num_contexts > 1`. More contexts increase fit work and cache memory. For multiple contexts, `context_indices_` returns a tuple of position arrays. Use `model.context_estimators_[i]` to inspect one cache, prepare queries, read attention or obtain member scores and logits.

### Sample a stream

For a table that exceeds host or device memory, pass an iterator of `(X, y)` chunks to `fit_stream`. TabKit reads the stream once for all contexts. Keep the feature columns and their order consistent. Use training rows only.

```python
import pandas as pd

def training_chunks(path):
    for frame in pd.read_csv(path, chunksize=50_000):
        labels = frame.pop("target")
        yield frame, labels

model = tk.AutoModel.from_name(
    "Kumo-Small", task="classification",
    context_selector=tk.StratifiedContext(2048, seed=42),
    num_contexts=2,
)
model.fit_stream(training_chunks("train.csv"))
print(model.inference_info()["input_rows"], model.context_indices_[0][:5])
```

Each `RandomContext(k)` retains up to `k` candidates. Each `StratifiedContext(k)` retains up to `k` per class until the final counts are known, then selects up to `k` rows in total. Both preserve original stream positions. Changing chunk sizes preserves the selection for the same seed and row order. In-memory `fit` uses a different sampling algorithm.

To sample without fitting a model, call `sample = tk.RandomContext(2048, seed=42).sample_stream(chunks)`. The result exposes `X`, `y`, `indices` and `input_rows`.

With `TabTensor` chunks, `sample.X` stays a `TabTensor` on the input device. Local category dictionaries can differ between chunks. Keep column storage types and the device consistent. Sampling detaches selected rows so the stream can release earlier chunks. Labels, row positions and dictionary metadata use the CPU. A model can still require a [host conversion](pytorch.md#table-tensors-and-representations) after sampling.

### Choose support per query

Use `predict_with_context` on a model without a fixed `context_selector`. Each distinct ordered set of neighbors gets a temporary fit. The original fit stays available. Set `return_indices=True` to inspect the selection.

```python
model = tk.AutoModel.from_name("Kumo-Small", task="classification")
task = tk.TabTask(X_train, y_train, X_val.head(3))
prediction, rows = model.predict_with_context(
    task, selector=tk.NearestContext(size=16), return_indices=True
)
print(prediction.labels)
print(X_train.iloc[list(rows[0])])  # Context for the first query
```

`NearestContext` standardizes finite numerical features using support rows. Ties favor earlier rows. Classification returns a `ClassificationPrediction` in training class order, with probability one for a single-class neighborhood. Regression returns a vector of point predictions.

For repeated queries, fit the selector independently. It retains the support and its scaling statistics. Each distance block has at most `batch_size` query rows and `support_batch_size` support rows. Exact search still scans the support for every query block.

```python
search = tk.NearestContext(16, batch_size=32, support_batch_size=8192).fit(
    X_train, y_train, task="classification",
)
rows = search.select(X_val.head(3))
prediction = model.predict_with_context(X_val.head(3), selector=search)
```

### Reuse an external index

`RetrievalContext` calls an index factory once with the support features. Implement `search(X_query, k)` to return one sequence of `k` distinct, zero-based support positions per query, in the order the model should see them. To use a prebuilt index, return it from the factory and keep the support in the same order.

```python
from sklearn.neighbors import NearestNeighbors

class NeighborIndex:
    def __init__(self, X):
        self.index = NearestNeighbors().fit(X)

    def search(self, X_query, k):
        return self.index.kneighbors(X_query, n_neighbors=k, return_distance=False)

search = tk.RetrievalContext(16, index_factory=NeighborIndex).fit(X_train, y_train)
prediction = model.predict_with_context(X_val.head(3), selector=search)
```

The index owns its distance metric and any feature scaling. The estimator fits its own transforms on each selected support. Refit the selector if labels, features or row order change. For regression, pass `task="regression"` to both the selector's `fit` and the estimator constructor.

### Custom selectors

Pass a callable with the appropriate signature. Return distinct training positions and leave the inputs unchanged.

| Selection | Signature | Labels and output |
|---|---|---|
| Once per fit | `select(X, y, *, task, seed)` | Encoded class labels. Return one vector of positions. |
| Per query | `select(X, y, X_query, *, task, seed)` | Original support labels and aligned query features. Return one sequence of positions per query. |

Built-in selectors can be saved with a recipe. Supply custom callables in each process.

## Predict multiple targets

Use [MultiOutputClassifier](extensions/multioutput.md#classification) for several categorical targets or binary labels and [MultiOutputRegressor](extensions/multioutput.md#regression) for numerical targets. Split rows once for all outputs and keep every target column out of the features.

```python
import numpy as np
from sklearn.datasets import make_regression
import tabkit as tk

X, Y = make_regression(n_samples=100, n_features=5, n_targets=2, random_state=0)
labels = np.column_stack([Y[:, 0] > 0, np.digitize(Y[:, 1], [-50, 50])])

classifier = tk.AutoModel.from_name("Kumo-Small", task="classification")
multi = tk.MultiOutputClassifier(classifier).fit(X[:80], labels[:80])
print([p.shape for p in multi.predict_proba(X[80:])])  # [(20, 2), (20, 3)]
multi.clear()

regressor = tk.AutoModel.from_name("Kumo-Small", task="regression")
multi = tk.MultiOutputRegressor(regressor).fit(X[:80], Y[:80])
print(multi.predict(X[80:]).shape)  # (20, 2)
first, second = multi.predict_distribution(X[80:])
multi.clear()
```

Both wrappers keep DataFrame target order in `target_names_`. Each target has separate preprocessing, support labels and cache. Compatible models share frozen weights. See [multi-output classification and regression](extensions/multioutput.md) for probabilities, distributions and scoring. To predict different columns from a reference table, see [conditional prediction](predictions.md#conditional-prediction).

## Inspect and edit a recipe

`model.recipe` describes processing and execution before loading weights. After fitting, `recipe.execution["fitted"]` includes table-specific decisions. Use `replace` to create a new recipe and `build` for an unfitted estimator.

```python
base = tk.AutoModel.from_name("Lattice", task="classification").recipe
trial = base.replace(lattice_views={"max_features": 256}, postprocessing={"temperature": 1.1})
print(base.diff(trial))
clf = trial.build()
```

Kumo accepts `max_features` and `feature_shuffle` directly. Lattice uses `lattice_views` for transforms, column limits and categorical expansion. Switching to shared preprocessing can require `allow_path_change=True`. See [processing recipes](processing.md) for numerical views and output settings.

## Using scikit-learn

`from_name` and `set_params` accept `n_estimators` for `num_estimators` and `seed` for `random_state`. Pass these settings at the top level, outside `context_options`. Use one name per setting. `get_params()` and saved recipes use `num_estimators` and `random_state`.

For Nori and Nori-30M, `inference_members` accepts a list of member configurations or a JSON file containing that list. By default the estimator uses every supplied member. Set `num_estimators` to use a shorter prefix.

Estimators support `clone`, `Pipeline` and `GridSearchCV`. `score` returns accuracy or R². `set_params` clears the fitted state. Predicting before fitting raises `NotFittedError`. Fit separately in each fold. Start with `n_jobs=1` for searches on one GPU.

## Reproduce an experiment

Table estimators default to `random_state=0`. An integer repeats the same random choices on every fit. Pass `random_state=None` to draw a new seed from NumPy's global random state on each fit, or pass a `numpy.random.RandomState` instance to advance its own sequence. This also applies to `fit_stream`. Inspecting a recipe and predicting from a fitted table leave the fit seed unchanged.

To repeat a particular fit, pass `model.inference_info()["seed"]` as the next estimator's `random_state`. A context selector with its own `seed` keeps that seed for row selection.

- Record the split, seed, member count and [recipe](checkpoints.md). Inspect `model.inference_info()` after fitting. [Benchmarks](../benchmarks/README.md) can differ in [cache placement](runtime.md#cache-contents-and-placement), operator defaults and validation procedures.
- Allow for rounding when changing batch size or query order. Use `query_batch_size=1` to debug independent rows. Set `PYTHONHASHSEED=0` before launching Python for reproducible set iteration in TabICL and TabSwift.
- For estimator CPU threads, `n_jobs=None` preserves PyTorch's setting, a positive value caps it and `-1` uses available CPUs. Nested calls restore the outer budget. Use the same limits for concurrent calls in one process.
