# Processing recipes

A `ProcessingRecipe` specifies how to transform inputs and combine predictions across ensemble members. Every fit learns its own statistics from the selected [support rows](inference.md#choose-the-context).

- Change one option with a dictionary, for example `postprocessing={"temperature": 1.3}`. This keeps the model's pooling rule.
- Pass a full `PreprocessingConfig` or `PostprocessingConfig` to fill omitted fields from that class's defaults.
- [Share a recipe](#share-a-recipe-across-models) for controlled comparisons. See the [Wine experiment](../examples/inference/compare_processing.py).

## Processing stages

| Recipe field | Estimator argument | When it runs |
|---|---|---|
| `feature_steps` | `feature_transform` | On the selected table, before member encoding |
| `features` | `preprocessing` | When encoding columns and creating numerical views |
| `members` | `member_options` | Within the family's ensemble schedule |
| `target` | `target_transform` | On regression targets, with an inverse transform after pooling |
| `output` | `postprocessing` | During member pooling and decoding |
| `output_steps` | `output_transform` | After decoding and restoring target units |

Set an option once, either on the estimator or in the recipe. For example, `target_transform="asinh"` and `processing=tk.ProcessingRecipe(target="asinh")` are equivalent.

`model.processing_recipe` contains your overrides. [`model.recipe`](inference.md#inspect-and-edit-a-recipe) also shows the model defaults and execution settings.

### Who chooses the numerical views?

A numerical view is the transformed table seen by an ensemble member. Call `with_transforms` on either recipe. Omit `source` to edit the current schedule.

| Source | Effect |
|---|---|
| `"family"` | Edit the model's member schedule using its own transform names. Switching back discards the shared feature policy, including its encoder and backend. |
| `"shared"` | Use the common preprocessing settings and transform names from `tk.numerical_transforms()`. This replaces the family's explicit `members.transforms` override. |

```python
import tabkit as tk

family = tk.ProcessingRecipe(output={"temperature": 1.1}).with_transforms("none", "power")
shared = family.with_transforms("identity", "power", source="shared")
ranked = shared.with_transforms("identity", "rank_gaussian")
for recipe in (family, shared, ranked):
    model = tk.AutoModel.from_name("TabICLv2", processing=recipe)
    print(model.recipe.processing["view_source"], model.recipe.processing["features"])
```

Switching sources preserves outer steps, target transforms, pooling and compatible member options. Explicit `features` or `preprocessing` selects the shared policy and can also change the Lattice or TabPFN input encoder. Inspect `model.recipe.processing` for `view_source`, `input_recipe` and `transform_option`. Names and implementations vary by family. Check `tk.model_info(name)["native"]["native_transform_names"]` where available.

For example, both Causilo generations and EXAONE-Tabular-1.5 can use a single robust view while retaining their own column encoders, sampling and label permutations.

```python
for name in ("Causilo", "Causilo-1.5", "EXAONE-Tabular-1.5"):
    base = tk.AutoModel.from_name(name, task="classification").recipe
    robust = base.with_transforms("robust")
    model = robust.build()
    print(name, model.recipe.processing["features"]["transforms"])
```

An explicit schedule cycles in member order. A shared view changes the input policy. Set `postprocessing={"average_logits": False, "temperature": 1.0}` as well to compare arithmetic probability pooling at the same temperature.

## Reuse fitted inputs

Use `model.prepare_query(X)` to apply the fitted preprocessing once and reuse the result. Check `model.inference_info()["query_stages"]` after fitting.

| Stage | `PreparedQuery.values` | What runs on replay |
|---|---|---|
| `"table"` (default) | DataFrame or `TabTensor` after column alignment, feature steps and table-level category coding | Member transforms, forward pass and output decoding |
| `"members"` | One `[query rows, encoded features]` tensor per member | Forward pass and output decoding |

Cached models with fixed member layouts, including Kumo, Seldon and TabICLv2, support both stages. Starting from the [fitted Kumo classifier](inference.md#predict-on-a-table), zero one feature for the first member and compare probabilities.

```python
query = model.prepare_query(X_val, stage="members")
baseline = model.predict_proba(query)
values = list(query.values)
values[0] = values[0].clone()
values[0][:, 0] = 0
edited = query.with_values(values)
proba = model.predict_prepared(edited, output="proba")
print(abs(proba - baseline).max())
```

Pass a prepared query directly to `predict` or `predict_proba`. For [gradients](pytorch.md#input-gradients), pass a floating tensor to `prepare_query` and call `model.predict_tensor(query)` on a supported path.

Inspect `query.column_orders` and `query.categorical_masks` to interpret the encoded positions. Keep the member order, shapes, dtypes and devices. The masks can be `None` for networks that consume a single numerical matrix.

Prepared inputs belong to one fit. A view made with `with_output_transform` shares that fit. Prepare fresh inputs after refitting or loading a snapshot. Member preparation materializes every view, so slice large queries first. Benchmarks take raw tables and time the full prediction path.

## Share a recipe across models

`Sequential` applies steps in order. `Dispatch` selects branches by column type at fit time. `Choice` assigns numerical transforms to members. The model still controls its network, target encoding and execution groups.

```python
import tabkit as tk

processing = tk.ProcessingRecipe(
    feature_steps=tk.Sequential(
        "drop_constant", tk.Dispatch(numerical="impute_median", categorical="frequency")
    ),
    features={"transforms": tk.Choice("identity", "power")},
    members={"feature_shuffle": "random"},
    output={"temperature": 1.0},
)
for name in ("Kumo-Small", "Seldon-Mini", "TabPFN-3.5-Fast"):
    model = tk.AutoModel.from_name(name, task="classification", processing=processing)
    print(model.recipe.processing["members"])
```

Unspecified `Dispatch` branches pass through. New columns appear last. Standalone `Sequential` supports `fit_transform` and `transform` on DataFrames and `TabTensor`. For a combined table, set `support_rows` so only the support prefix contributes statistics. A new recipe refits any supplied processors.

### Numerical views

`input_encoding="family"` uses the model encoder. `"ordinal"` fits a training vocabulary, maps missing and unseen categories to −1 and fills numerical gaps with training means. `transforms` controls numerical views. Even `identity` may include common scaling and outlier handling. Inspect `tk.numerical_transforms()` for choices.

For mixed `TabTensor` inputs, TabICL, TabICLv2 and Inpriora encode categories by label before passing numbers to their fitted transforms. Lattice's default encoder builds its one-hot, frequency and missingness features directly from tensors. TabICL, TabICLv2 and Lattice also support shared tensor views via `preprocessing={"backend": "torch"}`. Category metadata, some reductions and scikit-learn steps can still use the CPU. Inspect [table conversions](runtime.md#inspect-a-request) with `tk.record_inference()`.

Use `tk.NumericalViews` independently on encoded two-dimensional floating-point tensors. Fit once per support set or feature block. Queries compute only requested views, in order.

```python
import torch
import tabkit as tk

support, query = torch.randn(32, 5), torch.randn(3, 5)
policy = tk.PreprocessingConfig(transforms=tk.Choice("identity", "rank_gaussian"))
views = tk.NumericalViews(policy, num_members=4, seed=0).fit(support)
third, second = views.transform(query, members=(2, 1))
```

With `backend="sklearn"`, `NumericalViews` fits statistics on the CPU. CUDA queries replay those statistics in PyTorch on the query device. Use `backend="torch"` to fit the built-in views on the device too.

Treat shared results as read-only. Repeated built-in views share tensors within a call. Custom transforms fit separately by default. Set `share_custom=True` only if sharing is safe. Retrieve one fitted module with `views.for_member(i)`.

Register custom transforms with `tk.register_numerical_transform(name, factory)`. The factory receives a training tensor and keyword arguments `config` and `seed`. Return a `torch.nn.Module` that transforms query tensors. Use `register_buffer` for fitted statistics. See [examples in the tests](../tests/test_processing_config.py).

### Member options

Edit a recipe with `with_features`, `with_members` or `with_output`. Each returns a new recipe. Use `model.with_processing(recipe)` to build an unfitted estimator.

```python
import tabkit as tk

base = tk.AutoModel.from_name("TabICLv2", task="classification")
processing = base.processing_recipe.with_members(
    transforms=("none", "power"), feature_shuffle="random", class_shuffle="shift"
).with_output(temperature=1.1)
trial = base.with_processing(processing)
print(trial.recipe.processing)
```

Check `tk.model_info(name)["native"]["member_options_by_task"][task]`. With shared `features`, also check `members_with_preprocessing`. Inspect `tk.resolve_inference_profile(name, benchmark=True).get("member_config", {})` for benchmark overrides.

| Option | Effect |
|---|---|
| `context_sampling` | Choose [how members sample large training tables](runtime.md#large-training-tables). Read the options from `tk.model_info(name)["native"]["context_sampling_strategies"]`. |
| `feature_shuffle` | Permute features. Disabling permutations may reduce the number of distinct members. |
| `class_shuffle` | Permute classification labels. TabSwift and OrionMSP support `shift` and `none`. TabPFN also supports `random`. |
| `outlier_threshold` | Set a finite positive clipping threshold without changing transform order. |
| `target_transforms` | Give Inpriora or TabPFN regression members separate transforms, such as `("none", "safepower")`. |

Change only the row selection policy, keeping the family's feature and output settings.

```python
base = tk.AutoModel.from_name("Kumo-Small", task="classification")
trial = base.recipe.with_members(context_sampling="balanced_permutation").build()
print(trial.recipe.processing["context_sampling"])
```

## Regression targets

```python
import tabkit as tk
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True, as_frame=True)
recipe = tk.ProcessingRecipe(
    features={"transforms": ["identity", "power"]},
    target="asinh",
    output={"trim_fraction": 0.0},
)
for name in ("Kumo-Small", "Seldon-Mini"):
    reg = tk.AutoModel.from_name(name, task="regression", processing=recipe)
    reg.fit(X.iloc[:-10], y.iloc[:-10])
    print(name, reg.predict(X.iloc[-10:]))
```

Choose a regression transform with `tk.target_transforms()`. Use `standard` for centering and scaling, `log1p` for values above −1 and `asinh` for signed values. Chain them with `tk.Sequential("asinh", "standard")`.

TabKit fits transforms on support rows, pools predictions in transformed space and inverts the transforms before final output processing. Individual models may also normalize or bin targets. With `log1p`, the returned point estimate is `expm1` of the prediction and can differ from the conditional mean in original units. Refit after changing this setting.

For PyTorch training, `processor, decoder = recipe.for_episode()` shares the built-in target steps with the estimator. The processor fits them on support labels before applying the episode's own standardization. The decoder reverses both stages for predictions and metric labels. When pooling members, use the same fitted outer transform across all members. These steps preserve gradients on tensor inputs.

Register a custom estimator transform with `tk.register_target_transform("robust", RobustScaler)` using `sklearn.preprocessing.RobustScaler` or another no-argument factory. Provide `fit`, `transform` and `inverse_transform` for single-column NumPy arrays. The mapping must be increasing, invertible and row-wise, with finite outputs of the same shape.

## Compose table steps

Inspect `steps(stage)` for `"features"`, `"target"` or `"output"`. The methods `append`, `prepend`, `replace_step` and `remove` return new recipes. Replacement uses zero-based indices. Removal affects the first matching name.

```python
import tabkit as tk

base = tk.AutoModel.from_name("Kumo-Small", task="regression")
recipe = (base.processing_recipe
          .append("features", "drop_constant", "impute_median", "frequency")
          .append("target", "standard"))
experiment = base.with_processing(recipe)
variant = base.with_processing(recipe.replace_step("features", 1, "impute_mean"))
ablation = base.with_processing(recipe.remove("features", "frequency"))
```

Table steps see original labels before family category encoding. The support set determines statistics used on every query batch.

| Step | Behavior |
|---|---|
| `select` | Keeps named `columns` in the supplied order. |
| `drop_constant` | Counts missing as a value. Keeps the first column if every column is constant. |
| `calendar` | Extracts local year, month, day and weekday (Monday = 0) from datetime columns. Preserves missing values and ignores strings. |
| `impute_mean`, `impute_median` | Fills numerical gaps using support statistics or zero for entirely missing columns. |
| `standardize`, `robust` | Scales by mean and standard deviation or median and interquartile range. |
| `rank_gaussian`, `power` | Fits a quantile map or power transform, preserving missing values and categorical columns. |
| `pca` | Centers numerical columns, fills nonfinite centered values with zero and fits SVD. Appends `pca__0` etc. alongside other columns. Defaults to the smaller of the support row count and numerical width. |
| `ordinal` | Encodes observed categories. Unknown and missing values map to −1. |
| `frequency` | Uses counts divided by support size. Unknown and missing values map to zero. |
| `one_hot` | Creates columns such as `city__0` for observed categories. Unknown and missing values produce zeros. An entirely missing column yields one zero column. |

Use a dictionary for a parameterized step. The factory receives fields other than `name` as keyword arguments.

```python
recipe = tk.ProcessingRecipe(feature_steps=tk.Sequential(
    {"name": "select", "columns": ["age", "income", "balance", "region"]},
    tk.Dispatch(
        numerical=("standardize", {"name": "pca", "n_components": 2}),
        categorical="frequency",
    ),
))
```

`tk.register_feature_transform(name, factory)` registers a `tk.Processor`. Each fold creates a processor, fits it on support rows and calls `transform` on DataFrames. Keep step settings JSON-serializable. Register with `tensor_input=True` to also accept `TabTensor`. Preserve the input type, device, row order and index, and return the same columns at fit and query time. List steps with `tk.feature_transforms()`.

## Customize pooling and final outputs

A `member_reducer` combines member scores. An `output_transform` changes decoded predictions. You can use either or both.

```python
import tabkit as tk

def median(members):
    return members.median(dim=0).values

def smooth(values, *, kind):
    if kind == "probabilities":
        return 0.95 * values + 0.05 / values.shape[1]
    return values

tk.register_member_reducer("median", median)
tk.register_output_transform("smooth", smooth, tensor_input=True)
clf = tk.AutoModel.from_name(
    "Kumo-Small",
    task="classification",
    postprocessing={"member_reducer": "median", "average_logits": True},
    output_transform="smooth",
)
```

| Hook | Contract |
|---|---|
| `member_reducer` | Reduce aligned `[members, rows, ...]` tensors over members only. Keep device and dtype. `average_logits` chooses logits or probabilities. Reduced probabilities must be nonnegative with positive row sums. |
| `output_transform` | Return finite floats of the same shape, one row at a time. `kind` is `"probabilities"`, `"mean"` or `"quantiles"`. Probability rows must sum to one. Use `tensor_input=True` to receive tensors in place of NumPy copies. |

Custom pooling collects all members for each batch and requires zero trimming. EXAONE regression skips its own weighting. LightPFN-2 aligns regression quantiles in chunks, which can cost extra memory and time. Check `member_reducer_requires_preprocessing` for plugins.

List registered names with `tk.member_reducers()` and `tk.output_transforms()`. Saved settings refer to names, so register the functions again before loading in a new process.

Apply `smooth` to a fitted classifier using [the Wine split](inference.md).

```python
base = tk.AutoModel.from_name("Kumo-Small", task="classification").fit(X_train, y_train)
calibrated = base.with_output_transform("smooth")
p = base.predict_proba(X_val)
p_calibrated = calibrated.predict_proba(X_val)
```

Both views share the network and fitted context. Each prediction runs a forward pass. Pass `None` to remove the transform. Refitting one view leaves the other intact. Changing inputs, pooling or cache format requires a new fit.
