# Saving and loading

Choose what you want to reuse. The examples use the [Wine training and query rows](inference.md).

| Save | API | What you can reuse |
|---|---|---|
| Task head | `trainer.save_model` | Weights, model config, portable processor, decoder and optional [inference recipe](trainer.md#validate-with-the-inference-recipe). |
| Recipe | `model.recipe.save_pretrained` | Model name, task, settings and weight reference. Reload weights and fit again. Unspecified defaults come from the installed version. |
| Model bundle | `model.save_pretrained` | Weights, configuration and manifest. Fit a new table offline. The training table and cache stay out of the bundle. |
| Fitted snapshot | `model.save_fitted` | Network, mappings, transforms and table context. Resume prediction with the same TabKit version and dependencies. |

Use an integer or `None` for `random_state` in JSON recipes. A recipe saved with `None` draws a fresh seed on the next fit. A fitted estimator's `save_pretrained` bundle records the actual integer used for that fit.

Saved network configurations use the exact registered `model_type`, such as `lightpfn_v2`. When switching versions, check that the target version recognizes the architecture ID. Reload the recipe or model bundle and run `fit` again to rebuild the table context.

**Keep fitted snapshots private.** They can contain raw training data and use pickle, which can execute code during loading. Set `trusted=True` only for files you created or trust. Register any custom family or processing steps in the loading process first.

```python
import tabkit as tk

model = tk.AutoModel.from_name("Kumo-Small", task="classification").fit(X_train, y_train)
model.recipe.save_pretrained("experiment")
variant = tk.InferenceRecipe.from_pretrained("experiment").replace(num_estimators=2).build()

model.save_pretrained("bundle")
fresh = tk.AutoModel.from_pretrained("bundle", device="cpu")
fresh.fit(X_train, y_train)

model.save_fitted("private-table.pt")
ready = tk.AutoModel.load_fitted("private-table.pt", trusted=True)
predictions = ready.predict(X_val)
ready.clear()
```

`tk.InferenceRecipe.inspect_bundle("bundle")` reads `inference.json` for versions, settings, the fitted execution plan and SHA-256 hashes. Loading verifies configuration and weights. Batch sizes adapt to the new table, device and available memory.

For a trained head, use `tk.AutoModelForTabClassification.from_pretrained(path)` or `tk.AutoModelForTabRegression.from_pretrained(path)`. The loader checks the saved processing files against hashes in the weights. To change temperature or preprocessing, pass a new policy at prediction or export time. A head saved without processing files uses the default input processor and produces raw scores.

When a training export includes a table recipe, `tk.AutoModel.from_pretrained(path)` returns an unfitted estimator. Use `interface="native"` for the PyTorch head or `interface="estimator"` to require a recipe. Exports without a recipe still load as PyTorch models. The task-specific factories load training exports as heads.

The [trainer](trainer.md) writes `inference_config.json` when supplied with `export_recipe` or `inference_recipe`. It stores the variant, task, base profile and explicit options. The loader verifies the recipe against the weights. The device and source checkpoint paths are omitted. Use `tk.InferenceRecipe.from_pretrained(path).replace(num_estimators=2).build()` to change the ensemble size while retaining the trained weights.

To continue training from a classification bundle, use `tk.AutoModelForTabClassification.from_pretrained("bundle", interface="native")`. The task head retains the bundle's inference recipe for validation. Use the regression factory for a regression bundle.

## Distribute a bundle on the Hub

Install `tfmkit[hub]` and the model extra. Check the publisher's redistribution terms and review the configuration before calling `model.push_to_hub("org/my-model")`. It exports to a temporary directory and uploads the selected JSON and safetensors files. New repositories default to private. Existing repositories keep their visibility. Publish standalone task heads in a separate repository.

```python
bundle = tk.AutoModel.from_pretrained("org/my-model", revision=commit_sha, device="cpu")
bundle.fit(X_train, y_train)
print(bundle.predict(X_val))
```

Use a commit SHA for `revision` and `local_files_only=True` for cached revisions. A local directory takes precedence over a Hub name. Pass `pathlib.Path` to specify a local path explicitly. This loader reads TabKit bundles. For a publisher's original checkpoint, use the estimator's `weights` option or [`from_native_checkpoint`](pytorch.md).
