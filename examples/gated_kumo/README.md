# GatedKumo

Modify an existing family. A learned sigmoid gate rescales Kumo's row embeddings. The task heads reuse Kumo's attention, caching and prediction pipeline.

## Install and test

Use Python 3.12+ and a TabKit installation with `tk.check_model`. From this project directory, run the classification and regression checks on CPU.

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests
```

## Train and export

Two updates exercise the workflow. For regression, change `task` and use a separate output directory.

```python
import tabkit as tk

tk.load_plugin("gated-kumo")
task = "classification"
head = tk.AutoModel.from_name("GatedKumo", task=task, interface="native")
trainer = tk.Trainer(
    head,
    tk.TrainingArguments(max_steps=2, batch_size=2),
    train_dataset=tk.GaussianPrior(task=task, seed=42),
    export_recipe=tk.AutoModel.from_name("GatedKumo", task=task).recipe,
)
trainer.train()
trainer.save_model("results/classifier")
```

## Predict in a fresh process

```python
import tabkit as tk

tk.load_plugin("gated-kumo")
model = tk.AutoModel.from_pretrained("results/classifier")
model.fit([[0., 0.], [0., 1.], [3., 3.], [3., 4.]], ["A", "A", "B", "B"])
print(model.predict_proba([[0.2, 0.3], [3.1, 3.5]]))
```

## Make it your own

Edit the [configuration](gated_kumo/configuration_gated_kumo.py), [network](gated_kumo/modeling_gated_kumo.py) and [registration](gated_kumo/__init__.py). Choose unique names for the distribution, Python package, plugin entry point, catalog entry and `model_type`. Update [pyproject.toml](pyproject.toml) and the [tests](tests/test_gated_kumo.py), then reinstall.

To share the model, distribute the plugin package and include its version in your model card. With the Hub extra and credentials configured, `trainer.push_to_hub("your-org/your-model")` uploads the trained weights, configuration and policies. Users install the plugin and load it explicitly before opening the export.
