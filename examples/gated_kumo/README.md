# Build a Kumo variant outside TabKit

[GatedKumo](gated_kumo.py) learns a sigmoid gate on each encoded row. It inherits the Kumo task heads, preprocessing, attention and cache handling. The smaller dimensions keep this example practical on CPU. Both tasks start from random weights.

## Train

From the TabKit checkout, install the library and the example as separate packages. The [entry point](pyproject.toml) lets a fresh process find the model.

```bash
python -m pip install -e . -e examples/gated_kumo
python -m examples.pretrain --plugin gated-kumo --model GatedKumo \
    --recipe examples/recipes/gaussian.json --device cpu --steps 2 \
    --no-trackio --output results/gated-cls
```

Two updates check the workflow. For regression, add `--task regression` and use a separate output directory.

## Predict in a new process

```python
import tabkit as tk

tk.load_plugin("gated-kumo")
model = tk.AutoModel.from_pretrained("results/gated-cls")
model.fit([[0., 0.], [0., 1.], [3., 3.], [3., 4.]], ["A", "A", "B", "B"])
print(model.predict_proba([[0.2, 0.3], [3.1, 3.5]]))

head = tk.AutoModelForTabClassification.from_pretrained("results/gated-cls")
print(head.components["row_encoder"])
```

The estimator uses two ensemble members. The task head exposes a single differentiable PyTorch forward.

## Share and evaluate

Distribute the plugin package with your model and document its version. With the Hub extra installed, `head.push_to_hub("your-org/gated-cls")` publishes the weights, configuration and policies. Users install the plugin, call `tk.load_plugin("gated-kumo")` and replace the local path above with the Hub ID. TabKit loads only explicitly selected, installed plugins.

With the [TabArena dependencies](../../benchmarks/tabarena/README.md) installed, list the compatible datasets offline.

```bash
python -m benchmarks.tabarena.main --plugin gated-kumo \
    --pretrained-dir results/gated-cls --list-datasets
```

For a benchmark run, replace `--list-datasets` with `--datasets anneal --cache-root "$CACHE_ROOT" --output results/gated-arena`.
