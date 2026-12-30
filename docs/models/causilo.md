# Causilo-1.5 in TabKit

`Causilo-1.5` predicts classes and continuous targets from labeled rows. The network combines attention across the values in each column with attention across rows. To measure how much context helps, change the number of support rows and keep the test set fixed.

## Limit the labeled context

Install `python -m pip install 'tfmkit[causilo]'`. Select 60 support rows while preserving the class proportions in the training split.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import tabkit as tk

X, y = load_iris(return_X_y=True)
train, query, labels, _ = train_test_split(X, y, stratify=y, random_state=7)
model = tk.AutoModel.from_name(
    "Causilo-1.5", task="classification", device="cpu", num_estimators=1,
    context_selector=tk.StratifiedContext(size=60, seed=7),
)
model.fit(train, labels)
print(len(model.context_indices_), model.predict(query[:5]))
```

Pass `tk.IndexContext(model.context_indices_)` to a second estimator to compare models on exactly the same rows. Positions refer to `train`. See [context selection](../inference.md) for streams and query-specific support sets.

## Reuse context

The default 1.5 ensemble uses four classification members or eight regression members. The earlier `Causilo` uses eight for either task. Both cache the inputs to prediction layers and column keys and values. Version 1.5 also retains column statistics. A smaller support set reduces both cache size and the attention work per query.

[TabKit network](../../src/tabkit/models/causilo_v1_5/modeling_causilo_v1_5.py) · [Upstream code](https://github.com/nums-ai/causilo) · [Weights](https://huggingface.co/nums-ai/causilo-1.5) · [Paper](https://arxiv.org/abs/2612.08668)
