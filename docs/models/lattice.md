# Lattice and Lattice-tiny in TabKit

This guide covers Lattice 1.0. For `Lattice-1.1-Small` and `Lattice-1.1-Tiny`, see the [Lattice 1.1 model card](../model-cards/lattice-1.1.md).

Both 1.0 variants handle classification and regression. They embed cell values using Fourier features, then mix information within columns and rows. `Lattice-tiny` uses four ensemble members by default and `Lattice` uses eight.

## Compare probabilities on the same rows

Install `python -m pip install 'tfmkit[lattice]'`. This example fixes the split and member count so you can inspect how each checkpoint scores the same wine samples.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import tabkit as tk

X, y = load_wine(return_X_y=True)
train, query, labels, _ = train_test_split(X, y, stratify=y, random_state=7)
for name in ("Lattice-tiny", "Lattice"):
    model = tk.AutoModel.from_name(
        name, task="classification", num_estimators=1, device="cpu", random_state=7
    )
    model.fit(train, labels)
    print(name, model.classes_, model.predict_proba(query[:2]))
```

Remove `num_estimators=1` to evaluate each default ensemble. For an experiment that selects a model by validation loss and scores it on an untouched test split, see [Compare three classifiers](../../examples/notebooks/compare_models.ipynb).

## Reuse a feature view

Members can see different transformations and orders of the input features. Lattice caches the empirical distribution of each column, column states and the inputs to row attention layers. Query batches reuse the state for their own feature view. Classification above ten classes retains support rows. See [processing recipes](../processing.md) to change preprocessing or pooling.

[TabKit network](../../src/tabkit/models/lattice/modeling_lattice.py) · [Upstream code](https://github.com/hachure-ai/Lattice) · [Lattice weights](https://huggingface.co/hachure-ai/Lattice) · [Tiny weights](https://huggingface.co/hachure-ai/Lattice-tiny) · [Paper](https://arxiv.org/abs/2612.02229)
