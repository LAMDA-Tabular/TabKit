# TabKit

[TabKit](https://github.com/LAMDA-Tabular/TabKit) is a unified framework for defining, training, and running tabular foundation models in PyTorch. Compare TabPFN, TabICL, Kumo and Lattice with `fit` and `predict`, or work directly with the underlying PyTorch modules to train a new model.

[TabKit in 5 minutes](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/TabKit_in_5_minutes.ipynb) · [More tutorials](https://lamda-tabular.github.io/TabKit/examples.html#tutorials) · [Model guides](https://lamda-tabular.github.io/TabKit/models.html#model-guides)

## Installation

Use Python 3.12+ and PyTorch 2.9+. Install `tfmkit` and use `import tabkit as tk`. The alternative package [`tabkit-tfm`](https://pypi.org/project/tabkit-tfm/) installs the matching `tfmkit` release with the same extras.

```bash
python -m pip install tfmkit
python -m tabkit list-models
```

## Classify Iris flowers with Kumo-Small

Install the Kumo extra to download the weights on first use.

```bash
python -m pip install 'tfmkit[kumo]'
```

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

import tabkit as tk

X, y = load_iris(as_frame=True, return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
model = tk.AutoModel.from_name("Kumo-Small", task="classification")
model.fit(X_train, y_train)
print((model.predict(X_test) == y_test).mean())
```

Here `fit` supplies labeled examples for in-context learning and keeps the weights fixed. To try another classifier, choose a name and install its extra from the [model catalog](https://github.com/LAMDA-Tabular/TabKit/blob/main/docs/models.md).

## Train a model

[Fine-tune a checkpoint](https://github.com/LAMDA-Tabular/TabKit/blob/main/docs/finetuning.md) on your table or [pretrain a model from scratch](https://github.com/LAMDA-Tabular/TabKit/blob/main/docs/develop-a-model.md) on synthetic tasks. Both use the same [Trainer](https://github.com/LAMDA-Tabular/TabKit/blob/main/docs/trainer.md).

[Documentation](https://lamda-tabular.github.io/TabKit/) · [Examples](https://github.com/LAMDA-Tabular/TabKit/tree/main/examples) · [Benchmarks](https://github.com/LAMDA-Tabular/TabKit/tree/main/benchmarks)
