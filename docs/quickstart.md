# Quickstart

Predict a flower species with a pretrained classifier, switch to regression, or train a small network on CPU. Each example runs independently.

Read [TabKit in 5 minutes](../examples/notebooks/TabKit_in_5_minutes.ipynb), explore the [interactive demo](https://lamda-tabular.github.io/TabKit/TabKit_in_5_minutes.html) or [run the notebook in Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/TabKit_in_5_minutes.ipynb) to see how two classifiers can tie on accuracy while making different mistakes.

For a worked example, choose a [tutorial](../examples/README.md#tutorials) by task.

| Task | What you will learn |
|---|---|
| [Classification](../examples/notebooks/classification.ipynb) | Use class probabilities to investigate mistakes and score a binary classifier. |
| [Regression](../examples/notebooks/regression.ipynb) | Measure prediction error and check how often an interval contains the observed value. |
| [Time series forecasting](../examples/notebooks/forecasting.ipynb) | Build features from past observations and predict a full year with a regressor. |

## Install TabKit

Use **Python 3.12+** and **PyTorch 2.9+**. See [Installation](installation.md) to set up a virtual environment, choose a PyTorch build or [install from source](installation.md#install-from-source).

For the prediction examples, include the [extras](models.md) for Kumo-Small and Lattice-tiny. TabKit downloads the pretrained weights on first use.

```bash
python -m pip install 'tfmkit[kumo,lattice]'
```

To run just the [CPU training example](#train-from-scratch), install the base package with `python -m pip install tfmkit`.

## Predict a class

Split Iris into labeled examples and held-out rows. The classifier sees the labeled rows as context during `fit` and keeps its pretrained weights fixed.

<!-- #region classification -->
```python [Classification]
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import tabkit as tk

X, y = load_iris(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, random_state=42
)

model = tk.AutoModel.from_name("Kumo-Small", task="classification")
model.fit(X_train, y_train)
print("Accuracy:", (model.predict(X_test) == y_test).mean())
```
<!-- #endregion classification -->

Replace `"Kumo-Small"` with `"Lattice-tiny"` and rerun the example to compare the two on the same split. Use `model.predict_proba(X_test)` for probabilities in `model.classes_` order.

Each model uses its default ensemble. Pass `num_estimators=1` to `from_name` to [run a single member](inference.md#single-member-and-ensemble-inference). See [table inference](inference.md) for categorical columns, local checkpoints and context selection.

## Predict a number

For a continuous target, select `regression`. Here we measure the mean absolute error in the original target units.

<!-- #region regression -->
```python [Regression]
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
import tabkit as tk

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

model = tk.AutoModel.from_name("Kumo-Small", task="regression")
model.fit(X_train, y_train)
print("MAE:", mean_absolute_error(y_test, model.predict(X_test)))
```
<!-- #endregion regression -->

For prediction intervals, choose a [model with distribution support](models.md#find-a-model) and [request quantiles](predictions.md#regression-distributions).

## Train from scratch

This example initializes a small Kumo classifier with random weights. Each of the five optimizer steps uses four new synthetic tables. It runs on CPU without downloading a checkpoint.

<!-- #region training -->
```python [Pretraining]
import tabkit as tk

config = tk.KumoConfig(
    cell_channels=32, icl_channels=64, num_embedding_layers=1, num_icl_layers=1
)
trainer = tk.Trainer(
    model=tk.AutoModelForTabClassification.from_config(config),
    args=tk.TrainingArguments(max_steps=5, batch_size=4),
    train_dataset=tk.GaussianPrior(task="classification", seed=42),
)
print("Updates:", trainer.train().steps)
```
<!-- #endregion training -->

To continue, [compare architectures on the same tasks](develop-a-model.md#compare-architectures-with-one-recipe), [choose an optimizer](trainer.md#choose-an-optimizer) or [fine-tune a checkpoint](finetuning.md) on your own table.
