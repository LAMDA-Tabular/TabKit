# Runnable examples

[Tutorials](#tutorials) · [Inference](#inference) · [Research](#research-examples) · [Training](#training) · [Model templates](#model-templates)

Run the Python examples from the repository root with `python -m examples.<folder>.<module>`. Each notebook includes its own setup.

## Tutorials

Explore the <a href="https://lamda-tabular.github.io/TabKit/TabKit_in_5_minutes.html" target="_blank" rel="noopener">interactive digit demo</a> in your browser, or open a [notebook](notebooks/) in Jupyter or Colab. Choose **Runtime → Run all** in Colab. Each notebook runs independently on CPU with Python 3.12+ and includes saved outputs.

### Start with a prediction task

| Notebook | What you will do | Run |
|---|---|---|
| [TabKit in 5 minutes](notebooks/TabKit_in_5_minutes.ipynb) | Find the digits two models both misread and see what changes when you double their context. | [Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/TabKit_in_5_minutes.ipynb) |
| [Classification](notebooks/classification.ipynb) | Read class probabilities on Iris, inspect a confusion matrix and choose the positive class for binary ROC AUC. | [Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/classification.ipynb) |
| [Regression](notebooks/regression.ipynb) | Compare predictions with the training median on Diabetes and check how often prediction intervals cover the target. | [Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/regression.ipynb) |
| [Forecasting](notebooks/forecasting.ipynb) | Forecast twelve months of AirPassengers in one call and compare with a seasonal baseline at three cutoffs. | [Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/forecasting.ipynb) |

### Experiment with models

| Notebook | What you will do | Run |
|---|---|---|
| [Compare three classifiers](notebooks/compare_models.ipynb) | Choose between Lattice, Kumo-Small and TabICLv2 using validation log loss. | [Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/compare_models.ipynb) |
| [Explain a prediction](notebooks/interpretability.ipynb) | Investigate an Iris mistake with permutation importance, SHAP, partial dependence and training-row deletions. | [Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/interpretability.ipynb) |
| [Explore embeddings and imputation](notebooks/explore_embeddings_and_imputation.ipynb) | Classify Iris flowers, estimate missing wine measurements and retrieve similar digits with embeddings. | [Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/explore_embeddings_and_imputation.ipynb) |
| [Study distribution shift](notebooks/research_with_tfms.ipynb) | Replay a changing data stream and isolate the effects of context, preprocessing and pooling. | [Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/research_with_tfms.ipynb) |
| [Build and pretrain DeepNW](notebooks/pretrain_deepnw.ipynb) | Write a PyTorch model, train on synthetic tables, reload it on Iris and try a gated Kumo encoder. | [Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/pretrain_deepnw.ipynb) |
| [Distill a TFM](notebooks/distill_a_tfm.ipynb) | Train a linear student on out-of-fold predictions and compare it with a hard-label baseline. | [Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/distill_a_tfm.ipynb) |
| [Benchmark fit and inference](notebooks/benchmark_tfms.ipynb) | Measure request-size effects, compute seconds per 1,000 rows and move to TabArena-Lite. | [Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/benchmark_tfms.ipynb) |

The first run downloads each pretrained model's weights. The DeepNW tutorial trains from scratch and needs no checkpoints.

## Inference

### Compare two classifiers

To run locally, use these commands from the [TabKit checkout](../README.md#quickstart). The first run downloads the Kumo-Small and Lattice-tiny weights. The `tabiclv2` extra covers the regression and fine-tuning examples below.

```bash
python -m pip install -e '.[kumo,lattice,tabiclv2]'
python -m examples.inference.quickstart
```

[quickstart.py](inference/quickstart.py) prints each model's accuracy on Iris and the class probabilities for its least confident prediction. To try another model, install its [extra](../docs/models.md) and pass its name to `--models`.

> [!TIP]
> To run offline, install the base package with `python -m pip install -e .` and run [`python -m examples.templates.add_model`](templates/add_model.py). It registers a small network and tests classification, regression and input gradients on CPU.

### Compare preprocessing and pooling

```bash
python -m examples.inference.compare_processing --models Kumo-Small Lattice-tiny
```

[compare_processing.py](inference/compare_processing.py) adds a categorical column and missing values to Wine. Each run uses the same 96 labeled rows and two ensemble members. Compare **validation log loss** within each model.

| Change | [Processing recipe](../docs/processing.md) |
|---|---|
| Process numerical and categorical columns separately | `tk.Dispatch(numerical="impute_median", categorical="one_hot")` |
| Use shared numerical transforms | `family.with_transforms("identity", "power", source="shared")` |
| Replace the second transform | `base.with_transforms("identity", "rank_gaussian")` |
| Average probabilities | `base.with_output(average_logits=False)` |
| Change temperature | `base.with_output(temperature=1.5)` |
| Smooth final probabilities | Register `smooth`, then call `base.append("output", "smooth")` |

### Predictions and network internals

| Run from the repository root | What to inspect |
|---|---|
| [`python -m examples.inference.regression --model TabICLv2`](inference/regression.py) | MAE in original units after a `log1p` transform and interval coverage when available. |
| [`python -m examples.inference.cached_inference --model Kumo-Small --cache-content repr`](inference/cached_inference.py) | Fit once, predict three batches and verify [snapshot](../docs/checkpoints.md) reload. Repeat with `--cache-content kv` to compare memory use. |
| [`python -m examples.inference.batched_forward --model Kumo-Small`](inference/batched_forward.py) | Raw scores, embeddings and hidden states for Iris and Wine in one batch. |
| [`python -m examples.inference.input_gradients --model TabICLv2`](inference/input_gradients.py) | The five largest absolute input gradients and their signs for one query. |

## Research examples

These scripts run on CPU by default. Change `--model` to repeat the experiment with a [compatible model](../docs/models.md#find-a-model).

```bash
python -m examples.research.robustness --model Kumo-Small --epsilon 0.15
python -m examples.research.semi_supervised --model TabICLv2 --threshold 0.95
python -m examples.research.streaming_context --model Kumo-Small
python -m examples.research.bayesian_optimization --model Kumo-Small --kind ei
python -m examples.research.conditional --model Kumo-Small
```

| Experiment | What changes | What stays fixed |
|---|---|---|
| [Distribution shift and robustness](research/robustness.py) | Compare clean queries, sensor bias and a single gradient step (FGSM) using [input gradients](../docs/pytorch.md#input-gradients). | The fitted context and training statistics. Perturbations use training standard deviations. |
| [Semi-supervised classification](research/semi_supervised.py) | Start with 24 labels. Refit if any pseudo-labels pass the confidence threshold. | The test split, kept separate from the unlabeled pool. |
| [Streaming regression](research/streaming_context.py) | Compare fixed, recent and [nearest-neighbor contexts](../docs/inference.md#choose-support-per-query) as the feature–target relationship changes. | The query stream. Only past observations supply labels. |
| [Bayesian optimization](research/bayesian_optimization.py) | Choose the next experiment by expected improvement, probability of improvement or a confidence bound. | The initial observations, candidate pool and evaluation budget. |
| [Conditional prediction](research/conditional.py) | Predict a missing measurement from two sets of observed columns. | The reference table and held-out wines. |

## Training

### Pretrain a model from scratch

```bash
python -m pip install -e '.[kumo-prior,trackio]'
python -m examples.training.pretrain --device cuda --workers 4
trackio show --project tabkit
```

[pretrain.py](training/pretrain.py) trains a scaled-down Kumo classifier for 600 updates using the [Kumo-Small stage 1 example recipe](training/recipes/kumo-stage1.json). Each update uses 64 online SCM tables of 1,024 rows. [Trainer](../docs/trainer.md) uses BF16, Muon + AdamW and cosine decay. The example compares the current weights with a random forest every 120 steps and reloads the final model for prediction on held-out rows. Set `--workers` to the number of CPU sampling processes per rank. The default is zero for inline sampling.

For a quick offline CPU check with the base package, use the [lightweight comparison recipes](../docs/develop-a-model.md#compare-architectures-with-one-recipe). They also work with an [external model](templates/deepnw/README.md).

```bash
python -m examples.training.pretrain --recipe examples/training/recipes/gaussian.json --steps 5 --no-trackio
python -m examples.templates.deepnw --recipe examples/training/recipes/gaussian.json --steps 5 --no-trackio
```

To [mix Kumo and TabICLv2 tasks](../docs/priors.md#mix-generators), install `.[kumo-prior,tabiclv2-prior]` and run the [mixture recipe](training/recipes/mixture.json).

```bash
PYTHONHASHSEED=0 python -m examples.training.pretrain --recipe examples/training/recipes/mixture.json --steps 5 --no-trackio
```

To [evaluate on subsampled TabArena tables](../docs/develop-a-model.md#compare-against-random-forest) with online training data, install `.[pretrain]` and pass `--eval-suite tabarena` with either `--prior kumo` or [`--prior tabiclv2`](../docs/develop-a-model.md#use-the-tabiclv2-data-engine). Pass `--task regression` to train a regressor. The [model development guide](../docs/develop-a-model.md) also covers TabPFNv2 and TabICLv2.

### Fine-tune a checkpoint

```bash
python -m examples.training.finetune --model Kumo-Small --task classification
python -m examples.training.finetune --model TabICLv2 --task regression --output results/tuned-regressor
```

[finetune.py](training/finetune.py) selects weights on validation data and evaluates the test set once. See [fine-tuning](../docs/finetuning.md) for the training loop.

## Model templates

[add_model.py](templates/add_model.py) registers one network with separate classification and regression weights. See [model integration](../docs/native-model-adaptation.md) to adapt it to your architecture.

Create an independent project from the checkout. [DeepNW](templates/deepnw/README.md) implements a new architecture. [GatedKumo](templates/gated_kumo/README.md) replaces a single encoder. Both include classification and regression tests.

```bash
tabkit init ../my-tfm --template deepnw
tabkit init ../my-kumo --template gated-kumo
```

Follow the README in either directory to train, export and reload the model. See [benchmark options](../benchmarks/README.md#inference-options) for evaluating the export.
