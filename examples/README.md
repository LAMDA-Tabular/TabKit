# Runnable examples

[Pretraining](#pretrain-a-model-from-scratch) · [Preprocessing](#compare-preprocessing-and-pooling) · [Research](#research-examples) · [Model internals](#predictions-and-network-internals) · [Fine-tuning and new models](#fine-tune-or-add-a-model)

## Try TabKit in Colab

Open the [quickstart notebook](quickstart.ipynb) in [Google Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/quickstart.ipynb) and select **Runtime → Run all**. All three examples run on CPU.

| Dataset | What to try |
|---|---|
| Iris | Select a flower and compare the class probabilities from Kumo-Small and Lattice-tiny. |
| Wine | Hide a measurement, [estimate it from the other columns](../docs/extensions/conditional-prediction.md), and check how often the prediction intervals contain the measured values. |
| Digits | Pick a handwritten digit and compare its five closest matches using raw pixels and [Kumo-Small embeddings](../docs/predictions.md#query-embeddings). |

## Compare two classifiers

To run locally, use these commands from the [TabKit checkout](../README.md#quickstart). The first run downloads the Kumo-Small and Lattice-tiny weights. The `tabiclv2` extra covers the regression and fine-tuning examples below.

```bash
python -m pip install -e '.[kumo,lattice,tabiclv2]'
python -m examples.quickstart
```

[quickstart.py](quickstart.py) prints each model's accuracy on Iris and the class probabilities for its least confident prediction. To try another model, install its [extra](../docs/models.md) and pass its name to `--models`.

> [!TIP]
> To run offline, install the base package with `python -m pip install -e .` and run [`python -m examples.add_model`](add_model.py). It registers a small network and tests classification, regression and input gradients on CPU.

## Pretrain a model from scratch

```bash
python -m pip install -e '.[kumo-prior,trackio]'
python -m examples.pretrain --device cuda --workers 4
trackio show --project tabkit
```

[pretrain.py](pretrain.py) trains a scaled-down Kumo classifier for 600 updates using the [Kumo-Small stage 1 example recipe](recipes/kumo-stage1.json). Each update uses 64 online SCM tables of 1,024 rows. [Trainer](../docs/trainer.md) uses BF16, Muon + AdamW and cosine decay. The example compares the current weights with a random forest every 120 steps and reloads the final model for prediction on held-out rows. Set `--workers` to the number of CPU sampling processes per rank. The default is zero for inline sampling.

For a quick offline CPU check with the base package, use the [lightweight comparison recipes](../docs/develop-a-model.md#compare-architectures-with-one-recipe). They also work with an [external model](similarity/README.md).

```bash
python -m examples.pretrain --recipe examples/recipes/gaussian.json --steps 5 --no-trackio
python -m examples.similarity --recipe examples/recipes/gaussian.json --steps 5 --no-trackio
```

To [mix Kumo and TabICLv2 tasks](../docs/priors.md#mix-generators), install `.[kumo-prior,tabiclv2-prior]` and run the [mixture recipe](recipes/mixture.json).

```bash
PYTHONHASHSEED=0 python -m examples.pretrain --recipe examples/recipes/mixture.json --steps 5 --no-trackio
```

To [evaluate on subsampled TabArena tables](../docs/develop-a-model.md#compare-against-random-forest) with online training data, install `.[pretrain]` and pass `--eval-suite tabarena` with either `--prior kumo` or [`--prior tabiclv2`](../docs/develop-a-model.md#use-the-tabiclv2-data-engine). Pass `--task regression` to train a regressor. The [model development guide](../docs/develop-a-model.md) also covers TabPFNv2 and TabICLv2.

## Compare preprocessing and pooling

```bash
python -m examples.compare_processing --models Kumo-Small Lattice-tiny
```

[compare_processing.py](compare_processing.py) adds a categorical column and missing values to Wine. Each run uses the same 96 labeled rows and two ensemble members. Compare **validation log loss** within each model.

| Change | [Processing recipe](../docs/processing.md) |
|---|---|
| Process numerical and categorical columns separately | `tk.Dispatch(numerical="impute_median", categorical="one_hot")` |
| Use shared numerical transforms | `family.with_transforms("identity", "power", source="shared")` |
| Replace the second transform | `base.with_transforms("identity", "rank_gaussian")` |
| Average probabilities | `base.with_output(average_logits=False)` |
| Change temperature | `base.with_output(temperature=1.5)` |
| Smooth final probabilities | Register `smooth`, then call `base.append("output", "smooth")` |

## Research examples

These scripts run on CPU by default. Change `--model` to repeat the experiment with a [compatible model](../docs/models.md#find-a-model).

```bash
python -m examples.robustness --model Kumo-Small --epsilon 0.15
python -m examples.semi_supervised --model TabICLv2 --threshold 0.95
python -m examples.streaming_context --model Kumo-Small
python -m examples.bayesian_optimization --model Kumo-Small --kind ei
```

| Experiment | What changes | What stays fixed |
|---|---|---|
| [Distribution shift and robustness](robustness.py) | Compare clean queries, sensor bias and a single gradient step (FGSM) using [input gradients](../docs/pytorch.md#input-gradients). | The fitted context and training statistics. Perturbations use training standard deviations. |
| [Semi-supervised classification](semi_supervised.py) | Start with 24 labels. Refit if any pseudo-labels pass the confidence threshold. | The test split, kept separate from the unlabeled pool. |
| [Streaming regression](streaming_context.py) | Compare fixed, recent and [nearest-neighbor contexts](../docs/inference.md#choose-support-per-query) as the feature–target relationship changes. | The query stream. Only past observations supply labels. |
| [Bayesian optimization](bayesian_optimization.py) | Choose the next experiment by expected improvement, probability of improvement or a confidence bound. | The initial observations, candidate pool and evaluation budget. |

## Predictions and network internals

| Run from the repository root | What to inspect |
|---|---|
| [`python -m examples.regression --model TabICLv2`](regression.py) | MAE in original units after a `log1p` transform and interval coverage when available. |
| [`python -m examples.conditional --model Kumo-Small`](conditional.py) | Predict different Wine columns, combine distributions and sample values. |
| [`python -m examples.cached_inference --model Kumo-Small --cache-content repr`](cached_inference.py) | Fit once, predict three batches and verify [snapshot](../docs/checkpoints.md) reload. Repeat with `--cache-content kv` to compare memory use. |
| [`python -m examples.batched_forward --model Kumo-Small`](batched_forward.py) | Raw scores, embeddings and hidden states for Iris and Wine in one batch. |
| [`python -m examples.input_gradients --model TabICLv2`](input_gradients.py) | The five largest absolute input gradients and their signs for one query. |

## Fine-tune or add a model

```bash
python -m examples.finetune --model Kumo-Small --task classification
python -m examples.finetune --model TabICLv2 --task regression --output results/tuned-regressor
```

[finetune.py](finetune.py) selects weights on validation data and evaluates the test set once. See [fine-tuning](../docs/finetuning.md) for the training loop.

[add_model.py](add_model.py) registers one network with separate classification and regression weights. See [model integration](../docs/native-model-adaptation.md) to adapt it to your architecture.

Create an independent project from the checkout. [Similarity](similarity/README.md) implements a new architecture. [GatedKumo](gated_kumo/README.md) replaces a single encoder. Both include classification and regression tests.

```bash
tabkit init ../my-tfm --template similarity
tabkit init ../my-kumo --template gated-kumo
```

Follow the README in either directory to train, export and reload the model. See [benchmark options](../benchmarks/README.md#inference-options) for evaluating the export.
