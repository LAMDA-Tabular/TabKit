<h1 align="center">
  <img src="docs/assets/tabkit-logo.svg" width="201" alt="TabKit">
</h1>

<h3 align="center">A unified framework for tabular foundation models</h3>

<p align="center">One interface. Modular architectures. From pretraining to inference.</p>

<p align="center">
  <a href="https://pypi.org/project/tfmkit/"><img src="https://img.shields.io/pypi/v/tfmkit?label=PyPI&amp;labelColor=374151&amp;color=0073b7" alt="PyPI version"></a>
  <a href="https://pepy.tech/projects/tfmkit"><img src="https://static.pepy.tech/personalized-badge/tfmkit?period=total&amp;units=INTERNATIONAL_SYSTEM&amp;left_color=BLACK&amp;right_color=GREEN&amp;left_text=downloads" alt="PyPI Downloads"></a>
  <a href="docs/models.md"><img src="https://img.shields.io/badge/34_models-41_variants-6f42c1?labelColor=374151" alt="34 models, 41 variants"></a>
  <a href="https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/TabKit_in_5_minutes.ipynb"><img src="https://img.shields.io/badge/Try_in_Colab-374151?logo=googlecolab&amp;logoColor=F9AB00" alt="Try in Colab"></a>
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/Contributions-Welcome-2ea44f?labelColor=374151" alt="Contributions Welcome"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="https://lamda-tabular.github.io/TabKit/">Documentation</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="#pretrain-and-fine-tune-models">Training</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="https://lamda-tabular.github.io/TabKit/examples.html#tutorials">Tutorials</a> ·
  <a href="docs/faq.md">FAQ</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="#citation">Citation</a>
</p>

**TabKit** is an open-source PyTorch framework for [tabular foundation models](docs/models.md), designed to advance TFM research and facilitate applications across diverse domains. It provides a unified interface for pretraining, fine-tuning, inference, and benchmarking.

<p align="center">
  <a href="docs/assets/tabkit-animation.mp4"><img src="docs/assets/tabkit-animation.webp" width="500" alt="Thirteen model logos come together to form the TabKit icon"></a>
</p>

<a id="news"></a>

## 📢 News

- **Dec 30, 2026** — [Lattice-1.1](docs/model-cards/lattice-1.1.md) is now available in Small and Tiny variants for classification and regression.
- **Dec 28, 2026** — TabKit now supports [RefineICL-2](docs/model-cards/refineicl-2.md) and [FirePFN](docs/model-cards/firepfn.md) for classification and regression.
- **Dec 25, 2026** — [TabKit 0.1.1](https://github.com/LAMDA-Tabular/TabKit/releases/tag/v0.1.1) brings [streaming context selection](docs/inference.md#sample-a-stream), [out-of-fold predictions](docs/extensions/oof.md) and [memory-aware batching](docs/runtime.md#batching) to the table API.
- **Dec 22, 2026** — Added [EXAONE-Tabular-1.5](docs/model-cards/exaone-tabular-1.5.md) for classification and regression.
- **Dec 17, 2026** — The new [Trainer](docs/trainer.md) supports [pretraining from scratch](docs/develop-a-model.md) and [fine-tuning pretrained models](docs/finetuning.md).
- **Dec 15, 2026** — New [extensions](docs/extensions/README.md) cover model interpretation, unsupervised learning, many-class classification and TabEBM.
- **Dec 14, 2026** — Compare predictive performance, fit time, and inference time across models on [TabArena-Lite](benchmarks/tabarena/README.md#tabarena-lite-results) using the same evaluation protocol.
- **Dec 12, 2026** — TabKit began with native PyTorch implementations of [36 variants across 30 model families](docs/models.md), including TabPFN, TabICL, Kumo, and Lattice.

<a id="introduction"></a>

## 📖 Introduction

**Tabular foundation models (TFMs)** are neural networks pretrained on a wide range of tabular prediction tasks to generalize to new datasets with different features and targets. TabKit focuses on models such as [TabPFN](https://www.nature.com/articles/s41586-024-08328-6) and [TabICL](https://proceedings.mlr.press/v267/qu25d.html) that use **in-context learning (ICL)**. Given a new table, these models use labeled rows (the *support set*) to predict a class or a continuous value for each *query row* without updating their weights.

**TabKit** implements each architecture as a [PyTorch module](docs/pytorch.md) and exposes it through a [scikit-learn-style interface](docs/inference.md) for classification and regression. To switch models, change the name passed to `AutoModel.from_name`. You can also work directly with the same network to [extract representations](docs/predictions.md#query-embeddings), modify layers, or [fine-tune a checkpoint](docs/finetuning.md).

TabKit separates the network from [preprocessing, ensembling, and postprocessing](docs/processing.md). For example, you can implement a [context selection strategy](docs/inference.md#choose-support-per-query) once and study how it performs across model families under [distribution shift](examples/research/streaming_context.py). When [developing a new architecture](docs/develop-a-model.md), you can reuse the same [Trainer](docs/trainer.md), data generators, and [benchmark protocols](benchmarks/README.md).

<a id="features"></a>

## ✨ Features

### Supported models

TabKit supports **41 variants across 34 model families**. The [model catalog](docs/models.md) lists tasks, installation extras and checkpoint requirements for each variant, with links to the PyTorch forward passes. [Filter models by capability](docs/models.md#find-a-model) before downloading weights.

<details>
<summary><strong>Browse all models by architecture and release date</strong></summary>

Each model name links to its official repository. Pass the name to `tk.AutoModel.from_name`. Each group lists the [newest releases first](docs/models.md#release-dates). Sizes of the same generation share a row.

| Architecture                                                             | Introduced | Model                                                                                                                                                                                                          |
| ------------------------------------------------------------------------ | ---------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Cell-level ICL](docs/models.md#cell-level-icl)                           | Nov 2026   | [LimiX-2-1016](https://github.com/limix-ldm-ai/LimiX)                                                                                                                                                           |
|                                                                          | Oct 2026   | [FTFM](https://github.com/machinelearningnuremberg/ftfm-official)                                                                                                                                               |
|                                                                          | Jul 2026   | [EXAONE-Tabular](https://github.com/LGAI-Research/EXAONE-Tabular)                                                                                                                                               |
|                                                                          | Jun 2026   | [Nori](https://github.com/Synthefy/synthefy-nori), [Nori-30M](https://github.com/Synthefy/synthefy-nori)                                                                                                         |
|                                                                          | Mar 2026   | [TabPFN-2.6](https://github.com/PriorLabs/TabPFN)                                                                                                                                                               |
|                                                                          | Nov 2025   | [RealTabPFN-2.5](https://github.com/PriorLabs/TabPFN)                                                                                                                                                           |
|                                                                          | Jun 2025   | [SAP-RPT-OSS](https://github.com/SAP-samples/sap-rpt-1-oss)                                                                                                                                                     |
|                                                                          | Jan 2025   | [TabPFNv2](https://github.com/PriorLabs/TabPFN)                                                                                                                                                                 |
| [Row-level ICL (single-stage)](docs/models.md#row-level-icl-single-stage) | Sep 2026   | [TabDPT-1.3](https://github.com/layer6ai-labs/TabDPT-inference)                                                                                                                                                 |
|                                                                          | Jun 2026   | [TabDPT-Turbo](https://github.com/layer6ai-labs/TabDPT-inference)                                                                                                                                               |
|                                                                          | Jun 2026   | [TabSwift](https://github.com/LAMDA-Tabular/TabSwift)                                                                                                                                                           |
|                                                                          | Oct 2024   | [TabDPT](https://github.com/layer6ai-labs/TabDPT-inference)                                                                                                                                                     |
| [Row-level ICL (two-stage)](docs/models.md#row-level-icl-two-stage)       | Dec 2026   | [RefineICL-2](https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2)                                                                                                                                  |
|                                                                          | Dec 2026   | [Lattice-1.1-Small](https://github.com/hachure-ai/Lattice), [Lattice-1.1-Tiny](https://github.com/hachure-ai/Lattice)                                                                                           |
|                                                                          | Dec 2026   | [EXAONE-Tabular-1.5](https://github.com/LGAI-Research/EXAONE-Tabular/tree/v1.5)                                                                                                                                 |
|                                                                          | Dec 2026   | [LightPFN-2](https://github.com/GioOtto/LightPFN)                                                                                                                                                               |
|                                                                          | Dec 2026   | [FirePFN](https://github.com/LUH-AI/FirePFN)                                                                                                                                                                    |
|                                                                          | Dec 2026   | [TabSil-1.5](https://github.com/Aiden-Jeon/tabsil)                                                                                                                                                              |
|                                                                          | Nov 2026   | [Causilo-1.5](https://github.com/nums-ai/causilo)                                                                                                                                                               |
|                                                                          | Nov 2026   | [Lattice](https://github.com/hachure-ai/Lattice), [Lattice-tiny](https://github.com/hachure-ai/Lattice)                                                                                                         |
|                                                                          | Nov 2026   | [Inpriora](https://github.com/ai-for-data/inpriora)                                                                                                                                                             |
|                                                                          | Nov 2026   | [Seldon](https://github.com/Neuralk-AI/neuralk_oss), [Seldon-Mini](https://github.com/Neuralk-AI/neuralk_oss)                                                                                                    |
|                                                                          | Oct 2026   | [TabAbax](https://github.com/tababax-research/TabAbax)                                                                                                                                                          |
|                                                                          | Oct 2026   | [LightPFN](https://github.com/GioOtto/LightPFN)                                                                                                                                                                 |
|                                                                          | Sep 2026   | [Kumo-Tabular-Small](https://github.com/NVIDIA/structured-data-models), [Kumo-Tabular-Medium](https://github.com/NVIDIA/structured-data-models), [Kumo-Tabular](https://github.com/NVIDIA/structured-data-models) |
|                                                                          | Sep 2026   | [TabPFN-3.5](https://github.com/PriorLabs/TabPFN), [TabPFN-3.5-Fast](https://github.com/PriorLabs/TabPFN)                                                                                                        |
|                                                                          | Sep 2026   | [Causilo](https://github.com/nums-ai/causilo)                                                                                                                                                                   |
|                                                                          | Sep 2026   | [Xiaomi-TabLDM](https://github.com/xiaomi-research/xiaomi-tabldm)                                                                                                                                               |
|                                                                          | Jun 2026   | [TabFM](https://github.com/google-research/tabfm)                                                                                                                                                               |
|                                                                          | Jun 2026   | [TabH2O](https://github.com/h2oai/h2ofm)                                                                                                                                                                        |
|                                                                          | May 2026   | [TabPFN-3](https://github.com/PriorLabs/TabPFN)                                                                                                                                                                 |
|                                                                          | Feb 2026   | [TabICLv2](https://github.com/soda-inria/tabicl)                                                                                                                                                                |
|                                                                          | Nov 2025   | [OrionMSP](https://github.com/Lexsi-Labs/Orion-MSP)                                                                                                                                                             |
|                                                                          | Feb 2025   | [TabICL](https://github.com/soda-inria/tabicl)                                                                                                                                                                  |

For Kumo, you can also use `Kumo-Small`, `Kumo-Medium` and `Kumo-Large`. The large model's registered name is `Kumo-Tabular`.

</details>

### Pretrain and fine-tune models

Use [`Trainer`](docs/trainer.md) to [pretrain a model from scratch](#pretrain-a-model-from-scratch) or [fine-tune a checkpoint](docs/finetuning.md) on your own tables. Choose the architecture, [data prior](docs/priors.md) and [optimizer](docs/trainer.md#choose-an-optimizer) independently to [compare models under the same training recipe](docs/develop-a-model.md#compare-architectures-with-one-recipe).

### Build on shared PyTorch components

Use [row embeddings and member predictions](docs/predictions.md) as inputs to another method. For experiments inside a model, [differentiate predictions with respect to input features](docs/pytorch.md#input-gradients) or run a task head on [several tables at once](examples/inference/batched_forward.py).

### Switch preprocessing and postprocessing

Define a [`ProcessingRecipe`](docs/processing.md) once and pass `processing=recipe` to each compatible estimator. The [Wine example](examples/README.md#compare-preprocessing-and-pooling) fits Kumo-Small and Lattice-tiny on the same 96 labeled rows, then measures how changing one transform affects log loss on held-out rows.

- **Inputs.** Select the labeled rows, impute missing values and apply different transforms to numerical and categorical columns. Each fit learns its statistics from the selected rows.
- **Experiments.** [Inspect and edit transformed inputs](docs/processing.md#reuse-fitted-inputs) to see how a feature affects predictions. On supported models, you can change a single ensemble member's input and reuse the fitted context.
- **Outputs.** Average logits or probabilities, adjust the temperature or [register an output transform](docs/processing.md#customize-pooling-and-final-outputs). For regression, transform the target before fitting and report predictions in the original units.

### Choose attention backends and KV cache quantization

Set `attention_backend` and `kv_cache_format` independently in `tk.AutoModel.from_name`. On [supported models](docs/runtime.md#attention-compute-and-kv-storage), you can keep PyTorch SDPA and quantize only the cached keys and values.

<details>
<summary><strong>Attention backends and KV cache formats</strong></summary>

| Component               | Built-in options                                                                                               |
| ----------------------- | -------------------------------------------------------------------------------------------------------------- |
| Attention backend       | `native` (model default), `sdpa` (PyTorch), `chunked_sdpa` (split queries into chunks), `fp8` (Triton) |
| KV cache precision      | `native` (unquantized) or `auto` (backend preference)                                                      |
| Per-head quantization   | `fp8_per_head` or `fp8_per_head_centered` (center keys before quantization)                                |
| Per-member quantization | `int8_per_member` or `fp8_per_member`                                                                      |
| Mixed precision         | `int8_key_fp8_value` (INT8 keys and FP8 values)                                                              |

FP8 attention uses compatible CUDA kernels and falls back to SDPA for other inputs. [Check model support and inspect the active backend](docs/runtime.md#attention-compute-and-kv-storage).

</details>

<a id="quickstart"></a>

## 🚀 Quickstart

[**TabKit in 5 minutes**](https://lamda-tabular.github.io/TabKit/tutorials/five-minutes.html) · [Interactive demo](https://lamda-tabular.github.io/TabKit/TabKit_in_5_minutes.html) · [Run in Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/TabKit_in_5_minutes.ipynb) · [All tutorials](examples/README.md#tutorials)

### Installation

TabKit requires **Python 3.12+** and **PyTorch 2.9+**. For the prediction example, install [`tfmkit`](https://pypi.org/project/tfmkit/) with the [extras](docs/models.md) for Kumo-Small and Lattice-tiny. Import it as `tabkit`.

```bash
python -m pip install 'tfmkit[kumo,lattice]'
```

For the [CPU pretraining example](#pretrain-a-model-from-scratch) alone, run `python -m pip install tfmkit`. See the [installation guide](docs/installation.md) for virtual environments and CPU or CUDA builds.

<details>
<summary><strong>For developers · Install from source</strong></summary>

Use an editable install to try changes to the Python code without reinstalling TabKit.

```bash
git clone https://github.com/LAMDA-Tabular/TabKit.git
cd TabKit
python -m pip install -e '.[kumo,lattice]'
```

</details>

### One interface, multiple models

Switch between Kumo-Small and Lattice-tiny by changing only the model name. Both use the same `fit` and `predict` calls to classify flowers in the Iris dataset. TabKit downloads the weights on first use unless you supply [local checkpoints](docs/inference.md#weights-and-inputs).

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

import tabkit as tk

iris = load_iris(as_frame=True)
X, y = iris.data, iris.target_names[iris.target]
X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, random_state=42)

for name in ("Kumo-Small", "Lattice-tiny"):
    model = tk.AutoModel.from_name(name, task="classification")
    model.fit(X_train, y_train)
    labels = model.predict(X_val)
    print(name, f"{(labels == y_val).mean():.1%} accuracy")
```

Here `fit` prepares the labeled rows as context and keeps the weights fixed. Use `predict_proba` for probabilities in `model.classes_` order. For [regression](examples/inference/regression.py), set `task="regression"` and supply a numerical target.

TabKit uses each model's default ensemble. Pass `num_estimators=1` to `from_name` to [run a single member](docs/inference.md#single-member-and-ensemble-inference).

Try a notebook on [classification](examples/notebooks/classification.ipynb), [regression with prediction intervals](examples/notebooks/regression.ipynb) or [time series forecasting](examples/notebooks/forecasting.ipynb). Each runs independently on CPU.

### Pretrain a model from scratch

Train a small Kumo classifier on CPU without downloading weights or datasets. At each of five training steps, `GaussianPrior` generates four new tables and `Trainer` updates the model weights.

```python
import tabkit as tk

config = tk.KumoConfig(
    cell_channels=32, icl_channels=64, num_embedding_layers=1, num_icl_layers=1
)
model = tk.AutoModelForTabClassification.from_config(config)
trainer = tk.Trainer(
    model=model,
    args=tk.TrainingArguments(max_steps=5, batch_size=4),
    train_dataset=tk.GaussianPrior(task="classification", seed=42),
    inference_recipe=tk.AutoModel.from_name("Kumo-Small", task="classification").recipe,
)
result = trainer.train()
print(f"Completed {result.steps} updates")

path = trainer.save_model("results/kumo-classifier")
classifier = tk.AutoModel.from_pretrained(path, interface="estimator")
```

The export pairs your trained weights with Kumo-Small's inference recipe. Use `classifier.fit(X_train, y_train)` on a new table. To develop a new model, [start a standalone project](docs/native-model-adaptation.md#start-a-model-project) and either [write the network](examples/templates/deepnw/README.md) or [replace one encoder](examples/templates/gated_kumo/README.md).

For a longer run, try the [600-step example](examples/README.md#pretrain-a-model-from-scratch) with a random forest baseline and learning curves in Trackio. The [Trainer guide](docs/trainer.md#save-and-reuse-the-processor) covers processors, decoders and publishing.

<a id="compare-fit-and-inference-times-under-the-same-protocol"></a>
<a id="benchmarks"></a>

## 📊 Benchmarks

We evaluated 17 TabKit models on all 51 [TabArena-Lite](benchmarks/tabarena/README.md#tabarena-lite-results) datasets. For the 14 models with matching upstream versions on the same RTX PRO 6000, the median absolute Elo difference was **0.86**.

Under TabKit’s [shared timing protocol](benchmarks/README.md#compare-models-under-one-protocol), fit time includes eight validation folds and a full refit. Inference time includes CPU-to-GPU context transfers.

<details>
<summary><strong>TabArena-Lite results</strong></summary>

Each chart compares upstream implementations (left) with TabKit (right) on the same axes. The horizontal axis shows median time per 1,000 rows. The vertical axis shows Improvability (%), where lower values indicate scores closer to the best observed results. Purple markers show the Pareto front.

[![TabArena-Lite fit time Pareto fronts on RTX PRO 6000. Upstream implementations on the left and TabKit on the right.](benchmarks/tabarena/results/tabarena-lite/fit-comparison.svg)](benchmarks/tabarena/README.md#quality-versus-time)

[![TabArena-Lite inference time Pareto fronts on RTX PRO 6000. Upstream implementations on the left and TabKit on the right.](benchmarks/tabarena/results/tabarena-lite/inference-comparison.svg)](benchmarks/tabarena/README.md#quality-versus-time)

Each pair shows **upstream → TabKit**, with the lower time in bold. Across the 51 datasets, **s/1k** reports the median seconds per 1,000 rows and **total** sums the measured seconds. **Speedup** is upstream Infer s/1k divided by TabKit Infer s/1k.

| Model | Elo ↑ | Fit s/1k ↓ | Fit total (s) ↓ | Infer s/1k ↓ | Infer total (s) ↓ | Speedup ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Causilo-1.5 | 2129.57 → 2129.57 | **0.8982** → 1.3393 | **1102.50** → 1419.98 | 0.24448 → **0.13589** | 207.16 → **72.14** | 1.80× |
| Kumo-Large | 2059.55 → 2059.55 | 2.4681 → **1.8751** | 2855.00 → **2495.44** | 0.25402 → **0.14991** | 160.74 → **139.01** | 1.69× |
| RefineICL-2 | 2045.40 → 2047.50 | 2.6457 → **1.0733** | 1703.91 → **1277.45** | 0.32281 → **0.09364** | 149.59 → **70.07** | 3.45× |
| Seldon | 1943.34 → 1942.32 | 1.5511 → **1.0064** | 1406.25 → **1262.69** | 0.11464 → **0.06393** | 160.14 → **64.74** | 1.79× |
| TabPFN-3.5 | 1867.61 → 1866.76 | **1.0222** → 1.1183 | 1305.08 → **1216.03** | 0.27638 → **0.08017** | 230.94 → **65.87** | 3.45× |
| TabICLv2 | 1562.36 → 1563.23 | 0.8454 → **0.6765** | 857.49 → **506.13** | 0.12642 → **0.05042** | 89.08 → **24.79** | 2.51× |

[![TabArena-Lite inference time versus parameter count × ensemble size. The left panel shows 14 upstream implementations and the right shows 17 TabKit models.](benchmarks/tabarena/results/tabarena-lite/parameters-ensemble-inference.svg)](benchmarks/tabarena/results/tabarena-lite/parameters-ensemble-inference.svg)

The horizontal axis shows [parameter count × configured ensemble size](benchmarks/tabarena/results/tabarena-lite/parameters.csv), averaged over 38 classification and 13 regression datasets. Lower points indicate faster median inference per 1,000 test rows. Across the 14 matched models, median inference time correlated more strongly with this product in TabKit (Spearman’s ρ = **0.921**) than in the upstream implementations (ρ = **0.851**).

[See all results and the timing protocol](benchmarks/tabarena/README.md#tabarena-lite-results)

</details>

[Run TabArena-Lite](benchmarks/tabarena/README.md#run-a-benchmark) · [Run TabArena Full](benchmarks/tabarena/README.md#tabarena-full) · [Run BeyondArena Lite](benchmarks/tabarena/README.md#beyondarena-lite) · [Explore TALENT](benchmarks/talent/README.md)

<a id="applications"></a>

## 🧩 Applications

TabKit's [extensions](docs/extensions/README.md) use the same estimator interface across model families. Each guide includes a runnable example and lists what you need to get started.

| Application                                                    | What you can do                                                                                                                             |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| [Conformal prediction](docs/extensions/conformal-prediction.md) | Use held-out data to calibrate prediction sets for classification or prediction intervals for regression.                                   |
| [Conditional randomization](docs/extensions/conditional-prediction.md#conditional-randomization) | Test whether a feature helps predict the target given the other columns. |
| [Bayesian optimization](docs/predictions.md#bayesian-optimization) | Rank candidates by expected improvement, probability of improvement or a confidence bound. |
| [Interpretability](docs/extensions/interpretability.md) | Use `tk.analyze` to inspect member disagreement and [feature importance](docs/extensions/grouped-permutation-importance.md), or [explain a prediction](examples/notebooks/interpretability.ipynb) with SHAP and training-row deletions. |
| [Unsupervised learning](docs/extensions/unsupervised.md)        | Impute missing values, detect outliers and sample new rows from mixed numerical and categorical data.                                       |
| [Synthetic data generation](docs/extensions/tabebm.md)          | Generate numerical samples for each class with TabEBM.                                                                                      |
| [Many-class classification](docs/extensions/many-class.md)      | Split a task that exceeds a model's class limit into smaller classification problems.                                                       |
| [Multi-output classification and regression](docs/extensions/multioutput.md) | Predict multiple labels with `MultiOutputClassifier` or numerical targets with `MultiOutputRegressor`. |
| [Out-of-fold learning](docs/extensions/oof.md)                | Collect held-out predictions and embeddings, calibrate probabilities and learn ensemble weights across folds. |
| [Prediction tools](docs/extensions/prediction-tools.md)        | Review labels, measure uncertainty and distill a teacher into a smaller student. |
| [Context tools](docs/extensions/context-tools.md)              | Sample support rows, explain their influence and compare predictions with paired intervals. |
| [Imbalanced classification](docs/extensions/imbalanced-classification.md) | Balance a fixed context budget, optionally fill class shortfalls with SMOTE and restore training class priors. |
| Decision thresholds | Tune [binary](docs/extensions/binary-decision-threshold.md) or [multiclass](docs/extensions/multiclass-decision-threshold.md) decisions while preserving the original probabilities. |
| [Monotone prediction](docs/extensions/monotone.md) | Constrain binary probabilities or regression predictions to increase or decrease with selected features. |
| [Ensembling](docs/extensions/fitted-ensemble.md)                | Combine fitted models from different families and [learn their weights](docs/extensions/ensemble-weights.md) on validation data.             |
| [Adaptive inference](docs/extensions/adaptive-ensemble.md)      | Run additional models only on rows where the first models disagree most.                                                                    |

The [research examples](examples/README.md#research-examples) show how to study distribution shift, adversarial robustness, semi-supervised learning and streaming data.

## Contributing

**Contributions are welcome!** You can help by reproducing a bug, improving a guide, sharing a runnable example or reviewing a [pull request](https://github.com/LAMDA-Tabular/TabKit/pulls). [Open an issue](https://github.com/LAMDA-Tabular/TabKit/issues/new/choose) to discuss an idea, or [submit a PR directly](CONTRIBUTING.md#pull-requests) if your change is ready.

- **Models.** [Propose an original architecture](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=original-model.yml), [adapt a published model](docs/native-model-adaptation.md) or [register an external model](examples/templates/add_model.py).
- **Training and inference.** Contribute a [data prior](docs/trainer.md#register-a-generator), a [processing step](docs/processing.md) or a [runtime optimization](docs/runtime.md).
- **Benchmarks.** [Add a benchmark](CONTRIBUTING.md#add-a-benchmark) or reproduce [published results](benchmarks/README.md).

Every [new model or variant in the catalog](CONTRIBUTING.md#add-a-model) requires **released weights and reproducible TabArena-Lite results** from TabKit. BeyondArena Lite results are optional.

## Licenses

TabKit's original code is licensed under [Apache 2.0](LICENSE). [Third-party code and assets](THIRD_PARTY_LICENSES.md) retain their own licenses and attribution notices. Pretrained weights are distributed separately under each publisher's terms.

## Acknowledgements

TabKit builds on the collective work of the tabular foundation model community. We thank the authors and developers of the [models supported by TabKit](#supported-models) for sharing their research, implementations, and pretrained checkpoints.

We are especially grateful to the teams whose work shaped TabKit's shared components, training tools, and benchmarks.

- [Hugging Face Transformers](https://github.com/huggingface/transformers) inspired TabKit's unified model interface and the way we organize model families.
- [NVIDIA Structured Data Models](https://github.com/NVIDIA/structured-data-models) provided the foundation for parts of our attention, KV caching, and optimized inference code. We adapted its Kumo Tabular recipe and data loader for pretraining across model architectures.
- [TabICL](https://github.com/soda-inria/tabicl) provided the original implementations of both model generations and the synthetic data generator for TabICLv2 pretraining.
- [modded-nanoTabPFN](https://github.com/borawhocodess/modded-nanotabpfn) inspired our choice of evaluation tasks and the Random Forest baseline for monitoring pretraining.
- [TabPFN Extensions](https://github.com/PriorLabs/tabpfn-extensions) provided tools for interpretability and unsupervised learning that we adapted across model families.
- [Lattice](https://github.com/hachure-ai/Lattice) provided methods we adapted for ensemble weighting, permutation importance, and decision threshold selection.
- [TabArena](https://github.com/autogluon/tabarena) provides the evaluation protocols and leaderboard tools for TabArena v0.1 and BeyondArena.
- [TALENT](https://github.com/LAMDA-Tabular/TALENT) provides the data loaders, timers, and scoring routines for our fixed-split benchmarks.

## Related Projects

Explore more open-source projects from our team.

| Project                                                                                       | What you can do                                                                                  |
| --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| [TALENT](https://github.com/LAMDA-Tabular/TALENT)                                              | Evaluate tabular models on 300 classification and regression datasets.                           |
| [TALENT Leaderboard](https://huggingface.co/spaces/LAMDA-Tabular/TALENT-leaderboard)           | Compare rankings and per-dataset scores on TALENT-300 and TALENT-Tiny.                           |
| [Tabular-Survey](https://github.com/LAMDA-Tabular/Tabular-Survey)                              | Explore papers and code on representation learning for tabular data.                             |
| [Lattice](https://github.com/hachure-ai/Lattice)                                               | Try Lattice or Lattice-tiny for in-context classification and regression.                                                                                                                              |
| [TabSwift](https://github.com/LAMDA-Tabular/TabSwift)                                          | Use a single checkpoint for classification and regression with row-wise attention.               |
| [Retro](https://github.com/LAMDA-Tabular/Retro)                                                | Make in-context predictions with a model that reuses representations from earlier layers.        |
| [TabCausal](https://github.com/LAMDA-Tabular/TabCausal)                                        | Infer directed causal graphs from observational data alone or combined with interventional data. |
| [CausalArena Leaderboard](https://huggingface.co/spaces/LAMDA-Tabular/CausalArena-leaderboard) | Compare causal discovery methods on 1,200 structural causal models and 13 real-world datasets.   |

## Citation

If you use TabKit in your research, please cite the software using [CITATION.cff](CITATION.cff) or the BibTeX entry below.

```bibtex
@misc{tabkit2026,
  author = {{TabKit Team}},
  title  = {{TabKit}: A Unified Toolkit for Tabular Foundation Models},
  year   = {2026},
  url    = {https://github.com/LAMDA-Tabular/TabKit.git}
}
```

## Contact

For questions or collaborations, reach us at <yug@lamda.nju.edu.cn>, <liusy@lamda.nju.edu.cn>, or <yehj@lamda.nju.edu.cn>.
