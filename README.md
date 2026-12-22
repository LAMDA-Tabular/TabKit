<h1 align="center">
  <img src="docs/assets/tabkit-logo.svg" width="201" alt="TabKit">
</h1>

<h3 align="center">A unified framework for tabular foundation models</h3>

<p align="center">One interface. Modular architectures. From pretraining to inference.</p>

<p align="center">
  <a href="https://pypi.org/project/tfmkit/"><img src="https://img.shields.io/pypi/v/tfmkit?label=PyPI&amp;labelColor=374151&amp;color=0073b7" alt="PyPI version"></a>
  <a href="docs/models.md"><img src="https://img.shields.io/badge/31_models-37_variants-6f42c1?labelColor=374151" alt="31 models, 37 variants"></a>
  <a href="https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/quickstart.ipynb"><img src="https://img.shields.io/badge/Try_in_Colab-374151?logo=googlecolab&amp;logoColor=F9AB00" alt="Try in Colab"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="https://lamda-tabular.github.io/TabKit/">Documentation</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="#pretrain-and-fine-tune-models">Training</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="examples/README.md">Examples</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="#citation">Citation</a>
</p>

**TabKit** is an open-source PyTorch framework for defining, training, and running [tabular foundation models](docs/models.md). It provides a common interface for developing new methods, evaluating them across model families, and applying them in different domains.

<p align="center">
  <a href="docs/assets/tabkit-animation.mp4"><img src="docs/assets/tabkit-animation.webp" width="500" alt="Thirteen model logos come together to form the TabKit icon"></a>
</p>

<a id="news"></a>

## 📢 News

- **Dec 22, 2026** — Added [EXAONE-Tabular-1.5](docs/model-cards/exaone-tabular-1.5.md) for classification and regression.
- **Dec 17, 2026** — The new [Trainer](docs/trainer.md) supports [pretraining from scratch](docs/develop-a-model.md) and [fine-tuning pretrained models](docs/finetuning.md).
- **Dec 16, 2026** — Compare quality and runtime for 14 variants on [TabArena-Lite](benchmarks/tabarena/README.md#tabarena-lite-results) and [BeyondArena Quickstart](benchmarks/tabarena/README.md#beyondarena-quickstart-results).
- **Dec 15, 2026** — New [extensions](docs/extensions/README.md) cover model interpretation, unsupervised learning, many-class classification and TabEBM.
- **Dec 12, 2026** — Added native PyTorch implementations of [30 models and 36 variants](docs/models.md), including TabPFN, TabICL, Kumo, and Lattice.

<a id="introduction"></a>

## 📖 Introduction

**Tabular foundation models (TFMs)** are neural networks pretrained on a wide range of tabular prediction tasks to generalize to new datasets with different features and targets. TabKit focuses on models such as [TabPFN](https://www.nature.com/articles/s41586-024-08328-6) and [TabICL](https://proceedings.mlr.press/v267/qu25d.html) that use **in-context learning (ICL)**. Given a new table, these models use labeled rows (the *support set*) to predict a class or a continuous value for each *query row* without updating their weights.

**TabKit** implements each architecture as a [PyTorch module](docs/pytorch.md) and exposes it through a [scikit-learn-style interface](docs/inference.md) for classification and regression. To switch between TabPFN, TabICL, Kumo, and Lattice, change the model name in `AutoModel.from_name`. You can also work directly with the same network to [extract representations](docs/predictions.md#query-embeddings), modify layers, or [fine-tune a checkpoint](docs/finetuning.md).

TabKit separates the network from [preprocessing, ensembling, and postprocessing](docs/processing.md). For example, you can implement a [context selection strategy](docs/inference.md#choose-support-per-query) once and study how it performs across model families under [distribution shift](examples/streaming_context.py). When [developing a new architecture](docs/develop-a-model.md), you can reuse the same [Trainer](docs/trainer.md), data generators, and [benchmark protocols](benchmarks/README.md).

<a id="features"></a>

## ✨ Features

### Supported models

TabKit supports **37 variants across 31 model families**. The [model catalog](docs/models.md) lists tasks, installation extras and checkpoint requirements for each variant, with links to the PyTorch forward passes. [Filter models by capability](docs/models.md#find-a-model) before downloading weights.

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
| [Row-level ICL (two-stage)](docs/models.md#row-level-icl-two-stage)       | Dec 2026   | [EXAONE-Tabular-1.5](https://github.com/LGAI-Research/EXAONE-Tabular/tree/v1.5)                                                                                                                                 |
|                                                                           | Dec 2026   | [LightPFN-2](https://github.com/GioOtto/LightPFN)                                                                                                                                                               |
|                                                                          | Dec 2026   | [TabSil-1.5](https://github.com/Aiden-Jeon/tabsil)                                                                                                                                                              |
|                                                                          | Nov 2026   | [Causilo-1.5](https://github.com/nums-ai/causilo)                                                                                                                                                               |
|                                                                          | Nov 2026   | [Lattice](https://github.com/hachure-ai/Lattice), [Lattice-tiny](https://github.com/hachure-ai/Lattice)                                                                                                          |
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

Use [`Trainer`](docs/trainer.md) to [pretrain from scratch](docs/develop-a-model.md) or [fine-tune a checkpoint](docs/finetuning.md) on your tables. Choose the architecture, data source and [optimizer](docs/trainer.md#choose-an-optimizer) independently.

This CPU example builds a small Kumo classifier from scratch. `GaussianPrior` generates **four fresh tables per step**. Only the base package is required.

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
)
result = trainer.train()
print(f"Completed {result.steps} updates")
```

- **Compare architectures.** Train small versions of TabPFNv2, TabICLv2 and Kumo with [one recipe](docs/develop-a-model.md#compare-architectures-with-one-recipe). Generate tasks online with the [Kumo](docs/develop-a-model.md#use-the-kumo-data-engine) or [TabICLv2](docs/develop-a-model.md#use-the-tabiclv2-data-engine) prior, or [mix both and customize the tasks](docs/priors.md).
- **Track progress.** The [600-step pretraining example](examples/README.md#pretrain-a-model-from-scratch) compares Kumo with a random forest every 120 steps and logs learning curves in Trackio.
- **Reuse a trained model.** [Save the processor and decoder](docs/trainer.md#save-and-reuse-the-processor) alongside the weights and reload them for prediction.

### Build on shared PyTorch components

Use [row embeddings and member predictions](docs/predictions.md) as inputs to another method. For experiments inside a model, [differentiate predictions with respect to input features](docs/pytorch.md#input-gradients) or run a task head on [several tables at once](examples/batched_forward.py).

### Switch preprocessing and postprocessing

Define a [`ProcessingRecipe`](docs/processing.md) once and pass `processing=recipe` to each compatible estimator. The [Wine example](examples/README.md#compare-preprocessing-and-pooling) fits Kumo-Small and Lattice-tiny on the same 96 labeled rows, then measures how changing one transform affects log loss on held-out rows.

- **Inputs.** Select the labeled rows, impute missing values and apply different transforms to numerical and categorical columns. Each fit learns its statistics from the selected rows.
- **Experiments.** [Inspect and edit transformed inputs](docs/processing.md#reuse-fitted-inputs) to see how a feature affects predictions. On supported models, you can change a single ensemble member's input and reuse the fitted context.
- **Outputs.** Average logits or probabilities, adjust the temperature or [register an output transform](docs/processing.md#customize-pooling-and-final-outputs). For regression, transform the target before fitting and report predictions in the original units.

### Choose attention backends and KV cache quantization

Set `attention_backend` and `kv_cache_dtype` independently in `tk.AutoModel.from_name`. On [supported models](docs/runtime.md#attention-compute-and-kv-storage), you can keep PyTorch SDPA and quantize only the cached keys and values.

<details>
<summary><strong>Attention backends and KV cache formats</strong></summary>

| Component               | Built-in options                                                                                               |
| ----------------------- | -------------------------------------------------------------------------------------------------------------- |
| Attention backend       | `native` (model default), `sdpa` (PyTorch), `chunked_sdpa` (split queries into chunks), `fp8` (Triton) |
| KV cache precision      | `native` (unquantized) or `auto` (backend preference)                                                      |
| Per-head quantization   | `fp8_per_head` or `fp8_per_head_centered` (center keys before quantization)                                |
| Per-member quantization | `int8_per_member` or `fp8_per_member`                                                                      |
| Mixed precision         | `int8_key_fp8_value` (INT8 keys and FP8 values)                                                              |

Support varies by model and layer. FP8 attention requires compatible CUDA hardware and falls back to SDPA for ineligible inputs. [Check model support and inspect which backend ran](docs/runtime.md#attention-compute-and-kv-storage).

</details>

<a id="quickstart"></a>

## 🚀 Quickstart

TabKit requires **Python 3.12+** and **PyTorch 2.9+**. Install `tfmkit` from [PyPI](https://pypi.org/project/tfmkit/) and import it as `tabkit`.

For the example below, include the [extras](docs/models.md) for Kumo-Small and Lattice-tiny. See [Installation](docs/installation.md) for virtual environments and CPU or CUDA builds.

```bash
python -m pip install 'tfmkit[kumo,lattice]'
```

To run just the [CPU training example](#pretrain-and-fine-tune-models), install the base package with `python -m pip install tfmkit`.

<details>
<summary><strong>For developers · Install from source</strong></summary>

Use an editable install to try changes to the Python code without reinstalling TabKit.

```bash
git clone https://github.com/LAMDA-Tabular/TabKit.git
cd TabKit
python -m pip install -e '.[kumo,lattice]'
```

</details>

### Compare two classifiers

Kumo-Small and Lattice-tiny predict flower species on the same Iris split. TabKit downloads the weights on first use unless you supply [local checkpoints](docs/inference.md#weights-and-inputs).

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

Here `fit` prepares the labeled rows as context and keeps the weights fixed. Use `predict_proba` for probabilities in `model.classes_` order. For [regression](examples/regression.py), set `task="regression"` and supply a numerical target.

> [!TIP]
> To try TabKit without downloading weights, [train a small model on CPU](#pretrain-and-fine-tune-models) or run [`python -m examples.add_model`](examples/add_model.py) from the repository root.

<a id="compare-fit-and-inference-times-under-the-same-protocol"></a>
<a id="benchmarks"></a>

## 📊 Benchmarks

We compared TabKit with the upstream implementations on 51 [TabArena-Lite](benchmarks/tabarena/README.md#tabarena-lite-results) datasets using the same RTX PRO 6000. All 14 variants scored **within one Elo point** of their upstream counterparts. TabKit had lower median inference time per 1,000 rows for **11 of 14** variants.

Under the [shared timing protocol](benchmarks/README.md#compare-models-under-one-protocol), fit includes eight validation folds and a full refit. Inference includes any CPU-to-GPU cache transfers needed to answer the test queries.

<details>
<summary><strong>TabArena-Lite results · Inference Pareto fronts, Elo and timings</strong></summary>

[![TabArena-Lite inference Pareto fronts on RTX PRO 6000. Upstream implementations on the left and TabKit on the right. Lower and farther left is better.](benchmarks/tabarena/results/tabarena-lite/inference-comparison.svg)](benchmarks/tabarena/README.md#quality-versus-time)

Both panels use the same scales. Farther left means faster inference. Lower points are closer to the best results on each dataset.

Each pair shows **upstream → TabKit**. Times are median seconds per 1,000 rows, with the faster time in bold. **Inference speedup** = upstream inference time ÷ TabKit inference time.

| Model      |             Elo ↑ |              Fit (s/1k) ↓ |              Infer (s/1k) ↓ | Inference speedup ↑ |
| ---------- | -----------------: | -------------------------: | ---------------------------: | -------------------: |
| Kumo-Large | 2059.55 → 2059.55 | 2.4681 → **2.0300** | 0.25402 → **0.17055** |               1.49× |
| Seldon     | 1943.34 → 1943.34 | 1.5511 → **1.0375** | 0.11464 → **0.07685** |               1.49× |
| TabPFN-3.5 | 1867.61 → 1868.50 | **1.0222** → 1.1553 | 0.27638 → **0.13992** |               1.98× |
| Lattice    | 1834.25 → 1834.25 | 0.8915 → **0.8247** | 0.07741 → **0.05745** |               1.35× |

[See all 14 variants and the timing protocol](benchmarks/tabarena/README.md#tabarena-lite-results)

</details>

<details>
<summary><strong>BeyondArena Quickstart results · Inference Pareto fronts</strong></summary>

[![BeyondArena Quickstart inference time and Improvability for published methods and TabKit variants. Lower values are better on both axes.](benchmarks/tabarena/results/beyondarena-quickstart/inference.svg)](benchmarks/tabarena/README.md#beyondarena-quickstart-results)

Quickstart covers 36 random and four grouped splits. Improvability measures the average percentage by which each model's error could fall if it matched the best method on each split. The published methods and TabKit runs used different environments.

[Run Quickstart](benchmarks/tabarena/README.md#beyondarena-quickstart) · [See the method pool, fit times and end-to-end results](benchmarks/tabarena/README.md#beyondarena-quickstart-results)

</details>

[Run TabArena-Lite](benchmarks/tabarena/README.md#run-a-benchmark) · [Run TabArena Full](benchmarks/tabarena/README.md#tabarena-full) · [Run BeyondArena Quickstart](benchmarks/tabarena/README.md#beyondarena-quickstart) · [Explore TALENT](benchmarks/talent/README.md)

<a id="applications"></a>

## 🧩 Applications

TabKit's [extensions](docs/extensions/README.md) use the same estimator interface across model families. Each guide includes a runnable example and lists what you need to get started.

| Application                                                    | What you can do                                                                                                                             |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| [Conformal prediction](docs/extensions/conformal-prediction.md) | Use held-out data to calibrate prediction sets for classification or prediction intervals for regression.                                   |
| [Interpretability](docs/extensions/interpretability.md)         | Explain individual predictions with Shapley values or measure [feature group importance](docs/extensions/grouped-permutation-importance.md). |
| [Unsupervised learning](docs/extensions/unsupervised.md)        | Impute missing values, detect outliers and sample new rows from mixed numerical and categorical data.                                       |
| [Synthetic data generation](docs/extensions/tabebm.md)          | Generate numerical samples for each class with TabEBM.                                                                                      |
| [Many-class classification](docs/extensions/many-class.md)      | Split a task that exceeds a model's class limit into smaller classification problems.                                                       |
| [Multi-output classification and regression](docs/extensions/multioutput.md) | Predict multiple labels with `MultiOutputClassifier` or numerical targets with `MultiOutputRegressor`. |
| [Out-of-fold learning](docs/extensions/oof.md)                | Collect held-out predictions and embeddings, calibrate probabilities and learn ensemble weights across folds. |
| [Prediction tools](docs/extensions/prediction-tools.md)        | Review labels, measure uncertainty and distill a teacher into a smaller student. |
| [Context tools](docs/extensions/context-tools.md)              | Sample support rows, explain their influence and compare predictions with paired intervals. |
| [Imbalanced classification](docs/extensions/imbalanced-classification.md) | Balance a fixed context budget, optionally fill class shortfalls with SMOTE and restore training class priors. |
| [Monotone prediction](docs/extensions/monotone.md) | Constrain binary probabilities or regression predictions to increase or decrease with selected features. |
| [Ensembling](docs/extensions/fitted-ensemble.md)                | Combine fitted models from different families and [learn their weights](docs/extensions/ensemble-weights.md) on validation data.             |
| [Adaptive inference](docs/extensions/adaptive-ensemble.md)      | Run additional models only on rows where the first models disagree most.                                                                    |

The [research examples](examples/README.md#research-examples) show how to study distribution shift, adversarial robustness, semi-supervised learning and streaming data.

## Contributing

You can help by reproducing a bug, improving a guide, sharing a runnable example or reviewing a [pull request](https://github.com/LAMDA-Tabular/TabKit/pulls). [Open an issue](https://github.com/LAMDA-Tabular/TabKit/issues/new/choose) to discuss an idea, or [submit a PR directly](CONTRIBUTING.md#pull-requests) if your change is ready.

- **Models.** [Propose an original architecture](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=original-model.yml), [adapt a published model](docs/native-model-adaptation.md) or [register an external model](examples/add_model.py).
- **Training and inference.** Contribute a [data prior](docs/trainer.md#register-a-generator), a [processing step](docs/processing.md) or a [runtime optimization](docs/runtime.md).
- **Benchmarks.** [Add a benchmark](CONTRIBUTING.md#add-a-benchmark) or reproduce [published results](benchmarks/README.md).

Every [new model or variant in the catalog](CONTRIBUTING.md#add-a-model) requires **released weights and reproducible TabKit results** on TabArena-Lite and BeyondArena Quickstart.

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
| [Lattice](https://github.com/hachure-ai/Lattice)                                               | Try Lattice or Lattice-tiny for in-context classification and regression.                        |
| [TabSwift](https://github.com/LAMDA-Tabular/TabSwift)                                          | Use a single checkpoint for classification and regression with row-wise attention.               |
| [Retro](https://github.com/LAMDA-Tabular/Retro)                                                | Make in-context predictions with a model that reuses representations from earlier layers.        |
| [TabCausal](https://github.com/LAMDA-Tabular/TabCausal)                                        | Infer directed causal graphs from observational data alone or combined with interventional data. |
| [CausalArena Leaderboard](https://huggingface.co/spaces/LAMDA-Tabular/CausalArena-leaderboard) | Compare causal discovery methods on 1,200 structural causal models and 13 real-world datasets.   |

## Citation

If you use TabKit in your research, please cite the software using the following BibTeX entry.

```bibtex
@misc{tabkit2026,
  author = {{TabKit Team}},
  title  = {{TabKit}: A Unified Toolkit for Tabular Foundation Models},
  year   = {2026},
  url    = {https://github.com/LAMDA-Tabular/TabKit.git}
}
```
