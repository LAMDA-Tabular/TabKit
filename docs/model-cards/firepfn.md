# FirePFN

[FirePFN](https://arxiv.org/abs/2612.05628) is a two-stage row-level model for classification and regression. It summarizes the labeled rows with bidirectional state space layers. Each query then reads the support once through cross-attention. For a fixed column count, support mixing scales linearly with the number of labeled rows. The readout cost scales with the product of the support and query counts.

## Quickstart

Install from a checkout with `python -m pip install -e '.[firepfn]'`. The first fit downloads the checkpoint for the selected task. Both tasks run on CPU or CUDA with native PyTorch operators.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import tabkit as tk

X, y = load_wine(return_X_y=True, as_frame=True)
X_train, X_test, y_train, _ = train_test_split(X, y, stratify=y, random_state=42)
model = tk.AutoModel.from_name("FirePFN", task="classification", device="cpu")
model.fit(X_train, y_train)
print(model.predict(X_test.head()))  # [0 1 0 0 1]
print(model.get_embeddings(X_test.head()).shape)  # (5, 1024)
```

For continuous targets, set `task="regression"`. Use `predict` for the predictive mean or `predict_distribution` for quantiles and samples. The alias `LUHAI/FirePFN` selects the same model. To work offline, pass the downloaded checkpoint as `weights=`.

For CUDA inference, set `mamba3_backend="auto"` for either task and `gated_delta_backend="auto"` for classification to use [optional sequence kernels](../runtime.md#optional-sequence-kernels). These settings accelerate construction of the support context. Both default to `"torch"` for everyday inference.

## Architecture and weights

Felix Koch, Sasa Mladenovic, Marius Lindauer, Benjamin Tischler and Marcel Wever released the [original implementation](https://github.com/LUH-AI/FirePFN/tree/5234cc01a50b2c5b03042fab8a0f1e101fcd1c14). The [TabKit forward](../../src/tabkit/models/firepfn/modeling_firepfn.py) reuses the frozen Kumo-Large row encoder. Six blocks alternate column and row attention. Four 256-dimensional readout tokens form a 1,024-dimensional row embedding.

- **Classification** mixes the support with three bidirectional Mamba-3 blocks, two gated linear attention blocks and one bidirectional Gated DeltaNet block. A four-head cross-attention layer reads the result. The classifier combines cyclic shifts of features, support rows and labels, realigns the logits and averages them. A balanced hierarchy handles more than ten classes.
- **Regression** uses six bidirectional Mamba-3 blocks. A second attention readout retrieves the first two target moments. The head predicts 999 sorted quantiles. The second member uses a sign flip or, for strongly right-skewed positive targets, a logarithm. TabKit restores the original units before pooling.

Both tasks default to two members and up to 200 columns. The [fitted processor](../../src/tabkit/models/firepfn/processing_firepfn.py) handles missing values and categorical columns. Wide tables use univariate selection for classification and seeded column sampling for regression. The [PyTorch scan](../../src/tabkit/nn/recurrence.py) composes state updates in blocks of 64 rows. Memory limits depend on table shape and member batching. Fit offload applies to the row encoder. The default refit cache stores column projections and the final support representations. Set `cache_content="kv"` to precompute the readout projections instead.

| Task | Parameters | Public checkpoint at pinned Hub revision |
|---|---:|---|
| Classification | 55,722,958 | [fire-pfn.ckpt](https://huggingface.co/LUHAI/FirePFN/blob/30bb0e95b0b1eb19ba7b746b0951c6f0933be7b6/fire-pfn.ckpt) |
| Regression | 59,924,831 | [fire-pfn-regressor.ckpt](https://huggingface.co/LUHAI/FirePFN/blob/54d50e3b7b3ac57cd9f4931b6035444342b37f7b/fire-pfn-regressor.ckpt) |

The [FirePFN license](../../src/tabkit/models/firepfn/LICENSE-FirePFN.txt) covers the authors' code and weights. The Kumo encoder weights included in each checkpoint retain [OpenMDW-1.1](../../src/tabkit/models/firepfn/LICENSE-OpenMDW-1.1.txt).

## Training

The authors trained the support mixers and readout on synthetic tables from TabICLv2's `graph_scm` prior. The training objectives are cross-entropy for classification and pinball loss for regression. The classification release uses the last epoch of `stage2_cyc3`. The regressor starts with twelve state space blocks and keeps the first six for `reg_stage3`. See the [training configurations](https://github.com/LUH-AI/FirePFN/blob/5234cc01a50b2c5b03042fab8a0f1e101fcd1c14/firepfn/train/configs.py) and [training commands](https://github.com/LUH-AI/FirePFN/tree/5234cc01a50b2c5b03042fab8a0f1e101fcd1c14#training).

## TabArena-Lite

TabKit ran all 51 `r0f0` splits of TabArena v0.1 on 27 December 2026. The [upstream adapter](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/models/firepfn/model.py) supports classification only. The last two rows compare the same 38 classification splits. Times per 1,000 rows are medians across splits.

For Elo, the 51 measured results replace FirePFN's 38 observed classification scores and 13 imputed regression scores in the [117-method reference snapshot](../../benchmarks/tabarena/README.md#tabarena-lite-results).

| Implementation | Splits | Elo ↑ | Fit s/1k ↓ | Fit total (s) ↓ | Infer s/1k ↓ | Infer total (s) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| TabKit, all tasks | 51/51 | 1518.54 | 0.4199 | 175.32 | 0.02785 | 6.78 |
| TabKit, classification | 38/38 | — | 0.4212 | 149.77 | 0.02675 | 5.75 |
| Upstream, classification | 38/38 | — | 0.3328 | 174.81 | 0.01861 | 6.90 |

The [per-split results](../../benchmarks/tabarena/results/tabarena-lite/firepfn.csv) show mean absolute differences of 0.00076 in ROC AUC on 30 binary tasks and 0.00106 in log loss on eight multiclass tasks. Upstream inference was faster on 35 of 38 splits. On `APSFailure`, TabKit took 1.44 seconds and upstream took 3.01 seconds. That one split accounts for the lower cumulative inference time in TabKit.

Both runs used an RTX PRO 6000, 32 CPUs, PyTorch 2.13.0+cu130, Triton 3.7.1, BF16 autocast and two members. TabKit used [Mamba-3](../runtime.md#optional-sequence-kernels) (`mamba-ssm 2.3.2.post1`) on all 51 splits and FLA (`fla-core 0.6.2`) for the gated delta rule on all 38 classification splits. TabKit built the support cache during refit and timed transfers from pinned CPU memory during prediction. The upstream adapter kept the fitted context on the GPU.

To reproduce the comparison, use the [TabArena runner](../../benchmarks/tabarena/README.md#run-a-benchmark) with `--model FirePFN --arena tabarena --subset lite --datasets <name>`. Run each dataset in a fresh process with eight validation folds and a full refit. Start each backend (`native` and `official`) with a separate empty compilation cache and reuse it across datasets.
