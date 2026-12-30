# EXAONE-Tabular-1.5

LG AI Research's EXAONE Tabular 1.5 predicts classes and continuous targets from labeled rows. TabKit implements the [network](../../src/tabkit/models/exaone_tabular_v1_5/modeling_exaone_tabular_v1_5.py) in PyTorch and loads the Base checkpoints directly. The earlier generation remains available as `EXAONE-Tabular`.

## Model and weights

The [upstream source](https://github.com/LGAI-Research/EXAONE-Tabular/tree/4e9b5fba73cf1bd3832cb93a9552b46a3448921a) and [model weights](https://huggingface.co/LG-AI-Research/EXAONE-Tabular/tree/cc9242c2aaec27ebe0aea5cf6016260bd4e976a3/v1.5) have separate terms. See the [code notice](../../src/tabkit/models/exaone_tabular_v1_5/NOTICE) and the publisher's **EXAONE AI Model License Agreement 1.2 - NC** for the non-commercial checkpoints.

| Task | Parameters | File under `v1.5/` at revision `cc9242c2aaec27ebe0aea5cf6016260bd4e976a3` |
|---|---:|---|
| Classification | 216,263,930 | `exaone-tabular-classifier-v1.5_default.safetensors` |
| Regression | 217,266,135 | `exaone-tabular-regressor-v1.5_default.safetensors` |

Six alternating column and row blocks use width 256 and eight heads. Four tokens per row form the input to a 24-layer context transformer with width 1,024 and 16 heads. The classifier uses error-correcting output codes above ten classes. The regressor averages 999 predicted quantiles per member and restores the original target units.

## Quickstart

Install the `exaone-tabular` extra from the repository root with `python -m pip install -e '.[exaone-tabular]'`. The first fit resolves the task checkpoint from the Hugging Face Hub.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import tabkit as tk

X, y = load_wine(return_X_y=True, as_frame=True)
X_train, X_test, y_train, _ = train_test_split(X, y, stratify=y, random_state=42)
model = tk.AutoModel.from_name("EXAONE-Tabular-1.5", task="classification")
model.fit(X_train, y_train)
print(model.predict_proba(X_test.head()).shape)  # (5, 3)
```

## Inference and limitations

- The default ensemble uses two groups of 16 members with power, identity and robust transformations. It combines classification logits within each group and averages the two probability distributions.
- The recipe accepts numeric and categorical features with missing values. It fits transforms on support rows and limits each member to 100,000 labeled rows and 500 transformed features. Larger tables use [member sampling](../runtime.md#large-training-tables) and column selection. The default `native` sampler keeps a separate pool per statistical group. The optional shared samplers plan row indices across both groups.
- With at least 151 support rows, automatic type inference treats numeric columns with two or three distinct values as categorical. Missing values count as one distinct value.
- Refit stores column summaries and normalized layer inputs. If the full cache exceeds the memory budget, refit stores the input to the context transformer. Prediction then reconstructs the support one layer at a time.
- With `cpu_members` and [member-first execution](../runtime.md#reusing-a-member-group), TabKit stages large stacks of support representations one layer ahead. The threshold is an estimated 64 MiB per group. Each layer shares its K/V across the query batches in one window. Small stacks travel with the group.
- Inference reuses two workspaces for the column and row encoders. Differentiable forwards keep separate activations for backward.
- With CUDA FP16 autocast, `fused_backend="auto"` can compute imputation, empirical ranks, periodic features, projection and label injection in one cell kernel. Projection order and FP16 rounding can slightly change predictions. Set `fused_backend="torch"` to use the reference cell encoder. Residual RMSNorm and rotary embeddings have separate backend settings.
- With both `rmsnorm_backend="auto"` and `rotary_backend="auto"`, row attention can fuse RoPE, per-head RMSNorm and gated query scaling. Rotation, normalization and the final gain use FP32. The two gate projections use the autocast dtype and can introduce small rounding differences. Keys are stored in the attention dtype.
- TabKit uses released weights without additional pretraining. The upstream repository links a technical report for version 1.0. Training data overlap with evaluation suites has not been independently verified for 1.5.

## Evaluation

See the [TabArena-Lite results](../../benchmarks/tabarena/README.md#tabarena-lite-results) for all 51 splits. To reproduce the run, use the [TabArena runner](../../benchmarks/tabarena/README.md#run-a-benchmark) with `--backend native --model EXAONE-Tabular-1.5 --arena tabarena --subset lite --all-datasets`.
