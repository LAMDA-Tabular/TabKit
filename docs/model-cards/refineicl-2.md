# RefineICL-2

TabKit implements the [native RefineICL-2 model](../../src/tabkit/models/refineicl_v2/modeling_refineicl_v2.py) for classification and regression. The names `RefineICLV2`, `RefineICL-2` and `inclusionAI/LingSante-Pulse-RefineICL-2` select the same model. It matches the scope of [TabArena's RefineICLV2 adapter](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/models/refineicl2/model.py), which sets `thinking=False`. The upstream SDK also offers a separate Thinking system that searches over feature views and adapts the predictor to each table. TabKit does not run that search.

## Quickstart

From a source checkout, install `python -m pip install -e '.[refineicl]'`. TabKit fetches only the selected task's weights on first fit.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import tabkit as tk

X, y = load_wine(return_X_y=True, as_frame=True)
X_train, X_test, y_train, _ = train_test_split(X, y, stratify=y, random_state=42)
model = tk.AutoModel.from_name("RefineICL-2", task="classification", device="cpu")
model.fit(X_train, y_train)
print(model.predict(X_test.head()))  # [0 1 0 0 1]
```

For continuous targets, choose `task="regression"` and call `predict` for the mean or `predict_distribution` for quantiles. To work offline, pass `weights=` with the matching safetensors file or the root of a downloaded Hub snapshot.

## Architecture and weights

[Tian Zhou et al.](https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2/blob/4794be330fa7b2c8b76c6100ffdc87688f8af3f2/refineicl-2-technical-report.pdf) describe a two-stage model trained with Kumo's three-stage framework. The report does not specify the full pretraining data mixture. TabKit loads the published checkpoints directly and reuses [Kumo's row encoder and table processing](../models/kumo.md).

- Six alternating column and row blocks encode each row. From the second block on, the four readout tokens also exchange information across rows. Concatenating their 256-dimensional states yields a 1,024-dimensional row embedding.
- Eight learned task registers follow the labeled rows. Each of 24 ICL blocks applies a gated attention update. Support rows and registers use eight heads. Queries share two KV heads and attend only to the support and registers.
- Each of eight ensemble members uses up to 200,000 support rows and 500 transformed columns. The recipe handles mixed columns and missing values. Classification uses error-correcting output codes above ten classes. Regression permutes the support once, pools 999 quantiles across members with a 20% trim fraction and returns predictions in the original units.

[Hub revision `f91ddf9cb99fe7d91e38b8eee359952ea00b6342`](https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2/tree/f91ddf9cb99fe7d91e38b8eee359952ea00b6342/weights) contains both public checkpoints. The publisher's [MITNC-1.0 terms](../../src/tabkit/models/refineicl_v2/LICENSE-RefineICL-2.txt) apply to the original code and weights.

| Task | Checkpoint | Parameters | File |
|---|---|---:|---|
| Classification | 1214K | 163,344,602 | `weights/classification/model.safetensors` |
| Regression | Stage3-3000 | 165,359,543 | `weights/regression/model.safetensors` |

## TabArena-Lite

Both implementations ran all 51 `r0f0` splits of TabArena v0.1 on 26–27 December 2026 with eight validation folds and a full refit. Each run was scored separately against the [same 117 reference methods](../../benchmarks/tabarena/README.md#tabarena-lite-results). Times per 1,000 rows are medians across the [individual splits](../../benchmarks/tabarena/results/tabarena-lite/refineicl-2.csv).

| Implementation | Splits | Elo ↑ | Fit s/1k ↓ | Fit total (s) ↓ | Infer s/1k ↓ | Infer total (s) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| TabKit | 51/51 | 2047.50 | 1.0733 | 1277.45 | 0.09364 | 70.07 |
| [Upstream](https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2/tree/4794be330fa7b2c8b76c6100ffdc87688f8af3f2) | 51/51 | 2045.40 | 2.6457 | 1703.91 | 0.32281 | 149.59 |

Both runs used an RTX PRO 6000, 32 CPUs, PyTorch 2.13.0+cu130 and Triton 3.7.1, with eight members and FP16 autocast for classification or BF16 for regression. The shared PyTorch version was above the upstream package's declared range (`>=2.10,<2.13`).

To reproduce the comparison, use the [TabArena runner](../../benchmarks/tabarena/README.md#run-a-benchmark) with `--model RefineICLV2 --arena tabarena --subset lite`. Run each dataset in a fresh process with `--datasets <name>`. Start each backend (`native` and `official`) with a separate empty compilation cache and reuse it across that backend's 51 splits. TabKit warms up with one member on synthetic data, builds the KV cache during refit and includes CPU-to-GPU transfers in timed prediction.
