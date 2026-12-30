# TabPFN in TabKit

TabKit supports TabPFN v2, 2.5, 2.6, 3, 3.5 and 3.5 Fast. The two 3.5 variants each use one checkpoint for both classification and regression. Earlier releases use [different files and installation extras](../models.md#tabpfn).

## Run TabPFN-3.5-Fast with local weights

Install `python -m pip install 'tfmkit[tabpfn-v3-5]'`. Obtain the checkpoint from [Prior Labs](https://huggingface.co/Prior-Labs/tabpfn_3_5) and set `TABPFN_MODEL_CACHE_DIR` to the directory containing the file. For authenticated downloads through the optional downloader, install `tfmkit[tabpfn-v3-5,tabpfn]`.

```python
import os
from pathlib import Path
from sklearn.datasets import load_iris
import tabkit as tk

folder = Path(os.environ["TABPFN_MODEL_CACHE_DIR"])
model = tk.AutoModel.from_name(
    "TabPFN-3.5-Fast", task="classification", device="cpu",
    weights=folder / "tabpfn-v3.5-fast-20260909.safetensors",
)
X, y = load_iris(return_X_y=True)
model.fit(X[:-3], y[:-3])
print(model.predict_proba(X[-3:]))
print(model.inference_info()["effective_members"])
```

For the standard release, change both the model name to `TabPFN-3.5` and the filename to `tabpfn-v3.5-20260909.safetensors`. For continuous targets, change `task` to `"regression"` and call `predict`.

## What changes with Fast?

The released Fast recipe uses four members and the standard recipe uses eight. Both networks use multi-query attention with 16 query heads sharing one key/value head. The [refit cache](../../benchmarks/tabarena/README.md#default-refit-caches) stores those projected keys and values along with the fitted member transforms.

[TabKit network](../../src/tabkit/models/tabpfn_v3_5/modeling_tabpfn_v3_5.py) · [Upstream code](https://github.com/PriorLabs/TabPFN) · [TabPFN-3.5 technical report](https://arxiv.org/abs/2609.17895)
