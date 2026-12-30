# LightPFN and LightPFN-2 in TabKit

Both generations support classification and regression. `LightPFN` uses four members for classification and two for regression. `LightPFN-2` uses eight for either task.

## Predict a batch of queries

Install `python -m pip install 'tfmkit[lightpfn]'`. Here a single call to `predict_proba` returns a probability vector for each digit. TabKit can split the query into batches of at most eight rows.

```python
from sklearn.datasets import load_digits
import tabkit as tk

X, y = load_digits(return_X_y=True)
model = tk.AutoModel.from_name(
    "LightPFN-2", task="classification", device="cpu",
    num_estimators=1, query_batch_size=8,
)
model.fit(X[:200], y[:200])
print(model.predict_proba(X[200:220]).shape)  # (20, 10)
```

## Decide when to batch

`query_batch_size` bounds the number of queries in one forward pass. `num_estimators` changes how many predictions contribute to the result. Tune the former to reduce peak memory while keeping the ensemble fixed.

TabKit reuses encoded support when queries share it. A query-dependent selection of training rows can limit reuse. First-generation regression decodes queries jointly, so splitting them into independent calls can change the result. See [batching](../runtime.md#batching) and the [timing tutorial](../../examples/notebooks/benchmark_tfms.ipynb).

[TabKit network](../../src/tabkit/models/lightpfn_v2/modeling_lightpfn_v2.py) · [Upstream code](https://github.com/GioOtto/LightPFN) · [Weights](https://huggingface.co/ueuegio/LightPFN) · [LightPFN-2 paper](https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf)
