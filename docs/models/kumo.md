# Kumo-Tabular in TabKit

Use `Kumo-Small`, `Kumo-Medium` or `Kumo-Large` for classification and regression. Each size encodes the features of a row into a vector, then uses attention across rows to predict from labeled examples.

## Extract a vector for each query row

Install `python -m pip install 'tfmkit[kumo]'`. This example requests one member so you can inspect the features a single network passes to its prediction head.

```python
from sklearn.datasets import load_digits
import tabkit as tk

X, y = load_digits(return_X_y=True)
model = tk.AutoModel.from_name(
    "Kumo-Small", task="classification", num_estimators=1, device="cpu"
)
model.fit(X[:200], y[:200])
vectors = model.get_embeddings(X[200:210])
print(vectors.shape)  # 10 rows, one column per embedding dimension
```

To compare neighbors in pixel space and embedding space, follow [Embeddings and imputation](../../examples/notebooks/explore_embeddings_and_imputation.ipynb). Keep the support rows fixed when comparing embeddings.

## Choose a size

Small and Medium use eight members by default. Large uses sixteen. For cached prediction, Small saves the input to each row attention layer. Medium and Large share key and value heads across groups of query heads, so saving the projected keys and values takes less space. Use [member batching](../runtime.md#batching) to limit concurrent members while keeping the ensemble intact.

[TabKit network](../../src/tabkit/models/kumo/modeling_kumo.py) · [Upstream code](https://github.com/NVIDIA/structured-data-models) · [Weights](https://huggingface.co/nvidia/Kumo-Tabular) · [Paper](https://arxiv.org/abs/2611.23001)
