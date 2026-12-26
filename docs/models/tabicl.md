# TabICL and TabICLv2 in TabKit

Choose `TabICLv2` for classification or regression. The first-generation `TabICL` checkpoint supports classification only. Both models encode columns across rows, combine the features within each row and attend to labeled rows to make predictions.

## Estimate a regression interval

Install `python -m pip install 'tfmkit[tabiclv2]'`. Predict the 10th and 90th percentiles of a continuous target for each patient in the held-out batch.

```python
from sklearn.datasets import load_diabetes
import tabkit as tk

X, y = load_diabetes(return_X_y=True)
model = tk.AutoModel.from_name(
    "TabICLv2", task="regression", num_estimators=1, device="cpu"
)
model.fit(X[:-5], y[:-5])
dist = model.predict_distribution(X[-5:], levels=(0.1, 0.5, 0.9))
print(dist.quantile(0.1), dist.quantile(0.9))
```

The two quantiles delimit the middle 80% of the predicted distribution. Measure empirical coverage on held-out rows before using these bounds. See [regression distributions](../predictions.md#regression-distributions) for sampling and scoring.

## Scale to larger tables

TabICLv2 normally combines eight members. Its default drops to one for fits with at least 700,000 rows. During refit, it can cache column summaries from the inducing points and the input to each row attention layer. Hierarchical classification keeps the support rows to construct each subproblem.

[TabKit network](../../src/tabkit/models/tabicl_v2/modeling_tabicl_v2.py) · [Upstream code](https://github.com/soda-inria/tabicl) · [Weights](https://huggingface.co/jingang/TabICL) · [TabICLv2 paper](https://arxiv.org/abs/2602.11139)
