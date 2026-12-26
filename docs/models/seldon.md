# Seldon and Seldon-Mini in TabKit

Both models accept numerical and categorical features for classification and regression. Their input processing includes category codes and counts. Tell the model when an integer denotes a group, such as a site ID, so that its magnitude does not imply an ordering.

## Mark a categorical column

Install `python -m pip install 'tfmkit[seldon]'`. The example turns a wine measurement into a three-way group and passes its name to `fit`.

```python
import numpy as np
from sklearn.datasets import load_wine
import tabkit as tk

X, y = load_wine(as_frame=True, return_X_y=True)
X["alcohol_group"] = np.digitize(X.pop("alcohol"), bins=[12.0, 13.0])
model = tk.AutoModel.from_name(
    "Seldon-Mini", task="classification", device="cpu", num_estimators=1
)
model.fit(X.iloc[:-4], y.iloc[:-4], categorical_columns=["alcohol_group"])
print(model.classes_, model.predict_proba(X.iloc[-4:]))
```

The columns of the probability matrix follow `model.classes_`. Keep the same group definitions in training and prediction. See [table inputs](../inference.md) for column alignment and missing values.

## Choose an ensemble

Mini uses four members. Standard Seldon uses eight for classification and four for regression. Both cache column summaries. Mini saves row layer inputs, while standard Seldon uses grouped-query attention with two key/value heads for 16 query heads and saves the [projected keys and values](../runtime.md#cache-contents-and-placement).

[TabKit network](../../src/tabkit/models/seldon/modeling_seldon.py) · [Upstream code](https://github.com/Neuralk-AI/neuralk_oss) · [Mini weights](https://huggingface.co/Neuralk-AI/seldon-mini) · [Standard weights](https://huggingface.co/Neuralk-AI/seldon) · [Seldon technical report](https://technical-report.neuralk.ai/seldon-technical-report.pdf)
