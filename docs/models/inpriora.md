# Inpriora in TabKit

Inpriora uses rank transformations and Fourier features to represent cell values. It supports classification and regression with an eight-member ensemble. Members that use the same feature transformation can share fitted state.

## Reuse a fitted table

Install `python -m pip install 'tfmkit[inpriora]'`. This example adds a categorical feature, fits once, then sends two requests against the same support rows.

```python
from sklearn.datasets import load_iris
import tabkit as tk

X, y = load_iris(as_frame=True, return_X_y=True)
X["wide"] = (X.pop("sepal width (cm)") >= 3).map({True: "yes", False: "no"})
model = tk.AutoModel.from_name(
    "Inpriora", task="classification", device="cpu", num_estimators=1
)
model.fit(X.iloc[:-8], y.iloc[:-8], categorical_columns=["wide"])
for batch in (X.iloc[-8:-4], X.iloc[-4:]):
    print(model.predict(batch))
print(model.inference_info()["member_features"])
```

## Check how width affects memory

The default support budget caps the number of rows at 150,000 and limits the table to about 15 million feature values. For 300 input features, that gives a ceiling of 50,000 rows. Check [runtime information](../runtime.md#inspect-a-request) to see the fitted widths.

Refit normally stores the input to each row attention layer. Under memory pressure it can keep only the input to the in-context network and reconstruct later layers on demand. Classification above ten classes retains support rows.

[TabKit network](../../src/tabkit/models/inpriora/modeling_inpriora.py) · [Upstream code](https://github.com/ai-for-data/inpriora) · [Weights](https://huggingface.co/ai-for-data/inpriora)
