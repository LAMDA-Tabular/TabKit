# PyTorch interface

Use a [table estimator](inference.md) for preprocessing, ensembling and predictions in original units. A PyTorch **task head** gives you direct access to a network and its task-specific outputs.

| Goal | API |
|---|---|
| Run encoded tables through one ensemble member | [`forward_tables`](#run-a-single-member) |
| Inspect or swap a network stage | [Model components](#model-components) |
| Reuse one member's support across query batches | [`encode_support` and `decode_query`](#reuse-encoded-support) |
| Process tasks with different shapes | [`forward_batch`](#batch-independent-tables) |
| Inspect hidden states or feature embeddings | [`TabModelOutput`](#structured-outputs) |
| Differentiate through a query or its context | [Input gradients](#input-gradients) |
| Update network weights | [Fine-tuning](finetuning.md) |

## Load a task head

`from_native_checkpoint` reads the publisher's weights. Use `save_pretrained` and `from_pretrained` to save and reload a TabKit task head. Install the [Kumo and TabICLv2 extras](models.md) for this guide.

```python
from tempfile import TemporaryDirectory
from sklearn.datasets import load_diabetes
import tabkit as tk

X, y = load_diabetes(return_X_y=True, as_frame=True)

head = tk.AutoModelForTabRegression.from_native_checkpoint("Kumo-Small", num_estimators=1)
with TemporaryDirectory() as directory:
    head.save_pretrained(directory)
    restored = tk.AutoModelForTabRegression.from_pretrained(directory)
with restored.prepare_context(X.iloc[:-10], y.iloc[:-10]) as context:
    print(context.kind, context.rows, context.cache_bytes)
    print(context.predict_point(X.iloc[-10:]))
```

One frozen network can serve independent tables. Each `prepare_context` handle owns its table state. Release it with `with` or `close()`. Rebuild contexts after changing devices, precision or weights.

## Model components

Use `head.components` to find a stage by role. Every built-in task head exposes `icl_layers` and `head`. Depending on the architecture, you may also see `feature_encoder`, `column_encoder`, `row_encoder` and `icl_predictor`. These are references to the registered PyTorch modules. The original checkpoint keys are unchanged.

For example, to scale the logits of a single Kumo member, wrap its prediction head and restore it after the experiment.

```python
import torch
import tabkit as tk

head = tk.AutoModelForTabClassification.from_native_checkpoint("Kumo-Small").eval()
print(head.components.keys())

class ScaleLogits(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original

    def forward(self, hidden):
        return self.original(hidden) / 1.5

device = next(head.parameters()).device
x = torch.randn(1, 20, 4, device=device)
y = torch.arange(16, device=device)[None] % 3
original = head.replace_component("head", ScaleLogits(head.components["head"]))
try:
    logits = head.forward_tables(x, y)
finally:
    head.replace_component("head", original)
```

Rebuild prepared contexts after replacement. A new component must match the original stage's call signature, tensor layout, device, dtype and cache contract. For example, some predictors also implement support encoding. If a custom module changes the architecture, provide its implementation when reloading weights.

## Run a single member

`forward_tables(x, y_context, categorical_mask=None)` expects encoded data shaped `[batch, rows, columns]`. Put support rows first, then query rows. Supply labels for the support prefix only. Use zero-based classes or regression targets on the scale expected by the model. Move the input and network to the same device.

```python
import torch
import tabkit as tk

x = torch.randn(2, 19, 5)                 # Two tables with 16 support and 3 query rows each
y_context = torch.arange(16).repeat(2, 1) % 3
with torch.no_grad():
    for name in ("Kumo-Small", "TabICLv2"):
        head = tk.AutoModelForTabClassification.from_native_checkpoint(name, device="cpu")
        scores = head.forward_tables(x, y_context)
        print(name, scores.shape)          # Leading axes are [2, 3]
```

Outputs can be class scores, bucket scores or quantiles. Inspect `tk.model_info(name)["native"]` to check the contract.

- `dense_tables` indicates support for this input layout. SAP-RPT-OSS accepts anonymous numeric episodes with zero text and column embeddings and up to 62 classes. Standardize features and regression labels before a dense forward. The semantic path uses the estimator or native `model(data)` interface for column names, dates and text.
- `categorical_mask` indicates whether the network consumes a Boolean mask shaped `[batch, columns]`. Omitting it treats columns as numerical. Other networks consume encoded features.
- `input_gradients` describes differentiation through encoded floats in evaluation mode. For weight updates check `trainable` and see [fine-tuning](finetuning.md).

## Reuse encoded support

Use `tk.list_models("classification", requires=["encoded_support"])` to find task heads that can encode a fixed support set once. With the tensors above, split the three query rows into two batches and reuse the same state.

```python
head = tk.AutoModelForTabClassification.from_native_checkpoint("Kumo-Small", device="cpu").eval()
with torch.no_grad():
    state = head.encode_support(x[:, :16], y_context)
    first = head.decode_query(x[:, 16:18], state)
    last = head.decode_query(x[:, 18:], state)
    scores = torch.cat((first, last), dim=1)
```

Keep feature order and encoding fixed across batches. For heads that consume a `categorical_mask`, supply it at encoding time. The state belongs to this table and model. Rebuild it after changing weights, precision or device.

Each head stores the state it can safely reuse. TabDPT and LimiX-2 keep support statistics alongside attention keys and values. OrionMSP reuses the ICL layers but still needs the support features for its column encoder. Use `forward_tables` when first-generation EXAONE needs the query to select features, or when a classifier requires a hierarchical pass. SAP-RPT-OSS accepts anonymous numerical inputs here. Its table estimator also encodes column names and text.

This interface returns raw scores for one encoded member. Use `prepare_context` for fitted preprocessing, ensembles and outputs in the original units. Some table recipes select support rows or transform features based on the query, even when the underlying head supports a fixed encoded table.

## Batch independent tables

For tables with the same shape and device, use `head.forward_tables([table_a, table_b], y_context)`. `TabTensor.stack` encodes each table's vocabulary and mask independently. The second axis of `y_context` gives the support length.

For different shapes, create one `tk.TabTask(X_train, y_train, X_query)` per table. Call `tk.TabBatch.from_tasks(tasks, task="classification")` or select `"regression"`. `head.forward_batch(batch, return_dict=True)` groups tasks by shape, then restores input order for scores and labels. Floating tensors retain their computation graph. See the [batched forward example](../examples/inference/batched_forward.py).

For raw tensor tasks, the encoder fits medians, category IDs and target statistics on support rows. Numeric tensors and masks stay on the feature device. Only class vocabulary metadata and split indices need host access. Regression targets retain gradients through standardization.

If a data source already supplies encoded tensors, wrap them directly with `TabBatch.from_tensors`. This skips fitting and normalization. Supply contiguous class IDs starting at zero, or regression targets already in model coordinates.

```python
x = torch.randn(2, 19, 5)
y = torch.arange(19).repeat(2, 1) % 3
batch = tk.TabBatch.from_tensors(x, y[:, :16], y_query=y[:, 16:])
head = tk.AutoModelForTabClassification.from_config(
    tk.KumoConfig(cell_channels=32, icl_channels=64, num_embedding_layers=1, num_icl_layers=1)
)
loss = head.batch_loss(batch.to(next(head.parameters()).device))
loss.backward()
predictions = tk.Trainer(head).predict([batch])
```

For a [shared task processor and decoder](trainer.md#choose-the-processor-loss-and-decoder), use `batch = processor(tasks, task=head.task)` followed by `head.forward_batch(batch, return_dict=True, output_decoder=decoder)`. For a single table, `head.forward_episode(table, processing_class=processor, output_decoder=decoder)` ignores query labels. Omitting the decoder returns raw head scores.

For an ensemble of the same query rows, call `decoder.pool(raw_outputs, episodes)` with one structured output and its encoded episode per member. Decoding restores target units or aligns each vocabulary to the first member before averaging. Use `member_reducer` for a registered reduction or `trim_fraction` for a trimmed mean. Registered tensor `output_steps` run once after pooling. Released estimators retain their own calibration, member and distribution recipes.

For one table, omit the batch axis on features and targets. The optional Boolean `categorical_mask` has shape `[columns]` or `[batch, columns]`. Omit `y_query` for prediction. Both `TabEpisode.to(device)` and `TabBatch.to(device)` move features, masks and targets together and accept `non_blocking=True`.

## Table tensors and representations

Build `TabTensor` from a two-dimensional tensor or DataFrame. Here only the first four rows define the vocabulary. Missing and unseen categories map to −1. Use `table[:4]`, a one-dimensional integer tensor or a Boolean mask to select rows. Keep support rows before queries. Use `table.select_columns(names)` to select or reorder columns.

```python
import pandas as pd
import torch
import tabkit as tk

frame = pd.DataFrame({"age": [21, 37, 45, 29, 34], "city": ["A", "B", "A", "B", "C"]})
table = tk.TabTensor.from_pandas(frame, support_rows=4)
head = tk.AutoModelForTabClassification.from_native_checkpoint("Kumo-Small", device="cpu")
with torch.no_grad():
    out = head.forward_tables(
        table, torch.tensor([0, 1, 1, 0]),
        output_row_embeddings=True, output_hidden_states=True,
        output_feature_embeddings=True,
    )
print(out.kind, out.scores.shape, out.row_embeddings.shape)
print(len(out.row_hidden_states), out.feature_axis, out.feature_embeddings.shape)
```

Use `from_columns` when features already live in separate tensors. Columns retain their original dtypes and share a device. A boolean missing mask marks null entries. Integer codes with a vocabulary use `-1` for missing values. The processor aligns query codes to the support vocabulary and assigns `-1` to unseen categories. To get the aligned integer matrix directly, pass the fitted label indices to `table.category_matrix(vocabularies)`. The result follows the mapping order on the table device.

```python
table = tk.TabTensor.from_columns(
    {"count": torch.tensor([5, 0, 9]), "region": torch.tensor([0, 1, -1])},
    missing_masks={"count": torch.tensor([False, True, False])},
    vocabularies={"region": ["east", "west"]},
)
mask = table.missing_mask()  # Boolean [rows, columns] on the same device
```

Use `tk.TabTensor.concat_rows(chunks)` to join labeled chunks with matching columns, storage types and device. It aligns local category codes by label and preserves indices, missing masks and gradients. Join chunks before splitting off query rows. To select a bounded support set from a larger stream, use [`fit_stream`](inference.md#sample-a-stream).

For a table built with `from_tensor`, selecting consecutive columns keeps a view of the original matrix. `table.numeric_values(names)` can also gather reordered or repeated numerical columns on the same device.

Both `fit` and `predict` accept `TabTensor`. Check `tk.model_info(name)["native"]["tensor_input"]` for the default input path.

| Value | Meaning |
|---|---|
| `True` | The family encoder accepts mixed tensors. It may still decode columns or build arrays on CPU. |
| `"numeric"` | A custom model accepts numerical tensors. Mixed tables convert to DataFrames. |
| `"common"` | LimiX-2-1016 accepts mixed tensors with the common recipe. The default release recipe uses a DataFrame for joint preprocessing. |
| `False` | SAP-RPT-OSS converts the table to a DataFrame to encode names and text. |

TabKit can run common transforms and categorical encoding directly on `TabTensor`. Ordinal, frequency and one-hot steps can align numerical categories on the device, including across different integer widths or floating-point precisions. Kumo, Seldon and EXAONE-Tabular-1.5 share the fitted column encoder. Cached numerical queries in LightPFN, LightPFN-2, Causilo and TabSil-1.5 can stay on CUDA for point predictions and probabilities. String or mixed-type dictionaries, auxiliary classifiers, dates and distribution requests may still use the CPU.

Check `model.inference_info()["table_io"]` for conversions during the last successful fit and query. The reasons `feature_transform` and `family_input` identify pandas fallback at the table interface. Counts exclude copies inside models and processors. Encode dates, text and identifiers before calling `forward_tables` on dense inputs.

### Structured outputs

`return_dict=True` or any representation request yields `TabModelOutput`. `scores` preserves native values. Check `native["output_kinds"]` for the task. These optional fields contain query rows only.

| Field | Shape or content |
|---|---|
| `row_embeddings` | `[batch, queries, width]` at the prediction head |
| `row_hidden_states` | Tuple of `[batch, queries, width]` tensors in ICL layer order |
| `feature_embeddings` | `[batch, queries, features or groups, width]`. Read `feature_axis` before attributing a vector to one column. |

All built-in heads provide row embeddings and hidden states. TabDPT variants and TabSwift project whole rows directly, so they expose no per-column embeddings. Use `tk.list_models(requires="feature_embeddings")` to select models with feature or group tokens.

`native["feature_axis_by_task"].get(task)` returns `columns`, `groups` or `None` for unavailable features. To capture raw tensors, select names from `head.named_modules()` with `hidden_layers=("network.head.0",)`. `hidden_states` preserves each call's layout and order. Requesting multiple layers or per-feature representations increases memory usage.

## Input gradients

### Differentiate an ensemble prediction

Use `predict_tensor` for a query with a fixed support set, fitted processors and cached context. Call `recipe.for_tensor_query()` before fitting to enable context caching and select any required preprocessing or forward settings. The original recipe stays unchanged. The example differentiates the first query's probability for the first class.

```python
import torch
import tabkit as tk

name, task = "Kumo-Small", "classification"
base = tk.AutoModel.from_name(name, task=task, device="cpu")
model = base.recipe.for_tensor_query().build()
model.fit(torch.randn(32, 5), torch.arange(32) % 3)
query = torch.randn(4, 5, requires_grad=True)
result = model.predict_tensor(
    query, return_logits=True, return_members=True, return_embeddings=True
)
print(result.member_kind, result.member_scores.shape, result.row_embeddings.shape)
grad, = torch.autograd.grad(result.probabilities[0, 0], query)
```

All three flags default to false. Requesting them together observes the same forward, including across query batches. The returned tensors keep their connection to the query.

| Option | Additional fields |
|---|---|
| `return_logits=True` | Classification `logits` in fitted class order, averaged before temperature scaling. `predict_logits_tensor(query)` returns this tensor directly. |
| `return_members=True` | `member_scores` with axes `[members, queries, ...]`, `member_kind` and regression `member_metadata`. Add `return_logits=True` for aligned `member_logits`. |
| `return_embeddings=True` | Mean query `row_embeddings` over members, shaped `[queries, width]`. |

The final probabilities can differ from the softmax of the mean logits. Some recipes pool probabilities or calibrate the output. Missing classes get zero probability and negative-infinity logits. Paths that cannot expose the requested observation raise an error. For example, a hierarchical classifier may have no single raw logit axis.

Supply floating queries shaped `[queries, columns]` in training order or use `table.with_numeric_columns({"x": x})` for mixed inputs. Keep `cache_context=True`. You can also call `ctx.predict_tensor(query)` inside `with model.prepare_context(X, y) as ctx`. Compare with ordinary predictions on the **same fit**.

| Constraint | What to check |
|---|---|
| Model settings | TabFM needs `forward_numerics="sdm"`. TabPFN and Lattice require shared PyTorch preprocessing. |
| Numerical tables | SAP-RPT-OSS reuses fitted numerical scales and semantic column embeddings. Use ordinary prediction for text or date columns. Tensor queries require a materialized support cache. |
| Native classes | LightPFN and Causilo need a native class head. LightPFN-2 includes auxiliary binary predictions for 3–10 classes but reports members from the primary ensemble. |
| Discrete operations | Gradients cover continuous features. Category codes, retrieval and sort indices can interrupt them. TabSil-1.5 holds its row identifier fixed. |
| Reusable context | Inpriora needs nonconstant support. EXAONE may recompute support for constant columns. Hierarchies or entirely missing query columns can prevent differentiation. |
| Custom transforms | Register output transforms with `tensor_input=True`. Custom targets need `inverse_tensor(column)` on `[rows, 1]`. Preserve shape, device and the computation graph. |

### Differentiate support and query rows

Use a fresh episode to differentiate through the support. The task head runs a single member with the same support-only encoding as `TabBatch`. Regression targets are standardized. The output stays in the model's coordinates. Query labels are ignored.

```python
import torch
import tabkit as tk

head = tk.AutoModelForTabRegression.from_native_checkpoint("Kumo-Small", device="cpu")
head.eval().requires_grad_(False)
support = torch.randn(24, 5, requires_grad=True)
labels = torch.randn(24, requires_grad=True)
query = torch.randn(3, 5, requires_grad=True)
out = head.forward_episode(tk.TabTask(support, labels, query))
dx, dy, dq = torch.autograd.grad(out.scores[0, 0], (support, labels, query))
```

Continuous target gradients depend on the head's label embedding. Discrete class IDs have no gradient. Use `forward_tables` for your own encoding or `forward_batch` for multiple episodes.

### Differentiate a raw score

Freeze the task head in evaluation mode and differentiate a single member's class-zero score.

```python
import torch
import tabkit as tk

head = tk.AutoModelForTabClassification.from_native_checkpoint("TabICLv2")
head.eval().requires_grad_(False)
param = next(head.parameters())
support = torch.randn(1, 16, 5, device=param.device, dtype=param.dtype)
query = torch.randn_like(support[:, :3]).requires_grad_()
y = (torch.arange(16, device=support.device) % 3)[None]
scores = head.forward_tables(torch.cat([support, query], dim=1), y)
grad, = torch.autograd.grad(scores[0, 0, 0], query)
```

Keep gradients enabled. `predict` and `predict_proba` return NumPy arrays and are appropriate for timing. Autograd retains activations, can increase transfers and may select different kernels. For small perturbations, compare with `cuda_autocast=False` and, for Seldon, `amp=False`.

[Input gradient example](../examples/inference/input_gradients.py) · [TabBatch](../src/tabkit/batch.py) · [Model integration](native-model-adaptation.md)
