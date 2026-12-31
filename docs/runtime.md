# Inference performance

Start with the defaults and trace one prediction. The trace shows what actually ran for your table and device.

| Question | Where to look |
|---|---|
| What stays in memory? | [Cache contents and placement](#cache-contents-and-placement) |
| How can I reduce peak GPU memory during fit? | [Fit workspaces](#fit-workspaces) |
| How much training context does each member see? | [Large training tables](#large-training-tables) |
| How many members and rows run together? | [Batching](#batching) and [transfers](#planned-versus-actual-transfers) |
| Did a layer use FP8 or SDPA? | [Attention and KV storage](#attention-compute-and-kv-storage) |
| Which operators used Triton? | [Operator backends](#operator-backends) |
| Did warmup cover this input shape? | [Compilation](#compilation-and-warmup) |

## Inspect a request

```python
import tabkit as tk
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True, as_frame=True)
reg = tk.AutoModel.from_name("Kumo-Small", task="regression")
reg.fit(X.iloc[:-10], y.iloc[:-10])
with tk.record_inference() as trace:
    predictions = reg.predict(X.iloc[-10:])
print(reg.inference_info())
cache = reg.cache_info()
print(cache.bytes_by_device, cache.transfer_groups, cache.transfer_bytes)
print(trace.metrics())
print(trace.table_conversions)
```

Before fitting, `tk.model_info(name)["native"]["inference_profile"]` describes the defaults, including the ensemble size or the rule that selects it. Use `tk.resolve_inference_profile(name, benchmark=True)` to inspect benchmark settings. The [synthetic warmup](../benchmarks/tabarena/README.md#warmup-and-timing) uses one member regardless of the ensemble size. After fitting, `inference_info()` and `trace.batches` report the choices made for this table.

For example, TabPFN-3 uses `num_estimators="auto"` to choose the ensemble size from the task and feature count. TabPFN-3.5 uses `"checkpoint"` to read it from the weights. An explicit integer fixes the ensemble size. Check `model.inference_info()["effective_members"]` after fitting.

| Field | What to check |
|---|---|
| `model_name`, `task` | Canonical variant and task |
| `input_rows`, `input_features` | Shape entering shared inference |
| `context_selection`, `context_input`, `context_rows`, `context_features` | Support selection, input type and shape after shared processing |
| `member_context_rows` | Training rows per member for families with an independent row budget |
| `num_estimators`, `effective_members` | Requested members and fitted views. Additional rounds can create more views. |
| `member_features` | Width per view after family expansion, truncation or padding. May be `None` before the layout is known. |
| `query_stages` | [Reusable input stages](processing.md#reuse-fitted-inputs) available for this fit |
| `independent_queries` | Whether the shared runtime can split a request into independent batches |

`model.context_indices_` gives selected row positions. `trace.table_conversions` counts explicit `TabTensor` conversions to pandas, NumPy, another device or a numerical dtype at the table boundary. Internal operator copies are outside these counts. Member transfers are tracked separately.

## Cache contents and placement

Choose where to compute (`device`), where to keep state (`cache_device`) and what to store (`cache_content`). See the [cache example](../examples/inference/cached_inference.py).

- **Everyday inference** defaults to `cache_device="device"`. On CUDA this keeps the fitted cache on the GPU for repeated predictions. On CPU the cache stays in ordinary RAM.
- **Benchmarks** default to `cache_device="cpu_members"` for models with movable member caches. Prediction includes transfers from the host to the GPU. Choose this option for everyday inference too if the full cache is too large for GPU memory.

For CUDA, `cpu_members` pins host tensors at fit or reload when memory allows. TabKit
budgets a quarter of the smaller of available system RAM and cgroup headroom.
It counts the process's PyTorch pinned pool (including idle blocks) and reserves
up to twice the incoming payload for allocator rounding.

On supported CUDA builds, the first admitted allocation configures the
process-wide PyTorch pinned allocator unless you already set either option.
PyTorch 2.13 uses `pinned_max_cached_size_mb:1` to allocate blocks larger
than 1 MiB at their requested size and release them after use. This avoids
reusing an undersized block on that version. PyTorch 2.14+ uses
`pinned_max_round_threshold_mb:1` so large blocks can still be reused.
Pinned tensors stay pinned for the lifetime of the fitted cache.

If a TabArena reload exceeds the pinning budget, TabKit asks PyTorch to
release unused pinned blocks and checks the budget once more when the host
allocator supports it. This accounts for completed transfers from refit.

If a group exceeds the budget, its unpinned tensors stay in ordinary CPU memory.
If an individual allocation fails, TabKit keeps the successful allocations,
releases idle pinned blocks when supported and retries the failed tensors once
within budget. The group can then contain both pinned and ordinary tensors.
Only pinned tensors use asynchronous transfers. Predictions reuse this placement.
Copy and synchronization errors still propagate.

When the first member group is known, TabKit starts its transfer inside the prediction request so it can overlap query preprocessing. Later groups use the same two staging slots. A model that chooses cache slices from the query starts copying after that choice.

For models that support both representations, `cache_content="auto"` chooses the smaller one. At equal precision, count the elements per support row in each layer.

| Cache content | Elements stored | Work during prediction |
|---|---|---|
| `kv` | 2 × required KV heads × head width | Read projected keys and values |
| `repr` | Input width | Reconstruct K/V from each layer's saved input |

For TabICL and TabICLv2, `repr` stores the input to the K/V projection after
any pre-attention LayerNorm. Under autocast the stored tensor uses the
projection dtype. Prediction skips that normalization for the saved rows.

A tie favors `kv`. Explicit KV quantization retains projected values. Both formats keep shared state such as column caches and processor statistics. Some models instead store a retrieval index or support set. Inpriora can fall back to `row_representation` when one member still exceeds memory. It retains the input to the ICL stack and reruns support rows through that stack during prediction. Inspect `model.cache_info().kind`.

### Fit workspaces

On wide or tall tables, the per-cell embeddings can take more GPU memory than the final cache. Set `offload="cpu"` to keep these temporary activations in host memory and process rows or columns in chunks on the model device.

```python
import tabkit as tk

print(tk.list_models(requires="fit_offload"))
model = tk.AutoModel.from_name(
    "Kumo-Small", task="regression", device="cuda",
    offload="cpu", cache_device="device",
)
model.fit(X, y)
print(model.inference_info()["largest_fit_buffer_bytes"])
```

FirePFN, Kumo, RefineICL-2, Seldon, TabFM, TabICL, TabICLv2, Lattice and EXAONE-Tabular-1.5 support this option during cached fits. To enable it for a single table, use `model.fit(X, y, offload="cpu")`. Uncached validation folds keep their usual execution. The default `offload=None` leaves each family's workspace policy unchanged. `cache_content` and `cache_device` still control what prediction reuses and where it lives.

The reported size covers the largest single host workspace. Allow extra RAM for the input, staging buffers and any CPU cache. Transfers can slow fitting, and changes in batch shape can affect mixed-precision rounding. Leave the default in place when GPU memory is sufficient.

### Large training tables

These families use all eligible training rows up to the limit. Above it, benchmark profiles follow the upstream sampling strategies. The table API keeps its everyday defaults.

| Models | Rows per member | Everyday inference | Benchmark |
|---|---:|---|---|
| Kumo, RefineICL-2, Seldon | 200,000 | `independent` | `balanced_permutation` |
| Causilo-1.5 | 200,000 | `independent` | `independent` |
| TabSil-1.5 | 200,000 | `independent` | `shared` |
| EXAONE-Tabular-1.5 | 100,000 | `native` | `native` |

- **Independent** draws rows without replacement for each member and restores input order. Different members may overlap. Classification keeps at least one row per class.
- **Balanced permutation** concatenates seeded random permutations and gives each member a consecutive slice. This spreads visits evenly over the ensemble. A slice crossing a permutation boundary can contain duplicates. Kumo and RefineICL-2 preserve the sampled row order even if a member misses a rare class. Other supported classifiers replace the minimum number of rows needed for class coverage, which can change the visit counts.
- **Shared** draws one subset per fit before feature and target transforms. All TabSil members use the same rows, stratified by class for classification and sampled uniformly for regression.
- **Native** keeps EXAONE's group-specific pools, with stratified classification sampling and uniform regression sampling.

A fixed `random_state` reproduces the draws across member batch sizes and query splits. Choose a strategy with [member options](processing.md#member-options).

```python
model = tk.AutoModel.from_name(
    "Kumo-Large", task="regression", random_state=42, max_context=200_000,
    member_options={"context_sampling": "balanced_permutation"},
    cache_device="cpu_members", cache_traversal="member_first",
)
model.fit(X_train, y_train)
info = model.inference_info()
print(info["context_rows"], info["member_context_rows"])
predictions = model.predict(X_test)
```

An explicit `context_selector` runs first. `context_indices_` reports the original positions after all shared selections. The member budget limits the rows sent to the network, while shared schema and encoding steps can still inspect the full selected table. Query rows never count toward the limit. Attention readout requires a common support order and is unavailable when members use different rows. Lower `max_context` to reduce cache size and attention work. Kumo accepts at most 200,000 rows per member. Other families retain their own context policies.

### Batching

| Control | Capability to check | Effect |
|---|---|---|
| `member_batch_size` | `native["member_batching"]` | Limit parallel ensemble members |
| `query_batch_size` | `native["independent_queries"]` | Limit query rows when independent batching is safe |
| `attention_chunk_size` | `native["attention_backends_by_group"]` | Limit query positions per attention call with `chunked_sdpa` |
| `cache_traversal` | `native["cache_traversals"]` | Choose whether to process member groups or query batches first |
| `memory_budget_bytes` | `model.inference_info()` | Bound the planner's estimate. Actual peak memory depends on tensors and kernels. |

For example, `member_batch_size=2` and `query_batch_size=512` allow two ensemble members to process up to 512 rows together. With `chunked_sdpa`, `attention_chunk_size=128` splits the attention calculation inside that forward pass. Some native configurations also cap rows per model call with `max_query_rows`.

Check `independent_queries` before splitting a request. EXAONE-Tabular, Nori, OrionMSP, SAP-RPT-OSS, TabH2O, TabSwift and Xiaomi-TabLDM manage their own batches. Xiaomi-TabLDM detects missing columns across a batch and some EXAONE transforms depend on its length. Custom steps must also preserve row independence.

With both batch sizes set to `"auto"`, the planner can balance groups to avoid a small final transfer. Families that support slicing a staged group, including EXAONE-Tabular-1.5, can run fewer members in parallel to fit more query rows. The planner chooses a narrower group only when it reduces the estimated number of forwards within the same workspace. Check `trace.batches` for the transfer width, compute width and row limit of each request.

#### Encoder stage memory

TabICL, TabICLv2, Xiaomi-TabLDM, TabAbax, OrionMSP and Lattice share [stage settings and scheduling](../src/tabkit/stage_batching.py) for column, row and ICL work. Each stage targets the CUDA operation budget (`SDM_CHUNK_MEMORY_FRACTION`, default 5% of the process allowance) or 1,024 MiB on other devices. Set `context_options={"memory_budget_mb": 2048}` to override the target. Temporary activations count toward this estimate. Stage outputs, model weights and fitted caches need additional memory.

Use `context_options["inference_config"]` to override `COL_CONFIG`, `ROW_CONFIG` or `ICL_CONFIG` separately. For example, `{"ROW_CONFIG": {"memory_budget_mb": 512}}` changes only the row encoder. A positive `max_batch_cells` sets an additional limit for independent sequences. Lattice defaults to 2 million cells each for column and row work and splits its interleaved blocks along the independent axis.

The per-stage `offload` setting controls temporary outputs. Use `None` to keep them on the compute device, `"cpu"` for host memory, or `"disk"` with `disk_offload_dir` for a memory-mapped file. Set `cache_device` separately for the fitted context.

When a stage builds a cache in batches, each layer writes its slice directly into the final tensor. This works for dense KV, packed KV with scales, and per-layer inputs. Lattice also writes column groups this way. Smaller batches can reduce temporary memory during fit while keeping the same fitted cache size.

During eager CUDA inference, Kumo, Seldon, Inpriora, TabSil-1.5, TabPFN-3.5 and the SDM variant of TabFM share a row budget for Fourier projections. Each chunk reuses the same support statistics, including imputation means or learned frequencies.

LightPFN, LightPFN-2, TabSil-1.5 and TabPFN-3 / 3.5 also size encoder tiles against this budget. The model's tile limits still apply. LightPFN-2 can grow its buffered tiles when the full table and the working tile fit together. TabPFN retains its smaller tile size after an out-of-memory retry. Budgeting preserves the selected training rows, member order and fitted cache format.

EXAONE-Tabular-1.5 uses one FP32 workspace for large support tables. Column attention processes complete columns and row attention processes complete rows. If the workspace and an attention tile exceed available GPU memory, the encoder stages tiles from host RAM when space permits. This placement is independent of the fitted cache.

Column outputs stay on the execution device by default. Set `context_options={"offload_mode": "cpu"}` or specify `"disk"` with `disk_offload_dir`. For fit-only placement on families listed by `tk.list_models(requires="fit_offload")`, use `fit(..., offload="cpu")`. These options affect intermediate activations. Use `cache_device` to place the fitted context used by future predictions.

TabAbax uses the same selected training rows and columns for validation and refit. Refit keeps both column passes and the ICL projections in each member group. Use `context_selector` to limit training rows explicitly. The stage budget only changes how the network processes those rows.

#### Reusing a member group

For independently batchable models with selectable traversal, TabKit defaults to `query_first` on the inference device and `member_first` with `cpu_members`. TabFM keeps `query_first` in both profiles. Pass `cache_traversal` to override the default.

- `query_first` processes all members for each query batch.
- `member_first` lets a staged group serve several batches within one request. For example, two groups serving three batches in one window need two group reads instead of six.

Inspect the defaults without loading weights. After fitting, compare the requested order with the one supported by the fitted table.

```python
name = "Lattice-tiny"
profile = tk.model_info(name)["native"]["inference_profile"]
print(profile["cache_traversal"], profile["benchmark_cache_traversal"])

model = tk.AutoModel.from_name(name, task="classification", cache_device="cpu_members")
print(model.recipe.execution["cache_traversal"])
model.fit(X_train, y_train)
print(model.inference_info()["cache_traversal"])
```

Hierarchical classifiers, LightPFN-2's auxiliary multiclass heads and the common preprocessing paths for Lattice and TabPFN can require `query_first`. The fitted order describes the schedule for a split request. A small query can still fit in one batch.

For supported `repr` layers, TabKit can project support rows to K/V once and reuse them across query batches. These tensors live only for the current group and request. The fitted cache and its transfer format stay unchanged. The temporary cache uses at most a quarter of available CUDA memory or a quarter of the host query budget capped at 512 MiB on CPU. Layers that do not fit recompute their projections. An explicit `memory_budget_bytes`, a table-level OOM retry, gradient tracking or compiled execution disables this temporary cache.

EXAONE-Tabular-1.5 and Causilo-1.5 share [`stage_layers`](../src/tabkit/member_cache.py) for large CPU-resident prediction layers. Two CUDA buffers overlap transfers with computation. EXAONE projects each layer's support once per window. Causilo can stream layer inputs or K/V with their scales, and uses one layer at a time for memory-bounded replay. Layers already on the device need no copy. Layer transfers add bytes to the counters without adding member groups.

TabPFN-3 and 3.5 store the class count in the fitted cache. Reusing this count avoids a GPU synchronization on each query batch.

TabPFN-3.5 and TabPFN-3.5-Fast batch adjacent members with matching preprocessed shapes in one forward per group during cache construction and one per group per query batch during prediction. Automatic grouping respects the device budget and the checkpoint limits for a multi-member forward (32,768 rows and 768,000,000 cells by default). Large tables can fall back to one member per group. Set `member_batch_size=1` to run cached members individually.

Lattice-1.1 Small and Tiny refine the shared memory estimate after encoding the training columns. By default, a group can process up to 49,152 rows and 8,388,608 cells across its members. A single support table stays intact if it exceeds these limits. Query batches use the fitted group width, so a smaller group can process more rows at once.

The shared window planner estimates the bytes needed for each row of temporary inputs and scores. It limits the window to a quarter of available host RAM, including container limits. Windows holding CUDA tensors also respect a quarter of available device memory and the per-operation ceiling (`SDM_CHUNK_MEMORY_FRACTION`, default 5% of the process allowance). The smallest limit wins.

Each window covers whole query batches, with at least one batch even under memory pressure. Long requests can reload groups across windows. Changing the window size preserves the forward batch limit and the final partial batch. Check the transfer counters below to measure actual movement.

### CUDA memory recovery

The CUDA planner counts free memory and reusable allocator blocks, subject to the process allocation limit. Each family estimates work from its own tensor shapes. TabPFN-3 and 3.5 can shrink column and row tiles independently. Causilo-1.5 keeps completed tiles when retrying its recomputation path.

The same [batching helpers](../src/tabkit/batching.py) can split different axes. TabSwift regression retries the failed member group. FTFM can move its support grid to the CPU and shrink row tiles. EXAONE splits members and query rows after preprocessing so a retry keeps the original features. LimiX-2 retains every member and polynomial feature when reducing the query batch. A failed single row or member propagates the error.

During cache construction, TabPFN-3.5, Fast and Lattice can halve the member group size after a CUDA out-of-memory error. They keep completed members and propagate the error if a single member cannot fit.

For models with independent query rows, the table estimator and the native TabArena adapter retry a failed prediction forward at half the query batch size after a CUDA out-of-memory error. The smaller limit lasts for the rest of that request. A new request starts with its normal plan. If one row still fails, the error propagates.

Caller-managed batches keep completed rows. A model that owns the inner loop replays the current forward with a smaller row limit, so it can still share each staged member group across query chunks. The shared retry keeps the fitted context and ensemble intact. Smaller batches can change floating-point rounding.

The table-level query retry excludes fitting, differentiable prediction, member observations, embeddings and attention readout. In `tk.record_inference()`, `trace.metrics()["query_oom_retries"]` counts table-level retries and `trace.batches` reports `retry_query_batch_size` on affected batches. Models can also recover internally before an error reaches the table runtime. These internal retries are outside the counter.

### Planned versus actual transfers

| Source | Meaning |
|---|---|
| `cache.transfer_groups`, `transfer_bytes` | One planned pass through a grouped CPU cache. Can be `None` for query-dependent layouts. `staging_buffer_bytes` includes alignment and prefetch. |
| `trace.metrics()` | `member_h2d_groups` and `member_h2d_bytes` count actual transfers. `member_h2d_pinned_bytes` counts the bytes copied from pinned host memory. `member_cache_reads` includes CPU reads. `member_staging_reuses` counts GPU staging hits. |
| `trace.batches` | Outer batches, thread counts and `internal_query_batch_size`. A resident group can serve several chunks in one read. |
| [TabArena](../benchmarks/tabarena/README.md#batching-and-timing) | Divide `test_member_h2d_pinned_bytes` by `test_member_h2d_bytes` for the pinned share during timed test prediction. The share is undefined when no bytes moved. |

For Lattice and Lattice-tiny, `transfer_group_size` is the largest group allowed by the fitted feature views and the member limit. During CUDA prediction, `staged_group_sizes` in each traced batch lists the widths delivered to the forward pass, including partial groups. For example, a limit of 2 can produce `[2, 1]` or `[1, 1, 1]` depending on query size and available memory.

## Attention compute and KV storage

`attention_backend` selects the computation. `kv_cache_format` selects how to store keys and values. Omit both for family defaults. A string such as `"chunked_sdpa"` changes the ICL stack only. Pass a dictionary to select backends for individual groups. Unspecified groups keep their defaults.

For example, use the [Kumo estimator above](#inspect-a-request) to split ICL queries into chunks while keeping the row encoder on SDPA. Calling `set_params` clears the fitted context, so fit the estimator again before prediction.

```python
print(tk.model_info("Kumo-Small")["native"]["attention_backends_by_group"])
reg.set_params(
    attention_backend={"row_embedding": "sdpa", "icl": "chunked_sdpa"},
    attention_chunk_size=4,
)
reg.fit(X.iloc[:-10], y.iloc[:-10])
with tk.record_inference() as trace:
    predictions = reg.predict(X.iloc[-10:])
print(trace.attention.decisions("predict"))
```

The CUDA example uses the [Wine split](inference.md) and the Seldon extra. Its short context illustrates how to detect a fallback. Use a large support set to measure FP8 speed.

```python
import tabkit as tk

name = "Seldon-Mini"
info = tk.model_info(name)["native"]
print(info["attention_backends_by_group"], info["fp8_attention_groups"])
print(info["kv_cache_groups"], info["kv_cache_formats"], info["kv_cache_requires"])
print(tk.attention_backend_info("fp8"))

clf = tk.AutoModel.from_name(
    name, task="classification", device="cuda",
    attention_backend={"icl": "fp8"}, kv_cache_format="auto",
)
print(clf.check_attention(context_rows=len(X_train)))
with tk.record_inference() as trace:
    clf.fit(X_train, y_train)
    probabilities = clf.predict_proba(X_val)
print(trace.attention.decisions("predict"))
print(trace.attention.summary("predict"))
```

To isolate these effects, fix `cache_content="kv"` where supported.

| Experiment | `attention_backend` | `kv_cache_format` |
|---|---|---|
| SDPA baseline | `sdpa` | `native` |
| Compress the cache only | `sdpa` | `fp8_per_head_centered` |
| Change compute only | `fp8` | `native` |
| FP8 compute with a packed cache | `fp8` | `auto` |

- **Format.** Explicit `auto` follows `preferred_kv_format`. FP8 selects `fp8_per_head_centered` and can also read `fp8_per_head` directly. SDPA selects `native`. Falling back to SDPA decodes already packed K/V. TabPFN's `adaptive` follows its own storage policy. Explicit `repr` cannot store quantized K/V.
- **Eligibility.** The default `fp8_min_context` requires at least 8,193 actual key positions at the attention site. FP8 also requires supported CUDA hardware, Triton, a supported head width, disabled gradients, no mask and zero dropout. Check `tk.attention_backend_info("fp8")`. Ineligible calls fall back to SDPA.
- **Query scaling.** `fp8_query_scaling="support"` calibrates each query head on the support set and stores scales for reuse. `dynamic` uses the current batch. `support_or_dynamic` uses the batch only if calibration is missing. Dynamic scaling can make predictions batch-dependent.

### Verify what ran

| When | Call | What it shows |
|---|---|---|
| Before fit | `clf.check_attention(context_rows=4096, head_dim=64)` | Known FP8 constraints for the device and provided dimensions. A `runtime_check` status leaves the decision to the actual inputs. |
| After prediction | `trace.attention.decisions("predict")` | Requested and effective backend, call count and fallback reasons at each attention site |
| After prediction | `trace.attention.summary("predict")` | Logical calls, estimated FP8 coverage and cache reads for the prediction phase |

Use the number of **keys at the attention site** for `context_rows`. It can differ from the input row count. Omit unknown dimensions. Pass `strict=True` to `check_attention` to reject known incompatibilities or to `tk.record_inference` to raise on registered backend fallback during execution. TabKit dispatches these backends outside compiled kernels, so the runtime check also works with `model.compile()`.

- `fp8_coverage` weights requested FP8 calls by estimated QK and PV work. It can be `None` if no call requested FP8 or compilation obscured the trace.
- `kv_packed_reads`, `kv_dequantized_reads`, `kv_folded_scale_reads` and `kv_requantizations` show how the cache was read.
- LightPFN-2 only replaces softmax attention. Causilo masks and TabDPT retrieval can limit reuse. TabFM needs `context_options={"recipe": "common"}` for KV quantization.

## Operator backends

Optional fused operators default to **`torch` for ordinary inference** and **`auto` for benchmarks**. These settings are independent of attention and KV storage. Compare `tk.resolve_inference_profile(name)` with `tk.resolve_inference_profile(name, benchmark=True)`.

The following example uses [the Wine split](inference.md) and the TabICLv2 extra.

```python
model = tk.AutoModel.from_name(
    "TabICLv2", task="classification", device="auto",
    layernorm_backend="auto", rotary_backend="auto",
)
with tk.record_inference() as trace:
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_val)
print(trace.triton_ops)
print(trace.triton_ops_by_phase)
```

Inspect `rmsnorm_backends`, `layernorm_backends`, `rotary_backends`, `swiglu_backends` and `fused_backends` under `tk.model_info(name)["native"]`. Empty tuples mean the option is unavailable.

- `torch` uses PyTorch, which may itself dispatch Triton kernels. `auto` tries the library's Triton path when device, precision and shape permit it. First use may compile. Explicit `triton` on a shared operator raises if unsupported.
- TabICL exposes LayerNorm and RoPE. Both TabPFN-3.5 sizes, LightPFN and TabSil-1.5 also expose RMSNorm. Kumo and Seldon tie fused RoPE to RMSNorm. Inpriora exposes RMSNorm, SwiGLU and LayerNorm in its regression label embedding.
- TabPFN-3.5 RMSNorm and Inpriora residual RMSNorm use a size heuristic in `auto`. They prefer PyTorch below 32,768 independent vectors per call to limit dispatch overhead. Each token and head can contribute a vector, so this threshold counts more than table rows. TabPFN-3.5 accumulates FP16 inputs in FP32.
- Kumo, Seldon, EXAONE-Tabular-1.5 and Lattice rotate Q/K before per-head RMSNorm (`rotary_rmsnorm`). TabSil-1.5 normalizes first (`rmsnorm_rotary`). Use `tabkit.nn.rotary_rms_norm(..., norm_first=True)` for the latter order. Both orders support token-major heads (`sequence_dim=-3`), head-major layouts (`-2`) and strided projections. LightPFN's released row attention uses RoPE without per-head normalization.
- During CUDA autocast inference, Kumo, RefineICL-2, FirePFN's table encoder and Seldon's ICL layers can normalize keys in a fresh K/V projection buffer. SDPA reads both views without a separate value copy. Cache policy and precision stay the same.
- Under CUDA autocast, Kumo, Seldon and EXAONE-Tabular-1.5 can fuse query normalization with log-length scaling (`scaled_query`) and the optional two-layer gate (`gated_query`). This follows `rmsnorm_backend` and requires an enabled rotary backend where RoPE is configured separately. The gate can introduce small rounding differences. Use `rmsnorm_backend="torch"` for the reference computation.
- The normalization backend can fuse a residual addition with RMSNorm in Kumo, Seldon, EXAONE-Tabular-1.5, Inpriora, Lattice-1.1, LightPFN and TabSil-1.5, or with LayerNorm in TabICL, TabICLv2 and Lattice. Both outputs remain available to the block. Look for `add_rmsnorm` or `add_layernorm` in the trace.
- Both Lattice generations, Causilo-1.5, EXAONE-Tabular-1.5 and LightPFN-2 use `fused_backend="torch"` or `"auto"` for family-specific operations. EXAONE can fuse cell features and their projection (`cell_embedding`).
- During eager inference, row encoders can reuse RoPE tables across layers and row tiles that share the same frequencies and precision. A shorter readout uses the corresponding prefix. The shared tables expire when the encoder returns.
- Triton LayerNorm and RMSNorm can read sliced or transposed 3D and 4D feature grids directly when the last axis is contiguous. Fused residual RMSNorm supports one such view and one dense operand.
- Causilo-1.5 fuses residual RMSNorm for large column updates. It can normalize FP32 grids of at least 64 MiB directly into the attention input after the latent tokens and normalize keys in a packed K/V projection (`packed_k_norm`) under CUDA FP16 autocast.
- LightPFN-2 uses fused residual RMSNorm in the ICL blocks and may stay entirely on PyTorch for small tables.

`trace.triton_ops` lists each observed Triton operation once. Use `trace.triton_ops_by_phase` for individual stages and `trace.operator_backends` for backend choices. Warmup, kernel self-checks and kernels generated internally by PyTorch are excluded.

`trace.metrics()` groups operations by timing stage. `fit_triton_ops` covers fit, validation predictions and refit. `infer_triton_ops` covers prediction. A direct layer call outside these stages appears only in the overall `triton_ops` list and the `unscoped` entry.

### Optional sequence kernels

[FirePFN](model-cards/firepfn.md) uses the shared `tabkit.nn.mamba3_siso` scan for both tasks and `tabkit.nn.gated_delta_rule` for classification. They mix labeled rows during context construction. Predictions that reuse the fitted context skip these scans. The readout still uses the configured attention backend.

| Setting | Explicit CUDA provider | Optional extra | Requirements for the CUDA path |
|---|---|---|---|
| `gated_delta_backend` | `"fla"` | `fla` ([fla-core](https://pypi.org/project/fla-core/)) | SM80+, 64 Q/K channels and 64 or 128 V channels per head |
| `mamba3_backend` | `"mamba_ssm"` | `mamba3` ([mamba-ssm](https://pypi.org/project/mamba-ssm/)) | SM90+, 64 Q/K/V channels per head, SISO without rotation |

Each setting defaults to `"torch"` for everyday use and `"auto"` for benchmarks. With `"auto"`, each scan independently uses its installed provider for supported BF16 CUDA inputs in eager inference. Missing packages, unsupported inputs, gradient tracking and compilation select PyTorch. Explicit provider names require the CUDA path. Kernel execution errors propagate in either mode.

Install either or both extras. Install PyTorch first. Building `mamba-ssm` from source requires a compatible CUDA toolkit and may require [disabling build isolation](https://github.com/state-spaces/mamba#installation).

```bash
python -m pip install -e '.[firepfn,fla,mamba3]'
```

Using the Wine split above, inspect the dispatched providers during fit. First use can include compilation and autotuning.

```python
model = tk.AutoModel.from_name(
    "FirePFN", task="classification", device="cuda",
    gated_delta_backend="auto", mamba3_backend="auto",
)
with tk.record_inference() as trace:
    model.fit(X_train, y_train)
print(trace.operator_backends["gated_delta"], trace.operator_backends["mamba3"])
```

The benchmark records `gated_delta_backends_used` and `mamba3_backends_used`. The Mamba-3 SISO kernel also appears in `triton_ops`. FLA selects its own implementation internally.

## Compilation and warmup

Compilation is off by default. Pass `compile_config=tk.CompileConfig(...)` or continue with the fitted estimator above. TabKit compiles registered tensor operations such as attention, feed-forward layers and KV decoding. Preprocessing, scheduling and transfers stay outside the compiled regions.

```python
model.compile(dynamic="rows", fail_on_recompile=True)
model.warmup(X_train.head(8))
with tk.record_inference() as trace:
    proba = model.predict_proba(X_val.head(8))
print(model.inference_info()["compilation"])  # Whole request
print(trace.batches[-1]["compilation"])       # Last outer batch
model.disable_compile()                      # Keep the fitted context
```

`dynamic=True` allows PyTorch to generalize shapes, `False` uses static shapes and `"rows"` marks sequence and cache lengths dynamic while leaving other axes to PyTorch. Inductor is the default. Try `backend="eager"` to debug.

Warm up with training rows or separate examples. Single-row tail batches, different dtypes, masks or execution branches can still need new graphs. `fail_on_recompile` raises on recompilation after warmup, while first compilation remains possible. `calls` counts invocations per region. Compare both prediction changes and elapsed time after compiling.
