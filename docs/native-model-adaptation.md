# Add a model

To design a network and train its first checkpoint in TabKit, start with [Develop a model from scratch](develop-a-model.md).

Choose the smallest integration that fits your model.

| What you have | Where to start |
|---|---|
| A new checkpoint or settings for an existing model | [Register a variant](#reuse-a-family) |
| An existing architecture with a modified stage | [Derive a family](#derive-a-family) |
| A numerical PyTorch network | [Register a family](#register-a-numerical-network) |
| An integration distributed in another Python package | [Publish a plugin](#distribute-a-plugin) |
| A new architecture for the TabKit catalog | [Add a built-in family](#add-a-built-in-family) and [verify it](#verify-a-model) |

You can discuss an adaptation in a [model integration issue](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=model-adaptation.yml) or submit a completed implementation directly as a PR. The [model contribution checklist](../CONTRIBUTING.md#add-a-model) requires released weights and TabArena-Lite results for each new catalog entry. You can prototype a model with local weights using the external registration API below.

## Start a model project

From the root of a [TabKit checkout](installation.md#install-from-source), copy one of two standalone projects. Choose [DeepNW](../examples/templates/deepnw/README.md) to write a network or [GatedKumo](../examples/templates/gated_kumo/README.md) to replace one encoder. The destination must be new.

```bash
python -m pip install -e .
tabkit init ../my-tfm --template deepnw
cd ../my-tfm
python -m pip install -e '.[test]'
python -m pytest -q tests
tabkit check-model DeepNW --plugin deepnw --task classification
```

The folder name is independent of the registered model name. Edit the configuration, network, registration and package entry point together when naming your own model. Each project includes a training and export example. No changes to TabKit's model catalog are required.

Use the same CPU check in your project's tests. It works with an installed package outside the checkout.

```python
import tabkit as tk

tk.load_plugin("deepnw")
report = tk.check_model("DeepNW", "classification")
print(report["checks"], report["context_kind"])
```

The check runs a dense forward and declared gradient paths, compares repeated and cached predictions, tests query chunks for independent queries and reloads both weights and fitted state. A fresh trainable head receives a small update. Pass `pretrained_dir="results/classifier"` to check a local export without updating the weights. Use [released weights](#verify-a-model) for quality and timing comparisons.

## Register a model outside the repository

Run [`python -m examples.templates.add_model`](../examples/templates/add_model.py) offline on CPU. It registers a numerical model for both tasks, loads local weights and differentiates a query.

### Reuse a family

`register_variant` inherits the network, processing and caching from an existing model. Omit `checkpoint` to change only the recipe.

```python
import tabkit as tk

tk.register_variant("MyKumo", base="Kumo-Small", aliases=("mk2",), num_estimators=2)
```

### Derive a family

Use a distinct `model_type` when you change the network. The [GatedKumo plugin](../examples/templates/gated_kumo/README.md) subclasses the row encoder, selects it on a network subclass and sets `network_class` and `config_class` on each task head. The inherited forward uses the new stage in training and cached prediction.

```python
tk.register_family(
    base="Kumo-Small",
    catalog_name="GatedKumo",
    classification=GatedClassifier,
    regression=GatedRegressor,
    profile={"num_estimators": 2},
)
```

The base supplies architecture defaults, the attention and cache contract, and the inference profile. A family with both parent tasks also reuses the parent estimator. Supply your own weights. For changes to how queries depend on one another or how context is stored, declare the new inference behavior explicitly.

| Network | Replaceable stages on the network subclass |
|---|---|
| Kumo | `row_encoder_class`, `icl_predictor_class`, `head_class` |
| Seldon, TabICLv2, Lattice | `column_encoder_class`, `row_encoder_class`, `icl_predictor_class` |
| TabPFN-3.5 | `column_encoder_class`, `row_encoder_class`, `icl_block_class`, `head_class` |

Match the constructor, tensor layout and cache methods of the stage you replace. For a temporary change on a single instance, use [replace_component](pytorch.md#model-components).

### Register a numerical network

Extend `NumericalICLConfig` and set `model_type`. Point the network's `config_class` to it. Registration supplies an estimator and checkpoint loader.

```python
import tabkit as tk
from tempfile import TemporaryDirectory
from examples.templates.deepnw.tabkit_deepnw import DeepNWConfig, DeepNWModel

tk.register_family(classification=DeepNWModel)
with TemporaryDirectory() as weights:
    DeepNWModel(DeepNWConfig()).save_pretrained(weights)
    model = tk.AutoModel.from_name("deepnw", weights=weights, device="cpu")
    model.fit([[1., 0.], [0., 1.]], ["A", "B"])
    print(model.predict_proba([[0.8, 0.1]]))
```

For both tasks, follow [`register()`](../examples/templates/deepnw/tabkit_deepnw/__init__.py) and [`main()`](../examples/templates/add_model.py). Save separate weights under `classification/` and `regression/`, pass the parent directory as `weights` and select `task` in `from_name`.

| Model behavior | Base class | Implement |
|---|---|---|
| Joint support and query forward | `NumericalICLModel` | `forward(x, y_context)` with support rows first |
| Reusable support state | `CachedNumericalICLModel` | `encode_support(x, y)` and `decode_query(query, state)` |
| Retrieval, dependent queries or specialized outputs | [Reusable context](architecture.md#choose-a-reusable-context) | Family-specific state, estimator and inference preset as needed |

- **Shapes.** Inputs are `[members, rows, columns]` and support labels are `[members, support_rows]`. Return logits `[members, queries, classes]` or standardized means `[members, queries]`. Cached state can contain nested tensors.
- **Defaults.** Shared code handles encoding, transforms, pooling, target restoration and batching. Set `profile={"num_estimators": 4}` for four members. The default is one.
- **Weights.** Use a file, a directory with `model.safetensors` or a `checkpoint` mapping. For the Hub, use `tk.Checkpoint(..., repo_id="org/model")`. Override `from_native_checkpoint` for custom formats.
- **Tensor-only registration.** Supply `backbone` and omit `catalog_name` and `estimator`.

### Distribute a plugin

Registration is process-local. Register again before loading saved models in a new process. To ship a plugin, wrap registration in a no-argument function and declare its entry point in the extension's `pyproject.toml`.

```toml
[project.entry-points."tabkit.plugins.v1"]
my-kumo = "my_package:register"
```

Discover installed entries with `tk.list_plugins()`. Call `tk.load_plugin("my-kumo")` explicitly for trusted packages. Each entry runs once. A failed registration rolls back new names, aliases and recipes.

## Add a built-in family

Use `src/tabkit/models/<family>/`. The directory name, registry module, `model_type` and file suffixes must match. Group sizes of one generation together, as in [Kumo](../src/tabkit/models/kumo). Give distinct generations separate directories.

Use `_v<major>` or `_v<major>_<minor>` for version numbers. For example, `LightPFN-2` uses `lightpfn_v2` and `Causilo-1.5` uses `causilo_v1_5`. Keep the public catalog names. Unversioned models such as `lightpfn` keep their base directory. Place code shared across generations in `_<family>_shared/`, as in [Causilo](../src/tabkit/models/_causilo_shared).

Use one class prefix per generation. For `Causilo-1.5`, the registry derives `CausiloV15Config`, `CausiloV15Backbone`, `CausiloV15ForTabClassification` and `CausiloV15ForTabRegression` from `CausiloV15`. The table estimator is `CausiloV15Model`. Both tasks are enabled by default. For a single task, set `tasks=("classification",)` or `tasks=("regression",)` in the registry.

| File | Responsibility |
|---|---|
| `configuration_<family>.py` | Network dimensions, size options, task constraints and backends. Inherit `TabProcessingConfig` when using shared processing. |
| `modeling_<family>.py` | `TabModel` backbone, `config_class`, task heads, checkpoint mapping and native `forward`. |
| `processing_<family>.py` | Family-specific encoding, member transforms, context construction and decoding. |
| `inference.py` | `preset(...)` returns an `InferencePreset` defining checkpoints, revisions, cache capabilities and memory estimates. |
| `estimator.py` | A `NativeTabEstimator` subclass declares names, tasks and special arguments. Inherit loading, `fit` and `predict`. |
| `__init__.py` | Lazy exports through `family_exports`. See [Kumo](../src/tabkit/models/kumo/__init__.py). |

1. Add the prefix, tasks and aliases to the [registry](../src/tabkit/models/registry.py). For a single size with both tasks, see `Architecture.standard` and [LightPFN-2](../src/tabkit/models/lightpfn_v2).
2. Set `num_estimators` once in [profiles.json](../src/tabkit/inference/profiles.json). Use an integer, a task or row schedule, or a dynamic policy. For `"auto"`, provide `num_estimators_for_features` in the preset. For `"checkpoint"`, provide `checkpoint_num_estimators`.
3. Share an [installation extra](../pyproject.toml) across sizes and generations with the same requirements. Use a version suffix such as `tabpfn-v3-5` for a separate dependency set. Verify the resources in an installed package.
4. Keep the forward pass independent of upstream SDKs. Closely related generations can reuse [a family module](../src/tabkit/models/_lightpfn_shared/modeling.py) when their computation matches. Follow the [attribution checklist](../CONTRIBUTING.md#licensing-and-attribution).

## Forward contract

The public tensor interface is [`forward_tables`](pytorch.md#run-a-single-member). Implement the network first, then expose only the capabilities you have verified.

| Area | Contract |
|---|---|
| Forward pass | Use `forward(x, y_context)` on the backbone and task heads. For a third argument named `categorical_mask`, set `uses_categorical_mask = True`. Call `self(...)` to preserve PyTorch hooks. |
| Layout | Split support and query rows at the context length inside the network. Override `_forward_tables` for row-first tensors as in [TabPFN](../src/tabkit/models/_tabpfn_shared/modeling.py) or tokenized inputs as in [SAP-RPT-OSS](../src/tabkit/models/sap_rpt_oss/modeling_sap_rpt_oss.py). |
| Outputs | Declare `classification_output` and `regression_output`. Use `output_levels` for nondefault quantiles and `output_borders` for bucket edges. See [readouts](../src/tabkit/nn/readout.py). |
| [Components](pytorch.md#model-components) | Map each available role in `component_paths` to a PyTorch submodule path. Use a task-to-path mapping for separate heads. `icl_layer_path` supplies the `icl_layers` role automatically. |
| Representations | Set `row_embedding_site`, `icl_layer_path` and optional `icl_row_path` and `feature_embedding_site`. Exclude support rows, targets and prefixes. Record reassembled chunks with `record_query_features` and skipped blocks with `record_query_layer`. Use `embedding_networks()` for network copies. |
| Gradients | Verify [input gradients](pytorch.md#input-gradients) with frozen parameters before enabling `supports_input_grad`. Respect `input_grad_enabled()` when reusing buffers. Set `tensor_query_requires` to the required options, `{}` for defaults or `None` if unsupported. |
| Training | For [fine-tuning](finetuning.md), verify finite gradients and updates with `head.train().batch_loss(batch).backward()`. Return per-row losses from `_regression_loss`. Set `supports_training = False` when unsupported. |

## Reuse shared components

Keep the architecture readable in the model directory. Define projections, normalization, attention, feed-forward layers and task heads as named PyTorch modules. Call each submodule directly so hooks and replacements run. Keep the order of these operations in the family’s `forward`. A short local implementation is appropriate when combining two architectures would require model-specific switches in a shared layer.

Choose the smallest component that matches the computation. A variant can reuse a complete block, specialize a projection or implement a new attention pattern using the same [backend interface](../src/tabkit/nn/attention.py). Test the changed component in isolation and compare joint prediction with cached replay when the model supports both.

| Area | Integration point |
|---|---|
| Column encoding | [Group features](../src/tabkit/nn/embeddings.py), [induced attention](../src/tabkit/nn/set_transformer.py) and [TabICL-style label conditioning](../src/tabkit/models/_tabicl_shared/columns.py). |
| Task heads | [MLPReadout](../src/tabkit/nn/readout.py) implements linear–GELU–linear with checkpoint keys `0` and `2`. Keep task decoding in the family. |
| Processing | Set `processing_defaults`, `transform_option` and `InferencePreset.tensor_input`. Fit [encoders](../src/tabkit/preprocessing/sklearn.py) and [views](../src/tabkit/preprocessing/transforms.py) on support rows. Preserve query gradients in `transform_tensor`. |
| Members | Declare `member_fields`, `member_choices` and `members_with_preprocessing()`. Preserve [member order](../src/tabkit/preprocessing/ensemble.py) and [column permutations](../src/tabkit/preprocessing/column_ops.py) across joint and cached calls. |
| Pooling | Set `output_defaults()`, `fixed_native_outputs` and `reducer_requires_views`. Pass `member_reducer` to [postprocessing](../src/tabkit/postprocessing.py). Test output changes independently. |
| Context | Choose a [context mode and mixin](architecture.md#choose-a-reusable-context). Implement one builder for cached and uncached queries when they share a recipe. Cache only query-independent state. |
| Scheduling | Enable `independent_queries` only when safe. Declare `serving_batch_sizing` and reuse [batch planning](../src/tabkit/batching.py), [member transfers](../src/tabkit/member_cache.py) and [CPU scheduling](../src/tabkit/inference/threads.py). |
| Wide tables | Use `tk.MemberBatchBudget` for row and cell limits. If encoding changes the feature count, call `MemberBatchContext.plan_member_batches` with updated costs before building the cache. See [Lattice-1.1](../src/tabkit/models/lattice_v1_1/processing_lattice_v1_1.py). |

### Reusable query inputs

The estimator exposes [fitted table transforms](processing.md#reuse-fitted-inputs) automatically. Cached numerical heads also inherit member replay. For a custom fixed layout, implement `prepare_members(query)` on the fitted state. Yield `(values, column_order, categorical_mask)` in execution order, with one two-dimensional tensor per member and `None` for an unused mask. Pass `PreparedQuery.values` directly to the same forward and decoding paths. Check that replay matches raw prediction and that edits preserve gradients where supported.

### Customize a model variant

Use the [model implementation map](architecture.md#model-implementations) to find the component. For example, this small TabPFN-2.6 network uses SiLU in each feed-forward block. Other networks keep their original activation. This example uses internal model classes for architecture development.

```python
from torch import nn
from tabkit.models._tabpfn_shared.v2_block import TabPFNBlock
from tabkit.models.tabpfn_v2_6.network import TabPFNV2p6, TabPFNV2p6Config


class SiLUBlock(TabPFNBlock):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mlp[1] = nn.SiLU()


class SiLUModel(TabPFNV2p6):
    block_class = SiLUBlock


config = TabPFNV2p6Config(max_num_classes=3, emsize=48, nlayers=2, num_thinking_rows=2)
model = SiLUModel.from_config(config)
```

For a TabICL variant, set `network_class` on the backbone and override the relevant stage builder on the network. If the block layout changes, return the column, row and ICL blocks from `attention_blocks()` in execution order. [TabLDM](../src/tabkit/models/tabldm/modeling_tabldm.py) shows how to keep backend configuration and context handling intact.

For packed projections or fused inference, a kernel may read individual weight slices directly. Attach hooks to the enclosing attention or embedding module and check both joint and cached calls. See the [module replacement tests](../tests/test_tab_runtime.py).

### Attention and KV formats

Keep the family's projections, positional encoding and visibility rules. Mark replaceable sites with `AttentionSite` and use the [dispatcher](../src/tabkit/nn/attention.py) and [KV codecs](../src/tabkit/nn/kv_cache.py). Declare `attention_groups`, `fp8_attention_groups`, `kv_cache_formats` and constraints separately.

- [`TabMultiheadAttention`](../src/tabkit/nn/multihead.py) supports packed PyTorch QKV weights and `[..., rows, width]` inputs. Set `need_kv=True` to return `(output, key, value)` and replay the support with `cached_kv=KVCacheEntry(key, value)`. [TabICL](../src/tabkit/models/_tabicl_shared/layers/blocks.py) specializes the projection while keeping this attention pattern.
- For a different order of operations, write the family’s own `forward`. [Lattice](../src/tabkit/models/lattice/layers/attention.py) and [Orion-MSP](../src/tabkit/models/orionmsp/layers/attention.py) use `split_heads`, `merge_heads` and `attention_mask` from `tabkit.nn.multihead` and call `sdpa_with_flattened_batch` directly.
- For row attention use `ICLRowConfigMixin` and `ICLRowAttention.from_config`. Quantize K/V once and share the resulting values between support encoding and cached prediction. Preserve scales with `prepare_context_kv` when reading only some heads.
- Register new backends with `tk.register_attention_backend`. Declare `compute_precision` separately from the `kv_formats` the kernel can read. Set `preferred_kv_format` for automatic storage selection. For kernels calibrated on support rows, use `query_scale_source="support"` and an optional `calibration_eligible` predicate.
- For FP8, choose `FP8ICLConfigMixin` or the compute-only `FP8AttentionConfigMixin`. Bind via `ICLRowAttention.from_config` or `configure_attention_layer` and `attend_context_heads`. For per-head tuples use `calibrated_kv` and `replay`. Calibrate on normalized and scaled support queries. On prediction pass `calibration_rows=0` and reuse saved scales.

Check declared support using `tk.model_info` and actual calls, packed reads and fallback with `tk.record_inference()`. Keep backend selection outside compiled tensor regions so strict checks see every dispatch. Exercise KV and representation caches, skipped final-layer computation, grouped transfers and reload.

## Verify a model

1. Run the [CPU suite](../CONTRIBUTING.md#local-checks). Cover mixed columns, missing values, unseen categories and reordered columns.
2. Load the released checkpoint for each task and size using the access steps in the model card. Check label order, normalized probabilities, original target units and ordered quantiles where supported.
3. Compare joint and cached predictions, repeated queries, batches, save/reload and traces. Test input gradients where supported. Set `TABKIT_CHECK_MODELS` to comma-separated names or `all`.
4. Record a command and its prediction output in the [model card](model-cards/TEMPLATE.md). Link the card from the [catalog](models.md).

For example, run a [prediction check](../scripts/check_model.py) and the inference tests with the Kumo extra installed. Substitute your registered name and supported task.

```bash
python scripts/check_model.py Kumo-Small classification --options '{"device":"cpu"}'
TABKIT_CHECK_MODELS=Kumo-Small python -m pytest tests/test_inference_contracts.py
```

## Evaluate a model

Run the TabKit defaults on all supported TabArena-Lite splits with the checkpoints from the model card. For each suite you report, run the upstream adapter when available on the same GPU with matching checkpoints, CPU budgets, warmup and compilation cache state. [Pair the scores](../benchmarks/tabarena/README.md#compare-and-score) within each suite. If an adapter is unavailable, mark its row N/A.

Record the leaderboard snapshot, method pool, hardware, environment, weights and commands. Link `scores.csv`, `experiments.yaml`, `run.json`, leaderboard files and any paired results in the PR. Report coverage, failures and exclusions. For fit and inference, include median s/1k and cumulative seconds from `run_status.json`.

### Run paired TabArena-Lite evaluations

Follow the [Lite commands](../benchmarks/tabarena/README.md#run-a-benchmark) for eight validation folds and full refit. Use the [Lite results table](../.github/PULL_REQUEST_TEMPLATE/tabarena-lite.md). Report Elo only with all 51 `r0f0` splits. For smaller runs, give split errors and timings.

### BeyondArena Lite (optional)

For broader coverage, including temporal splits, follow the [BeyondArena Lite commands](../benchmarks/tabarena/README.md#beyondarena-lite). Keep the official task-specific validation and refit. Use the [optional results table](../.github/PULL_REQUEST_TEMPLATE/beyondarena-lite.md) to report coverage, Improvability (%), Elo and timings. Label any subset explicitly.
