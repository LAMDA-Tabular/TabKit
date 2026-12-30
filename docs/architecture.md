# Architecture

Training, inference and [benchmarks](../src/tabkit/integrations/) share the same PyTorch model. Each [model family](../src/tabkit/models/) defines its network, weight mapping and prediction defaults. The [inference runtime](../src/tabkit/inference/) loads weights, prepares a table, schedules queries and assembles predictions.

![TabKit layers for model selection, training, inference and benchmarks. A Kumo prior, standardization, TabICLv2 and softmax form one classification example.](assets/tabkit-architecture.svg)

The highlighted example pairs a **Kumo prior** with a **TabICLv2 classifier**. You can [swap either component](trainer.md#choose-the-processor-loss-and-decoder) while keeping the same processor and decoder.

1. With `raw=True`, the [prior](trainer.md#use-an-online-prior) yields a `TabTask`. A `TabProcessor` standardizes features using statistics from the support rows.
2. The [data collator](trainer.md#customize-batching) groups encoded `TabEpisode` objects into a `TabBatch` for the model.
3. A `TabOutputDecoder` applies softmax to the logits in each `TabModelOutput`. For regression, the same decoder can compute point estimates from bucket logits or quantiles.

[Source map](#where-to-make-a-change) · [Context implementations](#choose-a-reusable-context) · [Add a model](native-model-adaptation.md)

## TabKit types

Shared table abstractions use `Tab`. A `TabEstimator` exposes `fit` and `predict`. A `TabModel` is a PyTorch network that can run a forward pass or update its weights through the trainer.

| Role | Types |
|---|---|
| Feature values and column metadata | `TabTensor`, `TabSchema` |
| Support and query rows | `TabTask` for raw inputs, `TabEpisode` for one encoded task, `TabBatch` for a group of episodes |
| Context selection | [Fixed or streamed samples](inference.md#choose-the-context) with `ContextSelector`, [per-query retrieval](inference.md#choose-support-per-query) with `QueryContextSelector` and `ContextIndex` |
| Network definition | [TabArchitectureConfig](../src/tabkit/architecture.py) for a fresh network independent of processing and runtime options |
| PyTorch network | `TabConfig` or `TabProcessingConfig`, `TabModel`, `TabModelOutput` |
| Estimator | `TabEstimatorConfig`, `TabEstimator`, `NativeTabEstimator` |
| Task factories | `AutoModelForTabClassification`, `AutoModelForTabRegression` |

Use `tk.list_models()` to find the published model names. The factories resolve aliases such as `Kumo-Small` to the catalog name `Kumo-Tabular-Small`. Both `tk.AutoConfig.for_model` and `tk.AutoModel.from_name` select the table estimator by default. Pass `interface="native"` for the PyTorch configuration or network.

## Follow one prediction

For `tk.AutoModel.from_name("Kumo-Small", task="classification")`, follow these steps in order.

| Step | Responsibility | Source |
|---|---|---|
| Select a model | Resolve the name and task without loading weights. | [Registry](../src/tabkit/models/registry.py) · [Auto](../src/tabkit/auto.py) |
| Fit a table | Validate columns and labels. Select support rows before fitting transforms. | [Estimator](../src/tabkit/estimator.py) · [TabInference](../src/tabkit/inference/table.py) · [Selectors](../src/tabkit/selection.py) |
| Prepare the context | Load the task head, plan member groups and retain reusable support state. | [Loading](../src/tabkit/inference/loading.py) · [TabInferenceState](../src/tabkit/inference/runtime.py) |
| Predict | Batch queries, run the network, pool members and restore class order or target units. | [Kumo](../src/tabkit/models/kumo/modeling_kumo.py) · [Pooling](../src/tabkit/postprocessing.py) |

Table estimators and the [TabArena adapter](../src/tabkit/integrations/tabarena.py) both call [`TabInferenceState.fit` and `predict`](../src/tabkit/inference/runtime.py). Fit selects support rows and learns transforms before sizing the network and building the context. Prediction plans one request. It either splits query rows at the table boundary or reuses each staged member group across row batches.

TabArena supplies validation and refit settings, AutoGluon preprocessing and output conventions. The two entry points can use different [cache policies](../benchmarks/tabarena/README.md#default-refit-caches) and operator defaults.

## Query interfaces

| Operation | How results are assembled |
|---|---|
| [`prepare_query`, `predict_prepared`](processing.md#reuse-fitted-inputs) | Reuse a transformed table or edit individual member inputs while keeping the fitted context and output decoding. |
| `predict`, `predict_proba`, `predict_distribution` | Pool members and restore target units. A point prediction can skip distribution construction. |
| `predict_members` | Collect scores and coordinates in query order, including the final prediction from the same pass. |
| `get_embeddings` | Read selected layers. Average by member unless individual representations were requested. |
| `get_attention_readout` | Return decoder or final ICL attention together with the original support row positions. |
| `predict_tensor` | Preserve each batch's computation graph and concatenate results on the model device. |

Use [model metadata](models.md#find-a-model) to check declared capabilities. After fitting, [inspect the request](runtime.md#inspect-a-request) for actual member counts, feature widths and transfers.

## Where to make a change

| Responsibility | Source |
|---|---|
| Discovery and capability reporting | [Catalog](../src/tabkit/catalog.py), [model registry](../src/tabkit/models/registry.py), [plugins](../src/tabkit/plugins.py) |
| Checkpoint sources, cache capabilities and memory estimates | Family `inference.py` and [InferencePreset](../src/tabkit/inference/presets.py) |
| Ensemble sizes, task and row schedules, validation and refit | [Model profiles](../src/tabkit/inference/profiles.json) and [resolution](../src/tabkit/inference/profiles.py) |
| Inspectable experiment settings | [InferenceRecipe](../src/tabkit/inference/recipe.py) and family `processing_defaults` |
| Inputs and structured outputs | [TabTensor](../src/tabkit/tab_tensor.py), [PreparedQuery](../src/tabkit/prepared_query.py), [TabModelOutput and OutputMetadata](../src/tabkit/modeling_outputs.py) |
| Context selection and pooling | [Selector lifecycle](../src/tabkit/selection.py), [stream sampling](../src/tabkit/streaming.py), [exact search](../src/tabkit/_neighbors.py), [context ensembles](../src/tabkit/inference/contexts.py) |
| Composable transformations | [Processor, Sequential, Dispatch and Choice](../src/tabkit/processors.py), [ProcessingRecipe](../src/tabkit/processing_config.py) |
| Feature and target processing | [Table steps](../src/tabkit/preprocessing/features.py), [column encoding](../src/tabkit/preprocessing/columns.py), [target transforms](../src/tabkit/preprocessing/targets.py) |
| Per-member views and order | [NumericalViews](../src/tabkit/preprocessing/transforms.py), [EnsembleMember and fit_feature_orders](../src/tabkit/preprocessing/ensemble.py), [gather_columns](../src/tabkit/preprocessing/column_ops.py) |
| Prediction pooling and distributions | [Postprocessing](../src/tabkit/postprocessing.py), [task results](../src/tabkit/task.py), [predictive distributions](../src/tabkit/distributions.py) |
| Observing member outputs | [Callbacks](../src/tabkit/callbacks.py), including `observe_members`, `grouped_members` and `member_block` |
| Scheduling and transfers | [Batch sizing](../src/tabkit/batching.py), [encoder stages](../src/tabkit/stage_batching.py), [contexts](../src/tabkit/context.py), [member caches](../src/tabkit/member_cache.py), [CPU thread limits](../src/tabkit/inference/threads.py) |
| Encoder activation storage | [Fit workspaces](../src/tabkit/fit_offload.py) for cached fits and [ActivationManager](../src/tabkit/activation_offload.py) for staged encoders |
| Transformer blocks | [Packed multi-head attention](../src/tabkit/nn/multihead.py), [projections and residuals](../src/tabkit/nn/transformer.py), [RoPE](../src/tabkit/nn/rotary.py), [query scaling](../src/tabkit/nn/ssmax.py), [SwiGLU](../src/tabkit/nn/swiglu.py) |
| Attention, KV formats and compilation | [Attention dispatcher](../src/tabkit/nn/attention.py), [KV codecs](../src/tabkit/nn/kv_cache.py), [compile regions](../src/tabkit/compilation.py) |
| Pretraining, fine-tuning and validation | [Trainer](../src/tabkit/trainer.py), [TrainingArguments](../src/tabkit/training_args.py) and [single-table fine-tuning](../src/tabkit/training.py) |
| Precision, DDP, events and recovery | [Runtime](../src/tabkit/trainer_runtime.py), [callbacks](../src/tabkit/trainer_callback.py), [checkpoint state](../src/tabkit/trainer_checkpoint.py) |
| Episode processing | [TabProcessor](../src/tabkit/processing.py), [TabLoss](../src/tabkit/losses.py) and [TabOutputDecoder](../src/tabkit/decoding.py) for [shared training and prediction](trainer.md#choose-the-processor-loss-and-decoder) |
| Training data | [Pretraining recipes](../src/tabkit/pretraining.py), [Prior components](priors.md), [Online priors](../src/tabkit/prior/), [TabEpisode and TabBatch](../src/tabkit/batch.py) |
| Optimizers and schedules | [Registry and parameter grouping](../src/tabkit/trainer_optimizer.py), [MuonAdamW and learning rate schedules](../src/tabkit/optimization.py) |
| Checkpoints, fitted snapshots and Hub distribution | [Persistence](../src/tabkit/persistence.py) and [Hub](../src/tabkit/hub.py) |

## Model implementations

Start in `modeling_<family>.py` for the network and task heads. [`TabModel.forward_tables`](../src/tabkit/modeling_utils.py) takes encoded features shaped `[batch, support + query rows, columns]` and labels for the support prefix. Output starts with `[batch, query rows]`. Adapt a different native layout in `_forward_tables` so callers can switch models without transposing inputs.

Keep dimensions in `configuration_<family>.py`, checkpoint sources and presets in `inference.py`, and fitted transforms, ensembles and context assembly in `processing_<family>.py`. Decode family-specific checkpoint keys before calling `TabModel._from_network_state`. Its strict load targets `model.network` by default. Pass `whole_model=True` for layers registered directly on the backbone. Keep the neural computation visible in the model and delegate scheduling to the shared runtime. The links below point to the layers that distinguish each architecture.

| Family | Where to change the architecture |
|---|---|
| [Causilo](../src/tabkit/models/causilo/model.py) and [1.5](../src/tabkit/models/causilo_v1_5/modeling_causilo_v1_5.py) | Follow `CausiloV15Network.encode_rows` for interleaved column and row updates. The [runner](../src/tabkit/models/causilo_v1_5/execution/runner.py) selects direct execution or recomputation. |
| [EXAONE-Tabular-1.5](../src/tabkit/models/exaone_tabular_v1_5/modeling_exaone_tabular_v1_5.py) | Interleaved column and row attention produces four tokens per row. The context transformer attends over their concatenation. |
| [EXAONE-Tabular](../src/tabkit/models/exaone_tabular/modeling_exaone_tabular.py) | Set `label_encoder_class` to choose how targets enter the cross-axis transformer. |
| [FTFM](../src/tabkit/models/ftfm/modeling_ftfm.py) | Follow `FactorizedLayer` from summary attention to the row update and `ClassificationReadout`. |
| [Inpriora](../src/tabkit/models/inpriora/layers/stages.py) | Inspect the column, row, refinement and ICL stages. The [network](../src/tabkit/models/inpriora/modeling_inpriora.py) gates the refinement update. |
| [Kumo](../src/tabkit/models/kumo/layers.py) | `Block` scales queries by context length and reuses projected support keys and values. |
| [Lattice](../src/tabkit/models/lattice/layers/attention.py) | Change per-head normalization or the output gate while preserving the normalized keys used for replay. |
| [LightPFN](../src/tabkit/models/lightpfn/layers/blocks.py) and [LightPFN-2](../src/tabkit/models/lightpfn_v2/layers/network.py) | Both generations share [attention projections](../src/tabkit/models/_lightpfn_shared/layers.py). LightPFN-2 assembles its stages in the network and schedules [support encoding](../src/tabkit/models/lightpfn_v2/layers/support.py) and [query batches](../src/tabkit/models/lightpfn_v2/layers/query.py) separately. |
| [LimiX-2](../src/tabkit/models/limix_v2/layers.py) | Start with `FeatureEmbedding` and `LimiXV2Layer`. The [backbone](../src/tabkit/models/limix_v2/modeling_limix_v2.py) assembles the target tokens. |
| [Nori](../src/tabkit/models/nori/layers/transformer.py) | The [two-phase encoder](../src/tabkit/models/nori/layers/two_phase.py) switches from cell tokens to row tokens. The [predictor](../src/tabkit/models/nori/execution/predictor.py) shares [member transforms](../src/tabkit/models/nori/execution/features.py) between single-member and grouped execution. |
| [Orion-MSP](../src/tabkit/models/orionmsp/layers/attention.py) | Split support and query attention over the same labeled prefix. |
| [SAP-RPT-OSS](../src/tabkit/models/sap_rpt_oss/layers/torch_model.py) | `RPT` combines cell embeddings with two-dimensional attention. |
| [Seldon](../src/tabkit/models/seldon/attention.py) | Inspect query scaling and the output projection used by joint and cached attention. |
| [TabAbax](../src/tabkit/models/tababax/layers/model.py) | Follow the [Fourier projection](../src/tabkit/models/tababax/layers/embedding.py) through two passes of column and row attention. The [context](../src/tabkit/models/tababax/processing_tababax.py) retains both column caches in one group. |
| [TabDPT](../src/tabkit/models/tabdpt/network.py), [Turbo](../src/tabkit/models/tabdpt_turbo/modeling_tabdpt_turbo.py) and [1.3](../src/tabkit/models/tabdpt_v1_3/modeling_tabdpt_v1_3.py) | Turbo and 1.3 define their target encoders separately. Override `block_class` to specialize their [row transformer](../src/tabkit/models/_tabdpt_shared/v2_layers.py). |
| [TabFM](../src/tabkit/models/tabfm/layers.py) | `Block.forward` applies post-attention normalization before residual addition and supports masked attention. |
| [TabH2O](../src/tabkit/models/tabh2o/layers/model.py) | Inspect how column embedding, row interaction and ICL use the target encoders. |
| [TabICL](../src/tabkit/models/tabicl/modeling_tabicl.py) and [TabICLv2](../src/tabkit/models/tabicl_v2/modeling_tabicl_v2.py) | Override `build_column_encoder`, `build_row_encoder` or `build_icl_predictor` on the [network](../src/tabkit/models/_tabicl_shared/network.py). |
| [TabPFNv2](../src/tabkit/models/tabpfn_v2/network.py), [2.5](../src/tabkit/models/tabpfn_v2_5/network.py) and [2.6](../src/tabkit/models/tabpfn_v2_6/network.py) | Versions 2.5 and 2.6 specialize the [thinking-row backbone](../src/tabkit/models/_tabpfn_shared/v2_backbone.py) through `norm_layer` and [`block_class`](native-model-adaptation.md#customize-a-model-variant). |
| [TabPFN-3](../src/tabkit/models/tabpfn_v3/modeling_tabpfn_v3.py) and [3.5](../src/tabkit/models/tabpfn_v3_5/modeling_tabpfn_v3_5.py) | Each generation defines its row encoder, ICL stack and task decoding around a [shared forward pass](../src/tabkit/models/_tabpfn_shared/v3_backbone.py). |
| [TabSil-1.5](../src/tabkit/models/tabsil_v1_5/network.py) | `TabSilNetwork` assembles Fourier cells, target encoders and a retrieval decoder. |
| [TabSwift](../src/tabkit/models/tabswift/modeling_tabswift.py) | `GatedAttention` applies a headwise or elementwise gate to ICL attention. |
| [Xiaomi-TabLDM](../src/tabkit/models/tabldm/modeling_tabldm.py) | The network supplies dual-stream columns, attention residuals and a mixture of experts. Its [processor](../src/tabkit/models/tabldm/processing_tabldm.py) masks columns missing across the query table. |

## Shared operators

Each family defines its computation in `modeling_<family>.py` and local PyTorch modules. Read the block's `forward` to see which rows attend to each other, where normalization and gates run, and how residuals combine. A family can reuse a layer when those choices match, or compose smaller operators when they differ.

[PyTorch operators](../src/tabkit/nn/) handle shape checks, backend selection and fallback. Families declare supported operations and call `configure_operators(network, config)`. See [operator defaults](runtime.md#operator-backends).

[Shared Triton kernels](../src/tabkit/kernels/triton/) cover FP8 attention, RMSNorm, LayerNorm, RoPE and SwiGLU. Families control projection order, precision and specialized fusions. Lattice packs gate and up weights. LightPFN-2 fuses normalization with a residual update.

## Choose a reusable context

For tensor-only work, implement the [forward contract](native-model-adaptation.md#forward-contract). For table estimators, choose the smallest interface that fits the model.

| Context mode | What the head supplies |
|---|---|
| `raw` | `predict(task)` processes the original support and query together. |
| `support` | `prepare_support` fits the table recipe once. Queries reuse its transforms and labels. |
| `cache` | `prepare_context` also retains query-independent network state when available. |

A family can implement both prepared modes with one [mixin](../src/tabkit/modeling_utils.py). Use `OptionalCacheMixin` when `prepare_context(..., cache=False)` can skip building the cache, as in [TabICL](../src/tabkit/models/_tabicl_shared/modeling.py). Use `CachedSupportMixin` when the fitted state returned by `prepare_support` can build its cache in a second step, as in [OrionMSP](../src/tabkit/models/orionmsp/modeling_orionmsp.py).

| Model behavior | Shared implementation | Family supplies |
|---|---|---|
| Numerical classification logits or regression means | `NumericalICLConfig`, `NumericalICLModel` or `CachedNumericalICLModel` | `forward` for joint execution or `encode_support` and `decode_query` for cached execution. [Example](../examples/templates/add_model.py) |
| Numerical data with fixed support rows | [NumericalEnsembleSupport and CachedNumericalSupport](../src/tabkit/models/_numerical_support.py) | Output kind, optional `can_cache_support` and KV layout. See [TabDPT](../src/tabkit/models/_tabdpt_shared/context.py) and [TabPFN](../src/tabkit/models/_tabpfn_shared/processing.py). |
| One member recipe for joint forward, prefill and cached queries | [MemberwiseKVContext](../src/tabkit/models/_member_icl.py) | Fitted recipe, `_member_inputs` and any custom pooling. See [Kumo](../src/tabkit/models/kumo/processing_kumo.py) and [TabFM](../src/tabkit/models/tabfm/processing_tabfm.py). |
| Independent column, row or ICL batches | [EncoderStages and StageRunner](../src/tabkit/stage_batching.py) | Resolve `EncoderStages.for_table` at fit or reload. Supply the stage forward, independent axes and cache writes. |
| Column encoder, row encoder, ICL and quantile head | [QuantileICLContext](../src/tabkit/models/_quantile_icl.py) | Stage settings and cache packing. See [TabICLv2](../src/tabkit/models/_tabicl_shared/processing.py) and [Lattice](../src/tabkit/models/lattice/processing_lattice.py). |
| Numerical views with cyclic label shifts | [ShiftedMemberContext](../src/tabkit/models/_member_icl.py) | Label schedule, group forward and cache. See [TabSwift](../src/tabkit/models/tabswift/processing_tabswift.py) and [OrionMSP](../src/tabkit/models/orionmsp/processing_orionmsp.py). |
| Specialized networks or retrieval | [MemberBatchContext](../src/tabkit/context.py) | Group state and query decoding. For query-dependent retrieval, cache only the reusable support rows or index. |

### How cached execution works

Kumo and TabFM use `_member_inputs` to prepare features, labels and column masks for a group. For one-shot prediction, `MemberwiseKVContext` calls the network on support and query rows together. For repeated queries, it calls `encode_support` once per group and passes the returned state to `decode_query` for each query batch. The network determines the contents of the state. The context manages its lifetime, placement and reuse.

For [encoded tensors](pytorch.md#reuse-encoded-support), the caller holds the state and can interleave queries from different tables on the same frozen task head. Keep per-table state out of shared network attributes.

- `fit_groups` exposes a cache once all groups succeed. Check placement with `resident_groups`.
- Consume a staged group inside `replay_groups`. With member-first traversal, `iter_group_queries` reuses it across chunks of the same request.
- For selectable traversal, add `CacheTraversalMixin` to the config. The [profile resolver](../src/tabkit/inference/profiles.py) chooses the default from cache placement. Only put exceptions in `profiles.json`.
- A fitted adapter with its own row loop sets `supports_query_windows` to whether it can replay fixed groups across batches. Return `False` for query-dependent layouts. `PreparedContext` uses this flag for planning, retries and diagnostics.
- For whole-window preprocessing, implement `query_window_options(frame)` with `bytes_per_row` and the `device` holding the buffers. Call `ManagedCache.map_query_windows(frame, predict)`. Inside the forward, use `forward_query_batches` for member-major tensors or `request_batch_rows(limit)` to cap an existing loop.
- For smaller encoder batches, mark destinations with `cache_outputs` and write slices with `store_batch`. Read and write batch sizes can differ.

## Reuse boundaries

- To change only final calibration, [`with_output_transform`](processing.md#customize-pooling-and-final-outputs) shares a network and fitted context. Each request still runs the forward pass.
- Refit after changing features, targets, members or compute settings. These can change fitted statistics, row order or cached projections.
- Use [`forward_tables`](pytorch.md#run-a-single-member) on encoded tensors to isolate the network from table preprocessing and ensembling.
