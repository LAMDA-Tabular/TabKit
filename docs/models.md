# Model catalog

TabKit supports **41 variants across 34 model families**. Choose a model for your task, install its extra and pass the name to `tk.AutoModel.from_name`. Check [weight requirements](#checkpoint-notes) before your first fit.

For Kumo-Small, run `python -m pip install 'tfmkit[kumo]'`. If you [installed from source](installation.md#install-from-source), run `python -m pip install -e '.[kumo]'` from the repository root.

[Model guides](#model-guides) · [Find a model](#find-a-model) · [Cell-level ICL](#cell-level-icl) · [Row-level ICL (single-stage)](#row-level-icl-single-stage) · [Row-level ICL (two-stage)](#row-level-icl-two-stage)

## Model guides

These variants support classification, regression, row embeddings and fine-tuning. Each guide links to the network and its pretrained weights. The table shows which models can return a [regression distribution](predictions.md#regression-distributions), [offload work during fit](runtime.md#fit-workspaces) or use [FP8 attention and quantized KV caches](runtime.md#attention-compute-and-kv-storage). The two precision settings are independent.

| Guide | Variants | Regression distribution | Fit offload | FP8 attention | KV quantization |
|---|---|---|---|---|---|
| [Causilo](models/causilo.md) | 1.5 | Yes | No | Yes | Yes |
| [EXAONE-Tabular](model-cards/exaone-tabular-1.5.md) | 1.5 | No | Yes | No | No |
| [FirePFN](model-cards/firepfn.md) | FirePFN | Yes | Yes | No | No |
| [Inpriora](models/inpriora.md) | Inpriora | Yes | No | Yes | Yes |
| [Kumo](models/kumo.md) | Small, Medium, Large | Yes | Yes | Yes | Yes |
| [Lattice 1.0](models/lattice.md) | Standard, tiny | Yes | Yes | Yes | Yes |
| [Lattice 1.1](model-cards/lattice-1.1.md) | Small, Tiny | No | No | No | Yes |
| [LightPFN](models/lightpfn.md) | LightPFN, LightPFN-2 | Yes | No | Yes | Yes |
| [RefineICL-2](model-cards/refineicl-2.md) | RefineICLV2 | Yes | Yes | Yes | Yes |
| [Seldon](models/seldon.md) | Standard, Mini | Yes | Yes | Yes | Yes |
| [TabICL](models/tabicl.md) | TabICLv2 | Yes | Yes | Yes | Yes |
| [TabPFN](models/tabpfn.md) | 3.5, 3.5 Fast | Yes | No | Yes | Yes |

## Find a model

Use `requires` to find models that support an experiment. All requirements must hold for the same task. The catalog loads no weights.

```python
import tabkit as tk

names = tk.list_models("regression", requires=["distribution", "row_embeddings"])
print(names)
info = tk.model_info("Kumo-Small")
print(info["capabilities_by_task"]["classification"])
```

By default the catalog reports what each model can support. Pass `options={}` to check its default recipe or supply the same settings you would pass to `AutoModel.from_name`. For example, select classifiers that support both differentiable queries and attention readout with shared PyTorch preprocessing.

```python
options = {"device": "cpu", "preprocessing": {"backend": "torch"}}
required = ("tensor_query", "attention_readout")
names = tk.list_models("classification", requires=required, options=options)
model = tk.AutoModel.from_name("Lattice", task="classification", **options)
model.check_capabilities(*required, strict=True)
```

Use `model.check_capabilities(*required)` or `model.recipe.check_capabilities(*required)` for a report with `available`, `unavailable` and `compatible`. The report explains known configuration limits before fitting. The checkpoint, table shape, masks and support selection can impose further constraints.

The command line filters by declared capabilities.

```bash
python -m tabkit list-models --task classification --requires tensor_query attention_readout
```

| Goal | Pass to `requires` | Interface |
|---|---|---|
| Predict a distribution | `distribution` | [`predict_distribution`](predictions.md#regression-distributions) |
| Inspect individual scores | `member_scores`, `logits` (classification) | [`predict_members`](predictions.md#inspect-ensemble-members) and [`predict_raw_logits`](predictions.md#classification-logits) |
| Choose rows per member | `member_contexts` | [`fit(..., member_contexts=...)`](inference.md#choose-rows-for-each-member) |
| Record labeled support states | `support_embeddings` | [`fit(..., support_layer=-1)`](predictions.md#training-embeddings) |
| Inspect representations | `row_embeddings`, `row_hidden_states`, `feature_embeddings` | [Query embeddings](predictions.md#query-embeddings) and [PyTorch outputs](pytorch.md) |
| Inspect attention to support rows | `attention_readout`, `decoder_readout` or `last_icl_readout` | [`get_attention_readout`](extensions/interpretability.md) |
| Differentiate a single member | `input_gradients` | [`forward_tables`](pytorch.md#run-a-single-member) |
| Update parameters | `trainable` | [`finetune` or `batch_loss`](finetuning.md) |
| Reuse encoded support across query batches | `encoded_support` | [`encode_support` and `decode_query`](pytorch.md#reuse-encoded-support) |
| Differentiate fitted predictions | `tensor_query` | [`predict_tensor`](pytorch.md#input-gradients) |
| Select attention or cache formats | `sdpa`, `fp8_attention`, `kv_quantization`, `cpu_members` | [Compute and storage](runtime.md#attention-compute-and-kv-storage) |
| Reduce GPU memory during fit | `fit_offload` | [Fit workspaces](runtime.md#fit-workspaces) |

For task-specific settings, inspect `info["native"]`. Check actual execution with [`model.inference_info()` and `model.cache_info()`](runtime.md#inspect-a-request) after fitting.

## Read the tables

The groups follow how models represent features during in-context learning (ICL), as discussed in [TabICLv2](https://arxiv.org/html/2602.11139v1#S2) and [FTFM](https://arxiv.org/html/2610.25558v1#S2). Each lists the [newest releases first](#release-dates). Sizes share a row. **Both** means classification and regression.

**PyTorch forward** and **Estimator** link to TabKit code. **Official repository** links to the original implementation.

## Cell-level ICL

Cell-level models retain a **two-dimensional grid of embeddings** indexed by sample and feature (or feature group) throughout the backbone. [TabPFN v2](https://storage.googleapis.com/prior-labs-tabpfn-public/reports/TabPFN_3_model_report.pdf) uses **axial attention**, alternating attention across features within each row and across samples within each column. [EXAONE-Tabular](https://arxiv.org/abs/2608.25774) adds learned summary tokens for both axes.

[FTFM](https://arxiv.org/html/2610.25558v1#S3.SS2) preserves the grid through factorized updates using row and column summaries. [SAP-RPT-OSS](https://arxiv.org/abs/2506.10707) also encodes text values and column names.

| Model | PyTorch forward | Estimator | Tasks | Install extra | Official repository |
|---|---|---|---|---|---|
| LimiX-2-1016 | [Source](../src/tabkit/models/limix_v2/modeling_limix_v2.py) | [LimiXV2Model](../src/tabkit/models/limix_v2/estimator.py) | Both | limix-v2 | [LimiX](https://github.com/limix-ldm-ai/LimiX) |
| FTFM | [Source](../src/tabkit/models/ftfm/modeling_ftfm.py) | [FTFMModel](../src/tabkit/models/ftfm/estimator.py) | Classification | ftfm | [ftfm-official](https://github.com/machinelearningnuremberg/ftfm-official) |
| EXAONE-Tabular | [Source](../src/tabkit/models/exaone_tabular/modeling_exaone_tabular.py) | [EXAONETabularModel](../src/tabkit/models/exaone_tabular/estimator.py) | Both | exaone-tabular | [EXAONE-Tabular](https://github.com/LGAI-Research/EXAONE-Tabular) |
| Nori, Nori-30M | [Source](../src/tabkit/models/nori/modeling_nori.py) | [NoriModel](../src/tabkit/models/nori/estimator.py), [Nori30MModel](../src/tabkit/models/nori/estimator.py) | Regression | nori | [synthefy-nori](https://github.com/Synthefy/synthefy-nori) |
| TabPFN-2.6 | [Source](../src/tabkit/models/tabpfn_v2_6/modeling_tabpfn_v2_6.py) | [TabPFNV26Model](../src/tabkit/models/tabpfn_v2_6/estimator.py) | Both | tabpfn-v2 | [TabPFN](https://github.com/PriorLabs/TabPFN) |
| RealTabPFN-2.5 | [Source](../src/tabkit/models/tabpfn_v2_5/modeling_tabpfn_v2_5.py) | [TabPFNV25Model](../src/tabkit/models/tabpfn_v2_5/estimator.py) | Both | tabpfn-v2 | [TabPFN](https://github.com/PriorLabs/TabPFN) |
| SAP-RPT-OSS | [Source](../src/tabkit/models/sap_rpt_oss/modeling_sap_rpt_oss.py) | [SAPRPTOSSModel](../src/tabkit/models/sap_rpt_oss/estimator.py) | Both | sap-rpt-oss | [sap-rpt-1-oss](https://github.com/SAP-samples/sap-rpt-1-oss) |
| TabPFNv2 | [Source](../src/tabkit/models/tabpfn_v2/modeling_tabpfn_v2.py) | [TabPFNV2Model](../src/tabkit/models/tabpfn_v2/estimator.py) | Both | tabpfn-v2 | [TabPFN](https://github.com/PriorLabs/TabPFN) |

## Row-level ICL (single-stage)

Single-stage models project each row's feature vector directly into a **row token**. The Transformer applies attention across samples from the first layer. [TabDPT](https://github.com/layer6ai-labs/TabDPT-inference) can retrieve a separate support set for each query.

| Model | PyTorch forward | Estimator | Tasks | Install extra | Official repository |
|---|---|---|---|---|---|
| TabDPT-1.3 | [Source](../src/tabkit/models/tabdpt_v1_3/modeling_tabdpt_v1_3.py) | [TabDPTV13Model](../src/tabkit/models/tabdpt_v1_3/estimator.py) | Both | tabdpt | [TabDPT-inference](https://github.com/layer6ai-labs/TabDPT-inference) |
| TabDPT-Turbo | [Source](../src/tabkit/models/tabdpt_turbo/modeling_tabdpt_turbo.py) | [TabDPTTurboModel](../src/tabkit/models/tabdpt_turbo/estimator.py) | Both | tabdpt | [TabDPT-inference](https://github.com/layer6ai-labs/TabDPT-inference) |
| TabSwift | [Source](../src/tabkit/models/tabswift/modeling_tabswift.py) | [TabSwiftModel](../src/tabkit/models/tabswift/estimator.py) | Both | tabswift | [TabSwift](https://github.com/LAMDA-Tabular/TabSwift) |
| TabDPT | [Source](../src/tabkit/models/tabdpt/modeling_tabdpt.py) | [TabDPTModel](../src/tabkit/models/tabdpt/estimator.py) | Both | tabdpt | [TabDPT-inference](https://github.com/layer6ai-labs/TabDPT-inference) |

## Row-level ICL (two-stage)

Two-stage models first aggregate cell representations into a **contextualized embedding for each row**. An ICL module combines these embeddings using attention, state space layers or both. TabPFN adopted this two-stage architecture in [TabPFN-3](https://storage.googleapis.com/prior-labs-tabpfn-public/reports/TabPFN_3_model_report.pdf).

The first stage varies across models. [TabICL](https://proceedings.mlr.press/v267/qu25d.html) encodes each column and then aggregates features within each row. [TabFM](https://research.google/blog/introducing-tabfm-a-zero-shot-foundation-model-for-tabular-data/), [Kumo](https://arxiv.org/html/2611.23001v1#S2) and [Lattice](https://github.com/hachure-ai/Lattice/blob/main/src/lattice/_model_interleave/model.py) interleave column and row attention before pooling.

| Model | PyTorch forward | Estimator | Tasks | Install extra | Official repository |
|---|---|---|---|---|---|
| RefineICLV2 | [Source](../src/tabkit/models/refineicl_v2/modeling_refineicl_v2.py) | [RefineICLV2Model](../src/tabkit/models/refineicl_v2/estimator.py) | Both | refineicl | [RefineICL-2](https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2) |
| Lattice-1.1-Small, Lattice-1.1-Tiny | [Source](../src/tabkit/models/lattice_v1_1/modeling_lattice_v1_1.py) | [LatticeV11Model](../src/tabkit/models/lattice_v1_1/estimator.py), [LatticeV11TinyModel](../src/tabkit/models/lattice_v1_1/estimator.py) | Both | lattice | [Lattice](https://github.com/hachure-ai/Lattice) |
| EXAONE-Tabular-1.5 | [Source](../src/tabkit/models/exaone_tabular_v1_5/modeling_exaone_tabular_v1_5.py) | [EXAONETabularV15Model](../src/tabkit/models/exaone_tabular_v1_5/estimator.py) | Both | exaone-tabular | [EXAONE-Tabular v1.5](https://github.com/LGAI-Research/EXAONE-Tabular/tree/v1.5) |
| LightPFN-2 | [Source](../src/tabkit/models/lightpfn_v2/modeling_lightpfn_v2.py) | [LightPFNV2Model](../src/tabkit/models/lightpfn_v2/estimator.py) | Both | lightpfn | [LightPFN](https://github.com/GioOtto/LightPFN) |
| FirePFN | [Source](../src/tabkit/models/firepfn/modeling_firepfn.py) | [FirePFNModel](../src/tabkit/models/firepfn/estimator.py) | Both | firepfn | [FirePFN](https://github.com/LUH-AI/FirePFN) |
| TabSil-1.5 | [Source](../src/tabkit/models/tabsil_v1_5/modeling_tabsil_v1_5.py) | [TabSilV15Model](../src/tabkit/models/tabsil_v1_5/estimator.py) | Both | tabsil | [tabsil](https://github.com/Aiden-Jeon/tabsil) |
| Causilo-1.5 | [Source](../src/tabkit/models/causilo_v1_5/modeling_causilo_v1_5.py) | [CausiloV15Model](../src/tabkit/models/causilo_v1_5/estimator.py) | Both | causilo | [causilo](https://github.com/nums-ai/causilo) |
| Lattice, Lattice-tiny | [Source](../src/tabkit/models/lattice/modeling_lattice.py) | [LatticeModel](../src/tabkit/models/lattice/estimator.py), [LatticeTinyModel](../src/tabkit/models/lattice/estimator.py) | Both | lattice | [Lattice](https://github.com/hachure-ai/Lattice) |
| Inpriora | [Source](../src/tabkit/models/inpriora/modeling_inpriora.py) | [InprioraModel](../src/tabkit/models/inpriora/estimator.py) | Both | inpriora | [inpriora](https://github.com/ai-for-data/inpriora) |
| Seldon, Seldon-Mini | [Source](../src/tabkit/models/seldon/modeling_seldon.py) | [SeldonModel](../src/tabkit/models/seldon/estimator.py), [SeldonMiniModel](../src/tabkit/models/seldon/estimator.py) | Both | seldon | [neuralk_oss](https://github.com/Neuralk-AI/neuralk_oss) |
| TabAbax | [Source](../src/tabkit/models/tababax/modeling_tababax.py) | [TabAbaxModel](../src/tabkit/models/tababax/estimator.py) | Both | tababax | [TabAbax](https://github.com/tababax-research/TabAbax) |
| LightPFN | [Source](../src/tabkit/models/lightpfn/modeling_lightpfn.py) | [LightPFNModel](../src/tabkit/models/lightpfn/estimator.py) | Both | lightpfn | [LightPFN](https://github.com/GioOtto/LightPFN) |
| Kumo-Tabular-Small, Kumo-Tabular-Medium, Kumo-Tabular | [Source](../src/tabkit/models/kumo/modeling_kumo.py) | [KumoSmallModel](../src/tabkit/models/kumo/estimator.py), [KumoMediumModel](../src/tabkit/models/kumo/estimator.py), [KumoTabularModel](../src/tabkit/models/kumo/estimator.py) | Both | kumo | [structured-data-models](https://github.com/NVIDIA/structured-data-models) |
| TabPFN-3.5, TabPFN-3.5-Fast | [Source](../src/tabkit/models/tabpfn_v3_5/modeling_tabpfn_v3_5.py) | [TabPFNV35Model](../src/tabkit/models/tabpfn_v3_5/estimator.py), [TabPFNV35FastModel](../src/tabkit/models/tabpfn_v3_5/estimator.py) | Both | tabpfn-v3-5 | [TabPFN](https://github.com/PriorLabs/TabPFN) |
| Causilo | [Source](../src/tabkit/models/causilo/modeling_causilo.py) | [CausiloModel](../src/tabkit/models/causilo/estimator.py) | Both | causilo | [causilo](https://github.com/nums-ai/causilo) |
| Xiaomi-TabLDM | [Source](../src/tabkit/models/tabldm/modeling_tabldm.py) | [TabLDMModel](../src/tabkit/models/tabldm/estimator.py) | Both | tabldm | [xiaomi-tabldm](https://github.com/xiaomi-research/xiaomi-tabldm) |
| TabFM | [Source](../src/tabkit/models/tabfm/modeling_tabfm.py) | [TabFMModel](../src/tabkit/models/tabfm/estimator.py) | Up to 10 classes, point regression | tabfm | [tabfm](https://github.com/google-research/tabfm) |
| TabH2O | [Source](../src/tabkit/models/tabh2o/modeling_tabh2o.py) | [TabH2OModel](../src/tabkit/models/tabh2o/estimator.py) | Both | tabh2o | [h2ofm](https://github.com/h2oai/h2ofm) |
| TabPFN-3 | [Source](../src/tabkit/models/tabpfn_v3/modeling_tabpfn_v3.py) | [TabPFNV3Model](../src/tabkit/models/tabpfn_v3/estimator.py) | Both | tabpfn-v3 | [TabPFN](https://github.com/PriorLabs/TabPFN) |
| TabICLv2 | [Source](../src/tabkit/models/tabicl_v2/modeling_tabicl_v2.py) | [TabICLV2Model](../src/tabkit/models/tabicl_v2/estimator.py) | Both | tabicl | [tabicl](https://github.com/soda-inria/tabicl) |
| OrionMSP | [Source](../src/tabkit/models/orionmsp/modeling_orionmsp.py) | [OrionMSPModel](../src/tabkit/models/orionmsp/estimator.py) | Classification | orionmsp | [Orion-MSP](https://github.com/Lexsi-Labs/Orion-MSP) |
| TabICL | [Source](../src/tabkit/models/tabicl/modeling_tabicl.py) | [TabICLModel](../src/tabkit/models/tabicl/estimator.py) | Classification | tabicl | [tabicl](https://github.com/soda-inria/tabicl) |

## Release dates

The [model list](../README.md#supported-models) uses the month each generation first appeared in a paper or software release. Dates follow the [TabArena model metadata](https://github.com/autogluon/tabarena/tree/ca1c1f815085e7f4fcc48200bc9279aadd105c50/packages/tabarena/src/tabarena/models) and its [`date_introduced` field](https://github.com/autogluon/tabarena/blob/ca1c1f815085e7f4fcc48200bc9279aadd105c50/packages/tabarena/src/tabarena/models/_method_metadata.py#L352-L356). [TabPFNv2](https://github.com/autogluon/tabarena/blob/ca1c1f815085e7f4fcc48200bc9279aadd105c50/packages/tabarena/src/tabarena/contexts/tabarena/_tabarena_method_metadata_2025_06_12.py#L150) appears in TabArena's original catalog. [Xiaomi-TabLDM](https://github.com/xiaomi-research/xiaomi-tabldm/blob/90028eb0f2abb24c21a132abe73e42b957785362/README.md#L30) uses the authors' release announcement.

A later checkpoint or size can share a row with the original release. For example, [Nori](https://github.com/autogluon/tabarena/blob/ca1c1f815085e7f4fcc48200bc9279aadd105c50/packages/tabarena/src/tabarena/models/nori/info.py#L18-L70) debuted in June 2026 and Nori-30M followed in July.

## Checkpoint notes

See [weights and inputs](inference.md#weights-and-inputs) for local files and Hub downloads. Some [extras](../pyproject.toml) have tighter version requirements than the base package.

### Causilo, FirePFN, Kumo, Lattice, RefineICL-2 and Seldon

- **Causilo** uses the `classifier/` or `regressor/` directory of a release snapshot.
- **[FirePFN](model-cards/firepfn.md)** loads a task-specific checkpoint from `LUHAI/FirePFN`. Each checkpoint includes its frozen Kumo encoder.
- **Kumo** uses the base package with local files. Install `tfmkit[kumo]` for automatic downloads. The short names `Kumo-Small`, `Kumo-Medium` and `Kumo-Large` select `Kumo-Tabular-Small`, `Kumo-Tabular-Medium` and `Kumo-Tabular`, respectively. `Kumo-Tabular-Large` also selects the large model.
- **Lattice-1.1-Small** and **Lattice-1.1-Tiny** download [pinned 1.1 weights](model-cards/lattice-1.1.md). `Lattice-1.1` is an alias for Small. Small defaults to eight members and Tiny to four.
- **Lattice** and **Lattice-tiny** share Fourier cell encoding, interleaved column and row attention, and the AttnRes ICL stack.
- **[RefineICL-2](model-cards/refineicl-2.md)** selects the eight-member native model (`thinking=False` upstream). Use `RefineICLV2`, `RefineICL-2` or the full Hub ID. TabKit downloads a separate checkpoint for each task.
- **Seldon** and **Seldon-Mini** share category codes, count features and error-correcting output codes (ECOC) with Kumo. The Seldon recipe sets the permutation order and pooling. Customize via `recipe={...}` or `SeldonRecipe.numerical_view`.

### TabPFN

- **v2, 2.5 and 2.6** use `tfmkit[tabpfn-v2]`. Set `TABPFN_MODEL_CACHE_DIR` or pass `weights` to `from_name` with a file or directory. `from_native_checkpoint` accepts one file.
- **3** loads separate classification and regression checkpoints. Install `tfmkit[tabpfn-v3]`.
- **3.5 and 3.5-Fast** each use a multitask checkpoint with its own inference recipe. Install `tfmkit[tabpfn-v3-5]` for either model. Add `tfmkit[tabpfn]` for the optional authenticated downloader.

### TabFM, TabICL and TabSil

- **TabFM** reads `classification/model.safetensors` and `regression/model.safetensors`. Pass `weights` locally. For downloads install `tfmkit[tabfm]` and pass `accept_license=True` after accepting the [publisher's terms](https://huggingface.co/google/tabfm-1.0.0-pytorch/blob/main/LICENSE). The default is Google's 32-member recipe. Use `forward_numerics="sdm", num_estimators=1` for a single-member forward with SDM numerics.
- **TabICL** and **TabICLv2** share column encoding, row aggregation and ICL code. The v1.1 weights support classification only. The two 2026-02-12 v2 checkpoints support classification and quantile regression.
- **TabSil-1.5** uses one multitask checkpoint. Point `weights` at the directory containing `config.json` and `model.safetensors`. Its [eight members](../src/tabkit/models/tabsil_v1_5/inference.py) rotate four numerical views with counts for high-cardinality categories.

### Additional models

- **[EXAONE-Tabular-1.5](model-cards/exaone-tabular-1.5.md)** uses separate 216M and 217M checkpoints for classification and regression. The default ensemble has two groups of 16 members. See the [weight terms](https://huggingface.co/LG-AI-Research/EXAONE-Tabular) before use.
- **EXAONE-Tabular** has a ten-class checkpoint with ECOC above ten classes. Regression integrates each member's 999 quantiles before pooling. [Weights](https://huggingface.co/LG-AI-Research/EXAONE-Tabular) · [License](../src/tabkit/models/exaone_tabular/LICENSE)
- **LimiX-2-1016** (Built with StableAI LimiX) uses a single checkpoint with a ten-class head, ECOC for larger tasks and 5,000 regression buckets. [License](../src/tabkit/models/limix_v2/LICENSE)
- **OrionMSP** loads v1.5.
- **SAP-RPT-OSS** requires authorized [SAP weights](https://huggingface.co/SAP/sap-rpt-1-oss) and the [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- **TabDPT** variants load from local files or the Hub.
- **TabH2O** uses shared [v1.1 weights](https://huggingface.co/h2oai/tabh2o-v1.1). Pass a directory containing the authorized `config.json` and `model.safetensors` as `weights`.
- **Xiaomi-TabLDM** uses separate [checkpoints](https://huggingface.co/occams/Xiaomi-TabLDM/tree/0e10427273bc862fb60fe7df84c89e5298e16cc7/checkpoints) for classification and regression, with 8 and 32 members in the upstream recipe. [License](../src/tabkit/models/tabldm/LICENSE-Xiaomi.txt)

## Check a local installation

After installing a model's extra, run the [smoke test](../scripts/check_model.py) from the [repository root](installation.md#install-from-source). Use `regression` for the other task and supply paths in `--options` for local weights.

```bash
python scripts/check_model.py TabICLv2 classification --options '{"num_estimators":1,"device":"cpu"}'
```

## Further reading

- [Tabular-Survey](https://github.com/LAMDA-Tabular/Tabular-Survey) groups papers on tabular representation learning by how models generalize across tasks and datasets.
- [Awesome-FMSD](https://github.com/LAMDA-Tabular/Awesome-FMSD) collects papers, code and checkpoints for tabular and time series foundation models. It also covers agentic workflows.
