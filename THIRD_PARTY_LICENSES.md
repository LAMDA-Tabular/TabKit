# Third-party licenses and notices

TabKit's original code is licensed under the [Apache License 2.0](LICENSE). The components listed below retain their upstream terms. The linked files include copyright notices, license texts and, where available, descriptions of the changes made here. Paths inside upstream notices may refer to the original repositories.

## Prediction extensions

Copyright 2025 Prior Labs GmbH

The extensions listed below are adapted from
[PriorLabs/tabpfn-extensions](https://github.com/PriorLabs/tabpfn-extensions/tree/a42dd3e2b26c82c39f9bfed88bc3d5cb2c0e171a/src/tabpfn_extensions)
at commit `a42dd3e2b26c82c39f9bfed88bc3d5cb2c0e171a` under the
[Apache License, Version 2.0](LICENSE).
The following mapping applies to the modules included in this checkout.

| Local module under `src/tabkit/` | Upstream source under `src/tabpfn_extensions/` | Adaptation |
|---|---|---|
| `explain/{selection,partial_dependence,shapley,decoder}.py` | `interpretability/` | Use fitted table estimators, optional plotting and attribution packages, and the local decoder interface. |
| `many_class/` | `many_class/` | Use bounded, collision-free class codes and align cloned estimators' probability columns. |
| `monotone.py`, `_monotone.py` | `monotone/monotone.py` | Adapt the I-spline fit and conditional ridge references to TabKit schemas, fold-local encoding and generic batched estimators. |
| `unsupervised/` | `unsupervised/` | Fit conditional predictors for mixed columns and sample or score rows using local random generators. |
| `tabebm/` | `tabebm/` | Adapt class-specific surrogate negatives, energy evaluation and Langevin updates to differentiable table queries. |

These adaptations replace the upstream model loader and telemetry. They do
not include the sklearn-compat shim listed in the
[upstream notices](https://github.com/PriorLabs/tabpfn-extensions/blob/a42dd3e2b26c82c39f9bfed88bc3d5cb2c0e171a/THIRD-PARTY-NOTICES.md).
Model implementations and checkpoints retain their separate terms. See the
individual model directories for notices.

## Kumo training

Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

TabKit adapts the [Kumo Tabular training recipe and loader](https://github.com/NVIDIA/structured-data-models/tree/5560e8ab8274ec941e16c68030109e5e531457f4/train/kumo/tabular)
from NVIDIA structured-data-models at commit `5560e8ab8274ec941e16c68030109e5e531457f4`
under the [Apache License, Version 2.0](src/tabkit/models/kumo/LICENSE-Kumo.txt).
[`_kumo_recipe.py`](src/tabkit/prior/_kumo_recipe.py) packages the SCM configuration.
[`_kumo_loader.py`](src/tabkit/prior/_kumo_loader.py) uses local random generators and emits individual TabKit episodes with their original feature widths and categorical masks.

[`optimization.py`](src/tabkit/optimization.py) and [`trainer_optimizer.py`](src/tabkit/trainer_optimizer.py) adapt the [batched Muon update, parameter split and cosine schedule](https://github.com/NVIDIA/structured-data-models/blob/5560e8ab8274ec941e16c68030109e5e531457f4/train/kumo/tabular/optim.py)
from the same revision for TabKit task heads. The grouping also covers the label and output modules of other architectures and supports partially frozen models.

## TabICLv2 training data

The optional [TabICLv2 adapter](src/tabkit/prior/tabicl_v2.py) calls the graph generator in
[TabICL 2.2.1](https://github.com/soda-inria/tabicl/tree/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/prior)
at runtime. The generator is distributed separately under the
[BSD 3-Clause License](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/LICENSE)
by the Soda team at Inria.

## Model implementations

| Model | Upstream source | License and attribution files |
|---|---|---|
| Causilo, Causilo-1.5 | [nums-ai/causilo](https://github.com/nums-ai/causilo) | [Shared Apache-2.0](src/tabkit/models/_causilo_shared/LICENSE), [shared notice](src/tabkit/models/_causilo_shared/NOTICE), [1.0 license](src/tabkit/models/causilo/LICENSE) and [notice](src/tabkit/models/causilo/NOTICE), [1.5 license](src/tabkit/models/causilo_v1_5/LICENSE) and [notice](src/tabkit/models/causilo_v1_5/NOTICE) |
| EXAONE-Tabular | [LG AI Research](https://github.com/LGAI-Research/EXAONE-Tabular) | [BSD-3-Clause-LG AI Research License](src/tabkit/models/exaone_tabular/LICENSE), [notice](src/tabkit/models/exaone_tabular/NOTICE), [third-party notices](src/tabkit/models/exaone_tabular/THIRD_PARTY_NOTICES.md) |
| EXAONE-Tabular-1.5 | [LG AI Research](https://github.com/LGAI-Research/EXAONE-Tabular/tree/v1.5) | [BSD-3-Clause-LG AI Research License](src/tabkit/models/exaone_tabular_v1_5/LICENSE), [notice](src/tabkit/models/exaone_tabular_v1_5/NOTICE), [third-party notices](src/tabkit/models/exaone_tabular_v1_5/THIRD_PARTY_NOTICES.md) |
| FTFM | [ftfm-official](https://github.com/machinelearningnuremberg/ftfm-official) | [Apache-2.0](src/tabkit/models/ftfm/LICENSE-FTFM) |
| FirePFN | [FirePFN authors](src/tabkit/models/firepfn/LICENSE-FirePFN-authors.txt) · [upstream](https://github.com/LUH-AI/FirePFN) | [BSD-3-Clause](src/tabkit/models/firepfn/LICENSE-FirePFN.txt) for FirePFN code and weights, [OpenMDW-1.1](src/tabkit/models/firepfn/LICENSE-OpenMDW-1.1.txt) for the frozen Kumo encoder weights, [MIT](src/tabkit/models/firepfn/LICENSE-Hydra.txt) for Hydra, [Apache-2.0](LICENSE) for Kumo, Mamba and TabPFN v1 components. See the [upstream notices](src/tabkit/models/firepfn/NOTICE). |
| Inpriora | [ai-for-data/inpriora](https://github.com/ai-for-data/inpriora) | [Apache-2.0](src/tabkit/models/inpriora/LICENSE), [notice](src/tabkit/models/inpriora/NOTICE), [third-party notices](src/tabkit/models/inpriora/THIRD_PARTY_NOTICES.md) |
| Kumo-Tabular, all sizes | [NVIDIA structured-data-models](https://github.com/NVIDIA/structured-data-models) | [Apache-2.0](src/tabkit/models/kumo/LICENSE-Kumo.txt) |
| Lattice-1.1-Small, Lattice-1.1-Tiny | [hachure-ai/Lattice](https://github.com/hachure-ai/Lattice/tree/f0717cd7f2176b77b328da5759d20b114b2a1fc7) | [Apache-2.0](src/tabkit/models/lattice/LICENSE), [notice](src/tabkit/models/lattice_v1_1/NOTICE), [TabICL](src/tabkit/models/lattice/layers/LICENSE), [NVIDIA](src/tabkit/models/kumo/LICENSE-Kumo.txt) |
| Lattice, Lattice-tiny | [hachure-ai/Lattice](https://github.com/hachure-ai/Lattice) | [Apache-2.0](src/tabkit/models/lattice/LICENSE), [notice](src/tabkit/models/lattice/NOTICE), [TabICL layers](src/tabkit/models/lattice/layers/LICENSE), [NVIDIA preprocessing](src/tabkit/models/lattice/official_recipe/lattice_preprocessing/LICENSE) and [notice](src/tabkit/models/lattice/official_recipe/lattice_preprocessing/NOTICE) |
| LightPFN, LightPFN-2 | [GioOtto/LightPFN](https://github.com/GioOtto/LightPFN) | [LightPFN Apache-2.0](src/tabkit/models/lightpfn/LICENSE) and [notice](src/tabkit/models/lightpfn/NOTICE), [LightPFN-2 Apache-2.0](src/tabkit/models/lightpfn_v2/LICENSE) and [notice](src/tabkit/models/lightpfn_v2/NOTICE) |
| LimiX-2-1016 | [limix-ldm-ai/LimiX](https://github.com/limix-ldm-ai/LimiX) | [Stable AI Technology Co., Ltd. License v1.0](src/tabkit/models/limix_v2/LICENSE), [notice](src/tabkit/models/limix_v2/NOTICE), [Apache-2.0 for additional components](src/tabkit/models/limix_v2/LICENSE-Apache-2.0) |
| Nori, Nori-30M | [Synthefy Nori](https://pypi.org/project/synthefy-nori/0.23.1/) | [Apache-2.0](src/tabkit/models/nori/LICENSE), [notice](src/tabkit/models/nori/NOTICE), [upstream Apache-2.0](src/tabkit/models/nori/licenses/Apache-2.0.txt), [TabICL BSD-3-Clause](src/tabkit/models/nori/licenses/TabICL-BSD-3-Clause.txt) |
| Orion-MSP | [Lexsi-Labs/TabTune](https://github.com/Lexsi-Labs/TabTune) | [MIT](src/tabkit/models/orionmsp/LICENSE), [notice](src/tabkit/models/orionmsp/NOTICE) |
| RefineICL-2 | [RefineICL-2 contributors](https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2) | [MIT + NO CLAUDE (MITNC-1.0)](src/tabkit/models/refineicl_v2/LICENSE-RefineICL-2.txt) for upstream code and weights, [Apache-2.0](src/tabkit/models/kumo/LICENSE-Kumo.txt) for shared Kumo components |
| SAP-RPT-OSS | [SAP-samples/sap-rpt-1-oss](https://github.com/SAP-samples/sap-rpt-1-oss) | [Apache-2.0](src/tabkit/models/sap_rpt_oss/LICENSE) |
| Seldon, Seldon-Mini | [Neuralk AI](https://pypi.org/project/neuralk-oss/0.3.0/) | [Apache-2.0](src/tabkit/models/seldon/LICENSE-Neuralk.txt) |
| TabAbax | [tababax-research/TabAbax](https://github.com/tababax-research/TabAbax) | [Apache-2.0](src/tabkit/models/tababax/LICENSES/Apache-2.0.txt), [TabICL BSD-3-Clause](src/tabkit/models/tababax/LICENSES/BSD-3-Clause.txt), [scikit-learn BSD-3-Clause](src/tabkit/models/tababax/LICENSES/scikit-learn-BSD-3-Clause.txt), [MIT](src/tabkit/models/tababax/LICENSES/MIT.txt), [notice](src/tabkit/models/tababax/NOTICE), [provenance](src/tabkit/models/tababax/PROVENANCE.md) |
| TabDPT, TabDPT-Turbo, TabDPT-1.3 | [Layer 6 TabDPT](https://github.com/layer6ai-labs/TabDPT-inference) | [Apache-2.0](src/tabkit/models/_tabdpt_shared/LICENSE), [notice](src/tabkit/models/_tabdpt_shared/NOTICE) |
| TabFM | [Google Research](https://github.com/google-research/tabfm), [NVIDIA](https://github.com/NVIDIA/structured-data-models) | [TabFM Apache-2.0](src/tabkit/models/tabfm/LICENSE), [NVIDIA Apache-2.0](src/tabkit/models/kumo/LICENSE-Kumo.txt) |
| TabH2O | [H2O.ai](https://pypi.org/project/h2ofm/0.43.1/) | [Apache-2.0](src/tabkit/models/tabh2o/LICENSE), [third-party notices](src/tabkit/models/tabh2o/THIRD_PARTY.md) |
| TabICL, TabICLv2 | [Soda team at Inria](https://github.com/soda-inria/tabicl) | [BSD-3-Clause](src/tabkit/models/tabicl_v2/LICENSE-TabICL.txt) |
| TabPFNv2, RealTabPFN-2.5, TabPFN-2.6 and shared TabPFN code | [Prior Labs](https://github.com/PriorLabs/TabPFN) | [Apache-2.0](src/tabkit/models/_tabpfn_shared/LICENSE), [notice covering shared code and fixed column embeddings](src/tabkit/models/_tabpfn_shared/NOTICE) |
| TabPFN-3 | [Prior Labs](https://github.com/PriorLabs/TabPFN) | [Apache-2.0](src/tabkit/models/tabpfn_v3/LICENSE), [notice](src/tabkit/models/tabpfn_v3/NOTICE) |
| TabPFN-3.5, TabPFN-3.5-Fast | [Prior Labs](https://github.com/PriorLabs/TabPFN) | [Apache-2.0](src/tabkit/models/tabpfn_v3_5/LICENSE), [notice](src/tabkit/models/tabpfn_v3_5/NOTICE), [third-party notices](src/tabkit/models/tabpfn_v3_5/THIRD-PARTY-NOTICES.md) |
| TabSil-1.5 | [Aiden-Jeon/tabsil](https://github.com/Aiden-Jeon/tabsil) | [Apache-2.0](src/tabkit/models/tabsil_v1_5/LICENSE), [notice](src/tabkit/models/tabsil_v1_5/NOTICE), [TabICL BSD-3-Clause](src/tabkit/models/tabsil_v1_5/TabICL-BSD-3-Clause.txt) |
| TabSwift | [LAMDA-Tabular/TabSwift](https://github.com/LAMDA-Tabular/TabSwift) | [MIT](src/tabkit/models/tabswift/LICENSE), [notice](src/tabkit/models/tabswift/NOTICE) |
| Xiaomi-TabLDM | [Xiaomi Research](https://github.com/xiaomi-research/xiaomi-tabldm) | [Apache-2.0](src/tabkit/models/tabldm/LICENSE-Xiaomi.txt) |

**Built with StableAI LimiX** — Section 10 of the [LimiX license](src/tabkit/models/limix_v2/LICENSE) sets out additional attribution and model naming requirements.

## Shared components

Some implementations also contribute to the shared inference code. The relevant file headers and model notices identify the upstream authors. Package paths beginning with `tabkit/` in those notices are relative to `src/` in this repository.

- Numerical transforms, attention, KV caching and Triton kernels include adaptations from [NVIDIA structured-data-models](src/tabkit/models/kumo/LICENSE-Kumo.txt) and [TabICL](src/tabkit/models/tabicl_v2/LICENSE-TabICL.txt). The fused kernels also include work from [LightPFN-2](src/tabkit/models/lightpfn_v2/NOTICE), [Inpriora](src/tabkit/models/inpriora/NOTICE), [Lattice](src/tabkit/models/lattice/NOTICE) and [Causilo](src/tabkit/models/causilo_v1_5/NOTICE).
- Ensemble weighting, permutation importance and decision thresholds include code adapted from [Lattice](src/tabkit/models/lattice/NOTICE).
- The TabPFN preprocessing pipeline includes the [skrub](https://github.com/skrub-data/skrub) squashing scaler ([BSD-3-Clause](src/tabkit/models/_tabpfn_shared/LICENSE-skrub.txt)) and [SciPy's Yeo–Johnson overflow handling](https://github.com/scipy/scipy/pull/18852) ([BSD-3-Clause](src/tabkit/models/_tabpfn_shared/LICENSE-scipy.txt)).
- Multiclass prediction uses error-correcting output codes adapted from [TabPFN Extensions](#prediction-extensions) ([Apache-2.0](LICENSE)) and NVIDIA structured-data-models. The [LimiX notice](src/tabkit/models/limix_v2/NOTICE) also credits [TabArena](https://github.com/autogluon/tabarena) for large-table selection.
- Rotary embeddings and feature transforms include portions from [rotary-embedding-torch](https://github.com/lucidrains/rotary-embedding-torch) and [TabR](https://github.com/yandex-research/tabular-dl-tabr) ([MIT](src/tabkit/models/tababax/LICENSES/MIT.txt)). See also the [scikit-learn BSD-3-Clause terms](src/tabkit/models/tababax/LICENSES/scikit-learn-BSD-3-Clause.txt) for adapted preprocessing code.

## Pretrained weights and external dependencies

Full pretrained checkpoints are obtained separately. Check the model card and license for the exact revision before using or redistributing weights. Examples include the [TabFM 1.0 weights license](https://huggingface.co/google/tabfm-1.0.0-pytorch/blob/main/LICENSE), [TabAbax checkpoint terms](src/tabkit/models/tababax/NOTICE) and [EXAONE model notice](src/tabkit/models/exaone_tabular/NOTICE). The package includes the small fixed TabPFN column embedding described in the [shared TabPFN notice](src/tabkit/models/_tabpfn_shared/NOTICE).

Python dependencies, reference SDKs and external tools are installed separately under their own terms.
