# Working on TabKit

TabKit provides native PyTorch implementations of tabular foundation models (TFMs) for in-context learning. A user should be able to switch models, change one processing step or inspect a forward pass through the same public interfaces. Everyday inference, research extensions and benchmarks share the model implementation.

## Commands

Run from the repository root with Python 3.12+ and PyTorch 2.9+. Use the existing project environment when available. Install the [model extras](docs/models.md) needed for the task.

```bash
python -m pip install -e '.[test]'
python -m examples.templates.add_model
python -m pytest -q -ra tests/test_catalog.py tests/test_registration.py
CUDA_VISIBLE_DEVICES="" python -m pytest -q -ra
```

The example runs offline on CPU. Start with tests for the changed behavior. The last command runs the [CPU suite](.github/workflows/tests.yml). For a worktree or a moved checkout, verify the import path with `python -c "import tabkit; print(tabkit.__file__)"`.

For released weights, replace Kumo-Small with the relevant variant. The first command checks one task on mixed columns. The second exercises the supported tasks, including cache replay, fitted snapshots and input gradients where available.

```bash
python scripts/check_model.py Kumo-Small classification --options '{"device":"cpu"}'
TABKIT_CHECK_MODELS=Kumo-Small python -m pytest -q -ra tests/test_inference_contracts.py
```

For TabArena changes, follow the [integration workflow](.github/workflows/tabarena.yml) to install the benchmark dependencies. Run `CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python -m pytest -q -ra --strict-markers -m tabarena_cpu`. CI requires every selected integration test to run.

## Where to make a change

Trace a prediction from `tk.AutoModel.from_name` through the estimator's `fit` and `predict`, then follow `TabInference` to the family task head. See the [architecture map](docs/architecture.md) for the full call path.

| Responsibility | Location under [src/tabkit](src/tabkit/) |
|---|---|
| Public API, model discovery and aliases | `__init__.py`, `auto.py`, `catalog.py`, `models/registry.py` |
| Table interface, recipes, defaults and execution | `estimator.py`, `inference/`, `inference/profiles.json` |
| Table representation, context selection and transforms | `tab_tensor.py`, `selection.py`, `processing_config.py`, `processors.py`, `preprocessing/`, `postprocessing.py` |
| Networks, task heads, outputs and fine-tuning | `models/<family>/`, `modeling_utils.py`, `modeling_outputs.py`, `training.py` |
| Shared layers, attention and KV formats | `nn/`, `kernels/triton/` |
| Context lifetime, batch planning and transfers | `context.py`, `batching.py`, `stage_batching.py`, `member_cache.py` |
| Benchmark adapters | `integrations/`. Keep suite commands and scoring under [benchmarks](benchmarks/README.md). |

## Design and implementation

- Keep the table estimator thin. Ordinary `fit` prepares labeled support rows with frozen weights. Use [fine-tuning](docs/finetuning.md) for weight updates and [`forward_tables`](docs/pytorch.md#run-a-single-member) for encoded inputs.
- Fit selectors, encoders and statistics on the training portion of each split. Keep query labels out of prediction. Preserve column alignment, member order, class order and original regression units.
- Compose shared transforms through [`ProcessingRecipe`](docs/processing.md). Keep architecture-specific transforms, projections and decoding close to the network. Make stochastic choices reproducible through the public seed.
- Accept DataFrames and arrays at the boundary. Reuse `TabTensor` where supported and preserve device, dtype and gradients. Avoid repeated conversions, host synchronization and Python loops over rows in hot paths. Document non-obvious tensor axes.
- Use the shared [attention dispatcher and KV formats](docs/runtime.md#attention-compute-and-kv-storage). Keep compute precision independent of cache storage. Fused operators default to `torch` for ordinary inference and `auto` for benchmarks. Check actual execution and fallback with `tk.record_inference()`.
- Cache only query-independent state. Preserve query order and split a request only when predictions are independent across rows. Test repeated queries, uneven member groups and save/reload when changing the runtime.

## Adding a model

1. Follow the [integration guide](docs/native-model-adaptation.md). Reuse a family for a new size or checkpoint. Give distinct generations separate directories. See [Kumo](src/tabkit/models/kumo/) for multiple sizes and [the registration example](examples/templates/add_model.py) for an external model.
   Match the directory, `model_type` and file suffixes. Write versions as `_v1_5` in modules and `V15` in Python class names. Use `Backbone` for the network and `Model` for the table estimator. Put code shared across generations in `_<family>_shared/`.
2. Define the `TabModel` backbone and task heads in `modeling_<family>.py`. Implement the forward in PyTorch independently of upstream SDKs. Put dimensions in `configuration_<family>.py`, family processing in `processing_<family>.py` and checkpoint metadata in `inference.py`. Inherit the shared `NativeTabEstimator` lifecycle in `estimator.py`.
3. Register the canonical name, aliases and tasks. Declare ensemble size and task or row schedules in [profiles.json](src/tabkit/inference/profiles.json). Share an [installation extra](pyproject.toml) across sizes. Check packaged resources and lazy imports. Preserve [upstream notices](CONTRIBUTING.md#licensing-and-attribution) and document checkpoint terms separately. Update the [catalog](docs/models.md) and [README model list](README.md#supported-models).
4. Verify each supported task and size with released weights. Advertise only tested capabilities. Include a [model card](docs/model-cards/TEMPLATE.md) and [TabArena-Lite results](docs/native-model-adaptation.md#evaluate-a-model) in the model PR. BeyondArena Lite results are optional.

## Tests and benchmarks

- Reproduce a bug and cover it with a focused test of public behavior. Reuse [tiny models](tests/tiny_models.py) and [shared inference checks](src/tabkit/testing.py).
- For a performance claim, measure the same representative workload before and after, including prediction quality. Use CUDA events or synchronize at measurement boundaries when timing asynchronous GPU work.
- Compare TabKit (`native`) and the upstream adapter (`official`) where available. Match splits, hardware, checkpoints, warmup, compilation cache state and CPU budgets. Keep test data out of warmup.
- On [TabArena-Lite](.github/PULL_REQUEST_TEMPLATE/tabarena-lite.md), fit includes eight validation folds and full refit. TabArena-Lite Elo requires all 51 `r0f0` splits. If reporting [BeyondArena Lite](.github/PULL_REQUEST_TEMPLATE/beyondarena-lite.md), use task-specific validation and refit and include Improvability (%).
- For each suite reported, include coverage, Elo when applicable, median s/1k and cumulative seconds for fit and inference. For subsets, report split errors and timings. Identify missing adapters, failures and skipped checks. For movable caches, include CPU-to-GPU transfers in test prediction. A staged group can serve multiple chunks within one request. See the [timing protocol](benchmarks/tabarena/README.md#run-a-benchmark).

## Contributions and review

- Write docs and comments in English. Use `import tabkit as tk` and public APIs in [examples](examples/README.md). Follow [Contributing](CONTRIBUTING.md) and keep changes scoped to the task.
- Follow the [maintainer workflow](CONTRIBUTING.md#maintainer-workflow). Start each new change on a short-lived branch from the latest `main` and target `main` with a PR. Continue related work on its existing branch.
- Reserve direct pushes to `main` for tiny, self-contained corrections such as a typo, a broken documentation link or a badge. Check the diff and verify the correction locally. Use a PR for any behavior change, even a one-line fix.
- Review the latest PR commit in a separate worktree. Check the diff, tests and evidence for the affected paths. Keep private data, weights, fitted snapshots, credentials and machine-specific paths out of commits and logs.
- Before merging, verify that applicable CI checks pass on the latest revision and review feedback is resolved. Default to **Squash and merge**. Keep `main` ready for release.
- Post comments, open PRs, push or merge only when the user explicitly requests those actions. A request to commit ends with a local commit. Verify the repository and active account before publishing.
