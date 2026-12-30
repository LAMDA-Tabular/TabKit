# TabArena and BeyondArena

[TabArena-Lite results](#tabarena-lite-results) · [Quickstart results](#beyondarena-quickstart-results) · [Run TabArena-Lite](#run-a-benchmark) · [Run TabArena Full](#tabarena-full) · [Run BeyondArena](#beyondarena) · [Scoring](#compare-and-score) · [Execution options](#execution-options)

TabArena v0.1 covers 51 datasets. Lite evaluates the first split of each dataset. Full evaluates all 816 outer splits. BeyondArena includes grouped and temporal splits. Both suites use the same TabKit [inference and timing rules](../README.md#compare-models-under-one-protocol).

## TabArena-Lite results

**TabArena v0.1 · Updated 30 December 2026 · 51 splits per model.** Each pair shows **upstream → TabKit** on the same RTX PRO 6000. Bold marks the lower time. The first 14 rows follow the [published default Elo](https://huggingface.co/spaces/TabArena/leaderboard/resolve/7b402dbd9e32a23e3f1cf463e7aef5a350469bf1/data/entrants_models/imputation_yes/splits_lite/tasks_all/datasets_all/website_leaderboard.csv).

| Variant | Elo ↑ | Fit s/1k ↓ | Fit total (s) ↓ | Infer s/1k ↓ | Infer total (s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Causilo-1.5 | 2129.57 → 2129.57 | **0.8982** → 1.3393 | **1102.50** → 1419.98 | 0.24448 → **0.13589** | 207.16 → **72.14** |
| Kumo-Large | 2059.55 → 2059.55 | 2.4681 → **1.8751** | 2855.00 → **2495.44** | 0.25402 → **0.14991** | 160.74 → **139.01** |
| Seldon | 1943.34 → 1942.32 | 1.5511 → **1.0064** | 1406.25 → **1262.69** | 0.11464 → **0.06393** | 160.14 → **64.74** |
| Kumo-Medium | 1916.52 → 1915.52 | 1.3818 → **0.8936** | 1030.33 → **888.41** | 0.12978 → **0.06729** | 59.05 → **47.44** |
| TabPFN-3.5 | 1867.61 → 1866.76 | **1.0222** → 1.1183 | 1305.08 → **1216.03** | 0.27638 → **0.08017** | 230.94 → **65.87** |
| Lattice | 1834.25 → — | 0.8915 → — | 674.56 → — | 0.07741 → — | 36.14 → — |
| Seldon-Mini | 1824.46 → 1822.57 | 0.4950 → **0.3397** | 300.84 → **235.74** | 0.03594 → **0.02499** | 13.23 → **10.68** |
| Inpriora | 1815.98 → 1816.73 | 0.9823 → **0.8748** | 966.42 → **772.12** | **0.05694** → 0.07599 | **37.53** → 45.49 |
| Kumo-Small | 1801.60 → 1801.95 | 0.8278 → **0.5531** | 540.18 → **395.58** | 0.08783 → **0.03891** | 32.21 → **21.65** |
| TabPFN-3.5-Fast | 1795.69 → 1797.17 | 0.4923 → **0.4768** | 432.56 → **360.45** | 0.09254 → **0.03465** | 66.12 → **16.73** |
| Lattice-tiny | 1687.88 → — | 0.4477 → — | 251.04 → — | 0.03209 → — | 10.86 → — |
| LightPFN-2 | 1608.41 → 1608.41 | **0.2373** → 0.3638 | **159.05** → 167.40 | **0.02229** → 0.02791 | **8.55** → 9.31 |
| TabICLv2 | 1562.36 → 1563.23 | 0.8454 → **0.6765** | 857.49 → **506.13** | 0.12642 → **0.05042** | 89.08 → **24.79** |
| LightPFN | 1411.38 → 1411.55 | **0.2244** → 0.2559 | 104.14 → **102.96** | **0.01714** → 0.02107 | 6.75 → **6.41** |
| EXAONE-Tabular-1.5 | 2002.86 → 1998.08 | 4.5693 → **4.1516** | **5326.14** → 5951.38 | **0.34999** → 0.40433 | 727.88 → **671.58** |
| [RefineICL-2](../../docs/model-cards/refineicl-2.md#tabarena-lite) | 2045.40 → 2047.50 | 2.6457 → **1.0733** | 1703.91 → **1277.45** | 0.32281 → **0.09364** | 149.59 → **70.07** |
| [FirePFN](../../docs/model-cards/firepfn.md#tabarena-lite) | — → 1518.54 | — → 0.4199 | — → 175.32 | — → 0.02785 | — → 6.78 |
| [Lattice-1.1-Small](../../docs/model-cards/lattice-1.1.md#evaluation) | — → 1896.00 | — → 0.4909 | — → 461.85 | — → 0.04654 | — → 25.16 |
| [Lattice-1.1-Tiny](../../docs/model-cards/lattice-1.1.md#evaluation) | — → 1715.68 | — → 0.2481 | — → 147.53 | — → 0.01939 | — → 7.38 |
| **14 matched models** | — | — | 18089.90 → **17051.76** | — | 1948.98 → **1265.89** |

The upstream charts show the 14 models with matching TabKit versions. Their median absolute Elo difference was **0.86**. The table retains the upstream Lattice 1.0 results for reference. FirePFN's upstream adapter covers the 38 classification splits. Its [classification comparison](../../docs/model-cards/firepfn.md#tabarena-lite) is separate from the 51-split totals.

<details>
<summary><strong>Published TabArena-Lite reference · 14 models</strong></summary>

| Variant | Elo ↑ | Fit s/1k ↓ | Fit total (s) ↓ | Infer s/1k ↓ | Infer total (s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Causilo-1.5 | 2132.40 | 1.1048 | 1102.24 | 0.27402 | 203.95 |
| Kumo-Large | 2059.30 | 2.3278 | 2642.75 | 0.25391 | 155.52 |
| Seldon | 1944.10 | 1.7789 | 1732.99 | 0.12353 | 79.68 |
| Kumo-Medium | 1916.00 | 1.3633 | 988.68 | 0.15007 | 58.57 |
| TabPFN-3.5 | 1867.60 | 1.8453 | 1384.27 | 0.47336 | 231.42 |
| Lattice | 1834.00 | 1.0074 | 689.55 | 0.06711 | 31.05 |
| Seldon-Mini | 1825.50 | 0.5619 | 320.17 | 0.03658 | 14.24 |
| Inpriora | 1815.70 | 1.0474 | 966.40 | 0.06266 | 36.61 |
| Kumo-Small | 1801.40 | 0.7915 | 490.06 | 0.09191 | 31.77 |
| TabPFN-3.5-Fast | 1794.50 | 0.7334 | 498.26 | 0.15343 | 71.36 |
| Lattice-tiny | 1687.60 | 0.5103 | 266.69 | 0.03874 | 11.32 |
| LightPFN-2 | 1609.20 | 0.2763 | 168.72 | 0.02692 | 9.45 |
| TabICLv2 | 1562.30 | 0.7280 | 761.99 | 0.13686 | 84.21 |
| LightPFN | 1411.30 | 0.2384 | 109.24 | 0.01866 | 7.27 |

The [pinned snapshot](https://huggingface.co/spaces/TabArena/leaderboard/resolve/7b402dbd9e32a23e3f1cf463e7aef5a350469bf1/data/pages.sqlite) reports mean seconds per dataset. Multiplying each mean by 51 gives the published totals. The leaderboard lists Kumo-Large as Kumo-Tabular.

</details>

**How to read both suites**

- **Fit total and Infer total** sum the measured seconds across completed splits (`fit_total_s`, `infer_total_s`).
- **Fit s/1k and Infer s/1k** report the median across splits. For each split, multiply seconds by 1,000 and divide by the dataset's mean training or test row count. **End-to-end s/1k** (`total_s_1k`) is the median of the per-split sums.
- **Environment** — TabKit ran on an RTX PRO 6000 with 32 CPUs, PyTorch 2.13.0+cu130 and Triton 3.7.1. Each split ran in a fresh process. Each model started with an empty compilation cache and reused it across splits.

**TabArena-Lite protocol.** Each `r0f0` split includes eight validation folds and a full refit. TabKit includes [cache transfers](#default-refit-caches) in inference time. For models in the leaderboard snapshot, we replaced their default errors and recomputed Elo and Improvability against the other 116 methods. We scored EXAONE-Tabular-1.5, RefineICL-2 and each Lattice 1.1 variant separately against all 117 methods. RandomForest (default) anchors Elo at 1,000.

### Quality versus time

The [TabArena time view](https://huggingface.co/spaces/TabArena/leaderboard?__theme=system&view=time) plots Improvability (%) against median s/1k on a log scale. **Lower and farther left is better.** Purple markers show the Pareto front for each panel. Each point uses 51 measured splits. The published snapshot has 13 imputed regression scores for FirePFN, so only the TabKit panel includes it.

| Pareto front | Published by TabArena | Upstream (RTX PRO 6000) | TabKit (RTX PRO 6000) |
|---|---:|---:|---:|
| [Fit](results/tabarena-lite/fit-comparison.svg) | [6 of 14](results/tabarena-lite/published-fit.svg) | [5 of 14](results/tabarena-lite/upstream-fit.svg) | [7 of 17](results/tabarena-lite/tabkit-fit.svg) |
| [Inference](results/tabarena-lite/inference-comparison.svg) | [7 of 14](results/tabarena-lite/published-inference.svg) | [6 of 14](results/tabarena-lite/upstream-inference.svg) | [6 of 17](results/tabarena-lite/tabkit-inference.svg) |
| [End-to-end](results/tabarena-lite/end-to-end-comparison.svg) | [6 of 14](results/tabarena-lite/published-end-to-end.svg) | [5 of 14](results/tabarena-lite/upstream-end-to-end.svg) | [7 of 17](results/tabarena-lite/tabkit-end-to-end.svg) |

![TabArena-Lite fit time on RTX PRO 6000. Upstream implementations on the left and TabKit on the right share the same axes.](results/tabarena-lite/fit-comparison.svg)

![TabArena-Lite inference time on RTX PRO 6000. Upstream implementations on the left and TabKit on the right share the same axes.](results/tabarena-lite/inference-comparison.svg)

Compare [Improvability](results/tabarena-lite/parameters-comparison.svg) or [inference time](results/tabarena-lite/parameters-inference.svg) against model size. Both figures use [parameter counts](results/tabarena-lite/parameters.csv) from the released weights loaded in TabKit. We count shared weights once per network and average over 38 classification and 13 regression datasets.

The [ensemble comparison](results/tabarena-lite/parameters-ensemble-inference.svg) plots median inference time against parameter count × configured ensemble size. We multiply within each task type before averaging across the same 51 datasets. Both panels use the same configured member counts for the 14 matched models. Inpriora used 5–7 of its 8 configured members on four TabKit regression splits.

Run the [plotting script](results/plot_pareto.py) from the repository root to regenerate the comparisons and individual plots from the [plot data](results/tabarena-lite/points.csv).

```bash
python -m pip install matplotlib
python -m benchmarks.tabarena.results.plot_pareto
```

## BeyondArena Quickstart results

**Updated 24 December 2026 · 40 splits per model.** All 15 TabKit variants ran on the same 36 random and four grouped splits with task-specific validation and refit. The table ranks models by Elo. Each run was scored separately against the [56 published methods](https://github.com/autogluon/tabarena/blob/530f2f211418d9e75d807574a3ec5bf1281a1465/packages/tabarena/src/tabarena/contexts/beyondarena/methods.py).

| Variant | Elo ↑ | Improvability (%) ↓ | Fit s/1k ↓ | Fit total (s) ↓ | Infer s/1k ↓ | Infer total (s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kumo-Large | 1619.0 | 8.97 | 8.0740 | 100.53 | 0.20812 | 1.877 |
| Kumo-Medium | 1571.8 | 9.74 | 7.5758 | 78.54 | 0.16569 | 1.261 |
| TabPFN-3.5 | 1565.4 | 10.31 | 8.5931 | 93.13 | 0.18587 | 1.342 |
| EXAONE-Tabular-1.5 | 1565.1 | 9.84 | 9.3427 | 170.08 | 0.36284 | 4.213 |
| Kumo-Small | 1560.8 | 10.56 | 4.8891 | 53.98 | 0.12732 | 0.835 |
| Causilo-1.5 | 1555.7 | 8.64 | 8.1712 | 88.27 | 0.31088 | 2.058 |
| Inpriora | 1544.5 | 9.51 | 10.9352 | 120.50 | 0.24699 | 2.123 |
| Seldon | 1538.4 | 9.50 | 8.3884 | 87.07 | 0.13819 | 1.007 |
| TabPFN-3.5-Fast | 1533.2 | 11.11 | 5.0999 | 57.16 | 0.11851 | 0.862 |
| Seldon-Mini | 1503.5 | 10.70 | 5.0704 | 53.49 | 0.09672 | 0.598 |
| Lattice | 1470.4 | 12.23 | 6.0879 | 70.10 | 0.17585 | 1.816 |
| LightPFN-2 | 1462.1 | 13.21 | 5.4983 | 60.41 | 0.14048 | 1.048 |
| TabICLv2 | 1458.7 | 12.27 | 5.2279 | 63.24 | 0.12190 | 1.857 |
| Lattice-tiny | 1445.8 | 13.23 | 5.2846 | 64.51 | 0.17142 | 1.472 |
| LightPFN | 1402.3 | 15.29 | 3.8016 | 43.40 | 0.09202 | 0.928 |
| **All 15 models** | — | — | — | **1204.41** | — | **23.297** |

<details>
<summary><strong>Published BeyondArena reference · 11 models</strong></summary>

BeyondArena scored these models in its own environment against the published baseline pool.

| Variant | Elo ↑ | Improvability (%) ↓ | Fit s/1k ↓ | Fit total (s) ↓ | Infer s/1k ↓ | Infer total (s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kumo-Large | 1622.9 | 8.92 | 18.4350 | 205.72 | 0.67834 | 4.259 |
| Kumo-Medium | 1572.7 | 9.75 | 15.4627 | 155.36 | 0.55107 | 3.318 |
| EXAONE-Tabular-1.5 | 1567.2 | 9.84 | 11.5664 | 162.81 | 0.55354 | 3.902 |
| TabPFN-3.5 | 1567.2 | 10.29 | 23.8163 | 224.66 | 1.38315 | 7.796 |
| Causilo-1.5 | 1563.4 | 8.62 | 7.2384 | 81.16 | 0.42531 | 3.460 |
| Kumo-Small | 1558.7 | 10.58 | 11.1512 | 115.80 | 0.39591 | 2.317 |
| Seldon | 1538.4 | 9.51 | 13.5344 | 191.51 | 0.28320 | 2.077 |
| TabPFN-3.5-Fast | 1529.2 | 11.13 | 8.1463 | 89.24 | 0.44264 | 2.565 |
| Seldon-Mini | 1504.5 | 10.71 | 9.4526 | 101.82 | 0.18966 | 1.187 |
| LightPFN-2 | 1461.0 | 13.21 | 4.2911 | 50.03 | 0.13437 | 1.050 |
| TabICLv2 | 1457.3 | 12.08 | 76.8948 | 804.66 | 3.97520 | 24.077 |

</details>

[Inference](results/beyondarena-quickstart/inference.svg) · [End-to-end](results/beyondarena-quickstart/end-to-end.svg) · [Fit](results/beyondarena-quickstart/fit.svg) · [Scores and timings](results/beyondarena-quickstart/points.csv)

![BeyondArena Quickstart inference fronts. The left panel shows published results and the right panel shows TabKit on an RTX PRO 6000.](results/beyondarena-quickstart/inference.svg)

- **Improvability** in the tables comes from each run (`run_improvability_pct`). Both panels use the best error per split across 56 published methods and 15 TabKit runs. The plotted `improvability_pct` averages `100 × (1 − best error / model error)` across splits, with 0% for zero error.
- The **plots** show 14 TabKit models and 10 published baselines. The tables, CSV and scoring also include TabICLv2.

Run the [plotting script](results/plot_pareto.py) from the repository root with Matplotlib installed to regenerate all three SVGs.

```bash
python -m benchmarks.tabarena.results.plot_pareto --suite beyondarena-quickstart
```

## Run a benchmark

Run from the repository root with Python 3.12 or 3.13 and PyTorch 2.13.0+ for your device. The benchmark dependency group tracks TabArena `main`. Record the revisions you use. The command below installs Kumo. Add [other model extras](../../docs/models.md) as needed.

```bash
python -m pip install --upgrade pip
python -m pip install --all-releases autogluon.core,autogluon.tabular -e '.[kumo]' --group tabarena-benchmark
python -m benchmarks.tabarena.main --list-datasets
python -m benchmarks.tabarena.main --list-official-adapters Kumo-Small
```

Start with four example splits. Set `CACHE_ROOT` to a writable directory for benchmark data. For local upstream weights, add `--weights-dir "$WEIGHTS_DIR"`.

```bash
CACHE_ROOT="$HOME/.cache/tabarena"
python -m benchmarks.tabarena.main --model Kumo-Small \
    --cache-root "$CACHE_ROOT" --output results/kumo-example
```

To compare implementations on Lite, run TabKit (`native`) and the upstream adapter (`official`) sequentially on the same GPU. Install the adapter's dependencies in its environment and match checkpoint revisions. Use `--all-datasets` for all supported Lite splits, up to 51 at `r0f0`.

```bash
python -m benchmarks.tabarena.main --model Kumo-Small --backend native \
    --all-datasets --cache-root "$CACHE_ROOT" --output results/kumo-native
python -m benchmarks.tabarena.main --model Kumo-Small --backend official \
    --all-datasets --cache-root "$CACHE_ROOT" --output results/kumo-upstream
```

### Evaluate a trained model

Use `--pretrained-dir` for a local TabKit training export with an inference recipe or a saved estimator bundle. The runner reads the model name and selects datasets for the exported task. For an external model, pass `--plugin` with the name of its installed entry point. After installing the [GatedKumo plugin](../../examples/templates/gated_kumo/README.md), run these commands from the TabKit checkout to train and evaluate a classifier.

```bash
python -m examples.training.pretrain --plugin gated-kumo --model GatedKumo --device cpu \
    --recipe examples/training/recipes/gaussian.json --steps 5 --no-trackio --output results/gated-cls
tabkit benchmark --suite tabarena-lite --plugin gated-kumo \
    --pretrained-dir results/gated-cls --datasets anneal \
    --cache-root "$CACHE_ROOT" --output results/gated-arena
```

The runner keeps the model's prediction settings, including ensemble size and transforms. Validation, refit, batching, operators and cache placement use the benchmark profile. Explicit CLI overrides take precedence. Use `--list-datasets` to inspect compatible tasks or `tk.InferenceRecipe.from_pretrained(path).benchmark_profile()` to inspect the execution settings.

### TabArena Full

Use `--subset full` (alias `--subset all`) for all repeats and folds. Add `--all-datasets` for every supported dataset. The default is Lite on four example datasets.

| TabArena v0.1 | Datasets | Outer splits | Per dataset |
|---|---:|---:|---|
| `lite` | 51 | 51 | One split, `r0f0` |
| `full` | 51 | 816 | Three folds per repeat, with three repeats on 34 datasets and ten on 17 datasets |

Each outer split uses eight validation folds and a full refit. Preview the split counts, run the benchmark and score it against the installed baselines.

```bash
CACHE_ROOT="$HOME/.cache/tabarena"
python -m benchmarks.tabarena.main --subset full --model Kumo-Small --list-datasets
python -m benchmarks.tabarena.main --subset full --model Kumo-Small --backend native \
    --all-datasets --cache-root "$CACHE_ROOT" --output results/kumo-full-native --resume
python -m benchmarks.tabarena.evaluate results/kumo-full-native --cache-root "$CACHE_ROOT"
```

For an upstream comparison, repeat the run with `--backend official` and a fresh output path such as `results/kumo-full-upstream`. Score each run separately and pair the split-level results.

```bash
python -m benchmarks.tabarena.compare results/kumo-full-native results/kumo-full-upstream \
    --output results/kumo-full-paired.csv
```

For Full, `scores.csv` includes `repeat`, `fold` and TabArena's flattened `split` index. For example, `r1f0` maps to leaderboard fold 3.

### Run controls

| Goal | Setting |
|---|---|
| Select datasets | Pass names or task IDs with `--datasets anneal QSAR_fish_toxicity`. Reuse downloaded data with `--openml-cache-dir`. |
| Match validation | The default runs eight validation folds, refits on all training rows and predicts the test rows. `--no-cv` fits once. Use it on both sides and report separately. |
| Match compute | Match CPU allocation, BLAS thread limits, process boundaries and initial compilation cache state. `num_cpus=None` delegates allocation to the framework. |
| Set the model directory | Set `TMPDIR` before starting Python or use `TABARENA_MODEL_ARTIFACTS_BASE_PATH` for AutoGluon artifacts. |
| Resume Lite or Full | Repeat the command with `--resume`. Keep settings and completed split budgets unchanged. The runner skips completed dataset, repeat and fold combinations. Remove `--defer-datasets` to include postponed tables. |
| Record failures | `--continue-on-error` continues after timeouts or CUDA memory errors and returns a nonzero status if any split fails. |

Track [scores and progress](../README.md#read-the-results) in `scores.csv` and `run_status.json`. Each completed split counts once across resumes. TabKit records batches and `torch_num_threads` in `batch_sizes.jsonl`. With `--continue-on-error`, see `skipped_splits.jsonl` for failed splits.

For both suites, native `scores.csv` rows list distinct [Triton operations](../../docs/runtime.md#operator-backends) in `fit_triton_ops` (including validation predictions and refit), `infer_triton_ops` (test prediction) and `triton_ops` (overall). An operation can appear in both stages. Warmup and kernel self-checks are excluded.

### Warmup and timing

TabKit uses TabArena's synthetic fit and prediction with one ensemble member and no persistent context cache. Validation and refit keep the model's configured ensemble. The official backend follows the upstream adapter's warmup. For a separate LightPFN-2 experiment, `--extra-warmup` also exercises the model's CUDA kernels on a range of synthetic shapes.

Use a fresh `--output` for each model and backend. By default, Triton, TorchInductor and CUDA start with empty disk caches under `<output>/compile`. Splits and `--resume` reuse them. When launching one process per split, set `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` and `CUDA_CACHE_PATH` to the same three directories for that model and backend.

- `run.json` records the native settings `warmup_num_estimators` and `extra_warmup`, plus which compilation caches the launcher supplied.
- `scores.csv` reports TabArena's `time_warmup_s` separately from Fit and Infer. `warmup_dummy_fit_ran` tracks the synthetic fit, which TabArena can skip after the first matching task in a process. Compilation on unseen shapes stays in the stage that triggers it. Test prediction includes staging the fitted context on the GPU.

## BeyondArena

Select `--arena beyondarena` to use [BeyondArena's tasks, preprocessing and validation](https://github.com/autogluon/tabarena/tree/main/examples/beyondarena).

| `--subset` | Datasets | Outer splits | Coverage |
|---|---:|---:|---|
| `quickstart` | 40 | 40 | Tiny, low-dimensional Lite tasks with 36 random and four grouped splits. |
| `lite` | 142 | 142 | Default here. The first `r0f0` split of each dataset. |
| `core2k` | 142 | 2,000 | Official main leaderboard protocol with compute-weighted split allocation. |
| `all` | 142 | 3,722 | All available splits. |

Counts follow [TabArena b43f4990](https://github.com/autogluon/tabarena/blob/b43f4990856110825842ad238f8f0274f456ef21/examples/beyondarena/README.md). Lite has 103 random, 21 temporal and 18 grouped splits. BeyondArena defaults to five repeats of five folds for small tasks and one round of eight folds for larger tasks. It adapts validation to groups, time and class counts before refitting. The default fit budget is four hours per outer split.

Run from the repository root with the [benchmark prerequisites](#run-a-benchmark). Replace `Kumo-Small` throughout with your registered name.

```bash
python -m pip install --upgrade pip
python -m pip install --all-releases autogluon.core,autogluon.tabular,data-foundry -e '.[kumo]' --group beyondarena-benchmark
CACHE_ROOT="$HOME/.cache/tabarena"
```

Use `--list-datasets` to preview the scope. `--all-datasets` runs every supported task in it. With no selection, the runner uses any of the [four example tasks](suites.py) that match the scope. Pass short or hashed names to `--datasets` or narrow the scope with `--filter temporal`.

The runner downloads Data Foundry tasks on demand and uses the official cache for text features. `scores.csv` records the repeat, fold, split and validation fold count. `leaderboard.csv` compares methods on matching splits and includes cumulative times for the evaluated model.

### Single fit per outer split

Add `--no-cv` to any BeyondArena subset to skip inner validation and bagging. The official [outer experiment](https://github.com/autogluon/tabarena/blob/main/examples/beyondarena/advanced/run_quickstart_beyondarena_without_bagging.py) keeps the original random, grouped or temporal train/test split. TabKit applies the refit configuration once, including the model's ensemble and cache policy.

```bash
python -m benchmarks.tabarena.main --arena beyondarena --subset quickstart \
    --model Kumo-Small --no-cv --all-datasets \
    --cache-root "$CACHE_ROOT" --output results/quickstart-no-cv
python -m benchmarks.tabarena.evaluate results/quickstart-no-cv --cache-root "$CACHE_ROOT"
```

Report these results separately from the official validation protocol. The runner marks the run, scores and leaderboard entry with `no-cv`. Use the same flag on both sides of a paired comparison. Upstream adapters keep their direct-fit defaults, which can differ from their refit settings.

### BeyondArena Lite

This evaluation is **optional for model PRs**. Follow the [BeyondArena setup](#beyondarena) above, then preview the supported splits with the first command. Add `--filter temporal` to inspect time-based splits only.

```bash
python -m benchmarks.tabarena.main --arena beyondarena --subset lite \
    --model Kumo-Small --list-datasets
python -m benchmarks.tabarena.main --arena beyondarena --subset lite \
    --model Kumo-Small --backend native --all-datasets \
    --cache-root "$CACHE_ROOT" --output results/beyond-lite-native
python -m benchmarks.tabarena.evaluate results/beyond-lite-native --cache-root "$CACHE_ROOT"
```

Check for an upstream adapter with `python -m benchmarks.tabarena.main --arena beyondarena --list-official-adapters Kumo-Small`. If available, install its dependencies and run the following commands on the same hardware with the same checkpoint. Otherwise, report the native run alone.

```bash
python -m benchmarks.tabarena.main --arena beyondarena --subset lite \
    --model Kumo-Small --backend official --all-datasets \
    --cache-root "$CACHE_ROOT" --output results/beyond-lite-upstream
python -m benchmarks.tabarena.evaluate results/beyond-lite-upstream --cache-root "$CACHE_ROOT"
python -m benchmarks.tabarena.compare results/beyond-lite-native results/beyond-lite-upstream \
    --output results/beyond-lite-paired.csv
```

If you include BeyondArena Lite results, fill in the [optional results table](../../.github/PULL_REQUEST_TEMPLATE/beyondarena-lite.md) from the local method row in each `leaderboard.csv`. Report `elo`, `100 × improvability`, the baseline snapshot and the method pool. Use `median_time_train_s_per_1K` and `median_time_infer_s_per_1K` for median rates and `fit_total_s` and `infer_total_s` for cumulative seconds. Label any partial coverage out of 142 splits.

### BeyondArena Quickstart

For a smaller experiment, select the [40 Quickstart splits](#beyondarena-quickstart-results) explicitly. Use the [BeyondArena setup](#beyondarena) above.

```bash
python -m benchmarks.tabarena.main --arena beyondarena --subset quickstart \
    --model Kumo-Small --list-datasets
python -m benchmarks.tabarena.main --arena beyondarena --subset quickstart \
    --model Kumo-Small --backend native --all-datasets \
    --cache-root "$CACHE_ROOT" --output results/quickstart-native
python -m benchmarks.tabarena.evaluate results/quickstart-native --cache-root "$CACHE_ROOT"
```

## Compare and score

**Score one run.** The evaluator reads the protocol from `run.json`, validates the splits and scores the model against the suite's baselines. TabArena Elo requires all 51 Lite or 816 Full splits. For subsets, compare split-level errors and timings.

```bash
python -m benchmarks.tabarena.evaluate results/kumo-native --cache-root "$CACHE_ROOT"
```

**Compare two TabArena-Lite runs against a fixed snapshot.** Paired scoring replaces each model's default results in the snapshot. EXAONE-Tabular-1.5 and [RefineICL-2](../../docs/model-cards/refineicl-2.md#tabarena-lite) postdate this snapshot, so each is scored against all 117 original methods. Single-run scoring adds a new entry. Set `PAGES_SQLITE` and `LEADERBOARD_CSV` to the files linked in [TabArena-Lite results](#tabarena-lite-results).

```bash
python -m benchmarks.tabarena.compare results/kumo-native results/kumo-upstream \
    --output results/Kumo-Small-paired.csv
python -m benchmarks.tabarena.evaluate --model Kumo-Small --results results \
    --pages "$PAGES_SQLITE" --leaderboard "$LEADERBOARD_CSV"
```

[compare.py](compare.py) checks that the arena, TabArena subset, protocol, splits, metrics and row counts match. It writes errors, differences, raw seconds and normalized rates by split. Report any `--exclude-dataset` exclusions.

[evaluate.py](evaluate.py) uses the pinned snapshot only for Lite and requires all 51 `r0f0` pairs. It writes `lite-summary.json` with the snapshot, method count, Elo, median rates and cumulative seconds for each implementation. See the [PR results template](../../.github/PULL_REQUEST_TEMPLATE/tabarena-lite.md).

## Execution options

TabKit runs accept [shared inference options](../README.md#inference-options) and the overrides below. The upstream adapter keeps its own settings.

| Option | Effect |
|---|---|
| `--rmsnorm-backend torch`, `--fused-backend` | Pin [operators](../../docs/runtime.md#operator-backends). Ordinary inference defaults to `torch`. Native benchmarks default to `auto`, selecting Triton where eligible. |
| `--target-transform asinh` | Fit the [regression transform](../../docs/processing.md#regression-targets) independently in each fold and refit, scoring in original units. Classification stays unchanged. |
| `--feature-transform NAME` | Append a registered table processor. Repeated flags preserve order. Register the factory in each process. |
| `--compile` | Enable Inductor for supported tensor regions. Default is off. `--compile-dynamic` accepts `all`, `rows` and `static`. |
| `--fail-on-recompile` | With `--compile`, check recompilation outside synthetic warmup. Unseen shapes can still incur first compilation during timing. |

Keep test rows out of warmup. Record `compile_config` in `run.json` and `compilation` in `batch_sizes.jsonl`. Report compiled runs separately.

### Default refit caches

Validation retains support rows or fitted preprocessing. Full refit builds reusable context. For movable caches, TabKit stages member groups from CPU memory during timed prediction, using pinned memory when available. Check `refit_context_kind` and the transfer counters to see what each model reused.

| Variant | Members | Row attention | Default refit state |
|---|---|---|---|
| TabICLv2 | Usually 8, one at ≥700k rows per fit | MHA | Layer inputs and column inducing points. Hierarchical classification retains support rows. |
| Kumo-Small | 8 | MHA | Layer inputs |
| Kumo-Medium / Large | 8 / 16 | GQA | K/V used by the query heads |
| RefineICLV2 | 8 | GQA, 8 Q and 2 KV heads | Column K/V and query K/V for support rows and eight task registers |
| FirePFN | 2 | Four-head cross-attention | Column K/V, final support representations and regression targets where applicable |
| Seldon-Mini | 4 | MHA | Layer inputs and column summaries |
| Seldon | 8 classification, 4 regression | GQA, 16 Q and 2 KV heads | Query K/V and column summaries |
| TabPFN-3.5 / Fast | 8 / 4 in the released checkpoints | MQA, 16 Q and 1 KV head | Query K/V and member processing state |
| Inpriora | 8 | MHA | Layer inputs grouped by feature transform. Under memory pressure, only the ICL input. Support rows above ten classes. |
| EXAONE-Tabular-1.5 | 32 | MHA | Column summaries and per-layer row representations. When the cache exceeds its budget, save the context inputs and reconstruct the layers once per staged group. |
| Lattice / Lattice-tiny | 8 / 4 | MHA | Layer inputs, column cache and empirical CDF statistics. Query-dependent slices stay within each fitted feature view. Support rows above ten classes. |
| Causilo / Causilo-1.5 | 8 for v1, 4 classification and 8 regression for v1.5 | MHA in prediction layers | Layer inputs for prediction, column K/V and additional column statistics for v1.5 |
| LightPFN / LightPFN-2 | 4 classification and 2 regression for v1, 8 for v2 | Encoder groups | Support context and ICL cache. First-generation regression needs joint decoding. |

Where available, `--cache-content auto` chooses the smaller of per-layer inputs (`repr`) and projected keys and values (`kv`) for storage and transfer. Ties and explicit KV quantization select `kv`. See [cache contents](../../docs/runtime.md#cache-contents-and-placement).

### Compare attention and KV precision

Use `--attention-backend fp8 --kv-cache-format auto` for FP8 attention and per-head cache compression. Omit both for family defaults. Fix `--cache-content kv` to isolate [compute precision from storage](../../docs/runtime.md#attention-compute-and-kv-storage).

Set `WEIGHTS_DIR` to the checkpoint directory. Each variant uses a separate compilation cache and runs regression before classification. For a warm-cache repeat, keep the cache and change output directories.

```bash
for variant in sdpa-native sdpa-fp8_per_head_centered fp8-native fp8-auto; do
    TRITON_CACHE_DIR="$PWD/results/compile/$variant/triton" \
    TORCHINDUCTOR_CACHE_DIR="$PWD/results/compile/$variant/inductor" \
    CUDA_CACHE_PATH="$PWD/results/compile/$variant/cuda" \
    python -m benchmarks.tabarena.main --model Kumo-Small --backend native \
        --datasets houses HR_Analytics_Job_Change_of_Data_Scientists \
        --weights-dir "$WEIGHTS_DIR" --cache-root "$CACHE_ROOT" --cache-content kv \
        --attention-backend "${variant%-*}" --kv-cache-format "${variant#*-}" \
        --output "results/kumo-$variant" || break
done
```

`run.json` records resolved `kv_cache_format` and, when different, `requested_kv_cache_format`. Check `predict_fp8_coverage`, `predict_kv_packed_reads`, `predict_kv_dequantized_reads` and `predict_kv_requantizations` in `scores.csv`. Use `validation_` and `refit_` for other phases. Short contexts can fall back. On the native runner, `--strict-attention` raises on registered backend fallback, including with `--compile`. Compiled internals can hide calls, so coverage is left blank for compiled phases.

### Batching and timing

- `--context-selector '{"kind":"random","size":4096,"seed":7}'` limits the support rows for each fold and refit. The selector sees only training rows and skips synthetic warmup. Omit it for [family defaults](../../docs/inference.md#choose-the-context).
- Above [200,000 training rows](../../docs/runtime.md#large-training-tables), Kumo, RefineICL-2 and Seldon distribute consecutive slices of random permutations across members. Seldon repairs missing classes when needed. Causilo-1.5 samples independently. TabSil-1.5 draws one subset per fit, stratified for classification and uniform for regression. These defaults apply to validation and refit. Test queries remain complete. Override a supported strategy with `--member-options '{"context_sampling":"independent"}'`.
- [Batch sizing](../../src/tabkit/batching.py) considers architecture, table shape and available memory, then accounts for staging buffers after fitting. Transfer group size, parallel members and query batch size can differ. Joint decoders, distinct feature views and hierarchical classifiers constrain batching.
- `refit_transfer_group_size` in `scores.csv` is the fitted upper bound on members per CPU-to-GPU transfer group. For Lattice and Lattice-tiny, inspect `staged_group_sizes` in `batch_sizes.jsonl` for the actual slices used by each prediction batch.
- `test_member_h2d_pinned_bytes` counts the portion of `test_member_h2d_bytes` copied from pinned CPU memory during timed test prediction. Reusing a group already on the GPU adds no bytes to either counter.
- `--member-options '{"feature_shuffle":"random"}'` changes the [member schedule](../../docs/processing.md#member-options) in validation and refit. The recipe still determines the count.
- With `member_first`, a staged group can serve multiple batches within one request. The [window budget](../../docs/runtime.md#reusing-a-member-group) limits how many batches share a transfer. Compare schedules with `--cache-traversal query_first` or `--cache-traversal member_first`. Set separate limits with `--member-batch-size`, `--query-batch-size` and `--validation-query-batch-size`. Report overrides and fallback reasons.
- [CUDA query retries](../../docs/runtime.md#cuda-memory-recovery) run inside the original timer. In `scores.csv`, `query_oom_retries` counts shared retries across all phases and `test_query_oom_retries` counts only timed test prediction. Check `batch_sizes.jsonl` for reduced limits. The original row count excludes repeated work.

## CPU integration tests

Use the [benchmark installation command](#run-a-benchmark) with `-e '.[test,kumo]'` and run `python -m pytest -q -m tabarena_cpu`. The [CPU suite](../../.github/workflows/tabarena.yml) exercises the adapter, timing records, resumption and split matching for Lite and Full. See the [model catalog](../../docs/models.md#checkpoint-notes) for weights and the [integration guide](../../docs/native-model-adaptation.md#run-paired-tabarena-lite-evaluations) for benchmark reporting.
