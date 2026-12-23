# TabArena and BeyondArena

[TabArena-Lite results](#tabarena-lite-results) · [Quickstart results](#beyondarena-quickstart-results) · [Run TabArena-Lite](#run-a-benchmark) · [Run TabArena Full](#tabarena-full) · [Run BeyondArena](#beyondarena) · [Scoring](#compare-and-score) · [Execution options](#execution-options)

TabArena v0.1 covers 51 datasets. Lite evaluates the first split of each dataset. Full evaluates all 816 outer splits. BeyondArena includes grouped and temporal splits. Both suites use the same TabKit [inference and timing rules](../README.md#compare-models-under-one-protocol).

## TabArena-Lite results

**TabArena v0.1 · 23 December 2026 · 51 splits per model.** Each pair shows **upstream → TabKit** on the same RTX PRO 6000. Bold marks the lower time. Rows follow the [published default Elo](https://huggingface.co/spaces/TabArena/leaderboard/resolve/7b402dbd9e32a23e3f1cf463e7aef5a350469bf1/data/entrants_models/imputation_yes/splits_lite/tasks_all/datasets_all/website_leaderboard.csv), followed by EXAONE-Tabular-1.5.

| Variant | Elo ↑ | Fit s/1k ↓ | Infer s/1k ↓ | Fit total (s) ↓ | Infer total (s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Causilo-1.5 | 2129.57 → 2129.57 | **0.8982** → 1.3517 | 0.24448 → **0.14454** | **1102.50** → 1428.12 | 207.16 → **72.63** |
| Kumo-Large | 2059.55 → 2059.55 | 2.4681 → **1.8751** | 0.25402 → **0.14991** | 2855.00 → **2495.44** | 160.74 → **139.01** |
| Seldon | 1943.34 → 1942.32 | 1.5511 → **1.0064** | 0.11464 → **0.06393** | 1406.25 → **1262.69** | 160.14 → **64.74** |
| Kumo-Medium | 1916.52 → 1915.52 | 1.3818 → **0.8936** | 0.12978 → **0.06729** | 1030.33 → **888.41** | 59.05 → **47.44** |
| TabPFN-3.5 | 1867.61 → 1866.76 | **1.0222** → 1.1183 | 0.27638 → **0.08017** | 1305.08 → **1216.03** | 230.94 → **65.87** |
| Lattice | 1834.25 → 1834.25 | 0.8915 → **0.7736** | 0.07741 → **0.06557** | 674.56 → **605.00** | 36.14 → **27.50** |
| Seldon-Mini | 1824.46 → 1822.57 | 0.4950 → **0.3397** | 0.03594 → **0.02499** | 300.84 → **235.74** | 13.23 → **10.68** |
| Inpriora | 1815.98 → 1816.73 | **0.9823** → 0.9964 | **0.05694** → 0.08012 | 966.42 → **789.97** | **37.53** → 45.38 |
| Kumo-Small | 1801.60 → 1801.95 | 0.8278 → **0.5531** | 0.08783 → **0.03891** | 540.18 → **395.58** | 32.21 → **21.65** |
| TabPFN-3.5-Fast | 1795.69 → 1797.17 | 0.4923 → **0.4768** | 0.09254 → **0.03465** | 432.56 → **360.45** | 66.12 → **16.73** |
| Lattice-tiny | 1687.88 → 1687.61 | 0.4477 → **0.4340** | 0.03209 → **0.02877** | 251.04 → **233.61** | 10.86 → **9.33** |
| LightPFN-2 | 1608.41 → 1608.41 | **0.2373** → 0.3638 | **0.02229** → 0.02791 | **159.05** → 167.40 | **8.55** → 9.31 |
| TabICLv2 | 1562.36 → 1563.23 | 0.8454 → **0.6765** | 0.12642 → **0.05042** | 857.49 → **506.13** | 89.08 → **24.79** |
| LightPFN | 1411.38 → 1411.55 | **0.2244** → 0.2559 | **0.01714** → 0.02107 | 104.14 → **102.96** | 6.75 → **6.41** |
| EXAONE-Tabular-1.5 | 2002.86 → 1998.08 | 4.5693 → **4.1516** | **0.34999** → 0.40433 | **5326.14** → 5951.38 | 727.88 → **671.58** |
| **All 15 models** | — | — | — | 17311.59 → **16638.91** | 1846.38 → **1233.04** |

TabKit had lower median Infer s/1k for **11 of 15** models and lower cumulative inference time for **13 of 15**. For example, EXAONE-Tabular-1.5 had a higher median Infer s/1k but saved **56.30 seconds** across all 51 splits. The median absolute Elo difference was **0.75**.

<details>
<summary><strong>Published TabArena-Lite reference · 14 models</strong></summary>

| Variant | Elo ↑ | Fit s/1k ↓ | Infer s/1k ↓ | Fit total (s) ↓ | Infer total (s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Causilo-1.5 | 2132.40 | 1.1048 | 0.27402 | 1102.24 | 203.95 |
| Kumo-Large | 2059.30 | 2.3278 | 0.25391 | 2642.75 | 155.52 |
| Seldon | 1944.10 | 1.7789 | 0.12353 | 1732.99 | 79.68 |
| Kumo-Medium | 1916.00 | 1.3633 | 0.15007 | 988.68 | 58.57 |
| TabPFN-3.5 | 1867.60 | 1.8453 | 0.47336 | 1384.27 | 231.42 |
| Lattice | 1834.00 | 1.0074 | 0.06711 | 689.55 | 31.05 |
| Seldon-Mini | 1825.50 | 0.5619 | 0.03658 | 320.17 | 14.24 |
| Inpriora | 1815.70 | 1.0474 | 0.06266 | 966.40 | 36.61 |
| Kumo-Small | 1801.40 | 0.7915 | 0.09191 | 490.06 | 31.77 |
| TabPFN-3.5-Fast | 1794.50 | 0.7334 | 0.15343 | 498.26 | 71.36 |
| Lattice-tiny | 1687.60 | 0.5103 | 0.03874 | 266.69 | 11.32 |
| LightPFN-2 | 1609.20 | 0.2763 | 0.02692 | 168.72 | 9.45 |
| TabICLv2 | 1562.30 | 0.7280 | 0.13686 | 761.99 | 84.21 |
| LightPFN | 1411.30 | 0.2384 | 0.01866 | 109.24 | 7.27 |

The [pinned snapshot](https://huggingface.co/spaces/TabArena/leaderboard/resolve/7b402dbd9e32a23e3f1cf463e7aef5a350469bf1/data/pages.sqlite) reports mean seconds per dataset. Multiplying each mean by 51 gives the published totals. The leaderboard lists Kumo-Large as Kumo-Tabular.

</details>

**How to read both suites**

- **Fit total and Infer total** sum the raw `time_train_s` and `time_infer_s` values over completed splits. These totals exclude failed attempts and time outside the benchmark timers, such as process startup.
- **Fit s/1k and Infer s/1k** are medians across splits. On each split, divide seconds by the dataset's official mean training or test row count and multiply by 1,000. For end-to-end s/1k, add the two rates on each split before taking the median. The [Lite CSV](results/tabarena-lite/points.csv) and [Quickstart CSV](results/beyondarena-quickstart/points.csv) use `total_s_1k` for this rate and `fit_total_s` and `infer_total_s` for cumulative seconds.
- **Environment.** TabKit used an RTX PRO 6000, 32 CPUs, PyTorch 2.13.0+cu130 and Triton 3.7.1. The upstream results come from separate runs of TabArena adapters on the same GPU. Each TabKit model started with an empty compilation cache shared across its splits. Each split ran in a fresh process.

**Lite protocol.** Each implementation ran eight validation folds and a full refit on each `r0f0` split. Inference includes [cache transfers](#default-refit-caches) at query time. For each run we replaced the matching default errors in the pinned snapshot and recomputed Elo and Improvability against the other 116 methods. EXAONE-Tabular-1.5 is absent from that snapshot, so we scored it against all 117 methods. The Elo anchor is `RandomForest (default)` at 1,000. Rounding in the published errors can shift Elo slightly.

### Quality versus time

The [TabArena time view](https://huggingface.co/spaces/TabArena/leaderboard?__theme=system&view=time) plots Improvability (%) against median s/1k on a log scale. **Lower and farther left is better.** Purple markers show the Pareto front for each panel.

| Pareto front | Published by TabArena | Upstream (RTX PRO 6000) | TabKit (RTX PRO 6000) |
|---|---:|---:|---:|
| Inference | [7 of 14](results/tabarena-lite/published-inference.svg) | [7 of 15](results/tabarena-lite/upstream-inference.svg) | [4 of 15](results/tabarena-lite/tabkit-inference.svg) |
| End-to-end | [6 of 14](results/tabarena-lite/published-end-to-end.svg) | [6 of 15](results/tabarena-lite/upstream-end-to-end.svg) | [5 of 15](results/tabarena-lite/tabkit-end-to-end.svg) |
| Fit | [6 of 14](results/tabarena-lite/published-fit.svg) | [6 of 15](results/tabarena-lite/upstream-fit.svg) | [5 of 15](results/tabarena-lite/tabkit-fit.svg) |

![TabArena-Lite inference on RTX PRO 6000. Upstream implementations on the left and TabKit on the right share the same axes.](results/tabarena-lite/inference-comparison.svg)

Run the [plotting script](results/plot_pareto.py) from the repository root to regenerate the comparison and the nine individual plots from the [plot data](results/tabarena-lite/points.csv).

```bash
python -m pip install matplotlib
python -m benchmarks.tabarena.results.plot_pareto
```

## BeyondArena Quickstart results

**23 December 2026 · 40 splits per model.** All 15 TabKit variants ran on the same 36 random and four grouped splits with task-specific validation and refit. The table ranks models by Elo. Each run was scored separately against the [56 published methods](https://github.com/autogluon/tabarena/blob/530f2f211418d9e75d807574a3ec5bf1281a1465/packages/tabarena/src/tabarena/contexts/beyondarena/methods.py).

| Variant | Elo ↑ | Improvability (%) ↓ | Fit s/1k ↓ | Infer s/1k ↓ | Fit total (s) ↓ | Infer total (s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kumo-Large | 1619.0 | 8.97 | 8.0740 | 0.20812 | 100.53 | 1.877 |
| Kumo-Medium | 1571.8 | 9.74 | 7.5758 | 0.16569 | 78.54 | 1.261 |
| TabPFN-3.5 | 1565.4 | 10.31 | 8.5931 | 0.18587 | 93.13 | 1.342 |
| EXAONE-Tabular-1.5 | 1565.1 | 9.84 | 9.3427 | 0.36284 | 170.08 | 4.213 |
| Kumo-Small | 1560.8 | 10.56 | 4.8891 | 0.12732 | 53.98 | 0.835 |
| Causilo-1.5 | 1555.7 | 8.64 | 8.3532 | 0.31166 | 91.50 | 2.122 |
| Inpriora | 1544.5 | 9.51 | 10.9352 | 0.24699 | 120.50 | 2.123 |
| Seldon | 1538.4 | 9.50 | 8.3884 | 0.13819 | 87.07 | 1.007 |
| TabPFN-3.5-Fast | 1533.2 | 11.11 | 5.0999 | 0.11851 | 57.16 | 0.862 |
| Seldon-Mini | 1503.5 | 10.70 | 5.0704 | 0.09672 | 53.49 | 0.598 |
| Lattice | 1470.4 | 12.23 | 6.1678 | 0.18425 | 70.94 | 1.823 |
| LightPFN-2 | 1462.1 | 13.21 | 5.4983 | 0.14048 | 60.41 | 1.048 |
| TabICLv2 | 1458.7 | 12.27 | 5.2279 | 0.12190 | 63.24 | 1.857 |
| Lattice-tiny | 1445.8 | 13.23 | 5.3029 | 0.18243 | 60.86 | 1.537 |
| LightPFN | 1402.3 | 15.29 | 3.8016 | 0.09202 | 43.40 | 0.928 |
| **All 15 models** | — | — | — | — | **1204.84** | **23.433** |

<details>
<summary><strong>Published BeyondArena reference · 11 models</strong></summary>

The published results use the baseline pool alone. The published and TabKit runs used different environments.

| Variant | Elo ↑ | Improvability (%) ↓ | Fit s/1k ↓ | Infer s/1k ↓ | Fit total (s) ↓ | Infer total (s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kumo-Large | 1622.9 | 8.92 | 18.4350 | 0.67834 | 205.72 | 4.259 |
| Kumo-Medium | 1572.7 | 9.75 | 15.4627 | 0.55107 | 155.36 | 3.318 |
| EXAONE-Tabular-1.5 | 1567.2 | 9.84 | 11.5664 | 0.55354 | 162.81 | 3.902 |
| TabPFN-3.5 | 1567.2 | 10.29 | 23.8163 | 1.38315 | 224.66 | 7.796 |
| Causilo-1.5 | 1563.4 | 8.62 | 7.2384 | 0.42531 | 81.16 | 3.460 |
| Kumo-Small | 1558.7 | 10.58 | 11.1512 | 0.39591 | 115.80 | 2.317 |
| Seldon | 1538.4 | 9.51 | 13.5344 | 0.28320 | 191.51 | 2.077 |
| TabPFN-3.5-Fast | 1529.2 | 11.13 | 8.1463 | 0.44264 | 89.24 | 2.565 |
| Seldon-Mini | 1504.5 | 10.71 | 9.4526 | 0.18966 | 101.82 | 1.187 |
| LightPFN-2 | 1461.0 | 13.21 | 4.2911 | 0.13437 | 50.03 | 1.050 |
| TabICLv2 | 1457.3 | 12.08 | 76.8948 | 3.97520 | 804.66 | 24.077 |

</details>

[Inference](results/beyondarena-quickstart/inference.svg) · [End-to-end](results/beyondarena-quickstart/end-to-end.svg) · [Fit](results/beyondarena-quickstart/fit.svg) · [Scores and timings](results/beyondarena-quickstart/points.csv)

![BeyondArena Quickstart inference fronts. The left panel shows published results and the right panel shows TabKit on an RTX PRO 6000.](results/beyondarena-quickstart/inference.svg)

- **Quality.** The tables use each run's Improvability (`run_improvability_pct`). For the plots, both panels share the best error per split across the 56 published methods and 15 TabKit runs. The plotted `improvability_pct` averages `100 × (1 − best error / model error)` over the 40 splits. A model with zero error scores 0% on that split.
- **Coverage.** The plots omit TabICLv2 from both panels. It remains in the tables, CSV and quality calculation. LightPFN, Lattice-tiny, Lattice and Inpriora have no published entry in this snapshot.
- **Timing.** The plots use median seconds per 1,000 rows. Fit total and Infer total sum raw seconds across all 40 splits.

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

Start with four example splits. Set `CACHE_ROOT` to a writable directory for benchmark data. For local TabKit checkpoints, add `--weights-dir "$WEIGHTS_DIR"`.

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

### TabArena Full

Use `--subset full` for all repeats and folds of each selected dataset. Add `--all-datasets` to run every dataset supported by the model. With no dataset selection, the runner uses the same four examples as Lite. The alias `--subset all` also selects Full for TabArena. Omitting `--subset` keeps Lite as the default.

| TabArena v0.1 | Datasets | Outer splits | Per dataset |
|---|---:|---:|---|
| `lite` | 51 | 51 | One split, `r0f0` |
| `full` | 51 | 816 | Three folds per repeat, with three repeats on 34 datasets and ten on 17 datasets |

Each outer split uses eight validation folds and a refit on the full training partition. The first command previews split counts without fetching datasets. The second runs the benchmark. The third scores the run against the installed TabArena baselines.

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

Full records the original `repeat` and `fold` in `scores.csv` alongside TabArena's flattened `split` index. For example, `r1f0` maps to leaderboard fold 3. The evaluator checks every selected split against the official task metadata. Full Elo requires all 816 splits. A run restricted to specific datasets reports per-split errors and timings.

### Run controls

| Goal | Setting |
|---|---|
| Select datasets | Pass names or task IDs with `--datasets anneal QSAR_fish_toxicity`. Reuse downloaded data with `--openml-cache-dir`. |
| Match validation | The default runs eight validation folds, refits on all training rows and predicts the test rows. `--no-cv` fits once. Use it on both sides and report separately. |
| Match compute | Keep CPU allocation, BLAS thread limits, warmup, process boundaries and initial compilation cache state the same. `num_cpus=None` delegates allocation to the framework. |
| Match storage | Use the same disk for AutoGluon temporary models. Set `TMPDIR` before starting Python or override the model location with `TABARENA_MODEL_ARTIFACTS_BASE_PATH`. |
| Resume Lite or Full | Repeat the command with `--resume`. Keep settings and completed split budgets unchanged. The runner skips completed dataset, repeat and fold combinations. Remove `--defer-datasets` to include postponed tables. |
| Record failures | `--continue-on-error` continues after timeouts or CUDA memory errors and returns a nonzero status if any split fails. |

Keep a separate directory for each run. At the end of a run, `run_status.json` lists completed and pending splits and reports `fit_total_s` and `infer_total_s`. Resuming counts each completed split once. With `--continue-on-error`, `skipped_splits.jsonl` records individual failures. Check [scores and parameters](../README.md#read-the-results) and TabKit's `batch_sizes.jsonl` for actual batches and `torch_num_threads`.

## BeyondArena

Select `--arena beyondarena` to use [BeyondArena's tasks, preprocessing and validation](https://github.com/autogluon/tabarena/tree/main/examples/beyondarena). Model PRs require [TabArena-Lite results](#run-a-benchmark). You may also include [BeyondArena Lite results](#beyondarena-lite).

| `--subset` | Datasets | Outer splits | Coverage |
|---|---:|---:|---|
| `quickstart` | 40 | 40 | Tiny, low-dimensional Lite tasks. 36 random and four grouped splits. No temporal splits. |
| `lite` | 142 | 142 | Default here. The first `r0f0` split of each dataset. |
| `core2k` | 142 | 2,000 | Official main leaderboard protocol with compute-weighted split allocation. |
| `all` | 142 | 3,722 | All available splits. |

Counts follow [TabArena b43f4990](https://github.com/autogluon/tabarena/blob/b43f4990856110825842ad238f8f0274f456ef21/examples/beyondarena/README.md). Lite has 103 random, 21 temporal and 18 grouped splits. Smaller tasks usually run five folds repeated five times. Others usually run eight folds once. The official protocol adapts validation to groups, time and class counts, then refits. The default fit budget is four hours per outer split.

Run from the repository root with the [benchmark prerequisites](#run-a-benchmark). Replace `Kumo-Small` throughout with your registered name.

```bash
python -m pip install --upgrade pip
python -m pip install --all-releases autogluon.core,autogluon.tabular,data-foundry -e '.[kumo]' --group beyondarena-benchmark
CACHE_ROOT="$HOME/.cache/tabarena"
```

Use `--list-datasets` to preview the scope. `--all-datasets` runs every supported task in it. With no selection, the runner uses any of the [four example tasks](suites.py) that match the scope. Pass short or hashed names to `--datasets` or narrow the scope with `--filter temporal`.

The first run downloads Data Foundry tasks as needed. Text tasks use the official precomputed cache. `scores.csv` includes repeat, fold, split and actual validation fold count. The evaluator checks completeness and writes `leaderboard.csv` against baselines on the same splits. Only the evaluated method has cumulative timings in this file. Report the subset alongside the scores.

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

**Score one run.** The evaluator reads the protocol from `run.json`, checks the splits and calls the installed suite's `context.leaderboard`. It may download baselines. TabArena Elo requires all 51 Lite splits or all 816 Full splits. Compare errors and times for partial runs.

```bash
python -m benchmarks.tabarena.evaluate results/kumo-native --cache-root "$CACHE_ROOT"
```

**Compare two TabArena-Lite runs against a fixed snapshot.** For a variant in the snapshot, pair the splits, then replace the variant's default errors. Single-run scoring adds a method, so Elo can differ. Set `PAGES_SQLITE` and `LEADERBOARD_CSV` to the two files linked in [TabArena-Lite results](#tabarena-lite-results).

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

Validation keeps raw support rows or fitted preprocessing where possible. Full refit builds reusable context. For movable caches, the main state starts in pinned host memory and test timing includes transfers to the GPU. Frozen weights may be shared. Query-dependent row retrieval, feature selection or class trees can limit reuse. Inspect `refit_context_kind` and transfer counters.

| Variant | Members | Row attention | Default refit state |
|---|---|---|---|
| TabICLv2 | Usually 8, one at ≥700k rows per fit | MHA | Layer inputs and column inducing points. Hierarchical classification retains support rows. |
| Kumo-Small | 8 | MHA | Layer inputs |
| Kumo-Medium / Large | 8 / 16 | GQA | K/V used by the query heads |
| Seldon-Mini | 4 | MHA | Layer inputs and column summaries |
| Seldon | 8 classification, 4 regression | GQA, 16 Q and 2 KV heads | Query K/V and column summaries |
| TabPFN-3.5 / Fast | 8 / 4 in the released checkpoints | MQA, 16 Q and 1 KV head | Query K/V and member processing state |
| Inpriora | 8 | MHA | Layer inputs grouped by feature transform. Under memory pressure, only the ICL input. Support rows above ten classes. |
| EXAONE-Tabular-1.5 | 32 | MHA | Column summaries and per-layer row representations. When the cache exceeds its budget, save the context inputs and reconstruct the layers once per staged group. |
| Lattice / Lattice-tiny | 8 / 4 | MHA | Layer inputs, column cache and empirical CDF statistics. Query-dependent slices stay within each fitted feature view. Support rows above ten classes. |
| Causilo / Causilo-1.5 | 8 for v1, 4 classification and 8 regression for v1.5 | MHA in prediction layers | Layer inputs for prediction, column K/V and additional column statistics for v1.5 |
| LightPFN / LightPFN-2 | 4 classification and 2 regression for v1, 8 for v2 | Encoder groups | Support context and ICL cache. First-generation regression needs joint decoding. |

Where available, `--cache-mode auto` chooses the smaller of per-layer inputs (`repr`) and projected keys and values (`kv`) for storage and transfer. Ties and explicit KV quantization select `kv`. See [cache contents](../../docs/runtime.md#cache-contents-and-placement).

### Compare attention and KV precision

Use `--attention-backend fp8 --kv-cache-dtype auto` for FP8 attention and per-head cache compression. Omit both for family defaults. Fix `--cache-mode kv` to isolate [compute precision from storage](../../docs/runtime.md#attention-compute-and-kv-storage).

Set `WEIGHTS_DIR` to the checkpoint directory. Each variant uses a separate compilation cache and runs regression before classification. For a warm-cache repeat, keep the cache and change output directories.

```bash
for variant in sdpa-native sdpa-fp8_per_head_centered fp8-native fp8-auto; do
    TRITON_CACHE_DIR="$PWD/results/compile/$variant/triton" \
    TORCHINDUCTOR_CACHE_DIR="$PWD/results/compile/$variant/inductor" \
    python -m benchmarks.tabarena.main --model Kumo-Small --backend native \
        --datasets houses HR_Analytics_Job_Change_of_Data_Scientists \
        --weights-dir "$WEIGHTS_DIR" --cache-root "$CACHE_ROOT" --cache-mode kv \
        --attention-backend "${variant%-*}" --kv-cache-dtype "${variant#*-}" \
        --output "results/kumo-$variant" || break
done
```

`run.json` records resolved `kv_cache_dtype` and, when different, `requested_kv_cache_dtype`. Check `predict_fp8_coverage`, `predict_kv_packed_reads`, `predict_kv_dequantized_reads` and `predict_kv_requantizations` in `scores.csv`. Use `validation_` and `refit_` for other phases. Short contexts can fall back. On the native runner, `--strict-attention` raises on registered backend fallback, including with `--compile`. Compiled internals can hide calls, so coverage is left blank for compiled phases.

### Batching and timing

- `--context-selector '{"kind":"random","size":4096,"seed":7}'` limits the support rows for each fold and refit. The selector sees only training rows and skips synthetic warmup. Omit it for [family defaults](../../docs/inference.md#choose-the-context).
- Above [200,000 training rows](../../docs/runtime.md#large-training-tables), Kumo and Seldon distribute consecutive slices of random permutations across members. Seldon repairs missing classes when needed. Causilo-1.5 samples independently. TabSil-1.5 draws one subset per fit, stratified for classification and uniform for regression. These defaults apply to validation and refit. Test queries remain complete. Override a supported strategy with `--member-options '{"context_sampling":"independent"}'`.
- [Batch sizing](../../src/tabkit/batching.py) considers architecture, table shape and available memory, then accounts for staging buffers after fitting. Transfer group size, parallel members and query batch size can differ. Joint decoders, distinct feature views and hierarchical classifiers constrain batching.
- `refit_transfer_group_size` in `scores.csv` is the fitted upper bound on members per CPU-to-GPU transfer group. For Lattice and Lattice-tiny, inspect `staged_group_sizes` in `batch_sizes.jsonl` for the actual slices used by each prediction batch.
- `--member-options '{"feature_shuffle":"random"}'` changes the [member schedule](../../docs/processing.md#member-options) in validation and refit. The recipe still determines the count.
- With `member_first`, a resident group can serve multiple chunks **within one request**. The [window budget](../../docs/runtime.md#reusing-a-member-group) accounts for temporary inputs and scores on the host and GPU. Larger requests can reload groups. A new request cannot rely on the previous one's GPU state. Use `--member-batch-size`, `--query-batch-size` and `--validation-query-batch-size` to set separate limits. Report overrides and actual fallback reasons.
- [CUDA query retries](../../docs/runtime.md#cuda-memory-recovery) run inside the original timer. In `scores.csv`, `query_oom_retries` counts shared retries across all phases and `test_query_oom_retries` counts only timed test prediction. Check `batch_sizes.jsonl` for reduced limits. The original row count excludes repeated work.

## CPU integration tests

Use the [benchmark installation command](#run-a-benchmark) with `-e '.[test,kumo]'` and run `python -m pytest -q -m tabarena_cpu`. The [CPU suite](../../.github/workflows/tabarena.yml) exercises the adapter, timing records, resumption and split matching for Lite and Full. See the [model catalog](../../docs/models.md#checkpoint-notes) for weights and the [integration guide](../../docs/native-model-adaptation.md#run-paired-tabarena-lite-evaluations) for benchmark reporting.
