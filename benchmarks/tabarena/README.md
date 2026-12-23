# TabArena and BeyondArena

[TabArena-Lite results](#tabarena-lite-results) · [Quickstart results](#beyondarena-quickstart-results) · [Run TabArena-Lite](#run-a-benchmark) · [Run TabArena Full](#tabarena-full) · [Run BeyondArena](#beyondarena) · [Scoring](#compare-and-score) · [Execution options](#execution-options)

TabArena v0.1 covers 51 datasets. Lite evaluates the first split of each dataset. Full evaluates all 816 outer splits. BeyondArena includes grouped and temporal splits. Both suites use the same TabKit [inference and timing rules](../README.md#compare-models-under-one-protocol).

## TabArena-Lite results

**TabArena v0.1, 16 December 2026.** Compare **Upstream** and **TabKit** on matched hardware. **Published** gives the leaderboard reference. Each cell reports **Elo ↑ / Fit s/1k ↓ / Infer s/1k ↓**. Rows follow the published default Elo in the [Lite snapshot](https://huggingface.co/spaces/TabArena/leaderboard/resolve/7b402dbd9e32a23e3f1cf463e7aef5a350469bf1/data/entrants_models/imputation_yes/splits_lite/tasks_all/datasets_all/website_leaderboard.csv).

| Variant | Published by TabArena | Upstream (RTX PRO 6000) | TabKit (RTX PRO 6000) |
|---|---:|---:|---:|
| Causilo-1.5 | 2132 / 1.10 / 0.274 | 2129.57 / 0.8982 / 0.24448 | 2129.57 / 1.3486 / 0.15420 |
| Kumo-Large | 2059 / 2.33 / 0.254 | 2059.55 / 2.4681 / 0.25402 | 2059.55 / 2.0300 / 0.17055 |
| Seldon | 1944 / 1.78 / 0.124 | 1943.34 / 1.5511 / 0.11464 | 1943.34 / 1.0375 / 0.07685 |
| Kumo-Medium | 1916 / 1.36 / 0.150 | 1916.52 / 1.3818 / 0.12978 | 1916.52 / 1.0089 / 0.07343 |
| TabPFN-3.5 | 1868 / 1.85 / 0.473 | 1867.61 / 1.0222 / 0.27638 | 1868.50 / 1.1553 / 0.13992 |
| Lattice | 1834 / 1.01 / 0.067 | 1834.25 / 0.8915 / 0.07741 | 1834.25 / 0.8247 / 0.05745 |
| Seldon-Mini | 1826 / 0.56 / 0.037 | 1824.46 / 0.4950 / 0.03594 | 1824.46 / 0.3487 / 0.02785 |
| Inpriora | 1816 / 1.05 / 0.063 | 1815.98 / 0.9823 / 0.05694 | 1816.73 / 0.8994 / 0.07970 |
| Kumo-Small | 1801 / 0.79 / 0.092 | 1801.60 / 0.8278 / 0.08783 | 1801.60 / 0.5804 / 0.04147 |
| TabPFN-3.5-Fast | 1794 / 0.73 / 0.153 | 1795.69 / 0.4923 / 0.09254 | 1796.12 / 0.4918 / 0.05026 |
| Lattice-tiny | 1688 / 0.51 / 0.039 | 1687.88 / 0.4477 / 0.03209 | 1687.61 / 0.4380 / 0.02757 |
| LightPFN-2 | 1609 / 0.28 / 0.027 | 1608.41 / 0.2373 / 0.02229 | 1608.41 / 0.3625 / 0.02836 |
| TabICLv2 | 1562 / 0.73 / 0.137 | 1562.36 / 0.8454 / 0.12642 | 1563.25 / 0.7230 / 0.05964 |
| LightPFN | 1411 / 0.24 / 0.019 | 1411.38 / 0.2244 / 0.01714 | 1411.55 / 0.2360 / 0.02136 |

All 14 TabKit variants scored within one Elo point of their upstream counterparts on the same GPU. TabKit had lower median inference time for **11 of 14** variants, lower median fit time for **10 of 14** and lower median end-to-end time for **10 of 14**.

- **Coverage.** Both implementations ran on 51 `r0f0` splits, with eight validation folds and a full refit per split. The leaderboard lists Kumo-Large as Kumo-Tabular.
- **Environment.** RTX PRO 6000, PyTorch 2.13.0+cu130 and Triton 3.7.1. We reran Lattice-tiny after fixing uncached column attention. The upstream column uses earlier runs of TabArena's adapters on the same GPU.
- **Execution.** TabKit ran each split in a fresh process. Each model started with an empty compilation cache shared across its splits. The refitted context was staged from CPU memory at prediction time. See [refit caches](#default-refit-caches).
- **Timing.** For each dataset, divide fit and inference seconds by the official mean training and test row counts, respectively, and multiply by 1,000. Add those two rates **within each dataset** for end-to-end time. Report the median of each measure over the 51 datasets. See [timing records](records.py).
- **Scoring.** For each upstream or TabKit run, replace the variant's default errors in the [pinned Lite snapshot](https://huggingface.co/spaces/TabArena/leaderboard/resolve/7b402dbd9e32a23e3f1cf463e7aef5a350469bf1/data/pages.sqlite) and recompute Elo and Improvability against the other 116 methods. Elo anchors `RandomForest (default)` at 1,000. Rounded public errors can shift recomputed Elo slightly.

### Quality versus time

The [TabArena time view](https://huggingface.co/spaces/TabArena/leaderboard?__theme=system&view=time) plots Improvability (%) against time on a log scale. **Lower and farther left is better.** The links show how many of the 14 models lie on each Pareto front.

| View | Published by TabArena | Upstream (RTX PRO 6000) | TabKit (RTX PRO 6000) |
|---|---:|---:|---:|
| Pareto Front, inference time | [7 models](results/tabarena-lite/published-inference.svg) | [7 models](results/tabarena-lite/upstream-inference.svg) | [6 models](results/tabarena-lite/tabkit-inference.svg) |
| Pareto Front, end-to-end time | [6 models](results/tabarena-lite/published-end-to-end.svg) | [6 models](results/tabarena-lite/upstream-end-to-end.svg) | [6 models](results/tabarena-lite/tabkit-end-to-end.svg) |
| Pareto Front, fit time | [6 models](results/tabarena-lite/published-fit.svg) | [6 models](results/tabarena-lite/upstream-fit.svg) | [6 models](results/tabarena-lite/tabkit-fit.svg) |

![TabArena-Lite inference on RTX PRO 6000. Seven variants are on the upstream Pareto front and six are on the TabKit front.](results/tabarena-lite/inference-comparison.svg)

The left panel shows the [upstream implementations](results/tabarena-lite/upstream-inference.svg) and the right panel shows [TabKit](results/tabarena-lite/tabkit-inference.svg). Both use the same GPU, 14 variants and axis scales. Purple markers trace each panel's Pareto front. The [published leaderboard](results/tabarena-lite/published-inference.svg) is a separate reference.

Run the [plotting script](results/plot_pareto.py) from the repository root to regenerate the comparison and the nine individual plots from the [plot data](results/tabarena-lite/points.csv).

```bash
python -m pip install matplotlib
python -m benchmarks.tabarena.results.plot_pareto
```

## BeyondArena Quickstart results

**16 December 2026.** We evaluated 14 variants on the same 40 Quickstart splits. The plots show 13 TabKit variants and 9 from the [BeyondArena snapshot](https://github.com/autogluon/tabarena/blob/ca1c1f815085e7f4fcc48200bc9279aadd105c50/packages/tabarena/src/tabarena/contexts/beyondarena/methods.py). LightPFN, Lattice-tiny, Lattice and Inpriora appear only in the TabKit panel. Both panels omit TabICLv2, which remains in the CSV and the quality calculation.

[Inference](results/beyondarena-quickstart/inference.svg) · [End-to-end](results/beyondarena-quickstart/end-to-end.svg) · [Fit](results/beyondarena-quickstart/fit.svg) · [Plot data](results/beyondarena-quickstart/points.csv)

![Quickstart inference fronts. Seldon-Mini, Seldon and Causilo-1.5 appear on both fronts. LightPFN-2 also appears on the published front. LightPFN, Kumo-Small, Inpriora and Kumo-Large also appear on the TabKit front.](results/beyondarena-quickstart/inference.svg)

- **Quality.** Both panels use the lowest available error on each split across 54 published methods and 14 TabKit runs. Improvability is the mean of `100 × (1 − best error / model error)` over the 40 splits. A model with zero error scores 0% on that split. Lower is better.
- **Time.** We report median seconds per 1,000 rows. For end-to-end time, we add the fit and inference rates on each split before taking the median. Published and TabKit runs used different environments.
- **TabKit runs.** All runs used an RTX PRO 6000, PyTorch 2.13.0+cu130 and Triton 3.7.1. We took the 40 matching splits for LightPFN and LightPFN-2 from BeyondArena-Lite and ran the other 12 variants directly on Quickstart.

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

Keep a separate directory for each run. With recovery enabled, `run_status.json` lists pending splits and `skipped_splits.jsonl` records individual failures. Check [scores and parameters](../README.md#read-the-results) and TabKit's `batch_sizes.jsonl` for actual batches and `torch_num_threads`.

## BeyondArena

Select `--arena beyondarena` to use [BeyondArena's tasks, preprocessing and validation](https://github.com/autogluon/tabarena/tree/main/examples/beyondarena). For model PRs, run [BeyondArena Quickstart](#beyondarena-quickstart) alongside TabArena-Lite.

| `--subset` | Datasets | Outer splits | Coverage |
|---|---:|---:|---|
| `quickstart` | 40 | 40 | Tiny, low-dimensional Lite tasks. 36 random and four grouped splits. No temporal splits. |
| `lite` | 142 | 142 | Default here. The first `r0f0` split of each dataset. |
| `core2k` | 142 | 2,000 | Official main leaderboard protocol with compute-weighted split allocation. |
| `all` | 142 | 3,722 | All available splits. |

Counts follow [TabArena b43f4990](https://github.com/autogluon/tabarena/blob/b43f4990856110825842ad238f8f0274f456ef21/examples/beyondarena/README.md). Lite has 103 random, 21 temporal and 18 grouped splits. Smaller tasks usually run five folds repeated five times. Others usually run eight folds once. The official protocol adapts validation to groups, time and class counts, then refits. The default fit budget is four hours per outer split.

### BeyondArena Quickstart

Run from the repository root with the [benchmark prerequisites](#run-a-benchmark). Replace `Kumo-Small` throughout with your registered name. Select `quickstart` explicitly because the default is `lite`. Preview the supported splits before downloading the data.

```bash
python -m pip install --upgrade pip
python -m pip install --all-releases autogluon.core,autogluon.tabular,data-foundry -e '.[kumo]' --group beyondarena-benchmark
CACHE_ROOT="$HOME/.cache/tabarena"
python -m benchmarks.tabarena.main --arena beyondarena --subset quickstart \
    --model Kumo-Small --list-datasets
python -m benchmarks.tabarena.main --arena beyondarena --subset quickstart \
    --model Kumo-Small --backend native --all-datasets \
    --cache-root "$CACHE_ROOT" --output results/quickstart-native
python -m benchmarks.tabarena.evaluate results/quickstart-native --cache-root "$CACHE_ROOT"
```

Check for an upstream adapter with `python -m benchmarks.tabarena.main --arena beyondarena --list-official-adapters Kumo-Small`. If available, install its dependencies and run the following commands on the same hardware with the same checkpoint. Otherwise, report the native run alone.

```bash
python -m benchmarks.tabarena.main --arena beyondarena --subset quickstart \
    --model Kumo-Small --backend official --all-datasets \
    --cache-root "$CACHE_ROOT" --output results/quickstart-upstream
python -m benchmarks.tabarena.evaluate results/quickstart-upstream --cache-root "$CACHE_ROOT"
python -m benchmarks.tabarena.compare results/quickstart-native results/quickstart-upstream \
    --output results/quickstart-paired.csv
```

Fill in the [Quickstart results table](../../.github/PULL_REQUEST_TEMPLATE/beyondarena-quickstart.md) from the local method row in each `leaderboard.csv`. Use `100 × improvability` for the percentage, `elo` for Elo and `median_time_train_s_per_1K` and `median_time_infer_s_per_1K` for timing. Record the baseline snapshot and method pool. A new run can have a different pool from the [published plots](#beyondarena-quickstart-results). Label results covering fewer than 40 splits.

### Other BeyondArena subsets

Use the same installation and cache settings to explore the broader Lite subset, including temporal splits.

```bash
python -m benchmarks.tabarena.main --arena beyondarena --subset lite --list-datasets
python -m benchmarks.tabarena.main --arena beyondarena --subset lite --filter temporal --list-datasets

python -m benchmarks.tabarena.main --arena beyondarena --subset lite \
    --model Kumo-Small --backend native --all-datasets \
    --cache-root "$CACHE_ROOT" --output results/beyond-kumo
python -m benchmarks.tabarena.evaluate results/beyond-kumo --cache-root "$CACHE_ROOT"
```

Use `--list-datasets` to preview the scope. `--all-datasets` runs every supported task in it. With no selection, the runner uses any of the [four example tasks](suites.py) that match the scope. Pass short or hashed names to `--datasets` or narrow the scope with `--filter temporal`.

The first run downloads Data Foundry tasks as needed. Text tasks use the official precomputed cache. `scores.csv` includes repeat, fold, split and actual validation fold count. The evaluator checks completeness and writes `leaderboard.csv` against baselines on the same splits. Report the subset alongside the scores.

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

[compare.py](compare.py) checks that the arena, TabArena subset, protocol, splits, metrics and row counts match. It writes errors, differences and timings by split. Report any `--exclude-dataset` exclusions.

[evaluate.py](evaluate.py) uses the pinned snapshot only for Lite and requires all 51 `r0f0` pairs. It writes `lite-summary.json` with the snapshot, method count, Elo and timings. See the [PR results template](../../.github/PULL_REQUEST_TEMPLATE/tabarena-lite.md).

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
