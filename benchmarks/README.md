# Benchmark tabular foundation models

Benchmark the same [estimators](../docs/inference.md) you use for prediction. Choose a protocol, then follow its setup instructions from the repository root.

| Suite | Data and evaluation | Get started |
|---|---|---|
| TabArena v0.1 | 51 datasets. Lite uses the first split of each dataset. Full covers all 816 outer splits. | [Run Lite](tabarena/README.md#run-a-benchmark) · [Run Full](tabarena/README.md#tabarena-full) · [Lite results](tabarena/README.md#tabarena-lite-results) |
| BeyondArena | Lite covers 142 random, temporal and grouped splits. Quickstart covers 40 random or grouped splits. | [Run Lite](tabarena/README.md#beyondarena-lite) · [Run Quickstart](tabarena/README.md#beyondarena-quickstart) · [Quickstart results](tabarena/README.md#beyondarena-quickstart-results) |
| TALENT | Fixed training, validation and test sets. Rank binary classification, multiclass classification and regression separately. | [Run the examples](talent/README.md#run-the-examples) · [Compare models](talent/README.md#compare-models) |

To track learning curves, [compare checkpoints with Random Forest](../docs/develop-a-model.md#compare-against-random-forest) using five-fold cross-validation on subsampled OpenML tasks. The evaluation reports ROC AUC or regression metrics.

## Compare models under one protocol

Keep the splits, hardware, software and warmup policy fixed. Use each model's default prediction recipe and report any changes to the context, preprocessing, ensemble or output aggregation.

For each outer split of TabArena-Lite or TabArena Full, TabKit measures two stages.

| Stage | What the timer includes |
|---|---|
| Fit | Eight validation folds and a full refit, including construction of reusable context where supported |
| Inference | Prediction on the test rows, including any transfer of cached context from pinned CPU memory to the GPU |

[Cache contents](tabarena/README.md#default-refit-caches) depend on the model. Kumo-Small stores layer inputs and recomputes keys and values during prediction. Kumo-Medium stores keys and values directly.

For a [single fit per outer split](tabarena/README.md#single-fit-per-outer-split), pass `--no-cv` on TabArena or BeyondArena. This skips inner validation and keeps the model's ensemble. Compare timings only across runs with the same protocol.

The [RTX PRO 6000 results](tabarena/README.md#tabarena-lite-results) pair **upstream → TabKit** timings for each variant and list the published leaderboard separately.

## Inference options

Both runners accept `--model`, `--datasets`, `--weights-dir`, `--output` and [shared inference options](_inference.py). For example, add `--num-estimators 4 --rmsnorm-backend torch` to run Kumo-Small with four members and PyTorch RMSNorm. Check [model support](../docs/models.md) and run the command with `--help` for available overrides.

TabKit benchmarks default to `auto` for supported fused operators. On TabArena and BeyondArena, `--backend native` runs TabKit and `--backend official` runs the upstream adapter with its own settings.

## Read the results

Use a separate directory for each run. `run.json` records the environment and protocol. TabArena and BeyondArena save model parameters in `experiments.yaml`. TALENT saves them under `resolved_profile` in `run.json`.

Each row of `scores.csv` describes one split.

| Fields | Meaning |
|---|---|
| `time_train_s`, `time_infer_s` | Fit and prediction time in seconds |
| `fit_s_1k`, `infer_s_1k` | Seconds × 1,000 divided by the training or test row count, respectively |

TabArena and BeyondArena use each dataset's mean row counts. TALENT uses the fixed split's actual counts. See [TabArena scoring](tabarena/README.md#compare-and-score) or [TALENT scores and timing](talent/README.md#scores-and-timing).

For TabArena and BeyondArena, `run_status.json` tracks progress (`completed`, `total`) and cumulative seconds (`fit_total_s`, `infer_total_s`). Both totals appear in the evaluated model's `leaderboard.csv` row and in `lite-summary.json` for paired TabArena-Lite runs.

## Context cache benchmark

To isolate cache costs, use [context_cache.py](context_cache.py) on a synthetic mixed-type table. This requires CUDA, a [model with movable context](../docs/models.md) and a local checkpoint for the selected task.

```bash
python -m benchmarks.context_cache Kumo-Small classification "$CHECKPOINT" --rows 512 --members 4
```

The JSON output reports cache construction, CPU offload and GPU prefetch in milliseconds per operation, memory usage and prediction differences after restoring the cache.
