# Benchmark tabular foundation models

Benchmark the same [estimators](../docs/inference.md) you use for prediction. Choose a protocol, then follow its setup instructions from the repository root.

| Suite | Data and evaluation | Get started |
|---|---|---|
| TabArena v0.1 | 51 datasets. Lite uses the first split of each dataset. Full covers all 816 outer splits. | [Run Lite](tabarena/README.md#run-a-benchmark) · [Run Full](tabarena/README.md#tabarena-full) · [Lite results](tabarena/README.md#tabarena-lite-results) |
| BeyondArena | Lite covers 142 random, temporal and grouped splits. Quickstart covers 40 random or grouped splits. | [Run Lite](tabarena/README.md#beyondarena-lite) · [Run Quickstart](tabarena/README.md#beyondarena-quickstart) · [Quickstart results](tabarena/README.md#beyondarena-quickstart-results) |
| TALENT | Fixed training, validation and test sets. Rank binary classification, multiclass classification and regression separately. | [Run the examples](talent/README.md#run-the-examples) · [Compare models](talent/README.md#compare-models) |

For learning curves during training, the [pretraining evaluation](../docs/develop-a-model.md#compare-against-random-forest) compares current weights to Random Forest using five-fold cross-validation on subsampled OpenML tasks. It reports ROC AUC or regression metrics. Use the suite commands above for leaderboard results.

## Compare models under one protocol

Keep the splits, hardware, software and warmup policy fixed. Use each model's default prediction recipe and report any changes to the context, preprocessing, ensemble or output aggregation.

For each outer split of TabArena Lite or Full, TabKit measures two stages.

| Stage | What the timer includes |
|---|---|
| Fit | Eight validation folds and a full refit, including construction of reusable context where supported |
| Inference | Prediction on the test rows, including any transfer of cached context from pinned CPU memory to the GPU |

Models can store [different context](tabarena/README.md#default-refit-caches). Kumo-Small stores layer inputs and recomputes keys and values during prediction. Kumo-Medium stores keys and values directly. Both pay for transfers during inference.

To compare implementations, read each **upstream → TabKit** pair for the same variant in the [RTX PRO 6000 results](tabarena/README.md#tabarena-lite-results). The published leaderboard is a separate reference.

## Inference options

Both runners accept `--model`, `--datasets`, `--weights-dir`, `--output` and [shared inference options](_inference.py). For example, add `--num-estimators 4 --rmsnorm-backend torch` to run Kumo-Small with four members and PyTorch RMSNorm. Check [model support](../docs/models.md) and run the command with `--help` for available overrides.

TabKit benchmarks default to `auto` for supported fused operators. On TabArena and BeyondArena, `--backend native` runs TabKit and `--backend official` runs the upstream adapter with its own settings.

## Read the results

Keep each run in a separate directory. Inspect `run.json` for the environment and protocol. TabArena writes model parameters to `experiments.yaml`. TALENT records them in `run.json` under `resolved_profile`.

Each row of `scores.csv` describes one split. Compare times and ranks within the same protocol.

TabArena and BeyondArena write cumulative seconds to `run_status.json`. The fields `fit_total_s` and `infer_total_s` sum the two raw time columns over completed splits. Check `completed` and `total` before comparing runs. The same totals appear in the evaluated method's `leaderboard.csv` row and in paired `lite-summary.json` results.

| Fields | Meaning |
|---|---|
| `time_train_s`, `time_infer_s` | Fit and prediction time in seconds |
| `fit_s_1k`, `infer_s_1k` | Seconds × 1,000 divided by the training or test row count, respectively |

TabArena and BeyondArena use each dataset's mean row counts. TALENT uses the fixed split's actual counts. See [TabArena scoring](tabarena/README.md#compare-and-score) or [TALENT scores and timing](talent/README.md#scores-and-timing).

## Context cache benchmark

To isolate cache costs, use [context_cache.py](context_cache.py) on a synthetic mixed-type table. This requires CUDA, a [model with movable context](../docs/models.md) and a local checkpoint for the selected task.

```bash
python -m benchmarks.context_cache Kumo-Small classification "$CHECKPOINT" --rows 512 --members 4
```

The JSON output reports cache construction, CPU offload and GPU prefetch in milliseconds per operation, memory usage and prediction differences after restoring the cache.
