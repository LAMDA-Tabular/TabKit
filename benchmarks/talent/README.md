# TALENT fixed-split benchmarks

Evaluate TabKit models on fixed training, validation and test sets. [TALENT](https://github.com/LAMDA-Tabular/TALENT/tree/b6285a7da98ffac0585d69d8098d0521d9d8586a) loads the data, times each run and scores the predictions.

## Run the examples

Install the TALENT dependency group and the Kumo extra from the TabKit repository root. Preview the three example datasets offline.

```bash
python -m pip install --upgrade pip
python -m pip install -e '.[kumo]' --group talent-benchmark
python -m benchmarks.talent.main --list-datasets
```

By default, the runner looks for the data in a sibling TALENT checkout at `../TALENT/example_datasets`. If you store the [example datasets](https://github.com/LAMDA-Tabular/TALENT/tree/b6285a7da98ffac0585d69d8098d0521d9d8586a/example_datasets) elsewhere, pass the directory containing their folders to `--dataset-path`.

```bash
python -m benchmarks.talent.main --model Kumo-Small --output results/talent/examples
```

Repeat the command to resume. Use a fresh output directory after changing code, weights or data. See [shared inference options](../README.md#inference-options) for model settings.

## Evaluate an exported model

After [training Similarity](../../docs/develop-a-model.md#train-an-original-architecture), use the same installed plugin and export as in TabArena. The runner filters subsets by the exported task and rejects incompatible datasets selected explicitly.

```bash
tabkit benchmark --suite talent --plugin similarity --pretrained-dir results/similarity \
    --datasets mfeat-factors --output results/similarity-talent
```

## Choose a subset

The two [Tiny subsets](https://github.com/LAMDA-Tabular/TALENT/blob/b6285a7da98ffac0585d69d8098d0521d9d8586a/example_datasets/dataset_names.py) share only seven datasets. Report the exact subset.

| `--subset` | Binary | Multiclass | Regression | Total | Source |
|---|---:|---:|---:|---:|---|
| `examples` (default) | 1 | 1 | 1 | 3 | Bundled `bank`, `mfeat-factors` and `cpu_act` |
| `tiny-consistency` | 17 | 12 | 13 | 42 | `tiny_benchmark_consistency_old` |
| `tiny-diversity` | 18 | 12 | 12 | 42 | `tiny_benchmark_diversity_old` |
| `full` | 120 | 80 | 100 | 300 | `talent_dataset_names_241128` |

Check the [manifest](datasets.csv) for task types or pass individual IDs with `--datasets bank cpu_act`.

## Compare models

Download `dataset-latest.zip` from the [TALENT dataset repository](https://huggingface.co/datasets/LAMDA-Tabular/TALENT/tree/main) and replace `/path/to/data` with the extracted `data/` directory. Only load NumPy files you trust. Install the second model with `python -m pip install -e '.[lightpfn]'`.

```bash
python -m benchmarks.talent.main --model Kumo-Small --subset tiny-consistency \
    --dataset-path /path/to/data --output results/talent/kumo
python -m benchmarks.talent.main --model LightPFN-2 --subset tiny-consistency \
    --dataset-path /path/to/data --output results/talent/lightpfn
python -m benchmarks.talent.evaluate results/talent/{kumo,lightpfn} \
    --output results/talent/ranks.csv
```

The evaluator ranks models on shared datasets within each task. Lower average rank is better. Ties share the average rank. To include published baselines, add `--official-results ../TALENT/results`. This compares scores to four decimals and includes only baselines covering every selected dataset for that task.

## Scores and timing

| Stage | Protocol |
|---|---|
| Inputs | TALENT uses training means for missing numbers, fits ordinal codes on training data, marks categorical columns and standardizes regression targets. |
| Fit | Only training rows enter the context. By default, the runner uses one seed and selects the binary threshold using validation F1. |
| Test | Report accuracy or original-scale RMSE. Average times over seeds and normalize per 1,000 training or test rows. |

TALENT times `method.fit` and test `method.predict`, including processing and internal scoring. Test time excludes validation for threshold selection. The protocol skips cross-validation, full refit and reload.

Use `--seed-num N` for seeds 0 through N−1 on the same split. To match SDM's seed and threshold settings, pass `--seed-num 15 --no-tune-threshold`. Input processing can still differ.

Inspect `run.json` for settings, `scores.csv` for scores and `<dataset>/result.json` for individual seeds. If a dataset fails, check its `talent.log`. The runner finishes the queue and exits with a nonzero status.

## Use the Python API

The [adapter](../../src/tabkit/integrations/talent.py) registers `tabkit` in the current process only. Supply estimator options under `config["model"]`. This example assumes the sibling checkout.

```python
import TALENT
from tabkit.integrations.talent import register_talent_method

result = TALENT.run_from_dataset(
    register_talent_method(), "cpu_act", "../TALENT/example_datasets",
    config={"general": {"model_name": "Kumo-Small"}, "model": {"n_jobs": 8}},
    seed_num=1,
)
print(result.to_dict())
```
