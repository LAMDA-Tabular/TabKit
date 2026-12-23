# [Model family]

<!-- Copy to docs/model-cards/<family>.md and link it from the catalog. Replace the prompts and add rows for each variant. Complete the weight and evaluation sections before merge. -->

Describe what the model predicts, who should use it and what distinguishes it from related models.

## Model and weights

Give a download link or Hub ID for each trained checkpoint. Specify the exact revision and filename. For gated models, link the publisher's access instructions.

| TabKit name | Task | Parameters | Weight URL or Hub ID, revision and filename | Access and weight license |
|---|---|---:|---|---|
| | | | | |

- **Authors and provenance** — Name the developers. Link the TabKit implementation, paper and upstream code revision where applicable.
- **Architecture** — Describe how the model represents features, uses context rows and predicts queries. Give the dimensions, layers, heads and task-specific changes.
- **Capabilities and limits** — List supported feature types, missing values, row, column and class limits, outputs, caching and any fine-tuning support. Distinguish tested limits from architectural limits.

## Quickstart

Give the install command, any weight access steps and a runnable example. Adapt this classification example to the registered model and show the expected output.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import tabkit as tk

X, y = load_wine(return_X_y=True, as_frame=True)
X_train, X_test, y_train, _ = train_test_split(X, y, stratify=y, random_state=42)
model = tk.AutoModel.from_name("MODEL_NAME", task="classification")
model.fit(X_train, y_train)
print(model.predict(X_test.head()))
```

## Training and data

- **Data** — Identify datasets or synthetic priors, versions, sampling, preprocessing and usage terms. Describe checks for overlap with evaluation data and any known leakage risks.
- **Recipe** — Link the config and command for each training stage. Include the objective, optimizer, schedule, batch size, steps, seeds, hardware, compute budget and checkpoint selection rule. For upstream weights, cite the published recipe and flag unknowns.

## Evaluation

For every variant, report TabArena-Lite results using the [weights listed above](#model-and-weights). Omit the optional BeyondArena Lite row if you did not run it. Add separate rows for upstream comparisons when available. Link the run commands, settings, score files and baseline snapshot. Include the method pool, hardware, software versions, precision, ensemble size, warmup and cache settings.

| Suite | Variant / implementation | Completed / applicable splits | Elo ↑ | Improvability (%) ↓ | Fit s/1k ↓ | Infer s/1k ↓ | Fit total (s) ↓ | Infer total (s) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [TabArena-Lite](../../benchmarks/tabarena/README.md#run-a-benchmark) | | | | N/A | | | | |
| [BeyondArena Lite](../../benchmarks/tabarena/README.md#beyondarena-lite) (optional) | | | | | | | | |

Report median seconds per 1,000 rows and cumulative seconds across completed splits. Report TabArena-Lite Elo only for all 51 splits. Label partial BeyondArena Lite results against the full 142 splits. Explain exclusions and failures, link split-level results and note any missing upstream adapter. See the [model PR checklist](../../CONTRIBUTING.md#add-a-model).

## Limitations and responsible use

Describe observed failure cases, unsupported data or settings, potential biases and situations that require additional validation.

## License and citation

Link code and checkpoint licenses separately, credit third-party components and give the preferred citation or repository URL.
