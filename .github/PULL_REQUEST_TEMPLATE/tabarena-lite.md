## TabArena-Lite results

- **Model, size and trained weights** — Link the checkpoint or model card entry with the exact revision and filename for each task.
- **TabKit and TabArena revisions, baseline snapshot and method pool** —
- **Hardware, software, precision, CPU budget and warmup** —
- **Coverage** — List supported tasks, paired splits and reasons for exclusions or failures across the 51 `r0f0` splits.

| Implementation | Completed / applicable splits | Elo ↑ | Fit s/1k ↓ | Infer s/1k ↓ | Fit total (s) ↓ | Infer total (s) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| TabKit defaults | | | | | | |
| Upstream via TabArena adapter | | | | | | |

Report median s/1k and cumulative seconds with eight validation folds and full refit. Report Lite Elo only for 51/51 splits. For subsets, link split errors and times. Mark the upstream row N/A if no adapter exists.

**Reproduction** — Include commands, settings, protocol changes and links to each run's `scores.csv`, `experiments.yaml` and `run.json`. Link the paired CSV when available. Specify single-run scoring (`leaderboard.csv`) or fixed-snapshot replacement (`lite-summary.json`).
