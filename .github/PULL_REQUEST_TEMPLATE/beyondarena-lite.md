## BeyondArena Lite results (optional)

- **Model, size and trained weights** — Link the checkpoint or model card entry with the exact revision and filename for each task.
- **TabKit and TabArena revisions, baseline snapshot and method pool** —
- **Hardware, software, precision, CPU budget and warmup** —
- **Coverage** — List supported tasks, paired splits and reasons for exclusions or failures across the 142 Lite splits (103 random, 21 temporal, 18 grouped).

| Implementation | Completed / applicable splits | Improvability (%) ↓ | Elo ↑ | Fit s/1k ↓ | Infer s/1k ↓ | Fit total (s) ↓ | Infer total (s) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| TabKit defaults | | | | | | | |
| Upstream via TabArena adapter | | | | | | | |

Use `--arena beyondarena --subset lite` with task-specific validation and refit. Report median s/1k and cumulative seconds. Multiply the `improvability` fraction in `leaderboard.csv` by 100. Label any subset and link split errors and timings. Mark the upstream row N/A if no adapter exists.

**Reproduction** — Include commands, settings and links to each run's `scores.csv`, `experiments.yaml`, `run.json` and `leaderboard.csv`. Link the paired CSV when available.
