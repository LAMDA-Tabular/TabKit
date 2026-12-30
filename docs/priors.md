# Online priors

A prior generates a stream of synthetic tables for pretraining. Use a single generator, draw groups from multiple generators, or change the distribution with a sequence of steps. The same stream works with any compatible [task head](pytorch.md) and [Trainer](trainer.md#use-an-online-prior).

| Source | What it generates | Installation |
|---|---|---|
| `gaussian` | Two clusters or a linear regression task with fresh coefficients per table | Base package |
| [`kumo`](develop-a-model.md#use-the-kumo-data-engine) | A structural causal model (SCM) with numerical and categorical features, missingness and task filters | `tfmkit[kumo-prior]` |
| [`tabiclv2`](develop-a-model.md#use-the-tabiclv2-data-engine) | TabICLv2 graph SCM tasks with the upstream numerical encoding | `tfmkit[tabicl-v2-prior]` |
| `mixture` | Groups drawn from registered sources with relative weights | Extras for the selected sources |

## Compose a task stream

The following example runs on CPU with the base package. It masks 5% of feature values on average and drops columns that are constant on the support rows. The processor then fits scaling statistics on the support rows and fills missing values with zero.

```python
import tabkit as tk

source = tk.GaussianPrior(
    num_rows=128, num_columns=12, support_fraction=0.75, seed=43, raw=True,
    steps=(
        {"name": "mask_features", "probability": 0.05},
        "drop_constant",
        {"name": "min_features", "count": 4},
    ),
)
table = next(iter(source))
processor = tk.TabProcessor(feature_scaling="standard", missing="zero")
episode = processor.encode(table, task=source.task)
print(episode.x.shape, episode.query_rows)
```

The generator first samples and splits a table according to its own recipe. Steps run in order on the resulting `TabTask`. With `raw=True`, iteration stops at that representation. With the default `raw=False`, the prior calls `default_processor().encode` once per table. Use [processing recipes](processing.md) for transformations that learn statistics to apply at prediction time.

| Step | Effect |
|---|---|
| `mask_features` | Set each support and query feature value to NaN independently with the given `probability`. |
| `drop_constant` | Keep columns that vary on the support rows. Reject a task with no remaining columns. |
| `shuffle_columns` | Apply one permutation to both splits and update categorical column indices. |
| `min_features` | Reject a task with fewer than `count` columns. |

These steps operate on the CPU tensors returned by the three built-in generators. Use `tk.list_prior_steps()` to see registered names. If a step rejects a table, the entire group is discarded so adjacent layouts stay aligned. After `max_attempts` consecutive rejected groups (default 100), sampling raises an error identifying the last rejecting step.

## Mix generators

Install both SCM engines with `python -m pip install 'tfmkit[kumo-prior,tabicl-v2-prior]'`. This example draws a group of four tables from Kumo with probability 0.7 and from TabICLv2 with probability 0.3. Only Kumo tasks get extra missing values. All tasks share the final column shuffle.

```python
import tabkit as tk

config = tk.PriorConfig("mixture", {
    "sources": [
        tk.PriorConfig("kumo", {
            "steps": [{"name": "mask_features", "probability": 0.03}],
        }),
        "tabiclv2",
    ],
    "weights": [7, 3],
    "num_rows": 128, "num_columns": 12, "group_size": 4,
    "steps": ["shuffle_columns"], "seed": 43, "raw": True,
})
config.save_pretrained("results/mixture")
source = tk.AutoPrior.from_pretrained("results/mixture")
table = next(iter(source))
```

`tk.MixturePrior` also accepts these options directly. You can reuse configurations loaded with `tk.PriorConfig.from_pretrained`. Each source must match the mixture's task. The mixture controls `group_size`, `seed` and `raw`. Sources can override the shared row, column and support ranges. They keep separate iterators, and each source advances only when selected. Omitting `weights` gives equal probabilities. Filtering after mixing can change the accepted proportions.

The mixture uses one processor across sources. Its default preserves categorical columns and missing values and standardizes features using observed support values. The [pretraining recipe](develop-a-model.md#compare-architectures-with-one-recipe) can supply a different processor.

From a checkout, try the [equal-weight example](../examples/training/recipes/mixture.json) with a small Kumo head. It draws two groups of four binary tasks per update.

```bash
PYTHONHASHSEED=0 python -m examples.training.pretrain --model kumo \
    --recipe examples/training/recipes/mixture.json --steps 5 --workers 2 --no-trackio
```

For checkpoint replay, keep generator versions, ranks and worker counts fixed. TabICL 2.2.1 iterates over a Python set of feature groups. Set the same `PYTHONHASHSEED` **before starting Python** for the initial run and every resumed run that uses this generator.

## Register a step

A step factory receives the options in its configuration and returns a callable. TabKit creates a fresh callable and a local PyTorch generator for each step on each iterator. Return a `TabTask` to continue or `None` to reject the group. This example adds noise to numeric query features to simulate measurement error.

```python
from dataclasses import dataclass, replace

import torch
import tabkit as tk

@dataclass
class QueryNoise:
    std: float

    def __call__(self, table, *, generator):
        x = table.x_query
        noise = torch.randn(x.shape, dtype=x.dtype, generator=generator)
        return replace(table, x_query=x + self.std * noise)

tk.register_prior_step("query_noise", QueryNoise)
source = tk.GaussianPrior(steps=({"name": "query_noise", "std": 0.1},), raw=True)
table = next(iter(source))
```

Recipes store names and JSON options. Register custom components before iteration in each process. The pretraining CLI loads explicitly selected `--plugin` packages in its sampling workers too.

## Replace a generator component

Override `build_generator()` to change one engine while reusing its grouping, filtering and task conversion. Kumo returns an SDM `SCMPrior`. TabICLv2 returns a `PriorDataset` with a `get_batch()` method.

```python
import tabkit as tk

class NormalRoots(tk.KumoPrior):
    def build_generator(self):
        from sdm.prior import NormalRootSampler

        scm = super().build_generator()
        scm.root_sampler = NormalRootSampler(mean=0.0, std=1.0)
        return scm

tk.register_prior("normal_roots", NormalRoots)
source = tk.AutoPrior.from_name("normal_roots", num_rows=128, seed=43)
```

For an entirely new sampling process, [register an online generator](trainer.md#register-a-generator) that yields raw tasks. Its `raw_tasks()` method supplies the input to the shared steps.
