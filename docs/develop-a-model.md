# Develop a model from scratch

Start with [`examples/pretrain.py`](../examples/pretrain.py). The file contains three small network configurations, three ways to generate training tables and a shared [Trainer](trainer.md). You can change the network and keep the data fixed, or change the task distribution and keep the network fixed. This walkthrough follows the small, runnable experiment format of [nanoTabPFN](https://github.com/automl/nanoTabPFN).

If you already have a checkpoint or an upstream implementation, see [Add a model](native-model-adaptation.md). To update a pretrained network on one table, see [Fine-tuning](finetuning.md).

To change just one stage of an existing network, try [GatedKumo](../examples/gated_kumo/README.md). This standalone plugin replaces the row encoder and uses the same training command as built-in models.

## Train a first model

Use Python 3.12+ and a BF16-capable GPU. Run these commands from the root of your [TabKit checkout](installation.md#install-from-source).

```bash
python -m pip install -e '.[kumo-prior,trackio]'
python -m examples.pretrain --device cuda --workers 4
trackio show --project tabkit
```

The [default recipe](../examples/recipes/kumo-stage1.json) uses the data distribution and optimization settings of [Kumo-Small stage 1](https://github.com/NVIDIA/structured-data-models/tree/b6ba860f5b0ae554e93fa677185f7c04e47fb028/train/kumo/tabular) with a **scaled-down Kumo** of 2,477,714 parameters and a 600-step budget. Each update uses 64 online classification tables of 1,024 rows. A full run processes 38,400 tables and saves the final weights under `results/pretrain/kumo-kumo/`. The example uses TabKit's query-weighted loss and local evaluation.

With one, two, four or eight ranks, the default microbatch is eight tables per device. Gradient accumulation uses eight, four, two or one microbatches respectively. Use `--gradient-accumulation-steps` to choose a different number. A four-GPU run can use the following command.

```bash
torchrun --standalone --nproc-per-node=4 -m examples.pretrain --device cuda --workers 4
```

`--workers` sets the number of CPU sampling processes per rank. Zero, the default, samples inline. Keep the worker count fixed to reproduce the data stream. With only the base package installed, run a quick CPU check with `python -m examples.pretrain --recipe examples/recipes/gaussian.json --steps 2 --no-trackio`.

Read the output in three stages.

1. **Step 0** measures query cross-entropy on a fixed validation batch before any updates.
2. **Training** draws fresh tables at each step. Every 120 updates the default run measures loss on the same eight validation tables drawn with a separate seed. These tables never contribute gradients. At the same checkpoints, the example compares the network to a random forest using five-fold cross-validation.
3. **Transfer** reloads the final checkpoint and calls `fit` and `predict` on a stratified split of scikit-learn's breast cancer dataset. Here `fit` supplies labeled rows with the network frozen. The last quarter of the real dataset is held out of all the learning-curve evaluations. This last check uses accuracy for classification or RMSE on the diabetes dataset for regression.

## Compare architectures with one recipe

The lightweight [Gaussian](../examples/recipes/gaussian.json), [Kumo SCM](../examples/recipes/kumo.json) and [TabICLv2 graph](../examples/recipes/tabiclv2.json) recipes specify the data and optimization budget independently of the model. Run the same file for each architecture. This example uses the Kumo generator and the three small networks.

```bash
python -m pip install -e '.[kumo-prior,tabpfn-v2-native,tabiclv2]'
for model in kumo tabpfn tabicl; do
    python -m examples.pretrain --model "$model" --recipe examples/recipes/kumo.json \
        --output "results/comparison/$model" --no-trackio
done
```

Each reference run requests 300 updates of eight binary tasks, 64 rows per table, eight input columns before filtering and 48 support rows. This gives 2,400 training tables and 38,400 query targets with full updates. The initialization seed is 42. Training uses seed 43 and eight held-out tables use seed 44. All models see the same validation tasks and Random Forest folds. Performance comparisons still need parameter counts, training time and hardware. A shared table budget can require different amounts of compute.

Use `--task regression` for the continuous version. `--steps`, `--batch-size` and other explicit flags override the recipe. With `--recipe` the example adjusts the per-device batch size for the world size, unless `--batch-size` is supplied. Changing accumulation changes the effective batch. Keep the same number of ranks, accumulation, seeds, group size and generator versions to replay the same data. The console prints the resulting global tables per update.

```python
import tabkit as tk

recipe = tk.PretrainingRecipe.load("examples/recipes/gaussian.json")
training, validation = recipe.datasets()
print(recipe.tables_per_step, recipe.training.max_steps)
```

The CLI calls `recipe.for_model(head)` before creating the streams. This resolves the processor, requests raw tasks and saves the effective settings in `recipe.json`. Each run also writes the following files.

| File | Purpose |
|---|---|
| `architecture.json` | Rebuild the network with fresh weights via `tk.TabArchitectureConfig.from_pretrained` |
| `prior_config.json` | Replay the task generator via `tk.AutoPrior.from_pretrained` |
| `processor_config.json` | Reuse support-fitted input settings via `tk.TabProcessor.from_pretrained` |
| `config.json`, `model.safetensors` | Load the trained head via the matching classification or regression factory |
| `inference_config.json` | Restore the table estimator and its ensemble with `tk.AutoModel.from_pretrained` |
| `run.json` | Inspect the model name, parameter count and global batch size |

Reuse the saved `recipe.json` with another `--model` and a fresh `--output`. The example loads registry entries from explicitly selected installed packages with `--plugin NAME`. See [register a generator](trainer.md#register-a-generator) for user-defined priors.

### Resume an interrupted run

```bash
python -m examples.pretrain --model kumo --steps 100 --save-steps 20 \
    --output results/experiment --no-trackio
python -m examples.pretrain --resume-from-checkpoint results/experiment/checkpoint-40 \
    --no-trackio
```

The second command recovers the model name, recipe and training state. Keep the run metadata alongside the checkpoint directories. Use the same launcher and device settings. The first 40 updates still count towards the original budget. To continue in another directory, add `--output`. The Random Forest callback restores the curve through the saved step. Trackio starts a new run with the resumed step numbers. For a fixed-budget comparison keep early stopping disabled. To select weights on synthetic validation loss, set `--early-stopping-patience 3`.

See [mixed precision and distributed training](trainer.md#mixed-precision-and-distributed-training) for `--bf16`, `--fp16`, `--gradient-accumulation-steps` and `torchrun`. See [checkpoint replay](trainer.md#save-and-restore-optimization-state) for data-source requirements.

## Choose an optimizer

The example defaults to [Muon + AdamW](trainer.md#combine-muon-and-adamw) with a peak learning rate of `0.0003`, 12 warmup updates and cosine decay to zero. The three lightweight comparison recipes use AdamW at a constant learning rate of `0.003`. The [optimizer registry](trainer.md#choose-an-optimizer) also includes fused AdamW, Adam, SGD, Adagrad and RMSprop. To try the hybrid optimizer with the small Gaussian recipe, run the following from the checkout.

```bash
python -m examples.pretrain --recipe examples/recipes/gaussian.json --optim muon_adamw --steps 100 --no-trackio
```

The optimizer works independently of `--model` and `--prior`. In this example, `--optim muon_adamw` selects Kumo's [stage 1 optimization settings](https://github.com/NVIDIA/structured-data-models/tree/5560e8ab8274ec941e16c68030109e5e531457f4/train/kumo/tabular) for the small model. The table sizes and step budget stay unchanged.

| Option | `adamw` | `muon_adamw` |
|---|---|---|
| `--lr` | 0.003 | 0.0003 |
| `--weight-decay` | 0.01 except biases and normalization parameters | 0.01 for decayed groups |
| `--grad-clip` | 1 | 10 |
| `--lr-scheduler-type` | constant | cosine |
| `--warmup-ratio` | 0 | 0.02 |
| `--lr-end-factor` | 0 | 0 |

Override these options to compare optimizers with the same learning rate and schedule. For example, pass `--lr 3e-4 --lr-scheduler-type constant --grad-clip 10` to both runs. Choose a separate `--output` directory for each run.

## Compare against Random Forest

The default `--eval-suite local` keeps the run small. It uses the development portion of one scikit-learn table. For the full [modded-nanoTabPFN](https://github.com/borawhocodess/modded-nanotabpfn/tree/17c3642ec1f4ce569ee81bbdbf8b36bb5a62feb1) task selection, install the pretraining extra and choose `--eval-suite tabarena`. OpenML downloads missing tasks on first use. Set `OPENML_CACHE_DIR` to reuse an existing OpenML cache root.

```bash
python -m pip install -e '.[pretrain]'
python -m examples.pretrain --model kumo --prior kumo --eval-suite tabarena \
    --steps 100 --eval-steps 20 --output results/pretrain/kumo-classification
python -m examples.pretrain --model kumo --prior kumo --eval-suite tabarena \
    --task regression --steps 100 --eval-steps 20 --output results/pretrain/kumo-regression
trackio show --project tabkit
```

| Suite task | Tables | Metric across tables |
|---|---:|---|
| Classification | 38 | Mean ROC AUC, macro one-vs-rest for multiclass |
| Regression | 13 | Mean R² and mean normalized RMSE |

The [evaluation code](../benchmarks/pretrain.py) samples at most 100 columns and 1,000 rows per dataset. Each table uses five shuffled folds, stratified for classification. `--eval-seed` defaults to 11 and is independent of the training seed. Within each fold, support rows determine constant columns, numerical means, category codes and modes. The model and a 100-tree scikit-learn random forest receive the same fold inputs. The model's own prediction recipe still applies. Forest predictions are computed once at setup. The model runs again at step zero, every `--eval-steps` updates and after the final update.

Predictions are pooled across folds before scoring each table. Normalized RMSE divides RMSE by the population standard deviation of that table's targets. Each dataset has equal weight. The default classification prior samples class budgets from two to ten. Use these curves to follow one training run. For official splits, Elo and timing, see the separate [TabArena-Lite benchmark](../benchmarks/tabarena/README.md).

### Inspect a run

Trackio records locally by default. Change `--project` or `--run-name` to organize runs. Use `--no-trackio` to disable it. Add `--log-jsonl` to write scalar metrics to `trainer_log.jsonl` alongside the benchmark CSV. The example evaluates the current weights and saves the final checkpoint. Model selection stays independent of these comparison scores.

| Trackio keys | Meaning |
|---|---|
| `train/loss`, `train/learning_rate`, `train/grad_norm` | Per-update loss, first optimizer group learning rate and gradient norm before clipping |
| `train/tables`, `train/seconds` | Cumulative training tables and time in optimization steps, excluding sampling and evaluation |
| `eval/loss` | Loss on the fixed synthetic validation batch |
| `model/*`, `rf/*`, `gap/*` | Mean model score, fitted RF score and model minus RF. Positive favors the model for ROC AUC and R². Negative favors it for normalized RMSE. |

The checkpoint directory also contains `evaluation.csv` with one row per dataset per check. Use a different `--output` for each run to preserve the files.

## Design a network

Start by changing one dimension in `model_config`. For instance, add one layer to Kumo's in-context learner. Keep the initialization seed and the stream of training tasks fixed to make comparisons easier.

```python
from dataclasses import replace

import torch
import tabkit as tk
from examples.pretrain import gaussian_tasks, model_config

torch.set_num_threads(1)
torch.manual_seed(42)
_, config = model_config("kumo")
config = replace(config, num_icl_layers=config.num_icl_layers + 1)
head = tk.AutoModelForTabClassification.from_config(config)
trainer = tk.Trainer(
    head,
    tk.TrainingArguments(max_steps=100, batch_size=8, learning_rate=0.003),
    train_dataset=gaussian_tasks("classification", seed=43),
)
trainer.train()
head.save_pretrained("results/pretrain/deeper-kumo")
```

### Train an original architecture

The [Similarity example](../examples/similarity/) lives entirely outside the built-in catalog. It learns a cell encoder, compares row embeddings and retrieves support labels. The same two methods implement joint training and cached prediction. Try either task without pretrained weights.

```bash
python -m examples.similarity --recipe examples/recipes/gaussian.json --steps 5 --no-trackio
python -m examples.similarity --recipe examples/recipes/gaussian.json --task regression --steps 5 --no-trackio
```

1. Copy the [configuration](../examples/similarity/configuration_similarity.py) and choose a unique `model_type`. Declare layer dimensions as dataclass fields so saved checkpoints carry them.
2. Write a [network](../examples/similarity/modeling_similarity.py). Use `tk.NumericalICLModel.forward(x, y)` for a joint pass or implement `encode_support` and `decode_query` on `tk.CachedNumericalICLModel`. Both inherit the training loss, fine-tuning interface, table preprocessing and checkpoint support. Put family-specific transformations in `processing_<family>.py` when needed.
3. [Register](../examples/similarity/__init__.py) the supported task heads with `tk.register_family` once in each process. The [entry point](../examples/similarity/__main__.py) supplies the registered name to the regular pretraining script. The script uses `tk.AutoConfig.for_model` for external families. No changes to the trainer, example CLI choices or built-in catalog are required.
4. Test gradients, fine-tuning, checkpoint reload and predictions with the [external model tests](../tests/test_pretraining_recipe.py). The registration also lets you use the usual estimator in another process.

```python
import tabkit as tk
from examples.similarity import register

register(cell_dim=8)
model = tk.AutoModel.from_name(
    "Similarity", task="classification", device="cpu", num_estimators=1,
    pretrained_dir="results/pretrain/Similarity-gaussian",
)
model.fit([[0., 0.], [0., 1.], [3., 3.], [3., 4.]], ["A", "A", "B", "B"])
print(model.predict_proba([[0.2, 0.3], [3.1, 3.5]]))
```

## Define a training task

The **prior** is the distribution of tables used for pretraining. For a simple example, the Gaussian recipe samples two clusters with a new direction in each table. The class of a point depends on that table's direction. The model must use its labeled support rows to learn which cluster corresponds to which class.

The example generates a raw `tk.TabTask` and uses a [shared processor](trainer.md#choose-the-processor-loss-and-decoder) to build one `tk.TabEpisode` per table. In the Gaussian recipe, each episode has 64 rows and eight columns. The [trainer](trainer.md) batches eight independent tables for each update.

| Episode field | Shape | Meaning |
|---|---|---|
| `x` | `[64, F]` | Support rows followed by queries, standardized with support statistics |
| `y_context` | `[48]` | Support labels passed to the network |
| `categorical` | `[F]` | Boolean mask for categorical features |
| `y_query` | `[16]` | Query labels used only in the loss |
| `classes` | Tuple | Class vocabulary in output order, empty for regression |

Implement `forward(x, y)` on the numerical head with batched features `[B, 64, F]` and support labels `[B, 48]`. Return logits `[B, 16, C]` or standardized means `[B, 16]`. The default `head.batch_loss` selects the valid class outputs per table. For regression, standardize the support and query targets using the support mean and standard deviation. For raw tables, supply [TabTask objects](trainer.md#train-on-independent-tasks) and let TabKit encode them.

## Swap the architecture

The following commands initialize scaled-down versions of TabKit's native networks from their configs. Each uses the same Gaussian task stream for a given seed and batch size. No publisher weights are loaded.

```bash
python -m pip install -e '.[tabpfn-v2-native,tabiclv2,kumo,trackio]'
python -m examples.pretrain --model tabpfn --recipe examples/recipes/gaussian.json
python -m examples.pretrain --model tabicl --recipe examples/recipes/gaussian.json
python -m examples.pretrain --model kumo --recipe examples/recipes/gaussian.json
```

Each family uses the same backbone configuration for classification and regression. The counts below include the task head.

| `--model` | Architecture | Classification | Regression |
|---|---|---:|---:|
| `tabpfn` | TabPFNv2 | 486,538 | 867,688 |
| `tabicl` | TabICLv2 | 2,580,210 | 3,084,687 |
| `kumo` | Kumo | 2,477,714 | 2,982,191 |

The classifiers keep ten outputs. Regression has more parameters because TabPFNv2 predicts 1,000 buckets and TabICLv2 and Kumo each predict 999 quantiles.

- **TabPFNv2** uses width 96, four heads and three transformer layers.
- **TabICLv2** uses width 64, two column blocks and two row blocks. **Kumo** uses cell width 64 and two embedding layers. Both use four readout tokens and four ICL layers with width 256 and four heads. The Kumo example sets `num_icl_heads=4` explicitly. Leaving it unset uses the published size preset.

The names in `model_config` select the corresponding table estimators when reloading. The saved config determines the actual network dimensions. All three recipes support binary classification and regression. Pass `--task regression` to predict a continuous target and check transfer on the diabetes dataset. A short run on these tasks gives no estimate of the released models' quality.

## Use the Kumo data engine

Install the optional extra once. It supplies the underlying SCM primitives from `structured-data-models`. TabKit includes the [sampling recipe](../src/tabkit/prior/_kumo_recipe.py) and [loader](../src/tabkit/prior/_kumo_loader.py), so a separate SDM checkout is unnecessary.

```bash
python -m pip install -e '.[kumo-prior,trackio,tabiclv2]'
python -m examples.pretrain --model kumo --prior kumo --steps 100 --batch-size 8
python -m examples.pretrain --model tabicl --prior kumo --task regression --steps 20
```

`--model` selects the network. `--prior` selects the distribution of training tasks independently. The built-in priors generate tables on the local CPU. You can also [mix generators and configure task filters](priors.md#mix-generators). Use [KumoPrior with Trainer](trainer.md#use-an-online-prior) for a custom training run.

`tk.KumoPrior` adapts [NVIDIA's Kumo recipe](https://github.com/NVIDIA/structured-data-models/tree/5560e8ab8274ec941e16c68030109e5e531457f4/train/kumo/tabular). The following parameters accept fixed values or `(low, high)` pairs.

| Parameter | Default stage 1 example | Lightweight `kumo.json` |
|---|---|---|
| `num_rows` | 1,024 | 64 |
| `num_columns` | 2–100 | 8 |
| `num_classes` | 2–10 | 2 |
| `support_fraction` | 0.3–0.9 | 0.75 |

For regression, set `task="regression"` and omit `num_classes`. The sampler drops constant columns, can reject unlearnable tasks and returns unpadded tables. `group_size` controls how many consecutive tables share a sampled layout. `TrainingArguments.batch_size` controls the number of tables in a per-device microbatch. The example sets both to eight. The stage 1 recipe sets `keep_trivial_prob=0` and disables relabeling, coarsening, high-cardinality recoding, near-empty and latent-driver missingness, softmax argmax and heavy-tailed regression target warping.

`tk.KumoPrior` preserves the categorical mask and missing values by default. When a recipe omits `processor`, the CLI follows the prior’s recommended processor and fills missing values with zero after scaling for heads that lack `supports_missing_values`. The Kumo head declares this capability. An explicit processor takes precedence. The lightweight comparison recipe sets `missing="zero"` for every architecture. To vary the generator, pass probability overrides such as `prior_options={"mcar_missingness_prob": 0.1}`. Keep the seed, task settings and group size fixed when comparing architectures.

## Use the TabICLv2 data engine

Install `.[tabiclv2-prior]` for the generator alone or `.[pretrain]` for both SCM engines, Trackio and OpenML. The following commands train Kumo and TabICLv2 on fresh tables drawn from the same graph prior.

```bash
python -m pip install -e '.[tabiclv2-prior,trackio,tabiclv2]'
python -m examples.pretrain --model kumo --prior tabiclv2 --steps 20 --batch-size 4
python -m examples.pretrain --model tabicl --prior tabiclv2 --steps 20 --batch-size 4
python -m examples.pretrain --model tabicl --prior tabiclv2 --task regression --steps 20
```

`tk.TabICLV2Prior` calls [TabICL 2.2.1's PriorDataset](https://github.com/soda-inria/tabicl/tree/v2.2.1/src/tabicl/prior) with `prior_type="graph_scm"` on CPU. It uses the graph and dataset predictability filters from the upstream [classification](https://github.com/soda-inria/tabicl/blob/v2.2.1/scripts/train_v2_clf_stage1.sh) and [regression](https://github.com/soda-inria/tabicl/blob/v2.2.1/scripts/train_v2_reg_stage1.sh) scripts. The optional extra includes XGBoost because the upstream prior module imports it. Native TabICLv2 inference needs only the separate `tabiclv2` model extra. For [replay across Python processes](priors.md#mix-generators), set `PYTHONHASHSEED=0` before launching training and resuming.

| Parameter | Stage 1 defaults | Pretraining example |
|---|---|---|
| `num_rows` | 1,024 | 64 |
| `num_columns` | 1–100 | 8 |
| `max_classes` | 10 | 2 |
| `support_fraction` | 0.3–0.9 | 0.75 |
| `group_size` | 4 | Same as `--batch-size` |

Each group shares the requested dimensions and split. The generator samples a class budget between two and `max_classes` per classification table. Omit `max_classes` for regression. For larger tables, a pair such as `num_rows=(400, 10240)` samples log-uniformly as in stage 2. Use `support_fraction=(0.79, 0.81)` and `group_size=1` for that stage's split and grouping.

The upstream generator encodes and shuffles features, clips outliers and scales the synthetic table before splitting. It returns active widths without a categorical mask. TabKit strips padding, treats all encoded features as numerical and rescales features and regression targets using the support rows. Classification IDs are mapped to contiguous indices in the support vocabulary. Use the resulting stream with [Trainer](trainer.md#use-an-online-prior) just like Kumo tasks.

## Reload and predict

Start a fresh Python process after the default run. The export supplies the model name, reduced dimensions, trained weights and table recipe. For an external model, load its installed plugin first.

```python
import tabkit as tk

model = tk.AutoModel.from_pretrained("results/pretrain/kumo-kumo", device="cpu")
model.set_params(num_estimators=1)
model.fit([[0., 0.], [0., 1.], [3., 3.], [3., 4.]], ["A", "A", "B", "B"])
print(model.predict_proba([[0.2, 0.3], [3.1, 3.5]]))
```

For direct PyTorch access, use `head = tk.AutoModelForTabClassification.from_pretrained(path)`. Then `head.forward_episode(table)` applies the saved training processor and decoder. See [reusing processing policies](trainer.md#save-and-reuse-the-processor) and [multi-stage pretraining](trainer.md#train-in-stages). Save separate runs with `--output` to avoid replacing an earlier checkpoint. Use `--save-steps` to write separate [training checkpoints](#resume-an-interrupted-run).

## Check an original model

- Overfit one small batch, verify finite gradients and confirm that parameters change. Then test on independently sampled tables. Run `python -m pytest -q tests/test_pretrain.py` with the [test dependencies](../CONTRIBUTING.md#local-checks).
- Verify class ordering, query order and equal predictions before and after reloading. Test cached and joint paths together if your model supports caching.
- Record the data generator revision, seed, architecture, optimization settings and training budget. Compare against baselines on held-out datasets with the same splits and hardware.
- For early feedback, open an [Original model issue](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=original-model.yml). If your implementation is ready, follow the [catalog and packaging steps](native-model-adaptation.md#add-a-built-in-family) and submit a PR directly.
- Before merge, release the trained weights for each proposed variant. Include the download link, revision, license, access instructions and a prediction example in the [model card](model-cards/TEMPLATE.md).
- Evaluate those checkpoints on [TabArena-Lite](../benchmarks/tabarena/README.md#run-a-benchmark). Include TabKit results and split coverage in the [PR table](../.github/PULL_REQUEST_TEMPLATE/tabarena-lite.md). Mark missing upstream adapters N/A. You can also report [BeyondArena Lite](../benchmarks/tabarena/README.md#beyondarena-lite) results.
