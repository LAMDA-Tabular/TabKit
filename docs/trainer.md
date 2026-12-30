# Train a task head

Use `tk.Trainer` to update a PyTorch task head on a collection or stream of tables. [Pretraining](develop-a-model.md) starts with a randomly initialized head. [Fine-tuning](finetuning.md) starts with existing weights. Both paths use the same optimization loop. For fine-tuning on a single table, `head.finetune(X, y)` also prepares the splits and selects weights by validation accuracy or RMSE.

## Train on independent tasks

Each `TabTask` contains a labeled support set, query features and query targets. A **batch** here counts tables, not rows. The following CPU example trains a small Kumo architecture on synthetic tasks using only the base installation.

```python
import numpy as np
import torch
import tabkit as tk

torch.set_num_threads(1)
torch.manual_seed(42)
rng = np.random.default_rng(42)

def task():
    x = rng.normal(size=(64, 6))
    y = (x @ rng.normal(size=6) > 0).astype(int)
    y[1] = 1 - y[0]  # Include both classes in support.
    return tk.TabTask(x[:48], y[:48], x[48:], y_query=y[48:])

config = tk.KumoConfig(
    cell_channels=64, icl_channels=256, num_icl_heads=4, num_readout_tokens=4,
    num_embedding_layers=2, num_icl_layers=4,
)
head = tk.AutoModelForTabClassification.from_config(config)
trainer = tk.Trainer(
    model=head,
    args=tk.TrainingArguments(
        epochs=3, batch_size=4, learning_rate=0.001, load_best_model_at_end=True,
    ),
    train_dataset=[task() for _ in range(16)],
    eval_dataset=[task() for _ in range(4)],
)
history = trainer.train()
print(history.steps, history.validation, history.best_step)
head.save_pretrained("results/pretrain/linear-tasks")
```

Each epoch has four updates. The trainer scores the initial model and each epoch, then restores the lowest validation loss. Ties favor earlier weights. Use `trainer.evaluate()` to score the current weights.

## Predict and compute metrics

Use a finite set of tables. By default, `Trainer.predict()` runs a single member per table with the same support-only encoding as training. It accepts unlabeled queries. A trainer for prediction or evaluation needs no training dataset.

```python
def accuracy(result: tk.EvalPrediction):
    scores, labels = result
    correct = [s.argmax(-1) == y for s, y in zip(scores, labels, strict=True)]
    return {"accuracy": torch.cat(correct).float().mean()}

held_out = [task() for _ in range(4)]
scorer = tk.Trainer(head, compute_metrics=accuracy)
print(scorer.evaluate(held_out))  # eval/loss and eval/accuracy
output = scorer.predict(held_out)
print(output.metrics)             # test/loss and test/accuracy
print(output.classes[0], output.predictions[0].shape)

first = held_out[0]
query = tk.TabTask(first.x_context, first.y_context, first.x_query)
unlabeled = scorer.predict([query])
print(unlabeled.predictions[0].argmax(-1))
```

`PredictionOutput.predictions` contains one detached CPU tensor per table in input order. Query counts and class counts may vary. For classification, each column corresponds to one entry in that table's `classes` tuple. The example compares encoded IDs and weights each query row equally. To weight each table equally, average each table's accuracy first.

By default, regression `kind` identifies the raw head output, such as `mean`, `quantiles` or `bucket_logits`. Both the scores and `label_ids` use the episode's target coordinates. For raw tasks, targets are standardized with support statistics. Set `output_decoder=tk.TabOutputDecoder()` to obtain point predictions and metric labels in original units when the episode has support statistics. The [estimator](inference.md) applies the full family recipe for released checkpoints.

- Supply `y_query` for every table or omit it for the entire prediction set. Without labels, `label_ids` is `None`, `metrics` is empty and `compute_metrics` is skipped.
- For labeled data, `compute_metrics` runs once on the complete set and returns a dictionary of finite scalars. The built-in loss and predictions share one forward. Override `Trainer.prediction_step(batch)` to return a custom loss and episode scores together.
- `evaluate()` returns the metric dictionary when using `compute_metrics`. With just a loss or `eval_fn`, it returns the scalar score and streams evaluation without storing predictions. Use `return_metrics=True` for a dictionary in both cases. Both methods accept `metric_key_prefix`, for example `"holdout"`.
- To select weights by accuracy, pass `compute_metrics=accuracy` to `Trainer` and set `metric_for_best_model="accuracy"`, `greater_is_better=True` and `load_best_model_at_end=True` in `TrainingArguments`. Early stopping, `TrainResult.validation` and plateau schedulers use that same score. By default the trainer minimizes loss or the custom `eval_fn` score and maximizes other named metrics. Set `greater_is_better=False` for an error such as RMSE.

### Validate with the inference recipe

Pass `inference_recipe=estimator.recipe` to score the current weights with the same support selection, preprocessing, ensemble and output settings you will use after training. The example reuses the small Kumo head and held-out tables above.

```python
recipe = tk.AutoModel.from_name(
    "Kumo-Small", task="classification", num_estimators=4, random_state=42,
    postprocessing={"temperature": 1.2},
).recipe
trainer = tk.Trainer(
    head, inference_recipe=recipe, eval_dataset=held_out, compute_metrics=accuracy,
)
print(trainer.evaluate())
predictions = trainer.predict(held_out)
trainer.save_model("results/kumo")

model = tk.AutoModel.from_pretrained("results/kumo")
table = held_out[0]
model.fit(table.x_context, table.y_context, categorical_columns=table.categorical_columns)
np.testing.assert_allclose(
    model.predict_proba(table.x_query), predictions.predictions[0].numpy(), rtol=1e-5, atol=1e-6,
)
```

- Use raw `TabTask` inputs for validation and prediction. The trainer fits a fresh estimator for each table on the head's device, using an isolated copy of the current weights. The recipe must match the variant and task. Weight paths in the recipe are ignored.
- Training still uses the selected processor, collator and loss. Estimator evaluation bypasses those hooks and the episode decoder. It reports query-weighted log loss for classification probabilities or mean squared error for regression predictions in original units. Use `compute_metrics` and `metric_for_best_model` to select a different score.
- The exported head retains this recipe. Load it with the task-specific factory and pass it to `Trainer` to reuse the recipe automatically. Pass `inference_recipe=None` to return to single-member evaluation. For lower memory use during training, reserve full estimator evaluation for selected checkpoints.

## Choose a data source

Use one representation per batch. The trainer only consumes the source. Sampling, seeding and support/query splits belong to the source.

| Dataset yields | When to use it | Batching |
|---|---|---|
| `tk.TabTask` | Raw tables, including mixed columns and string labels | `TabBatch.from_tasks` fits the encodings on support rows |
| `tk.TabEpisode` | Already encoded and normalized tensors, including [KumoPrior](develop-a-model.md#use-the-kumo-data-engine) and [TabICLV2Prior](develop-a-model.md#use-the-tabiclv2-data-engine) | Episodes keep their categorical masks and class order |
| `tk.TabBatch` | [Encoded tensor batches](pytorch.md#batch-independent-tables) or `tk.training_batches` | One microbatch per item. Leave `batch_size=1` |

Tables can have different shapes. The head groups compatible shapes for the forward pass. The default `head.batch_loss` averages over query rows and passes only support labels to the network. Classification uses class IDs in the range of the episode's vocabulary. Regression uses the head's mean, quantile or bucket objective.

For finite data, supply a repeatable iterable or a function `train_dataset(epoch)` that creates a fresh iterator for each zero-based epoch. For an infinite stream, set `max_steps`. This overrides `epochs` and counts successful optimizer updates. A finite source that ends early must be repeatable to fill the budget. A one-shot generator works for a single pass.

### Customize batching

`tk.TabDataCollator(task=head.task, processing_class=processor)` handles the three input types above. It also works as a PyTorch DataLoader's `collate_fn`. To unpack your own records, pass a callable as `Trainer(data_collator=...)`. It receives each group of source records, including a short final group, during training, evaluation and prediction. Return a nonempty `TabBatch` for the head's task.

```python
processor = tk.TabProcessor(feature_scaling="standard")
collate = tk.TabDataCollator(task=head.task, processing_class=processor)

def collate_records(records):
    return collate(record["table"] for record in records)

trainer = tk.Trainer(
    head, tk.TrainingArguments(batch_size=2),
    train_dataset=[{"table": task()} for _ in range(5)],
    data_collator=collate_records, processing_class=processor,
)
```

A custom collator owns the conversion. The trainer keeps the explicit processor for export and never applies it to the resulting batch a second time.

## Use an online prior

A prior generates independent support and query tasks online. `tk.list_priors()` lists the available constructors. `gaussian` only needs the base package. Install `tfmkit[kumo-prior]` for [Kumo](develop-a-model.md#use-the-kumo-data-engine) or `tfmkit[tabicl-v2-prior]` for [TabICLv2](develop-a-model.md#use-the-tabiclv2-data-engine). Optional engines load on first iteration.

```python
from itertools import islice

config = tk.PriorConfig("gaussian", {
    "task": "classification", "num_rows": (48, 64), "num_columns": 8,
    "support_fraction": 0.75, "group_size": 4, "seed": 43, "raw": True,
})
config.save_pretrained("results/stream")
source = tk.AutoPrior.from_pretrained("results/stream")
validation = list(islice(tk.AutoPrior.from_config(config, seed=44), 4))
trainer = tk.Trainer(
    head,
    tk.TrainingArguments(max_steps=20, batch_size=4, learning_rate=0.003, eval_steps=5),
    train_dataset=source,
    eval_dataset=validation,
    processing_class=source.default_processor(),
    compute_loss_func=tk.TabLoss.for_model(head),
    output_decoder=tk.TabOutputDecoder(),
    compute_metrics=accuracy,
)
history = trainer.train()
print(history.validation_steps, history.validation)
```

`tk.AutoPrior.from_name("kumo", num_classes=2, seed=43)` builds the engine directly. `prior_config.json` stores the name and constructor arguments. A fresh iterator replays the seed. Give validation its own seed. For parallel CPU sampling, use `torch.utils.data.DataLoader(source, batch_size=None, num_workers=2)` and keep the worker count fixed.

Use [prior steps and mixtures](priors.md) to combine generators, add missing values or filter tasks before encoding. The built-in priors default to encoded `TabEpisode` objects. With `raw=True`, each returns a `TabTask` after the generator's own sampling, distribution transforms, filtering and split. Kumo retains synthetic missingness and categorical values. TabICLv2 retains the upstream graph prior's numerical encoding and feature permutations. The [processor](#choose-the-processor-loss-and-decoder) handles subsequent support-fitted transforms. To replay the default encoding, pass `processing_class=source.default_processor()` as above.

### Register a generator

Subclass `tk.OnlinePrior` and implement `raw_tasks()` yielding `tk.TabTask` objects. Optionally override `default_processor()` for the encoded stream. A generator that already prepares episodes can implement `__iter__` directly. Keep sampling reproducible, use local random generators and isolate worker seeds. An existing prior can also supply the sampling code for a new distribution.

```python
from dataclasses import dataclass

@dataclass(kw_only=True)
class WidePrior(tk.GaussianPrior):
    num_columns: int = 32
    num_rows: int = 128

tk.register_prior("wide", WidePrior)
wide = tk.AutoPrior.from_name("wide", seed=43)
```

Register the name once per process before loading its configuration. A custom finite source needs only the iterable or epoch factory interface. See [matched pretraining runs](develop-a-model.md#compare-architectures-with-one-recipe) to reuse the same generator across models.

## Choose the processor, loss and decoder

Each component can change independently. This example reuses the classifier and accuracy function above and runs on CPU.

```python
architecture = head.config.to_architecture_config()
fresh = tk.AutoModelForTabClassification.from_config(architecture)
processor = tk.TabProcessor(feature_scaling="standard", missing="median")
decoder = tk.TabOutputDecoder(temperature=1.2)
source = tk.GaussianPrior(raw=True, seed=43)
trainer = tk.Trainer(
    model=fresh,
    args=tk.TrainingArguments(max_steps=2, batch_size=4),
    train_dataset=source,
    processing_class=processor,
    compute_loss_func=tk.TabLoss("cross_entropy"),
    output_decoder=decoder,
    compute_metrics=accuracy,
)
trainer.train()
table = next(iter(tk.GaussianPrior(raw=True, seed=44)))
print(trainer.predict([table]).metrics)
prediction = fresh.eval().forward_episode(
    table, processing_class=processor, output_decoder=decoder
)
print(prediction.classes, prediction.probabilities.shape)
```

### Build a fresh network

`TabArchitectureConfig` contains the family, task and network parameters. Save a design with `architecture.save_pretrained(path)` and reload it with `tk.TabArchitectureConfig.from_pretrained(path)`. Use `architecture.to_config(**options)` to add table and execution settings. For a custom flat configuration, declare the network fields in `architecture_fields`.

### Encode raw tasks

Call `processor.encode(table, task=head.task)` for one episode or `processor(tables, task=head.task)` for a batch. The trainer passes raw tasks through this hook. Encoded episodes and batches go straight to the head.

Registered `feature_steps` run first. The default processor fits medians, category vocabularies and regression target statistics on support rows. Use `categorical_encoding="preserve"` for tensors with numerical category codes. Scaling and clipping then include those columns and preserve their mask. Use `missing="zero"` to fill after scaling. The optional `preprocessing` configuration selects additional numerical views.

### Customize the objective

| Interface | Behavior |
|---|---|
| `TabLoss.for_model(head)` | Select the native objective. |
| `TabLoss(name)` | Choose `cross_entropy`, `mse`, `pinball` or `bucket_cross_entropy`. Pass `grid=` for custom quantile levels or bucket borders. |
| `TabLoss(row_fn)` | Call `row_fn(scores, targets)` once per table, then average its per-query losses across the batch. |
| `compute_loss_func(outputs, batch)` | Receive raw tensors in episode order and return a scalar floating tensor. Read labels from `batch.episodes[i].y_query` and move them to the score device as needed. |

### Decode predictions

`TabOutputDecoder` converts logits to probabilities and regression scores to means. It integrates quantiles on their declared grid with constant tails and uses the model borders for bucket logits. Set `original_units=False` to keep model units. Batches created with `from_tensors` lack the support statistics needed to invert scaling.

A custom decoder implements two methods. `decoder(output, episode)` receives the support vocabulary and an episode with `y_query=None`. For labeled evaluation, `decoder.decode_target(episode)` receives the complete episode to put metric labels in the same units as predictions. Loss computation always uses raw scores.

### Save and reuse the processor

Use `ProcessingRecipe.for_episode()` to share feature steps, numerical views, [built-in regression transforms](processing.md#regression-targets), class pooling, temperature and final output steps with an estimator. This creates a single-member input processor and an output decoder. Use `decoder.pool(outputs, episodes)` to align and pool several episode outputs. Family-specific member schedules, custom NumPy target transforms and custom quantile tails require an estimator.

```python
recipe = tk.ProcessingRecipe(
    features={"transforms": ["identity"]},
    output={"temperature": 1.5, "average_logits": True},
)
processor, decoder = recipe.for_episode(seed=42)
trainer = tk.Trainer(head, processing_class=processor, output_decoder=decoder)
path = trainer.save_model("results/linear/head")
loaded = tk.AutoModelForTabClassification.from_pretrained(path)
prediction = loaded.forward_episode(table)
assert tk.Trainer(loaded).predict([table]).kind == "probabilities"
raw = loaded.forward_episode(table, output_decoder=None)
```

`Trainer`, `forward_episode` and `finetune` inherit the saved policies. Pass an explicit replacement or `None` to override either one. `forward_tables` and the default `forward_batch` return raw scores. An estimator's `fit` and `predict` still follow its own family recipe, including any calibration, caching and ensemble schedule.

Only built-in `TabProcessor` and `TabOutputDecoder` policies are portable. For arbitrary hooks, export the underlying weights with `head.save_pretrained(path, processing_class=None, output_decoder=None)` and recreate the hooks in code. Training checkpoints validate built-in settings and compare custom hooks by qualified name.

## Choose an optimizer

`tk.list_optimizers()` lists the names available to `TrainingArguments.optim`, `head.finetune(optim=...)` and the examples' `--optim` option. The [optimizer registry](../src/tabkit/trainer_optimizer.py) selects a PyTorch class or a factory that can inspect the whole model. Move the model to its training device and freeze any layers before creating the optimizer.

| Name | Implementation |
|---|---|
| `adamw` (default), `adamw_torch` | PyTorch AdamW |
| `adamw_torch_fused` | PyTorch AdamW with `fused=True` |
| `adam`, `sgd`, `adagrad`, `rmsprop` | Corresponding PyTorch optimizer |
| `muon_adamw` | [Kumo's hybrid optimizer](#combine-muon-and-adamw) |

The standard groups exclude biases and normalization parameters from weight decay. Override `Trainer.get_decay_parameter_names(model)` to change this rule. For Adam and AdamW, use `adam_beta1`, `adam_beta2` and `adam_epsilon`. Extra optimizer options go in `optim_args`.

```python
args = tk.TrainingArguments(
    optim="sgd", optim_args={"momentum": 0.9}, learning_rate=0.01,
    max_steps=100, lr_scheduler_type="linear", warmup_steps=5,
)
trainer = tk.Trainer(head, args, train_dataset=stream)
```

To supply an optimizer yourself, leave `optim` at its default and choose one of the following arguments to `Trainer`.

| Argument | Behavior |
|---|---|
| `optimizer=opt` | Use the existing optimizer and create the schedule from the training arguments. |
| `optimizers=(opt, scheduler)` | Use a prepared optimizer and its scheduler. A `ReduceLROnPlateau` scheduler receives the validation score after each evaluation following an update. |
| `optimizer_cls_and_kwargs=(torch.optim.SGD, {"lr": 0.01})` | Create the optimizer when training starts, using the standard parameter groups and the supplied keyword arguments. |

A factory receives the entire model and owns its parameter grouping. You can pass it directly through `optimizer_cls_and_kwargs` or register it once per process for reuse by name.

```python
def momentum_sgd(model, *, lr, weight_decay):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)

tk.register_optimizer("momentum_sgd", momentum_sgd)
args = tk.TrainingArguments(optim="momentum_sgd", learning_rate=0.01, max_steps=100)
trainer = tk.Trainer(head, args, train_dataset=stream)
```

For a custom training policy, subclass `Trainer` and override `create_optimizer()`, `create_scheduler(num_training_steps)` or `create_optimizer_and_scheduler(num_training_steps)`. These methods set `trainer.optimizer` and `trainer.lr_scheduler`. Calling the default methods again reuses the same instances.

## Combine Muon and AdamW

Set `optim="muon_adamw"` to use the [Kumo optimizer split](https://github.com/NVIDIA/structured-data-models/blob/5560e8ab8274ec941e16c68030109e5e531457f4/train/kumo/tabular/optim.py) with any training stream. The following example uses the first stage's peak learning rate, clipping and cosine schedule with a short step budget. It reuses the head and stream from the previous example.

```python
args = tk.TrainingArguments(
    max_steps=100, batch_size=4, optim="muon_adamw",
    learning_rate=3e-4, weight_decay=0.01, max_grad_norm=10.0,
    lr_scheduler_type="cosine", warmup_ratio=0.02, lr_end_factor=0.0,
)
trainer = tk.Trainer(head, args, train_dataset=stream)
history = trainer.train()
```

Each trainable parameter belongs to one group. For Kumo the split is as follows.

| Optimizer | Parameters | Default weight decay |
|---|---|---|
| Muon | Two-dimensional `Linear` weights outside the AdamW modules below | 0.01 |
| AdamW | All query scaling parameters, including the gate biases, plus label projections, output head matrices and remaining matrices except Fourier frequencies | 0.01 |
| AdamW | Other biases, normalization vectors, Fourier frequencies and remaining scalars or vectors | 0 |

Muon batches matrices of the same shape, device and dtype. It uses PyTorch's Muon defaults with `adjust_lr_fn="match_rms_adamw"`. AdamW uses fused updates on CUDA. The trainer checks and clips one gradient norm across the entire model before stepping either optimizer. Frozen parameters are skipped. With both branches active, `trainer.optimizer` is a single [`tk.MuonAdamW`](../src/tabkit/optimization.py) with standard PyTorch parameter groups and one state dictionary. `trainer.optimizers` exposes the underlying branches for inspection. If freezing leaves a single branch, the trainer uses that optimizer directly.

The [grouping rules](../src/tabkit/trainer_optimizer.py) also recognize the label encoders, decoders and attention scaling modules in the small TabICLv2 and TabPFNv2 examples. When adding a new architecture, check how its label and output modules are named.

`TrainingArguments` keeps optimizer selection and scheduling independent. The default schedule is constant. For linear or cosine decay, supply `max_steps`. Set `warmup_steps` to an integer count or a fraction in `[0, 1)`. The existing `warmup_ratio` option also accepts a fraction. Choose one of these fields. Fractional warmup spans `round(fraction * max_steps)` steps. As in Kumo, the first update uses a zero learning rate when warmup is nonempty. The scheduler advances after each update and reaches `learning_rate * lr_end_factor` after the last step. Trackio records the base learning rate used for the current update, before Muon's matrix scaling.

## Control optimization and validation

- **Optimization.** The default optimizer is AdamW with a constant learning rate of `1e-5` and weight decay of `0.01`. Only parameters with `requires_grad=True` participate. Half-precision heads are promoted to FP32. Set `max_grad_norm` to control clipping, or pass your own `optimizer=` to the trainer with its own learning rate. Use `compute_loss_func` or override `Trainer.compute_loss(batch)` for a different scalar objective.
- **Validation.** Supply a finite, repeatable `eval_dataset` for mean query loss or `eval_fn(model)` for a custom score. Set `greater_is_better=True` for accuracy. With validation enabled, the trainer evaluates at step zero, every `eval_steps` updates (default, each epoch) and the final step. Set `load_best_model_at_end=True` to retain a CPU copy of the best weights.
- **Results.** `train()` updates the head in place, invalidates old prediction contexts and leaves it in evaluation mode. `TrainResult.train_loss` contains a query-weighted mean for each complete or partial epoch. `validation_steps` aligns with `validation`. `best_step` and `best_epoch` identify the best score, including the initial model at zero.
- **Device and saving.** Move the head to the desired device before creating the trainer. The head transfers each group at forward time. `head.save_pretrained(path)` saves weights and configuration for [reloading](checkpoints.md). To keep the optimizer moments and scheduler position, see [Save and restore optimization state](#save-and-restore-optimization-state).

### Compile a training forward or trade compute for memory

Set `torch_compile=True` to compile the grouped table forward. The default backend is `"inductor"`. Use `torch_compile_backend="eager"` to check graph capture. Set `gradient_checkpointing=True` to recompute each group's forward during backward with PyTorch's non-reentrant checkpointing. Both options are off by default. They leave evaluation, model parameters and exported weight names unchanged. The pretraining example accepts `--torch-compile`, `--torch-compile-backend` and `--gradient-checkpointing`.

### Train in stages

Use an ordered collection of `PretrainingRecipe` objects to change the data distribution, table size, batch size, optimizer or learning rate between stages. The model keeps the weights selected at the end of each stage. Each new stage starts its own optimizer and schedule.

```python
stages = [
    tk.PretrainingRecipe(
        prior=tk.PriorConfig("gaussian", {"num_rows": rows, "seed": rows}),
        training=tk.TrainingArguments(max_steps=4, learning_rate=lr, save_steps=2),
        validation_tables=2,
    )
    for rows, lr in [(32, 3e-4), (128, 3e-5)]
]
history = tk.train_stages(head, stages, output_dir="results/curriculum")
```

Each `stage-N` directory contains its resolved recipe, checkpoints and final export. To resume, pass the same recipes, output root and `resume_from_checkpoint="results/curriculum/stage-2/checkpoint-2"`. This restores optimizer and RNG state inside the stage and skips completed stages. The returned tuple contains one `TrainResult` per stage executed by this call.

## Mixed precision and distributed training

`batch_size` counts tables per device and microbatch. With built-in priors, a full update uses `batch_size × gradient_accumulation_steps × world_size` tables. The loss and gradient weight each microbatch by its actual query count. A short final window is flushed at the end of each epoch. Clipping, scheduling and step counters run once per optimizer update. A preassembled `TabBatch` may itself contain multiple tables.

Set `bf16=True` for CPU or supported GPUs, or `fp16=True` for CUDA with dynamic gradient scaling. Parameters and optimizer state stay in full precision. An FP16 overflow consumes those batches and skips the update and schedule advance. Validation runs outside autocast.

```bash
torchrun --standalone --nproc-per-node=2 -m examples.training.pretrain --device cuda --bf16 \
    --model kumo --batch-size 2 --gradient-accumulation-steps 2 --save-steps 50 \
    --output results/pretrain/two-gpus --no-trackio
```

In your own script, create the head and run `Trainer` inside `with tk.distributed_training("cuda") as device:`. Move the head to `device` before constructing the trainer. The context uses the local rank, initializes NCCL for CUDA or Gloo for CPU, and accepts an existing process group. Trainer wraps the loss in DistributedDataParallel and synchronizes gradients on the last microbatch of each update.

Pass the prior object directly so each rank generates its own seeded tables. Other sources must expose the same ordered batches on every rank. Trainer partitions them by batch index, including uneven tails. Avoid an additional distributed sampler. A custom stream can implement `for_rank(rank, world_size)` to provide its own shard with the same number of batches on every rank. Only rank zero validates, runs callbacks and writes files. Keep the output directory visible to all ranks when resuming.

## Callbacks and early stopping

```python
class SaveBest(tk.TrainerCallback):
    def on_evaluate(self, args, state, control, *, score, **kwargs):
        if state.global_step and state.global_step == state.best_step:
            control.should_save = True

trainer = tk.Trainer(
    head,
    tk.TrainingArguments(
        max_steps=100, eval_steps=10, logging_steps=5,
        output_dir="results/run", save_steps=20, load_best_model_at_end=True,
    ),
    train_dataset=source, eval_dataset=validation,
    callbacks=[SaveBest(), tk.EarlyStoppingCallback(patience=3, threshold=0.001)],
)
history = trainer.train()
```

Callbacks receive `TrainingArguments`, `TrainerState`, `TrainerControl` and the model. Implement `on_train_begin`, `on_step_end`, `on_evaluate`, `on_log`, `on_save` or `on_train_end`. In `on_step_end` set `control.should_evaluate`, `should_log`, `should_save` or `should_training_stop`. Evaluation can add scalar values to `metrics` before logging. Save events receive `checkpoint` after writing. Implement `state_dict()` and `load_state_dict(state)` for persistent counters, using tensors and plain Python values compatible with `weights_only=True`.

Early stopping uses the primary validation score, including the initial baseline. Patience counts consecutive checks with no improvement above the threshold. `greater_is_better` sets the direction. Best-weight selection uses the best absolute score. The example [Random Forest callback](../benchmarks/pretrain.py) records secondary metrics and preserves earlier CSV rows across restarts.

## Save and restore optimization state

`save_steps=N` writes `output_dir/checkpoint-N/trainer.pt` at each multiple of N. To continue an interrupted run, recreate the same head, source, validation, settings and callbacks. Pass the checkpoint directory to the training call.

```python
history = trainer.train(resume_from_checkpoint="results/run/checkpoint-20")
```

A checkpoint includes the current weights, optimizer, scheduler, scaler, epoch totals, step counters, best score and any retained best weights, callback state and per-rank random states. Saving precedes final best-weight restoration. Use `trainer.save_model(path)` for the inference export with the trainer's processor and decoder.

Keep the same world size, precision, batch layout, trainable parameters and schedule. Resume replays the consumed batches of the current epoch from its start, then restores the saved random states. Replay time grows with the number of consumed batches. Use repeatable sources with their own seeded generators or a deterministic epoch factory. A live iterator, external service or changing dataset cannot guarantee the same sequence. Bitwise equality also depends on the underlying kernels and hardware.

## Log training with Trackio

The main process stores scalar records in `trainer.state.log_history` and restores them when resuming. Each record includes `step` and `epoch`. Call `trainer.log({"custom/value": 1.5})` to add a record. External reporters are disabled by default.

Install `tfmkit[trackio]` for local experiment tracking. The trainer opens and closes the run around `train()`, including on exceptions. To save a local file without installing Trackio, use only `report_to="jsonl"`.

```python
args = tk.TrainingArguments(
    epochs=3, batch_size=4, output_dir="results/linear",
    logging_steps=2, report_to=("trackio", "jsonl"),
    trackio_project="tabkit", run_name="linear",
    metric_for_best_model="accuracy", greater_is_better=True, load_best_model_at_end=True,
)
trainer = tk.Trainer(
    head, args, train_dataset=[task() for _ in range(16)],
    eval_dataset=held_out, compute_metrics=accuracy,
)
trainer.train()
print(trainer.state.log_history[-1])
```

Run `trackio show --project tabkit` to inspect the curves. Use `trackio_config` for additional run metadata. If you manage your own run, pass `log_fn=run.log` and leave Trackio out of `report_to`.

The JSONL reporter writes `output_dir/trainer_log.jsonl` during training. A fresh run replaces the file. A resumed run rebuilds it from checkpoint history before appending new records. The pretraining and fine-tuning examples support `--log-jsonl` independently of `--trackio`.

Step zero contains the initial validation score. By default each optimizer update gets one record. Use `logging_steps` to reduce the frequency between validation checks. `eval/loss` denotes query loss and `eval/score` denotes a custom `eval_fn` score.

To monitor additional metrics, pass `eval_metrics(model, step)` alongside `eval_dataset` or `eval_fn`. This callable runs in evaluation mode without gradients and returns a dictionary of scalars. The trainer merges those values into the corresponding record and selects weights using the original validation metric. See the [five-fold Random Forest comparison](develop-a-model.md#compare-against-random-forest).

## Export and publish a trained head

`trainer.save_model()` writes `config.json` and `model.safetensors` to `output_dir` on the main process. Supply a different directory to keep the export separate from local training records.

Set `export_recipe` to publish a table estimator while keeping validation on individual training episodes. Both `save_model` and `push_to_hub` use this recipe. If omitted, the export uses `inference_recipe`. Pass `export_recipe=None` for a head without a table recipe.

```python
recipe = tk.AutoModel.from_name("Kumo-Small", task="classification", num_estimators=4).recipe
trainer = tk.Trainer(head, train_dataset=[task() for _ in range(4)], export_recipe=recipe)
trainer.train()
path = trainer.save_model("results/kumo-classifier")
model = tk.AutoModel.from_pretrained(path)
restored = tk.AutoModelForTabClassification.from_pretrained(path)
```

Install `tfmkit[hub]` and authenticate before publishing. To upload the current weights, call `trainer.push_to_hub("your-org/your-model", private=True)`. To publish once after successful training and best-weight restoration, set `push_to_hub=True` and `hub_model_id="your-org/your-model"` in `TrainingArguments`. New repositories default to private. `hub_revision` selects a target revision. Pass a token directly to the method if needed.

Both paths use the head's [Hub export](checkpoints.md). Alongside the weights and configuration, the export includes `processor_config.json`, `decoder_config.json` and `inference_config.json` when supplied. Load them separately with `tk.AutoProcessor.from_pretrained(path)`, `tk.TabOutputDecoder.from_pretrained(path)` and `tk.InferenceRecipe.from_pretrained(path)`. Local logs, optimizer checkpoints and training tables stay out of the export. Portable pretraining recipes omit Hub publishing settings.
