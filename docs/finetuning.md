# Fine-tune on your own table

`fit` prepares a table with fixed weights. Use `finetune` on a [PyTorch task head](pytorch.md) to update weights. Find compatible classifiers with `tk.list_models("classification", requires="trainable")`.

To run the [fine-tuning examples](../examples/training/finetune.py), [clone TabKit](installation.md#install-from-source) and install the [model extras](models.md) from the repository root.

```bash
python -m pip install -e '.[kumo,tabiclv2]'
python -m examples.training.finetune --model Kumo-Small --task classification
python -m examples.training.finetune --model TabICLv2 --task regression --output results/tuned-regressor
```

To record each update and validation score locally, pass `--log-jsonl` to the example. For a dashboard, install `.[trackio]`, pass `--trackio` and run `trackio show --project tabkit`. In Python, `head.finetune(..., training_args=args)` accepts the same [reporting options](trainer.md#log-training-with-trackio) as `Trainer`. Use `log_fn=run.log` for a run you manage yourself.

## Select a checkpoint

This example splits Wine into training, validation and test sets. Select the checkpoint on validation data and use the test set once.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import tabkit as tk

X, y = load_wine(return_X_y=True, as_frame=True)
X_dev, X_test, y_dev, y_test = train_test_split(X, y, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, stratify=y_dev, random_state=42)

name = "Kumo-Small"
factory = tk.AutoModelForTabClassification
head = factory.from_native_checkpoint(name, device="auto")
recipe = factory.from_name(name, num_estimators=4, random_state=42).recipe
history = head.finetune(
    X_train, y_train, epochs=3, lr=1e-5, max_rows=512,
    validation_data=(X_val, y_val), inference_recipe=recipe, seed=42,
)
print(history.validation, history.best_epoch)
head.save_pretrained("results/tuned")
```

Validation uses accuracy for classification and original-scale RMSE for regression. Use `tk.AutoModelForTabRegression` for the latter. `history.validation[0]` is the pretrained baseline. Ties favor the earlier checkpoint. Without validation, the final epoch wins.

Weight updates invalidate old contexts. Reload the head with `factory.from_pretrained("results/tuned", device="auto")` and provide labeled support rows for prediction.

The saved [inference recipe](trainer.md#validate-with-the-inference-recipe) reproduces the validation ensemble on a fresh table. For a head saved without a recipe, choose the settings explicitly with `factory.from_name(name, pretrained_dir="results/tuned")`.

```python
model = tk.AutoModel.from_pretrained("results/tuned", interface="estimator", device="auto")
prediction = model.fit(X_train, y_train).predict(X_test)
print("Test accuracy", (prediction == y_test.to_numpy()).mean())
```

## What happens in a step

1. Each epoch shuffles rows. Each member sees up to `max_rows` per step, about 20% as queries by default. Classification reserves one support row per class and regression reserves two support rows across the epoch's batches. Support and query rows are disjoint within a step. Only the loss sees query labels.
2. Fit imputation, category mappings, numerical transforms and regression scaling on support rows. Defaults use one member, standardization, clipping and random feature and class permutations. Try `num_estimators=2, preprocessing={"transforms": ["identity", "robust"]}` to train on two views. Validation rebuilds a context with the head's inference settings.
3. Compute cross-entropy for classification or the head's squared-error, quantile or bucket loss for regression. The class count must fit the native head.
4. The trainer clips the global gradient norm to 1 and updates trainable weights at a constant learning rate (default `1e-5`). The default AdamW optimizer skips weight decay for biases and normalization parameters.

Choose a [registered optimizer](trainer.md#choose-an-optimizer) with `optim`. For [Kumo's parameter split](trainer.md#combine-muon-and-adamw), pass `optim="muon_adamw"` to `head.finetune` or `--optim muon_adamw` to the example. Half-precision weights are promoted to FP32. Freeze selected parameters beforehand to train fewer layers. Lower `max_rows` if memory is tight.

## Use Trainer directly

Pass `processing_class=processor` and `compute_loss_func=loss_fn` to `head.finetune` to reuse a [pretraining processor and loss](trainer.md#choose-the-processor-loss-and-decoder). An inference recipe takes precedence during validation. Without one, an explicit processor or decoder selects a single forward with original target units. The default validation path uses the family's prediction method.

For custom loops, pass the processor to `tk.training_batches` and the objective to `head.batch_loss`. The processor seed controls numerical views for every ensemble member. The `training_batches` seed controls the split and the column and label permutations.

`head.finetune` uses [Trainer](trainer.md) internally. It also evaluates on a separate table split and restores the best accuracy or RMSE when you pass `validation_data`. Pass `training_args=tk.TrainingArguments(...)` to configure [precision, accumulation and saving](trainer.md#mixed-precision-and-distributed-training). This replaces the `epochs`, `lr` and `optim` shortcuts and uses the explicit `load_best_model_at_end` setting. `callbacks` and `resume_from_checkpoint` work through the same training loop. Keep `batch_size=1` because `training_batches` already yields assembled batches.

```python
settings = tk.TrainingArguments(
    epochs=10, gradient_accumulation_steps=2, load_best_model_at_end=True,
    output_dir="results/adaptation", save_steps=5,
)
history = head.finetune(
    X_train, y_train, validation_data=(X_val, y_val), training_args=settings,
    callbacks=[tk.EarlyStoppingCallback(patience=2)],
)
```

To combine multiple tables, construct the trainer directly. For a single table, this epoch factory generates fresh splits with the same settings as the convenience method.

```python
def batches(epoch):
    return tk.training_batches(X_train, y_train, task=head.task, seed=42 + epoch)

trainer = tk.Trainer(
    model=head,
    args=tk.TrainingArguments(epochs=3, learning_rate=1e-5),
    train_dataset=batches,
)
history = trainer.train()
print(history.train_loss)
```

## Write a training loop

```python
import torch

head.float().train()
optimizer = torch.optim.AdamW(head.parameters(), lr=1e-5)
for batch in tk.training_batches(X_train, y_train, task=head.task, seed=42):
    optimizer.zero_grad(set_to_none=True)
    loss = head.batch_loss(batch)
    loss.backward()
    optimizer.step()
head.eval()
```

For explicit support and query splits, pass `tk.TabTask` objects with `y_query` to `tk.TabBatch.from_tasks`.
