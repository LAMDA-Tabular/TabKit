"""One optimization loop for task heads, independent of the source of tables."""

import logging
from collections.abc import Callable, Iterable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import batched, chain, islice
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from . import trainer_optimizer
from .batch import TabBatch, TabDataCollator, TabEpisode
from .losses import compute_batch_loss
from .optimization import get_scheduler
from .processing_io import USE_SAVED
from .task import TabTask
from .trainer_callback import (
    EvaluationCallback,
    LoggingCallback,
    TrainerCallback,
    TrainerControl,
    TrainerState,
)
from .trainer_checkpoint import load_checkpoint, restore_rng, rng_state, save_checkpoint
from .trainer_evaluation import PredictionOutput, prediction_loop, scalar_metrics
from .trainer_reporting import training_reporters
from .trainer_runtime import TrainingRuntime
from .training import FineTuningMixin
from .training_args import TrainingArguments

logger = logging.getLogger(__name__)

Dataset = Iterable[TabTask | TabEpisode | TabBatch]


@dataclass(frozen=True)
class TrainResult:
    """Epoch losses weighted by query count and validation scores at recorded steps."""

    train_loss: tuple[float, ...]
    steps: int
    validation: tuple[float, ...]
    validation_steps: tuple[int, ...]
    best_step: int | None
    best_epoch: int | None


class Trainer:
    """Train a TabKit task head on table tasks, encoded episodes or prepared batches.

    train_dataset can also be a factory called with the zero-based epoch.
    Provide a finite, repeatable eval_dataset for mean query loss, or an
    eval_fn(model) for a custom metric. A fixed update budget overrides epochs.
    compute_metrics(EvalPrediction) scores all labeled tables in one call.
    data_collator can replace default batching and receives a tuple of source items.
    processing_class converts raw tasks into batches. compute_loss_func receives
    raw scores and the batch. output_decoder only affects predictions and metrics.
    inference_recipe uses the full table estimator for raw evaluation and prediction
    tasks, leaving the training processor and objective unchanged.
    export_recipe overrides the table recipe for save_model and push_to_hub only.
    eval_metrics(model, step) adds measurements without changing selection.
    log_fn(metrics, step=step) receives one record per update, including
    validation at step zero when configured. Use optimizer= for a prepared
    instance, optimizers=(optimizer, scheduler) for a pair, or
    optimizer_cls_and_kwargs=(builder, kwargs) for lazy construction.
    """

    def __init__(
        self,
        model,
        args: TrainingArguments | None = None,
        *,
        train_dataset: Dataset | Callable[[int], Dataset] | None = None,
        eval_dataset: Dataset | None = None,
        eval_fn: Callable | None = None,
        compute_metrics: Callable | None = None,
        processing_class=USE_SAVED,
        data_collator: Callable | None = None,
        compute_loss_func: Callable | None = None,
        output_decoder=USE_SAVED,
        inference_recipe=USE_SAVED,
        export_recipe=USE_SAVED,
        greater_is_better: bool | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None]
        | None = None,
        optimizer_cls_and_kwargs: tuple[Callable, dict] | None = None,
        log_fn: Callable | None = None,
        eval_metrics: Callable | None = None,
        callbacks: Iterable[TrainerCallback] = (),
    ):
        self.model = model
        self.args = args or TrainingArguments()
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.eval_fn = eval_fn
        self.compute_metrics = compute_metrics
        if inference_recipe is USE_SAVED:
            inference_recipe = getattr(model, "inference_recipe", None)
        from .inference.recipe import head_recipe

        self.inference_recipe = (
            head_recipe(inference_recipe, model.config) if inference_recipe is not None else None
        )
        self.export_recipe = (
            self.inference_recipe if export_recipe is USE_SAVED else head_recipe(export_recipe, model.config)
        )
        if processing_class is USE_SAVED:
            processing_class = getattr(model, "processing_class", None)
        if isinstance(data_collator, TabDataCollator):
            if data_collator.task != model.task:
                raise ValueError("Collator task differs from model task")
            if processing_class is not None and data_collator.processing_class != processing_class:
                raise ValueError("Use the same processing_class on the trainer and TabDataCollator")
            processing_class = data_collator.processing_class
        if output_decoder is USE_SAVED:
            output_decoder = getattr(model, "output_decoder", None)
        for name, hook in (
            ("processing_class", processing_class), ("compute_loss_func", compute_loss_func),
            ("data_collator", data_collator),
        ):
            if hook is not None and not callable(hook):
                raise TypeError(f"{name} must be callable")
        if output_decoder is not None and (
            not callable(output_decoder) or not callable(getattr(output_decoder, "decode_target", None))
        ):
            raise TypeError("output_decoder must be callable and implement decode_target")
        self.processing_class = processing_class
        self.data_collator = data_collator
        self.compute_loss_func = compute_loss_func
        self.output_decoder = output_decoder
        metric = self.args.metric_for_best_model or ("score" if eval_fn is not None else "loss")
        self.selection_metric = "eval/" + metric.removeprefix("eval/")
        if greater_is_better is None:
            greater_is_better = self.args.greater_is_better
        if greater_is_better is None:
            greater_is_better = self.selection_metric not in ("eval/loss", "eval/score")
        self.greater_is_better = greater_is_better
        supplied = sum(
            item is not None for item in (optimizer, optimizers, optimizer_cls_and_kwargs)
        )
        if supplied > 1:
            raise ValueError(
                "Supply only one of optimizer, optimizers and optimizer_cls_and_kwargs"
            )
        if supplied and self.args.optim != "adamw":
            raise ValueError("Choose either a custom optimizer or a named optim")
        self.optimizer, self.lr_scheduler = (
            optimizers if optimizers is not None else (optimizer, None)
        )
        if self.lr_scheduler is not None and self.lr_scheduler.optimizer is not self.optimizer:
            raise ValueError("The supplied scheduler must be bound to the supplied optimizer")
        self.optimizer_cls_and_kwargs = optimizer_cls_and_kwargs
        self.log_fn = log_fn
        self.eval_metrics = eval_metrics
        self.state, self.control = TrainerState(), TrainerControl()
        self.sync_events = set()
        self._reporter = None
        self.callbacks = []
        if eval_metrics is not None:
            self.callbacks.append(EvaluationCallback(eval_metrics))
        self.callbacks.extend(callbacks)
        if log_fn is not None:
            self.callbacks.append(LoggingCallback(log_fn))
        self.has_eval = eval_dataset is not None or eval_fn is not None
        if eval_fn is not None and eval_dataset is not None:
            raise ValueError("Supply either eval_dataset or eval_fn")
        if eval_fn is not None and compute_metrics is not None:
            raise ValueError("Choose compute_metrics with a dataset or an independent eval_fn")
        if eval_dataset is not None and (
            isinstance(eval_dataset, Iterator) or getattr(eval_dataset, "is_infinite", False)
        ):
            raise ValueError("Use a finite, repeatable eval_dataset, e.g. a list of held-out tasks")
        if self.args.max_steps is None and getattr(train_dataset, "is_infinite", False):
            raise ValueError("Set max_steps for an infinite training stream")
        if eval_fn is None and eval_dataset is None:
            if eval_metrics is not None:
                raise ValueError("Additional metrics require eval_dataset or eval_fn")
            if self.args.load_best_model_at_end:
                raise ValueError("Restoring the best weights requires validation data")

    @property
    def optimizers(self):
        """Expose individual optimizer branches for inspection by existing callers."""
        if self.optimizer is None:
            return ()
        return getattr(self.optimizer, "optimizers", (self.optimizer,))

    @staticmethod
    def get_optimizer_cls_and_kwargs(args, model=None):
        """Return the registered optimizer class or factory and its keyword arguments."""
        return trainer_optimizer.get_optimizer_cls_and_kwargs(args, model)

    def get_decay_parameter_names(self, model):
        """Override to change which standard optimizer parameters receive decay."""
        return trainer_optimizer.decay_parameter_names(model)

    def create_optimizer(self, model=None):
        """Construct an optimizer once, after device placement and freezing."""
        if self.optimizer is None:
            model = self.model if model is None else model
            builder, kwargs = self.optimizer_cls_and_kwargs or self.get_optimizer_cls_and_kwargs(
                self.args, model
            )
            self.optimizer = trainer_optimizer.build_optimizer(
                model, builder, kwargs, self.get_decay_parameter_names
            )
        return self.optimizer

    def create_scheduler(self, num_training_steps, optimizer=None):
        """Keep a supplied scheduler or create one over all parameter groups."""
        if self.lr_scheduler is None:
            self.lr_scheduler = get_scheduler(
                self.args.lr_scheduler_type,
                self.create_optimizer() if optimizer is None else optimizer,
                num_training_steps=num_training_steps,
                num_warmup_steps=self.args.get_warmup_steps(num_training_steps or 0),
                lr_end_factor=self.args.lr_end_factor,
            )
        return self.lr_scheduler

    def create_optimizer_and_scheduler(self, num_training_steps):
        self.create_optimizer()
        self.create_scheduler(num_training_steps)

    def _batches(self, dataset: Dataset) -> Iterator[TabBatch]:
        collate = self.data_collator
        if collate is None:
            collate = TabDataCollator(self.model.task, self.processing_class)
        for group in batched(dataset, self.args.batch_size):
            if (
                self.data_collator is None
                and isinstance(group[0], TabBatch)
                and self.args.batch_size != 1
            ):
                raise ValueError("Leave batch_size=1 for preassembled TabBatch inputs")
            batch = collate(group)
            if not isinstance(batch, TabBatch) or not batch.episodes:
                raise TypeError("data_collator must return a nonempty TabBatch")
            if batch.task != self.model.task:
                raise ValueError("Batch task differs from model task")
            yield batch

    def compute_loss(self, batch: TabBatch) -> torch.Tensor:
        """Override for a custom objective. The default is the mean over query rows."""
        if self.compute_loss_func is not None:
            return compute_batch_loss(self.model, batch, self.compute_loss_func)[0]
        return self.model.batch_loss(batch)

    def prediction_step(self, batch: TabBatch):
        """Return optional loss and raw episode scores. Override for custom objectives."""
        if batch.episodes[0].y_query is None:
            return None, self.model.forward_batch(batch)
        if type(self).compute_loss is Trainer.compute_loss:
            if self.compute_loss_func is not None:
                return compute_batch_loss(self.model, batch, self.compute_loss_func)
            if type(self.model).batch_loss is FineTuningMixin.batch_loss:
                return self.model.batch_loss(batch, return_outputs=True)
        return self.compute_loss(batch), self.model.forward_batch(batch)

    @torch.no_grad()
    def _evaluation_metrics(self, dataset, prefix):
        training = self.model.training
        self.model.eval()
        try:
            if dataset is None:
                if self.eval_fn is None:
                    raise ValueError("Provide eval_dataset or eval_fn for evaluation")
                return scalar_metrics({f"{prefix}/score": self.eval_fn(self.model)})
            return prediction_loop(self, dataset, prefix, predict=False).metrics
        finally:
            self.model.train(training)

    def evaluate(self, eval_dataset=None, *, metric_key_prefix="eval", return_metrics=None):
        """Return a metric dictionary with compute_metrics, otherwise the scalar score.

        Set return_metrics=True to always get the dictionary, including loss-only runs.
        """
        dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        metrics = self._evaluation_metrics(dataset, metric_key_prefix)
        self.log(metrics)
        if return_metrics is True or (return_metrics is None and self.compute_metrics is not None):
            return metrics
        return self._score(metrics, metric_key_prefix)

    @torch.no_grad()
    def predict(self, test_dataset: Dataset, *, metric_key_prefix="test") -> PredictionOutput:
        """Predict each table in order, computing loss and metrics only for labeled queries."""
        training = self.model.training
        self.model.eval()
        try:
            return prediction_loop(self, test_dataset, metric_key_prefix, predict=True)
        finally:
            self.model.train(training)

    def _score(self, metrics, prefix="eval"):
        key = f"{prefix}/{self.selection_metric.removeprefix('eval/')}"
        if key not in metrics:
            raise ValueError(f"Missing metric_for_best_model {key!r}. Available: {list(metrics)}")
        return metrics[key]

    def is_world_process_zero(self):
        if hasattr(self, "runtime"):
            return self.runtime.rank == 0
        return not dist.is_initialized() or dist.get_rank() == 0

    def save_model(self, output_dir=None):
        """Export the head and its portable input and output policies on the main process."""
        if self.is_world_process_zero():
            directory = Path(self.args.output_dir if output_dir is None else output_dir)
            self.model.save_pretrained(
                directory, processing_class=self.processing_class, output_decoder=self.output_decoder,
                inference_recipe=self.export_recipe,
            )
            return directory

    def push_to_hub(
        self, repo_id=None, *, private=None, revision=None, token=None, commit_message=None
    ):
        """Publish a clean model export, excluding training records and source tables."""
        if not self.is_world_process_zero():
            return None
        repo_id = repo_id or self.args.hub_model_id
        if not repo_id:
            raise ValueError("Supply repo_id or set hub_model_id")
        from .hub import publish

        return publish(
            self.save_model, repo_id,
            private=self.args.hub_private_repo if private is None else private,
            revision=self.args.hub_revision if revision is None else revision,
            token=token,
            commit_message=commit_message,
        )

    def log(self, logs):
        """Record one scalar snapshot and dispatch on_log on the main process."""
        if self.is_world_process_zero():
            metrics = scalar_metrics(logs)
            if metrics.keys() & {"step", "epoch"}:
                raise ValueError("Trainer supplies step and epoch in the log history")
            record = {"step": self.state.global_step, "epoch": self.state.epoch, **metrics}
            self.state.log_history.append(record)
            if self._reporter is not None:
                self._reporter(record)
            self._call_callbacks("on_log", metrics=metrics)

    def _call_callbacks(self, event, **kwargs):
        for callback in self.callbacks:
            getattr(callback, event)(
                self.args, self.state, self.control, model=self.model, **kwargs
            )

    def _event(self, event, **kwargs):
        if event == "on_log":
            self.log(kwargs["metrics"])
        elif self.runtime.rank == 0:
            self._call_callbacks(event, **kwargs)
        if event in self.sync_events:
            self.control = self.runtime.broadcast(self.control)

    @torch.no_grad()
    def _validate(self, metrics):
        model, state = self.model, self.state
        step = state.global_step
        training = model.training
        model.eval()
        try:
            validation = self.runtime.evaluate_on_main(self._evaluation_metrics, self.eval_dataset)
            score = self._score(validation)
            if step and self.metric_schedule:
                self.lr_scheduler.step(score)
            if self.runtime.rank == 0:
                logger.info("step %d | %s %.5f", step, self.selection_metric, score)
            metrics.update(validation)
            state.validation.append(score)
            state.validation_steps.append(step)
            best = state.best_score
            if best is None or (score > best if self.greater_is_better else score < best):
                state.best_epoch, state.best_step, state.best_score = state.epoch, step, score
                if self.args.load_best_model_at_end:
                    self.best_weights = {
                        k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                    }
            self._event(
                "on_evaluate",
                score=score,
                metrics=metrics,
                greater_is_better=self.greater_is_better,
            )
        finally:
            model.train(training)

    def _report(self, metrics):
        if self.control.should_evaluate:
            self._validate(metrics)
        if self.control.should_log:
            self._event("on_log", metrics=metrics)
        if self.control.should_save:
            path = save_checkpoint(self)
            self._event("on_save", checkpoint=path)

    def _epoch_batches(self, resume_rng):
        state, runtime = self.state, self.runtime
        if resume_rng is None:
            state.epoch += 1
            state.batches_seen = state.epoch_rows = 0
            state.epoch_loss_sum = 0.0
            self.epoch_rng = rng_state(runtime.device)
        else:
            restore_rng(self.epoch_rng, runtime.device)
        dataset = self.train_dataset
        if callable(dataset):
            dataset = dataset(state.epoch - 1)
        batches, stride = runtime.stream(dataset, self._batches)
        if resume_rng is not None:
            skipped = sum(1 for _ in islice(batches, state.batches_seen))
            if skipped != state.batches_seen:
                raise ValueError("Cannot replay train_dataset up to the saved batch")
            restore_rng(resume_rng, runtime.device)
        return batches, stride

    def _train_epoch(self, resume_rng):
        state, args = self.state, self.args
        self.model.train()
        batches, stride = self._epoch_batches(resume_rng)
        last_epoch = args.max_steps is None and state.epoch == args.epochs
        pending = None
        while state.global_step != args.max_steps:
            source = batches if pending is None else chain((pending,), batches)
            window, consumed = self.runtime.window(source, stride)
            pending = None
            if not window:
                break
            state.batches_seen += consumed
            start = perf_counter()
            lr = float(self.optimizer.param_groups[0]["lr"])
            result = self.runtime.update(window, self.optimizer)
            if result is None:
                # A scaled FP16 gradient overflow consumed data but did not update the model.
                continue
            if not self.metric_schedule:
                self.lr_scheduler.step()
            total, rows, tables, norm = result
            state.global_step += 1
            step = state.global_step
            state.epoch_loss_sum += total
            state.epoch_rows += rows
            state.tables += tables
            state.query_rows += rows
            state.train_seconds += perf_counter() - start
            metrics = {
                "train/loss": total / rows,
                "train/learning_rate": lr,
                "train/grad_norm": norm,
                "train/tables": state.tables,
                "train/query_rows": state.query_rows,
                "train/seconds": state.train_seconds,
            }
            scheduled = self.has_eval and bool(args.eval_steps and step % args.eval_steps == 0)
            self.control = TrainerControl(
                should_log=step % args.logging_steps == 0 or scheduled,
                should_evaluate=scheduled,
                should_save=bool(args.save_steps and step % args.save_steps == 0),
                should_training_stop=step == args.max_steps,
            )
            self._event("on_step_end", metrics=metrics)
            finished = self.control.should_training_stop or step == args.max_steps
            # Probe only if an epoch-end check or final log may be due.
            # Never pull the next table beyond a fixed optimizer budget.
            check_epoch = self.has_eval and (args.eval_steps is None or last_epoch)
            if (
                not finished
                and not scheduled
                and (check_epoch or (last_epoch and not self.control.should_log))
            ):
                pending = next(batches, None)
                if pending is None:
                    self.control.should_evaluate = self.has_eval
                    self.control.should_log = True
            if finished and self.has_eval:
                self.control.should_evaluate = True
            if finished or self.control.should_evaluate:
                self.control.should_log = True
            self._report(metrics)
            if self.control.should_training_stop:
                break
        if not state.epoch_rows:
            raise ValueError(
                "Empty or exhausted train_dataset. Supply a repeatable source or epoch factory"
            )
        state.train_loss.append(state.epoch_loss_sum / state.epoch_rows)
        return (
            self.control.should_training_stop or state.global_step == args.max_steps or last_epoch
        )

    @torch.enable_grad()
    def train(self, resume_from_checkpoint=None) -> TrainResult:
        """Train or continue from a checkpoint directory using the same replayable source."""
        model, args = self.model, self.args
        if self.train_dataset is None:
            raise ValueError("Provide train_dataset to train()")
        if args.metric_for_best_model is not None and not self.has_eval:
            raise ValueError("metric_for_best_model requires validation data")
        if not getattr(model, "supports_training", False) or getattr(model, "task", None) not in (
            "classification",
            "regression",
        ):
            raise ValueError("Training requires a supported classification or regression head")
        params = [p for p in model.parameters() if p.requires_grad]
        if not params or torch.is_inference_mode_enabled():
            raise ValueError("Training requires trainable parameters outside inference mode")
        if any(p.dtype in (torch.float16, torch.bfloat16) for p in params):
            model.float()
        self.runtime = TrainingRuntime(model, args, self.compute_loss)
        self.create_optimizer_and_scheduler(args.max_steps)
        self.metric_schedule = isinstance(
            self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
        )
        if self.metric_schedule and not self.has_eval:
            raise ValueError("ReduceLROnPlateau requires evaluation data or eval_fn")
        # Only synchronize controls for events handled by user callbacks.
        events = {
            name
            for name in vars(TrainerCallback)
            if name.startswith("on_")
            for cb in self.callbacks
            if not isinstance(cb, (LoggingCallback, EvaluationCallback))
            and getattr(type(cb), name) is not getattr(TrainerCallback, name)
        }
        self.sync_events = self.runtime.broadcast(events) if self.runtime.world_size > 1 else set()
        self.state, self.control = TrainerState(), TrainerControl()
        self.best_weights = None
        self.epoch_rng = None
        model.invalidate_contexts()
        try:
            resume_rng = None
            if resume_from_checkpoint is not None:
                resume_rng = load_checkpoint(self, resume_from_checkpoint)
            reporters = (
                training_reporters(args, self.state) if self.runtime.rank == 0 else nullcontext()
            )
            with reporters as self._reporter:
                self._event("on_train_begin", has_eval=self.has_eval)
                if self.has_eval and resume_rng is None:
                    self.control.should_evaluate = self.control.should_log = True
                    self._report({})
                if self.state.epoch == 0:
                    resume_rng = None
                while not self.control.should_training_stop:
                    if self._train_epoch(resume_rng):
                        break
                    resume_rng = None
                state = self.state
                if self.best_weights is not None and state.best_step != state.global_step:
                    model.load_state_dict(self.best_weights)
                self._event("on_train_end")
        finally:
            self._reporter = None
            self.optimizer.zero_grad(set_to_none=True)
            model.eval()
        if args.push_to_hub:
            self.push_to_hub()
        return TrainResult(
            tuple(state.train_loss),
            state.global_step,
            tuple(state.validation),
            tuple(state.validation_steps),
            state.best_step,
            state.best_epoch,
        )
