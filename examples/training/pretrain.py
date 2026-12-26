"""Pretrain a small model on fresh tables, then predict on a real one."""

import argparse
import json
import logging
import random
from dataclasses import asdict, dataclass, replace
from itertools import chain
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

import tabkit as tk
from benchmarks.pretrain import ForestBenchmark, transfer_split
from examples.training._tracking import tracking_arguments, tracking_options


def model_config(model, task="classification"):
    """Size each backbone for classification and reuse it for regression."""
    if model == "tabpfn":
        return "TabPFNv2", tk.TabPFNV2Config(task=task, emsize=96, nhead=4, nlayers=3)
    if model == "tabicl":
        return "TabICLv2", tk.TabICLV2Config(
            task=task,
            architecture={
                "embed_dim": 64,
                "col_num_blocks": 2,
                "row_num_blocks": 2,
                "icl_num_blocks": 4,
                "col_nhead": 4,
                "row_nhead": 4,
                "icl_nhead": 4,
                "row_num_cls": 4,
                "col_num_inds": 128,
            },
        )
    if model == "kumo":
        return "Kumo-Small", tk.KumoConfig(
            task=task,
            cell_channels=64,
            icl_channels=256,
            num_icl_heads=4,
            num_readout_tokens=4,
            num_embedding_layers=2,
            num_icl_layers=4,
        )
    return model, tk.AutoConfig.for_model(model, interface="native", task=task)


def gaussian_tasks(task, seed):
    """Small Gaussian stream for development and CPU checks."""
    return iter(tk.GaussianPrior(task=task, seed=seed))


@dataclass(frozen=True)
class _ParallelPrior(torch.utils.data.IterableDataset):
    """Prefetch complete microbatches without sharing seeds across ranks and workers."""

    prior: tk.OnlinePrior
    batch_size: int
    workers: int
    plugins: tuple[str, ...] = ()
    rank: int = 0
    world_size: int = 1
    is_infinite = True

    def for_rank(self, rank, world_size):
        return replace(self, rank=rank, world_size=world_size)

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        if worker is not None:
            # Spawned workers have their own prior and step registries.
            for plugin in self.plugins:
                tk.load_plugin(plugin)
            shard = self.rank + worker.id * self.world_size
            return iter(self.prior.for_rank(shard, self.workers * self.world_size))
        batches = torch.utils.data.DataLoader(
            self,
            batch_size=self.batch_size,
            collate_fn=tuple,
            num_workers=self.workers,
            multiprocessing_context="spawn",
            generator=torch.Generator().manual_seed(self.prior.seed),
        )
        return chain.from_iterable(batches)


def evaluate(task, output, device):
    support, query, labels, truth = transfer_split(task)
    model = tk.AutoModel.from_pretrained(output, device=device).set_params(num_estimators=1)
    prediction = model.fit(support, labels).predict(query)
    if task == "classification":
        print(f"Breast cancer test accuracy {(prediction == truth).mean():.3f}")
    else:
        print(f"Diabetes test RMSE {((prediction - truth) ** 2).mean() ** 0.5:.3f}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="kumo, tabpfn, tabicl or a registered family")
    parser.add_argument(
        "--plugin", action="append", default=[], help="Load a trusted installed plugin"
    )
    parser.add_argument(
        "--recipe", type=Path, help="JSON recipe. Explicit CLI settings override it"
    )
    parser.add_argument("--prior", help="Registered generator, including mixture")
    parser.add_argument("--task", choices=["classification", "regression"])
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, help="Tables per device and microbatch")
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction)
    parser.add_argument("--torch-compile", action=argparse.BooleanOptionalAction)
    parser.add_argument("--torch-compile-backend")
    parser.add_argument("--workers", type=int, help="CPU sampling workers per rank (default 0)")
    parser.add_argument(
        "--optim", "--optimizer", help="Registered optimizer, e.g. adamw or muon_adamw"
    )
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument("--lr-scheduler-type", choices=["constant", "linear", "cosine"])
    parser.add_argument("--warmup-ratio", "--warmup-proportion", type=float)
    parser.add_argument("--lr-end-factor", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cpu")
    precision = parser.add_mutually_exclusive_group()
    for name in ("bf16", "fp16", "fp32"):
        precision.add_argument(f"--{name}", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--eval-suite", choices=["local", "tabarena"])
    parser.add_argument("--eval-seed", type=int)
    parser.add_argument("--eval-steps", type=int)
    parser.add_argument("--save-steps", type=int)
    parser.add_argument("--logging-steps", type=int)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--early-stopping-patience", type=int)
    tracking_arguments(parser, enabled=True)
    return parser.parse_args(argv)


def _prior_for_task(config, task):
    """Apply a CLI task override to each source, including nested mixtures."""
    options = {**config.options, "task": task}
    if config.name == "mixture":
        options["sources"] = tuple(_prior_for_task(c, task) for c in options["sources"])
    elif task == "regression" and config.name in ("kumo", "tabiclv2"):
        options.pop("num_classes", None)
        options.pop("max_classes", None)
    return tk.PriorConfig(config.name, options)


def resolve_recipe(args, world_size=1):
    """Apply CLI overrides to a portable recipe after registration and device setup."""
    recipe_path = args.recipe
    if args.resume_from_checkpoint and recipe_path is None:
        recipe_path = args.resume_from_checkpoint.parent / "recipe.json"
    folder = Path(__file__).with_name("recipes")
    base = tk.PretrainingRecipe.load(recipe_path or folder / "kumo-stage1.json")
    name = args.prior or base.prior.name
    prior = base.prior
    if name != prior.name:
        if name in ("kumo", "tabiclv2", "gaussian", "mixture"):
            prior = tk.PretrainingRecipe.load(folder / f"{name}.json").prior
        else:
            prior = tk.PriorConfig(name)
    if recipe_path and args.batch_size is None:
        base = base.for_world_size(world_size)
    task = args.task or prior.options.get("task", "classification")
    if args.task:
        prior = _prior_for_task(prior, task)
    options = {**prior.options, "task": task}
    if args.seed is not None:
        options["seed"] = args.seed + 1
    settings = asdict(base.training)
    if not recipe_path and args.gradient_accumulation_steps is None:
        # Keep one eight-table group per microbatch and share the updates across ranks.
        groups, remainder = divmod(base.training.gradient_accumulation_steps, world_size)
        if remainder:
            raise ValueError("Set --gradient-accumulation-steps when ranks do not divide 8")
        settings["gradient_accumulation_steps"] = groups
    if args.optim is not None and (args.optim != settings["optim"] or not recipe_path):
        hybrid = args.optim == "muon_adamw"
        settings.update(
            optim=args.optim,
            optim_args={},
            learning_rate=3e-4 if hybrid else 0.003,
            max_grad_norm=10.0 if hybrid else 1.0,
            lr_scheduler_type="cosine" if hybrid else "constant",
            warmup_ratio=0.02 if hybrid else 0.0,
            warmup_steps=0,
            lr_end_factor=0.0,
        )
    if args.lr_scheduler_type == "constant":
        settings.update(warmup_ratio=0.0, warmup_steps=0, lr_end_factor=0.0)
    if args.warmup_ratio is not None:
        settings["warmup_steps"] = 0
    if args.fp16 or args.bf16 or args.fp32:
        settings.update(fp16=args.fp16, bf16=args.bf16)
    if args.steps is not None and not recipe_path:
        settings["eval_steps"] = max(1, args.steps // 5)
    for key, value in vars(args).items():
        key = {"steps": "max_steps", "lr": "learning_rate", "grad_clip": "max_grad_norm"}.get(
            key, key
        )
        if key in settings and value is not None and key not in ("bf16", "fp16", "run_name"):
            settings[key] = value
    if not recipe_path:
        options["group_size"] = settings["batch_size"]
        base = replace(base, validation_tables=settings["batch_size"])
    suffix = "-regression" if task == "regression" else ""
    output = args.output or (
        args.resume_from_checkpoint.parent
        if args.resume_from_checkpoint
        else Path("results/pretrain") / f"{args.model}-{name}{suffix}"
    )
    settings["output_dir"] = output
    overrides = {
        key: getattr(args, key)
        for key in ("seed", "eval_suite", "eval_seed", "early_stopping_patience")
        if getattr(args, key) is not None
    }
    if overrides.get("early_stopping_patience"):
        settings["load_best_model_at_end"] = True
    return replace(
        base,
        prior=tk.PriorConfig(name, options),
        processor=base.processor if base.prior.name == name else None,
        training=tk.TrainingArguments(**settings),
        world_size=world_size,
        **overrides,
    )


def run_pretraining(args, device):
    main = not dist.is_initialized() or dist.get_rank() == 0
    recipe = resolve_recipe(args, dist.get_world_size() if dist.is_initialized() else 1)
    settings = recipe.training
    output = Path(settings.output_dir)
    random.seed(recipe.seed)
    np.random.seed(recipe.seed % (2**32))
    torch.manual_seed(recipe.seed)
    task = recipe.prior.options["task"]
    name, config = model_config(args.model, task)
    architecture = config.to_architecture_config()
    factory = (
        tk.AutoModelForTabClassification
        if task == "classification"
        else tk.AutoModelForTabRegression
    )
    head = factory.from_config(architecture).to(device)
    recipe = recipe.for_model(head)
    if args.resume_from_checkpoint:
        saved = tk.PretrainingRecipe.load(args.resume_from_checkpoint.parent / "recipe.json")
        # Logging, checkpoint cadence and output location do not affect the data or updates.
        compatible = replace(
            saved.training,
            logging_steps=settings.logging_steps,
            save_steps=settings.save_steps,
            output_dir=output,
        )
        if compatible.lr_scheduler_type == "constant":
            compatible = replace(compatible, max_steps=settings.max_steps)
        if replace(saved, training=compatible) != recipe:
            raise ValueError("Resume with the original recipe, precision and world size")
    stream, validation = recipe.datasets()
    workers = args.workers or 0
    if workers:
        stream = _ParallelPrior(stream, settings.batch_size, workers, tuple(args.plugin))
    count = sum(p.numel() for p in head.parameters())
    metadata = {
        "model": args.model,
        "parameters": count,
        "task": task,
        "prior": recipe.prior.name,
        "tables_per_step": recipe.tables_per_step,
        "world_size": recipe.world_size,
        "workers": workers,
        "seed": recipe.seed,
        "eval_suite": recipe.eval_suite,
        "eval_seed": recipe.eval_seed,
    }
    benchmark = None
    if main:
        print(
            f"{type(head).__name__} | {count:,} parameters | {recipe.prior.name} prior | "
            f"{settings.optim} | {settings.lr_scheduler_type} lr {settings.learning_rate:g} | "
            f"{recipe.tables_per_step} tables/update",
            flush=True,
        )
        benchmark = ForestBenchmark(task, recipe.eval_suite, output, seed=recipe.eval_seed)
        recipe.save(output / "recipe.json")
        recipe.prior.save_pretrained(output)
        architecture.save_pretrained(output)
        (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    callbacks = [benchmark] if main else []
    if recipe.early_stopping_patience:
        callbacks.append(tk.EarlyStoppingCallback(recipe.early_stopping_patience))
    reporting = tracking_options(
        args, report_to=settings.report_to, stage="pretrain", folds=5, rf_trees=100, **metadata,
    )
    trainer = tk.Trainer(
        head, replace(settings, **reporting),
        train_dataset=stream, eval_dataset=validation, callbacks=callbacks,
        processing_class=recipe.processor, compute_loss_func=tk.TabLoss.for_model(head),
        output_decoder=tk.TabOutputDecoder(),
        export_recipe=tk.AutoModel.from_name(name, task=task).recipe,
    )
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    if main:
        trainer.save_model()
        print(f"Saved {output}")
        evaluate(task, output, device)
    return result


def main(argv=None):
    args = parse_args(argv)
    for plugin in args.plugin:
        tk.load_plugin(plugin)
    if args.resume_from_checkpoint:
        previous = json.loads(
            (args.resume_from_checkpoint.parent / "run.json").read_text(encoding="utf-8")
        )
        if args.model and previous["model"] != args.model:
            raise ValueError("Checkpoint requires the original model")
        args.model = previous["model"]
        workers = previous.get("workers", 0)
        if args.workers is not None and args.workers != workers:
            raise ValueError("Checkpoint replay requires the original worker count")
        args.workers = workers
    if args.workers is not None and args.workers < 0:
        raise ValueError("--workers must be nonnegative")
    args.model = args.model or "kumo"
    logging.basicConfig(format="%(message)s")
    logging.getLogger("tabkit.trainer").setLevel(logging.INFO)
    torch.set_num_threads(1)
    with tk.distributed_training(args.device) as device:
        return run_pretraining(args, device)


if __name__ == "__main__":
    main()
