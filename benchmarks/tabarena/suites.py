"""Select task metadata and build experiments with the two official v0.1 contexts."""

import os
import tempfile
from collections import defaultdict
from dataclasses import replace

import pandas as pd
from tabarena.caching import CacheConfig

from tabkit import model_info
from tabkit.integrations._tabarena_api import (
    BeyondArenaExperimentBundle,
    ExperimentRunner,
    TabArenaV0pt1ExperimentBundle,
    TaskSubset,
    YamlExperimentSerializer,
)
from tabkit.integrations._tabarena_measure import measured_method

DEFAULT_DATASETS = (
    "blood-transfusion-service-center",
    "anneal",
    "QSAR_fish_toxicity",
    "Bank_Customer_Churn",
)
BEYONDARENA_DATASETS = (
    "airfoil_self_noise",
    "hepatitis_survival_prediction",
    "parkinsons_biomedical_voice_measurements",
    "ghanas_indigenous_intel",
)
TABARENA_SUBSETS = ("lite", "full", "all")
BEYONDARENA_SUBSETS = {
    "lite": ("core2k", "lite"),
    "quickstart": ("core2k", "lite", "tiny", "!high-dim"),
    "core2k": ("core2k",),
    "all": ("all",),
}


def task_subset(arena, subset, filters):
    if arena == "tabarena":
        if subset not in TABARENA_SUBSETS or filters:
            raise ValueError("TabArena v0.1 supports lite and full (alias all) without --filter.")
        # The unfiltered v0.1 metadata supplies the repeat count for each dataset.
        return TaskSubset(split_indices="lite") if subset == "lite" else TaskSubset()
    if subset not in BEYONDARENA_SUBSETS:
        raise ValueError(f"Unknown BeyondArena subset {subset!r}. Choose from {list(BEYONDARENA_SUBSETS)}.")
    # Explicit lists avoid the implicit historical 'core' applied to bare predicates.
    return TaskSubset(subset=[*BEYONDARENA_SUBSETS[subset], *filters])


def dataset_aliases(metadata):
    """Map unambiguous display names to the release-specific task identifiers."""
    names = defaultdict(set)
    for task in metadata:
        names[getattr(task, "dataset_name", task.tabarena_task_name)].add(task.tabarena_task_name)
    return {name: next(iter(ids)) for name, ids in names.items() if len(ids) == 1}


def select_datasets(metadata, requested, *, all_datasets, model_name, defaults=DEFAULT_DATASETS, task=None):
    """Respect the model's task heads even when a suite spans multiple repeats."""
    try:
        tasks = model_info(model_name)["tasks"] if model_name else None
    except ValueError:
        tasks = None  # Upstream-only model outside this library's catalog.
    supported = set()
    for entry in metadata:
        kind = "regression" if entry.problem_type == "regression" else "classification"
        if (tasks is None or kind in tasks) and (task is None or kind == task):
            supported.add(entry.tabarena_task_name)
    if requested is None and all_datasets:
        return sorted(supported)
    aliases = dataset_aliases(metadata)
    names = [aliases.get(name, name) for name in (defaults if requested is None else requested)]
    if requested is not None:
        invalid = set(names) - supported
        if invalid:
            raise ValueError(
                f"Unknown or unsupported datasets in this subset for {model_name}: {sorted(invalid)}"
            )
        if len(set(names)) != len(names):
            raise ValueError("Datasets must be unique, including aliases")
    return [name for name in names if name in supported]


def split_index(metadata, datasets):
    """Keep the original repeat/fold pair even when only some splits are selected."""
    selected = set(datasets)
    return {
        (task.tabarena_task_name, split.repeat, split.fold): (task, split)
        for task in metadata
        if task.tabarena_task_name in selected
        for split in task.splits_metadata.values()
    }


def dataset_listing(splits):
    rows = {}
    for (name, _, _), (task, split) in splits.items():
        row = rows.setdefault(
            name,
            dict(
                dataset=name,
                dataset_name=task.dataset_name,
                problem_type=task.problem_type,
                task_type=task.task_type or "random",
                splits=0,
                max_selected_train_rows=0,
            ),
        )
        row["splits"] += 1
        row["max_selected_train_rows"] = max(row["max_selected_train_rows"], int(split.num_instances_train))
    return pd.DataFrame(rows.values()).sort_values("dataset")


def check_validation(protocol, *, expected_key=None):
    """Check the effective bag/refit schedule, including BeyondArena's adaptive folds."""
    counts = (protocol["num_bag_folds_fitted"], protocol["num_bag_sets_fitted"])
    expected = (8, 1)
    if expected_key is not None:
        if protocol["key"] != expected_key:
            raise ValueError(f"Expected {expected_key}, got {protocol['key']}")
        expected = (protocol["num_bag_folds_resolved"], protocol["num_bag_sets_resolved"])
    if counts != expected or protocol["bag_params"]["refit_folds"] is not True:
        raise ValueError(f"Unexpected bag/refit protocol: {protocol}")


class LiteOuterRunner(ExperimentRunner):
    """Record split sizes and execution settings for a single outer fit."""

    def _train_test_split(self):
        split = super()._train_test_split()
        self.train_rows, self.test_rows = len(split[1]), len(split[3])
        return split

    def convert_to_output(self, out):
        out["lite_outer_fit"] = {
            "train_rows": self.train_rows,
            "test_rows": self.test_rows,
            "num_cpus": self.model.num_cpus_budget,
            "batch_plan": self.model.model.get_info(include_feature_metadata=False).get("batch_plan"),
        }
        return super().convert_to_output(out)


def make_cache_config(cache_root, openml_cache_dir=None, *, use_env_hub_cache=False):
    overrides = {"huggingface": None} if use_env_hub_cache else {}
    if openml_cache_dir is not None:
        overrides["openml"] = openml_cache_dir
    return CacheConfig.from_root(cache_root, **overrides)


def experiment_bundle(model, *, arena="tabarena", **options):
    bundle_cls = BeyondArenaExperimentBundle if arena == "beyondarena" else TabArenaV0pt1ExperimentBundle
    return bundle_cls(
        models=[(model, 0)],
        model_verbosity=2,
        model_artifacts_base_path=os.environ.get(
            "TABARENA_MODEL_ARTIFACTS_BASE_PATH", tempfile.gettempdir()
        ),
        **options,
    )


def build_jobs(ctx, scope, splits, model, args):
    """One official job per selected split, grouped by the requested fit budget."""
    bundle = experiment_bundle(model, arena=args.arena, outer_experiments=args.no_cv)
    default = bundle.DEFAULT_TIME_LIMIT
    aliases = dataset_aliases(task for task, _ in splits.values())
    limits = {aliases.get(name, name): seconds for name, seconds in args.dataset_time_limit}
    if len(limits) != len(args.dataset_time_limit) or set(limits) - set(args.datasets):
        raise ValueError("Time limits must be unique and refer to selected datasets")
    if set(args.defer_datasets) - set(args.datasets):
        raise ValueError("Deferred datasets must be selected in the suite")
    groups = defaultdict(list)
    for name in args.datasets:
        groups[limits.get(name, default)].append(name)
    jobs = []
    yamls = {}
    primary = default if default in groups else next(iter(groups))
    for seconds, names in groups.items():
        experiments = bundle.build_experiments(
            num_cpus=None, num_gpus=1, memory_limit=None, time_limit=seconds,
        )
        for experiment in experiments:
            if args.no_cv:
                experiment.experiment_cls = LiteOuterRunner
            if args.backend == "native":
                experiment.method_cls = measured_method(experiment.method_cls)
        # The context applies the validation protocol when it builds the jobs.
        jobs.extend(ctx.build_jobs(experiments, task_subset=replace(scope, dataset_names=names)))
        filename = "experiments.yaml" if seconds == primary else f"experiments-{seconds}s.yaml"
        yamls[filename] = YamlExperimentSerializer.to_yaml_str(experiments=experiments)
    keys = {(j.task.dataset, j.task.repeat, j.task.fold) for j in jobs}
    if len(jobs) != len(splits) or keys != splits.keys():
        raise ValueError("Expected exactly one job for every selected dataset, repeat and fold")
    order = {name: i for i, name in enumerate(args.datasets)}
    jobs.sort(key=lambda job: order[job.task.dataset])
    return jobs, yamls, default, limits
