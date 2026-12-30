"""Capabilities and checkpoint selection declared by each model family."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import pandas as pd
import torch

from ..batching import BatchMemory, BatchSize, ServingBatchSizing
from ..configuration import TabConfig
from ..selection import ContextSelector
from ..weights import Checkpoint, HubWeights


@dataclass(frozen=True, kw_only=True)
class InferencePreset:
    """Checkpoint access, runtime capabilities and shape-dependent sizing for a variant.

    The inference profile owns its ensemble size and task or row schedules.
    """

    checkpoint: Callable[[str, str | Path | HubWeights | None], str | Path] = Checkpoint()
    # "numeric" allows dense numerical tables. "common" enables mixed tensors
    # only when the common preprocessing recipe is selected.
    tensor_input: bool | Literal["numeric", "common"] = False
    checkpoint_sidecars: tuple[str, ...] = ()
    weight_resolver_options: tuple[str, ...] = ()
    checkpoint_depends_on_shape: bool = False
    # Module paths safe to borrow on one device for an uncached, read-only support recipe.
    readonly_support_modules: Callable[[dict], tuple[str, ...]] | None = None
    # Opt in separately when cached fits also keep all table state outside these modules.
    readonly_context_modules: Callable[[dict], tuple[str, ...]] | None = None
    # The fold stores all fitted data outside its network and can reuse a private tree.
    reuse_validation_network: bool = False
    checkpoint_num_estimators: Callable[[str | Path], int] | None = None
    num_estimators_for_features: Callable[[str, int], int] | None = None
    member_batch_for_shape: Callable[[int, int, int], int] | None = None
    cache_validation: bool = False
    fit_offload: bool = False
    default_cache_device: str = "device"
    # None denotes a head with no member-batching option.
    member_batch_size: BatchSize | None = None
    query_batch_size: BatchSize | None = None
    independent_queries: bool = False
    cache_devices: tuple[str, ...] = ("device",)
    categorical_columns: Callable[[pd.DataFrame], tuple] | None = None
    context_selector: ContextSelector | None = None
    # Optional data-independent kernel compilation before a timed benchmark fit.
    benchmark_warmup: Callable | None = None
    max_context_rows: int | None = None
    # Families sampling their own support accept larger inputs than their per-member row budget.
    member_context_option: str | None = None
    # Benchmarks can follow the upstream draw without changing everyday inference.
    benchmark_context_sampling: str | None = None
    # Costs derived from this fitted task head's checkpoint dimensions.
    serving_batch_sizing: Callable[..., ServingBatchSizing] | None = None
    estimate_memory: (
        Callable[[TabConfig, int, int, int, torch.dtype], BatchMemory] | None
    ) = None

    @classmethod
    def for_registration(cls, default, *, inference=None, checkpoint=None):
        """Keep the family's execution capabilities when only the weights change."""
        if inference is not None and checkpoint is not None:
            raise ValueError("Pass only one of checkpoint and inference")
        preset = default if inference is None else inference
        if preset is None:
            preset = cls()
        if not isinstance(preset, cls):
            raise TypeError("Expected an InferencePreset")
        if checkpoint is None:
            return preset
        if isinstance(checkpoint, (str, dict)):
            checkpoint = Checkpoint(checkpoint.copy() if isinstance(checkpoint, dict) else checkpoint)
        if not callable(checkpoint):
            raise TypeError("Expected a filename, task mapping, Checkpoint or callable resolver")
        return replace(preset, checkpoint=checkpoint)

    def resolve_weights(self, task, weights, **options):
        """Resolve an explicit source without treating a missing local path as a download."""
        if isinstance(weights, dict):
            weights = HubWeights(**weights)
        if weights is not None and not isinstance(weights, HubWeights):
            weights = Path(weights).expanduser()
            if not weights.exists():
                raise FileNotFoundError(weights)
        path = (
            weights
            if isinstance(weights, Path) and weights.is_file()
            else Path(self.checkpoint(task, weights, **options))
        )
        for file in (
            path,
            *(path.with_name(sidecar) for sidecar in self.checkpoint_sidecars),
        ):
            if not file.is_file():
                raise FileNotFoundError(file)
        return path

    def resolve_checkpoint(self, task, *, weights=None, **options):
        """Use the family default unless an explicit file, directory or Hub source was supplied."""
        if weights is None:
            return self.checkpoint(task, None, **options)
        return self.resolve_weights(task, weights, **options)

    @property
    def benchmark_cache_device(self):
        """Stage movable member caches inside the timed prediction."""
        return "cpu_members" if "cpu_members" in self.cache_devices else self.default_cache_device

    def check_cache_device(self, name, device):
        if device not in self.cache_devices:
            raise ValueError(
                f"{name} supports cache policies {self.cache_devices}, got {device!r}"
            )

    def check_member_policy(self, name, policy):
        """Check a dynamic count before opening the checkpoint or fitting a table."""
        if policy == "auto" and self.num_estimators_for_features is not None:
            return
        if policy == "checkpoint" and self.checkpoint_num_estimators is not None:
            return
        raise ValueError(f"{name} cannot resolve num_estimators={policy!r}")


def task_setting(value, task, *, rows=None):
    """Resolve task-specific settings, including the large-table member limit."""
    if not isinstance(value, dict):
        return value
    if rows is not None and "min_rows" in value and rows >= value["min_rows"]:
        return value["at_or_above"]
    return value[task]


def resolve_preset(name):
    """Resolve aliases while keeping native-only extensions addressable by model type."""
    from ..auto import native_family

    family = native_family(name)
    if family is None or family.inference is None:
        raise ValueError(f"{name!r} has no registered inference preset")
    return family.catalog_name or name, family.inference


def inference_preset(name):
    return resolve_preset(name)[1]
