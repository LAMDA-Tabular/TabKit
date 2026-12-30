"""Released filenames and estimator counts used by the v2 series."""

from functools import partial
from math import ceil

from ...batching import ServingBatchSizing
from ...inference import InferencePreset
from .._tabpfn_shared.inference import readonly_support_modules, resolve_checkpoint


def serving_batch_sizing(head, shape, classes, device):
    cfg = head.config
    groups = ceil(shape[1] / cfg.features_per_group)
    return ServingBatchSizing.transformer(
        shape[0],
        cfg.num_estimators,
        elements_per_row=(groups + 1) * cfg.emsize,
        outputs=classes or cfg.num_buckets,
    )


def checkpoint(task, root=None, *, version):
    kind = "classifier" if task == "classification" else "regressor"
    if version == "v2":
        name = (
            "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"
            if kind == "classifier"
            else "tabpfn-v2-regressor.ckpt"
        )
    else:
        name = f"tabpfn-{version}-{kind}-{version}_default.ckpt"
    return resolve_checkpoint(task, root, version, name)


def release_member_count(task, columns, *, version):
    width = 1_000_000 if version == "v2" and task == "classification" else 500
    return max(8, min(32, ceil(columns / width)))


def preset(version):
    return InferencePreset(
        tensor_input=True,
        checkpoint=partial(checkpoint, version=version),
        member_batch_size=1,
        num_estimators_for_features=partial(release_member_count, version=version),
        readonly_support_modules=readonly_support_modules,
        independent_queries=True,
        serving_batch_sizing=serving_batch_sizing,
        cache_devices=("device", "cpu", "cpu_members"),
    )
