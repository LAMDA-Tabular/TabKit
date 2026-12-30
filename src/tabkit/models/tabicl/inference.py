"""TabICL v1 release weights and TabArena ensemble settings."""

from .._tabicl_shared.inference import benchmark_checkpoint, release_preset


def checkpoint_name(task):
    if task != "classification":
        raise ValueError("TabICL v1 supports classification only")
    return "tabicl-classifier-v1.1-20250506.ckpt"


def checkpoint(task, root=None):
    return benchmark_checkpoint(checkpoint_name(task), root)


def preset():
    return release_preset(checkpoint, reuse_validation_network=True)
