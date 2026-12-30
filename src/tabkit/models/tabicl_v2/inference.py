"""TabICL v2 release weights and TabArena ensemble settings."""

from .._tabicl_shared.inference import benchmark_checkpoint, release_preset


def checkpoint_name(task):
    return f"tabicl-{'classifier' if task == 'classification' else 'regressor'}-v2-20260212.ckpt"


def checkpoint(task, root=None):
    return benchmark_checkpoint(checkpoint_name(task), root)


def preset():
    return release_preset(checkpoint, reuse_validation_network=True)
