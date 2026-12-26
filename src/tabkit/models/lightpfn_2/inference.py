"""Published checkpoints and execution settings for LightPFN2."""

from ...inference import InferencePreset
from ...nn._backends import fused_kernels
from .._lightpfn_shared.batching import release_members, serving_batch_sizing
from .._lightpfn_shared.weights import readonly_network
from .checkpoint import weights


def checkpoint(task, source=None):
    return weights.resolve(task, source)


@fused_kernels("auto")
def _warmup(problem_type, params):
    if params.get("fused_backend", "auto") == "torch":
        return
    from .ensemble.warmup import warmup

    source = params.get("weights")
    release = preset()
    kwargs = {}
    for task, role in (("classification", "classifier"), ("regression", "regressor")):
        if problem_type is None or (task == "regression") == (
            problem_type == "regression"
        ):
            kwargs[f"{role}_kwargs"] = {
                "checkpoint": release.resolve_weights(task, source)
            }
    warmup(
        "cuda",
        classification="classifier_kwargs" in kwargs,
        regression="regressor_kwargs" in kwargs,
        n_estimators=params.get("num_estimators", 8),
        **kwargs,
    )


def preset():
    return InferencePreset(
        tensor_input=True,
        checkpoint=checkpoint,
        checkpoint_sidecars=("config.json",),
        member_batch_size="auto",
        member_batch_for_shape=release_members,
        independent_queries=True,
        serving_batch_sizing=serving_batch_sizing,
        num_estimators=8,
        readonly_support_modules=readonly_network,
        readonly_context_modules=readonly_network,
        benchmark_warmup=_warmup,
        cache_devices=("device", "cpu", "cpu_members"),
    )
