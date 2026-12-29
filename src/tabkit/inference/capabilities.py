"""Check a resolved table recipe against task-specific model declarations."""

from ..catalog import _requirements, model_info
from ..nn.attention import check_attention, group_setting
from ..postprocessing import tensor_output_steps
from ..preprocessing.features import tensor_feature_steps
from .loading import resolve_device


def _missing(recipe, settings):
    for key, expected in settings.items():
        if key == "preprocessing":
            if recipe.processing["view_source"] == "shared" and all(
                recipe.processing["features"].get(k) == v for k, v in expected.items()
            ):
                continue
        elif recipe.execution.get(key) == expected:
            continue
        return f"requires {key}={expected!r}"
    return None


def _restrictions(recipe, native, requested):
    execution, processing = recipe.execution, recipe.processing
    blocked = {}
    if not execution["cache_context"]:
        for key in ("cpu_members", "kv_quantization", "tensor_query", "member_contexts", "support_embeddings"):
            blocked[key] = "requires cache_context=True"
    elif reason := _missing(recipe, native["kv_cache_requires"]):
        blocked["kv_quantization"] = reason

    if execution.get("num_contexts", 1) > 1:
        for key in ("logits", "member_scores", "member_contexts", "support_embeddings"):
            blocked[key] = "requires a single context"
    if execution.get("context_selector") is not None:
        blocked["member_contexts"] = "explicit member contexts replace context_selector"
    if processing.get("context_sampling") == "shared":
        blocked["member_contexts"] = "requires per-member row sampling"
    if processing["view_source"] == "shared" and native.get("normalized_views"):
        blocked["logits"] = "the shared views expose normalized class scores only"

    if native["tensor_input"] == "common" and processing.get("input_recipe") != "common":
        blocked["tensor_input"] = "requires the common input recipe"
    if not tensor_feature_steps(processing["feature_steps"]):
        blocked["tensor_input"] = blocked["tensor_query"] = "feature steps must accept tensor input"
    elif not tensor_output_steps(processing["output_steps"]):
        blocked["tensor_query"] = "output transforms must be registered with tensor_input=True"
    elif reason := _missing(recipe, native["tensor_query_requires"].get(recipe.task, {})):
        blocked["tensor_query"] = reason

    sites = native["attention_readouts"].get(recipe.task, ())
    if not execution["cache_context"]:
        blocked["decoder_readout"] = blocked["last_icl_readout"] = "requires cache_context=True"
    elif execution.get("num_contexts", 1) > 1:
        blocked["decoder_readout"] = blocked["last_icl_readout"] = "inspect each context_estimators_ entry"
    elif group_setting(execution.get("attention_backend") or "native", "icl") not in (
        "sdpa", "chunked_sdpa", "native",
    ):
        blocked["last_icl_readout"] = "requires SDPA for ICL attention"
    elif (
        group_setting(execution.get("kv_cache_format") or "native", "icl") not in ("native", "auto")
        and not native["quantized_key_readout"]
    ):
        blocked["last_icl_readout"] = "requires unquantized keys"
    if sites and all(f"{site}_readout" in blocked for site in sites):
        blocked["attention_readout"] = blocked[f"{sites[0]}_readout"]

    if "fp8_attention" in requested:
        fitted = execution.get("fitted", {})
        device = fitted.get("device") or resolve_device(recipe.options.get("device") or "auto")
        if reason := check_attention("fp8", device)["icl"]["reason"]:
            blocked["fp8_attention"] = reason
    return blocked


def matches_options(info, task, required, options):
    """Check only the remaining recipe constraints after the catalog's static filter."""
    from ..auto import AutoModel

    try:
        model = AutoModel.from_name(info["name"], task=task, **options)
        if not hasattr(model, "check_capabilities"):
            return not options
        recipe = model.recipe
    except (ValueError, TypeError, NotImplementedError):
        # An option valid on one family may not exist on another.
        return False
    return not required or required.isdisjoint(_restrictions(recipe, info["native"], required))


def check_capabilities(recipe, requires, *, strict):
    info = model_info(recipe.name)
    declared = set(info["capabilities_by_task"][recipe.task])
    requested = _requirements(requires) if requires else declared
    blocked = _restrictions(recipe, info["native"], requested & declared)
    unavailable = {
        key: blocked[key] if key in declared else f"not declared for {recipe.task}"
        for key in sorted(requested) if key not in declared or key in blocked
    }
    if strict and unavailable:
        reasons = ", ".join(f"{key} ({value})" for key, value in unavailable.items())
        raise ValueError(f"{recipe.name} {recipe.task}: {reasons}")
    return {
        "compatible": not unavailable,
        "available": tuple(sorted(requested - unavailable.keys())),
        "unavailable": unavailable,
    }
