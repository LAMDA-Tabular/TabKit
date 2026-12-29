"""Load published weights and plan context construction for the current table."""

from dataclasses import dataclass, replace

import torch

from ..batching import BatchPlan, ServingBatchSizing, plan_batches, workspace_budget
from ..frozen_weights import frozen_checkpoint_head
from ..nn._backends import FUSION_OPTIONS, configure_operators
from ..nn._attention_trace import strict_attention_enabled
from ..nn.attention import check_attention
from .presets import inference_preset, task_setting


def resolve_device(device):
    """Resolve an explicit automatic choice for table and tensor inference."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def check_head_config(name, task, config):
    """Validate both portable checkpoints and in-memory training heads."""
    from ..auto import native_family

    family = native_family(name)
    if family is None or config.model_type != family.config.model_type or config.task != task:
        raise ValueError("Pretrained bundle does not match this family and task")
    if any(getattr(config, key, None) != value for key, value in family.config_defaults.items()):
        raise ValueError("Pretrained bundle does not match this model variant")


def network_reuse(preset, params, cache_device, *, sequential, share_weights=True):
    """Choose safe module sharing for a temporary context or benchmark fit.

    Read-only modules can serve simultaneous contexts. Mutable workspaces
    are loaned to one live owner at a time, and only on opted-in support paths.
    """
    if not share_weights or params.get("pretrained_dir") is not None:
        return (), False
    cached = params["cache_context"]
    reuse = sequential and not cached and preset.reuse_validation_network
    declare = preset.readonly_context_modules if cached else preset.readonly_support_modules
    if declare is None or cache_device not in ("device", "cpu_members") or params.get("defer_preprocessing"):
        return (), reuse
    return declare(params.get("context_options", {})), reuse


def load_inference_head(
    name,
    *,
    task,
    shape,
    num_classes=0,
    device="cpu",
    seed=0,
    pretrained_dir=None,
    source_head=None,
    weights=None,
    weight_options=None,
    attention_backend="native",
    share_weights=True,
    reference_weights=False,
    readonly_modules=(),
    reuse_validation_network=False,
    layernorm_backend="torch",
    rotary_backend="torch",
    rmsnorm_backend="torch",
    swiglu_backend="torch",
    gated_delta_backend="torch",
    mamba3_backend="torch",
    fused_backend="torch",
    forward_numerics=None,
    preprocessing=None,
    postprocessing=None,
    num_estimators=None,
    member_batch_size=None,
    query_batch_size="default",
    attention_chunk_size=None,
    cache_device=None,
    cache_traversal=None,
    kv_cache_format=None,
    fp8_min_context=None,
    fp8_query_scaling=None,
    cached=True,
    memory_budget_bytes=None,
    dtype=None,
):
    """Load a frozen task head and resolve batching before fitting its context.

    shape describes the preprocessed training frame before the family's recipe.
    The caller applies the returned query cap and selected cache policy.
    reference_weights records checkpoint provenance for the native TabArena writer.
    readonly_modules borrows the declared submodules on this device. The caller must
    isolate the fitted model before moving it or modifying those submodules.
    reuse_validation_network lets sequential uncached folds reuse the execution
    tree of an opted-in family after the previous fold has released it.
    """
    from ..auto import native_family, task_head_factory

    family = native_family(name)
    preset = inference_preset(name)
    family.check_attention_backend(attention_backend)
    if strict_attention_enabled() and attention_backend != "native":
        # Only the device is certain before fitting. Family transforms can change key counts.
        check_attention(attention_backend, resolve_device(device), strict=True)
    rows, columns = shape
    if query_batch_size == "default":
        query_batch_size = preset.query_batch_size if cached else None
    if preset.max_context_rows is not None and rows > preset.max_context_rows:
        raise ValueError(
            f"{name} supports at most {preset.max_context_rows:,} context rows"
        )
    if cache_device is None:
        cache_device = preset.default_cache_device
    preset.check_cache_device(name, cache_device)
    if not preset.independent_queries and query_batch_size is not None:
        raise ValueError(f"{name} does not declare independent query rows")
    if preset.member_batch_size is None and member_batch_size is not None:
        raise ValueError(f"{name} does not declare member batching")
    members = (
        preset.member_batch_size if member_batch_size is None else member_batch_size
    )
    factory = task_head_factory(task)

    def checkpoint():
        options = dict(weight_options or {})
        unknown = options.keys() - set(preset.weight_resolver_options)
        if unknown:
            raise ValueError(
                f"{name} does not support weight options {sorted(unknown)}"
            )
        if preset.checkpoint_depends_on_shape:
            options["shape"] = shape
        return preset.resolve_checkpoint(task, weights=weights, **options)

    path = None
    total = num_estimators
    trained = pretrained_dir is not None or source_head is not None
    if trained:
        if weights is not None:
            raise ValueError("A pretrained bundle already contains weights")
        from ..auto import AutoConfig

        if source_head is not None and pretrained_dir is not None:
            raise ValueError("Supply only one source for the trained weights")
        saved = (
            source_head.config if source_head is not None else AutoConfig.from_pretrained(pretrained_dir)
        )
        check_head_config(name, task, saved)
        if total is None and preset.checkpoint_num_estimators is not None:
            total = saved.num_estimators
    elif total is None and preset.checkpoint_num_estimators is not None:
        path = checkpoint()
        total = preset.checkpoint_num_estimators(path)
    if total is None:
        total = preset.regression_num_estimators if task == "regression" else None
        total = preset.num_estimators if total is None else total
        if preset.num_estimators_for_features is not None:
            total = preset.num_estimators_for_features(task, columns)
        if preset.num_estimators_for_rows is not None:
            total = preset.num_estimators_for_rows(rows)
    if members == "auto" and preset.member_batch_for_shape is not None:
        members = preset.member_batch_for_shape(rows, columns, total)
    auto = "auto" in (members, query_batch_size) or memory_budget_bytes is not None
    if auto and preset.estimate_memory is None and preset.serving_batch_sizing is None:
        raise ValueError(f"{name} has no memory estimator for automatic batching")
    if auto and task == "classification" and num_classes < 1:
        raise ValueError("Provide num_classes to estimate classification memory")
    if auto and query_batch_size is None:
        if not preset.independent_queries:
            raise ValueError(
                "Budgeting an unknown query length requires independent query rows"
            )
        query_batch_size = "auto"
    operators = {
        "rmsnorm_backend": rmsnorm_backend,
        "layernorm_backend": layernorm_backend,
        "rotary_backend": rotary_backend,
        "swiglu_backend": swiglu_backend,
        "gated_delta_backend": gated_delta_backend,
        "mamba3_backend": mamba3_backend,
        "fused_backend": fused_backend,
    }
    validation_backends = None
    if reuse_validation_network and preset.reuse_validation_network and not cached:
        validation_backends = tuple(operators.items())
    # Some release numerics change the parameter dtype during checkpoint import.
    checkpoint_options = ()
    if (
        forward_numerics is not None
        and hasattr(family.config, "forward_numerics")
        and not hasattr(family.backbone, "configure_forward_numerics")
    ):
        checkpoint_options = (("forward_numerics", forward_numerics),)
    if fp8_query_scaling is not None:
        if not family.config.fp8_attention_groups:
            raise ValueError(f"{name} has no FP8 attention backend")
        checkpoint_options += (("fp8_query_scaling", fp8_query_scaling),)
    if fp8_min_context is not None:
        if not family.config.fp8_attention_groups:
            raise ValueError(f"{name} has no FP8 attention backend")
        checkpoint_options += (("fp8_min_context", fp8_min_context),)
    if kv_cache_format is not None:
        if not hasattr(family.config, "kv_cache_format"):
            raise ValueError(f"{name} has no selectable KV cache format")
        family.config.validate_kv_cache_format(kv_cache_format)
        checkpoint_options += (("kv_cache_format", kv_cache_format),)
    # Layers bind their attention chunk size at construction, including in
    # shared checkpoint templates. Updating only the head config is too late.
    if attention_chunk_size is not None:
        checkpoint_options += (("attention_chunk_size", attention_chunk_size),)
    if cache_traversal is not None:
        family.config.validate_cache_traversal(cache_traversal)
    # Bind operators when constructing a reusable, read-only network. Give
    # each backend choice its own template so a later fit cannot mutate it.
    operator_overrides = {key: value for key, value in operators.items() if value != "torch"}
    for key in operator_overrides:
        if not hasattr(family.config, key):
            raise ValueError(f"{name} has no replaceable {FUSION_OPTIONS[key]}")
    if not trained and (preset.readonly_support_modules or preset.readonly_context_modules):
        checkpoint_options += tuple(operator_overrides.items())
    if trained:
        settings = dict(
            attention_backend=attention_backend,
            kv_cache_format=kv_cache_format, fp8_query_scaling=fp8_query_scaling,
            fp8_min_context=fp8_min_context, attention_chunk_size=attention_chunk_size,
        )
        if source_head is None:
            head = factory.from_pretrained(pretrained_dir, device=device, **settings)
        else:
            # Rebuild the inference modules as on reload. A fit can change buffers,
            # precision and operators, so never freeze or mutate the optimizer's model.
            config = replace(saved, **{k: v for k, v in settings.items() if v is not None})
            with torch.random.fork_rng(devices=[]):
                head = factory.from_config(config)
            state = {k: v.clone() for k, v in source_head.state_dict().items()}
            head.load_state_dict(state, assign=True)
            head.to(resolve_device(device)).eval()
        head.requires_grad_(False)
        head.config = replace(head.config, seed=seed, num_estimators=total)
    else:
        head = frozen_checkpoint_head(
            factory,
            name,
            path if path is not None else checkpoint(),
            attention_backend=attention_backend,
            checkpoint_options=checkpoint_options,
            device=resolve_device(device),
            share=share_weights,
            reference=reference_weights,
            readonly_modules=readonly_modules,
            validation_backends=validation_backends,
            checkpoint_sidecars=preset.checkpoint_sidecars,
            seed=seed,
            num_estimators=total,
        )
    if auto:
        device = next(head.parameters()).device
    if auto and preset.estimate_memory is None:
        # The same fitted-head cost hook used by table profiles is sufficient for
        # tensor callers too. Here the query estimate precedes cache construction.
        cost = preset.serving_batch_sizing(head, shape, num_classes, device)
        family_plan = plan_batches(
            total_members=total,
            members=total if members == "auto" else members,
            queries=None if query_batch_size == "auto" else query_batch_size,
            cache_device=cache_device,
            cached=cached,
        )
        plan = cost.fit_plan(
            total,
            member_batch_size,
            family_plan.member_batch_size,
            query_batch_size,
            device,
            memory_budget_bytes,
        )
        if query_batch_size == "auto":
            budget = cost.query_budget(device, memory_budget_bytes, 0)
            plan = replace(
                plan, query_batch_size=cost.queries(plan.member_batch_size, budget)
            )
    else:
        memory = budget = None
        if auto:
            budget = workspace_budget(device, memory_budget_bytes)
            if dtype is None:
                dtype = torch.float16 if device.type == "cuda" else torch.float32
            memory = preset.estimate_memory(
                head.config, rows, columns, num_classes, dtype
            )
        plan = plan_batches(
            total_members=total,
            members=members,
            queries=query_batch_size,
            cache_device=cache_device,
            cached=cached,
            memory=memory,
            budget=budget,
        )
    overrides = {
        k: v
        for k, v in (
            ("cache_traversal", cache_traversal),
            ("preprocessing", preprocessing),
            ("postprocessing", postprocessing),
        )
        if v is not None
    }
    for key, backend in operators.items():
        if hasattr(head.config, key) and getattr(head.config, key) != backend:
            overrides[key] = backend
    if preset.member_batch_size is not None:
        overrides["member_batch_size"] = plan.member_batch_size
    if overrides:
        head.config = replace(head.config, **overrides)
    if operators.keys() & overrides.keys():
        configure_operators(head, head.config)
    if forward_numerics is not None and "forward_numerics" not in dict(
        checkpoint_options
    ):
        if not hasattr(head, "configure_forward_numerics"):
            raise ValueError(f"{name} does not support choosing forward_numerics")
        head.configure_forward_numerics(forward_numerics)
    return head, plan


@dataclass(frozen=True)
class LoadedHead:
    """Task head and its initial batch limits, before the table cache exists."""

    head: torch.nn.Module
    plan: BatchPlan | None = None
    sizing: ServingBatchSizing | None = None
    auto_query_rows: bool = False
    member_context_rows: int | None = None
    borrowed: bool = False


def load_profile_head(
    name,
    task,
    shape,
    num_classes,
    params,
    *,
    device,
    seed,
    cache_device,
    query_limit,
    share_weights=True,
    reference_weights=False,
    readonly_modules=(),
    reuse=False,
    source_head=None,
):
    """Load the native network, then size its context using the live device budget."""
    if query_limit not in (None, "auto") and (
        type(query_limit) is not int or query_limit < 1
    ):
        raise ValueError("query batch size must be a positive integer or 'auto'")
    count = task_setting(params.get("num_estimators"), task, rows=shape[0])
    preset = inference_preset(name)
    sizing = preset.serving_batch_sizing
    members = task_setting(params.get("member_batch_size"), task)
    config_overrides = dict(params.get("config_overrides") or {})
    cap = params.get("memory_budget_bytes")
    head, plan = load_inference_head(
        name,
        task=task,
        shape=shape,
        num_classes=num_classes,
        device=device,
        seed=seed,
        pretrained_dir=params.get("pretrained_dir"),
        source_head=source_head,
        weights=params.get("weights"),
        weight_options=params.get("weight_options"),
        attention_backend=params.get("attention_backend", "native"),
        attention_chunk_size=config_overrides.pop("attention_chunk_size", None),
        **{key: params.get(key, "torch") for key in FUSION_OPTIONS},
        forward_numerics=params.get("forward_numerics"),
        preprocessing=params.get("preprocessing"),
        share_weights=share_weights,
        reference_weights=reference_weights,
        readonly_modules=readonly_modules,
        reuse_validation_network=reuse,
        num_estimators=count,
        member_batch_size=1 if sizing and members == "auto" else members,
        query_batch_size=(
            None if sizing else ("default" if query_limit is None else query_limit)
        ),
        cache_device=cache_device,
        cache_traversal=params.get("cache_traversal"),
        kv_cache_format=params.get("kv_cache_format"),
        fp8_min_context=params.get("fp8_min_context"),
        fp8_query_scaling=params.get("fp8_query_scaling"),
        cached=params["cache_context"],
        memory_budget_bytes=None if sizing else cap,
    )
    if config_overrides:
        head.config = replace(head.config, **config_overrides)
    if settings := params.get("member_config"):
        head.config = head.config.with_member_settings(settings)
    # Sparse output settings inherit the final family and checkpoint defaults.
    if params.get("postprocessing") is not None:
        head.config = replace(head.config, postprocessing=params["postprocessing"])
    sampled_rows = None
    if key := preset.member_context_option:
        limit = getattr(head.config, key, (params.get("context_options") or {}).get(key))
        if limit is not None:
            from ..preprocessing.context import validate_context_limit

            sampled_rows = min(shape[0], validate_context_limit(limit))
            shape = (sampled_rows, shape[1])
    cost = None
    if sizing is not None:
        if query_limit is not None and not preset.independent_queries:
            raise ValueError(f"{name} does not support independent query batches")
        device = next(head.parameters()).device
        total = head.config.num_estimators
        cost = sizing(head, shape, num_classes, device)
        plan = cost.fit_plan(
            total, members, plan.member_batch_size, query_limit, device, cap
        )
        if preset.member_batch_size is not None:
            head.config = replace(
                head.config, member_batch_size=plan.member_batch_size
            )
    return LoadedHead(
        head, plan, cost, query_limit == "auto", sampled_rows,
        borrowed=bool(readonly_modules) or reuse,
    )
