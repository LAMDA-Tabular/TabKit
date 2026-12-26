"""Translate inference recipes or upstream defaults into TabArena experiments."""

import math
from pkgutil import resolve_name

from tabarena.utils.config_utils import ConfigGenerator

from benchmarks._inference import inference_overrides
from benchmarks.tabarena.records import package_git_commit, tabarena_package_version
from benchmarks.tabarena.suites import experiment_bundle
from tabkit import HubWeights, InferenceRecipe, inference_preset, load_plugin, resolve_inference_profile
from tabkit.catalog import canonical_name
from tabkit.inference.profiles import DEFAULT_PROFILE, profile_context, profile_parameters
from tabkit.integrations.tabarena import NativeTabArenaModel

TABDPT_ADAPTERS = {
    "TabDPT": "TabDPTModel",
    "TabDPT-Turbo": "TabDPTTurboModel",
    "TabDPT-1.3": "TabDPTv13Model",
}


def official_tabdpt_adapter(name):
    from tabarena.models.tabdpt import model

    adapter_name = TABDPT_ADAPTERS[name]
    adapter = getattr(model, adapter_name, None)
    if adapter is None:
        raise ValueError(f"The loaded TabArena does not provide {adapter_name}")
    return adapter


class NativeConfigGenerator(ConfigGenerator):
    """TabArena builds bag names from the class name plus this config suffix."""

    def generate_all_configs_lst(self, num_random_configs, name_id_suffix=""):
        configs = super().generate_all_configs_lst(num_random_configs, name_id_suffix)
        for config in configs:
            args = config["ag_args"]
            suffix = self.name.removeprefix(self.model_cls.ag_name)
            args["name_suffix"] = f"{suffix}{args['name_suffix']}"
        return configs


def official_model_name(name):
    try:
        return canonical_name(name)
    except ValueError:
        return name  # Allow models registered only in TabArena.


def official_benchmark_model(name, weights_dir=None, *, tabdpt_batch_size=None):
    name = official_model_name(name)
    if tabdpt_batch_size is not None and (name not in TABDPT_ADAPTERS or tabdpt_batch_size < 1):
        raise ValueError("--official-batch-size requires a positive limit and an upstream TabDPT model")
    if weights_dir is not None:
        if name not in ("Nori", "Nori-30M"):
            raise ValueError("the official baseline uses its own checkpoint loader")
        from tabarena.models.nori.model import Nori30MModel, NoriModel

        adapter, size = {
            "Nori": (NoriModel, "nori-6m"),
            "Nori-30M": (Nori30MModel, "nori-30m"),
        }[name]
        weights = inference_preset(name).resolve_weights("regression", weights_dir)
        return ConfigGenerator(
            model_cls=adapter, name=name, search_space={},
            manual_configs=[{"model_path": str(weights.resolve()), "model": size}],
        )
    if name in TABDPT_ADAPTERS:
        adapter = official_tabdpt_adapter(name)
        settings = {}
        if tabdpt_batch_size is not None:
            option = "inf_batch_size" if name == "TabDPT" else "batch_size"
            if name == "TabDPT":
                adapter._constructor_defaults = {**adapter._constructor_defaults, option: None}
            settings[option] = tabdpt_batch_size
        return ConfigGenerator(
            model_cls=adapter, name=name, search_space={}, manual_configs=[settings],
        )
    return name


def official_adapter_report(names, *, arena="tabarena"):
    """Check whether the installed TabArena can build each default experiment."""
    rows = []
    for name in dict.fromkeys(map(official_model_name, names)):
        row = {"model": name, "backend": "official"}
        try:
            model = official_benchmark_model(name)
            experiments = experiment_bundle(model, arena=arena, verbosity=0).build_experiments(
                num_cpus=None,
                num_gpus=1,
                memory_limit=None,
            )
            if not experiments:
                raise ValueError("TabArena did not build a default experiment")
        except (ImportError, KeyError, ValueError) as error:
            reason = str(error).partition(" Options are:")[0]
            row.update(available=False, reason=reason)
        else:
            experiment = experiments[0]
            adapter = experiment.method_kwargs.get("model_cls") or experiment.method_cls
            row.update(
                available=True,
                adapter=f"{adapter.__module__}.{adapter.__qualname__}",
            )
        rows.append(row)
    return {
        "tabarena_version": tabarena_package_version(),
        "tabarena_git_commit": package_git_commit("tabarena"),
        "models": rows,
    }


def prepare_model(args):
    """Resolve explicitly requested plugins and the trained task before dataset selection."""
    if not args.plugin and args.pretrained_dir is None:
        return None
    if args.backend != "native" or args.model_class:
        raise ValueError("--plugin and --pretrained-dir require a registered native model")
    for name in args.plugin:
        load_plugin(name)
    if args.pretrained_dir is None:
        return None
    path = args.pretrained_dir.expanduser()
    if not any((path / file).is_file() for file in ("model.safetensors", "head/model.safetensors")):
        raise ValueError("--pretrained-dir requires a training export or bundle with weights")
    recipe = InferenceRecipe.from_pretrained(path)
    if args.model and canonical_name(args.model) != recipe.name:
        raise ValueError(f"Expected --model {recipe.name} for this export")
    args.model = recipe.name
    return recipe


def benchmark_model(args, *, recipe=None):
    """Protect upstream defaults and route explicit native overrides through the public recipe."""
    if recipe is None and getattr(args, "pretrained_dir", None) is not None:
        recipe = prepare_model(args)
    no_cv = getattr(args, "no_cv", False)
    name = args.model or "Kumo-Small"
    options = inference_overrides(args)
    if (limit := getattr(args, "validation_query_batch_size", None)) is not None:
        if no_cv:
            raise ValueError("--no-cv uses --query-batch-size for its only fit")
        options["validation_query_batch_size"] = limit
    dynamic = getattr(args, "compile_dynamic", None)
    strict = getattr(args, "fail_on_recompile", False)
    if getattr(args, "compile", False):
        compile_config = {"fail_on_recompile": strict}
        if dynamic is not None:
            compile_config["dynamic"] = {"all": True, "rows": "rows", "static": False}[dynamic]
        options["compile_config"] = compile_config
    elif strict or dynamic is not None:
        raise ValueError("Specifying compilation behavior requires --compile")

    hub_weights = getattr(args, "hub_weights", None)
    embed = getattr(args, "embed_weights", False)
    upstream_batch = getattr(args, "official_batch_size", None)
    if args.backend == "official":
        if (options or args.profile is not None or args.memory_budget_gib is not None
                or args.model_class or args.no_share_weights or embed or hub_weights is not None):
            raise ValueError("the official baseline uses its own cache policy and checkpoint loader")
        return official_benchmark_model(name, args.weights_dir, tabdpt_batch_size=upstream_batch)
    if upstream_batch is not None:
        raise ValueError("--official-batch-size requires an official adapter")
    if args.memory_budget_gib is not None and (
        not math.isfinite(args.memory_budget_gib) or args.memory_budget_gib <= 0
    ):
        raise ValueError("memory budget must be finite and positive")
    if args.model and args.model_class:
        raise ValueError("select one of --model or --model-class")

    model_cls = resolve_name(args.model_class) if args.model_class else NativeTabArenaModel
    if not isinstance(model_cls, type) or not issubclass(model_cls, NativeTabArenaModel):
        raise ValueError("--model-class must name a NativeTabArenaModel subclass")
    preset_name = model_cls.model_name if args.model_class else name
    profile_name = args.profile or DEFAULT_PROFILE
    profile = (
        recipe.benchmark_profile(**options)
        if recipe is not None
        else resolve_inference_profile(preset_name, profile_name, benchmark=True, **options)
    )
    refit = {**profile_context(profile, "refit"), "ag.max_batch_size": profile["query_batch_size"]}
    config = profile_parameters(profile)
    if recipe is not None:
        config["pretrained_dir"] = recipe.options["pretrained_dir"]
    if getattr(args, "plugin", None):
        config["tabkit_plugins"] = args.plugin
    if no_cv:
        config.update(refit)
    else:
        config.update(profile_context(profile, "validation"))
        config["ag.refit_hyperparameters"] = refit
    if not no_cv and (limit := profile.get("validation_query_batch_size")) is not None:
        config["ag_args_fit"] = {"max_batch_size": limit}
    if args.no_share_weights:
        config["ag.share_pretrained_weights"] = False
    if embed:
        config["embed_weights"] = True
    if hub_weights is not None:
        HubWeights(**hub_weights)
        if args.weights_dir:
            raise ValueError("Pass only one of --hub-weights and --weights-dir")
        config["weights"] = hub_weights
    if args.weights_dir:
        config["weights"] = str(args.weights_dir.expanduser().absolute())
    if not args.model_class:
        config["model_name"] = name
    if args.memory_budget_gib is not None:
        config["memory_budget_bytes"] = int(args.memory_budget_gib * 2**30)
    generator = ConfigGenerator if args.model_class else NativeConfigGenerator
    return generator(
        model_cls=model_cls,
        name=None if args.model_class else f"{model_cls.ag_name}-{name}-{profile_name}",
        search_space={},
        manual_configs=[config],
    )
