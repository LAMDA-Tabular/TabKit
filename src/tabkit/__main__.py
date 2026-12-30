"""Inspect models, start an extension and run a benchmark from a checkout."""

import argparse
import json
from pathlib import Path

from . import __version__, list_models, load_plugin, model_info

_TEMPLATES = {"deepnw": "tabkit_deepnw", "gated-kumo": "gated_kumo"}
_SUITES = ("tabarena-lite", "tabarena-full", "beyondarena-quickstart", "beyondarena-lite", "talent")


def _checkout(parser):
    for root in (Path(__file__).resolve().parents[2], Path.cwd()):
        if (root / "src/tabkit/__main__.py").is_file() and (root / "benchmarks/_inference.py").is_file():
            return root
    parser.error("Run this command from a TabKit checkout or install it with python -m pip install -e .")


def _init_project(parser, template, destination):
    from shutil import copyfile

    source = _checkout(parser) / "examples" / "templates" / template.replace("-", "_")
    module = _TEMPLATES[template]
    if destination.exists():
        parser.error(f"{destination} already exists. Choose a new directory.")
    destination.mkdir(parents=True)
    files = (
        source / "README.md", source / "pyproject.toml",
        *(source / module).glob("*.py"), *(source / "tests").glob("test_*.py"),
    )
    for file in files:
        target = destination / file.relative_to(source)
        target.parent.mkdir(exist_ok=True)
        copyfile(file, target)
    print(f"Created {destination}. See {destination / 'README.md'} for installation and tests.")


def _benchmark(parser, suite, remaining):
    import sys
    from importlib import import_module

    arena = suite.partition("-")[0]
    runner = "talent" if arena == "talent" else "tabarena"
    # Keep optional dependencies and protocol implementations in the checkout.
    root = str(_checkout(parser))
    sys.path.insert(0, root)
    try:
        module = import_module(f"benchmarks.{runner}.main")
        return module.main(remaining, suite=suite)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] not in {"tabarena", "bencheval", "autogluon", "data_foundry"}:
            raise
        parser.error(f"Missing {exc.name}. Install the {arena}-benchmark group from the checkout.")
    finally:
        sys.path.remove(root)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tabkit", allow_abbrev=False)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    catalog = commands.add_parser("list-models", help="List available models")
    catalog.add_argument("--task", choices=("classification", "regression"))
    catalog.add_argument("--requires", nargs="+", default=(), help="Require all listed capabilities")
    catalog.add_argument(
        "--interface", choices=("estimator", "native"), default="estimator"
    )
    info = commands.add_parser(
        "model-info", help="Show supported tasks, options and execution defaults as JSON"
    )
    info.add_argument("name", help="Model name or alias")
    check = commands.add_parser("check-model", help="Check a registered model on CPU")
    check.add_argument("name")
    check.add_argument("--task", choices=("classification", "regression"), required=True)
    check.add_argument("--pretrained-dir", type=Path, help="Check a local export instead of a fresh head")
    for command in (catalog, info, check):
        command.add_argument("--plugin", action="append", default=[], help="Load a trusted installed plugin")
    init = commands.add_parser("init", help="Copy a standalone model project from the checkout")
    init.add_argument("directory", type=Path)
    init.add_argument("--template", choices=_TEMPLATES, default="deepnw")
    benchmark = commands.add_parser(
        "benchmark", allow_abbrev=False, add_help=False, help="Run a suite from the checkout",
        description="Select a suite and use --help to see its options.",
    )
    benchmark.add_argument("--suite", choices=_SUITES)
    benchmark.add_argument("-h", "--help", action="store_true", help="Show available suites or suite options")
    args, remaining = parser.parse_known_args(argv)
    if args.command == "benchmark":
        if not args.suite:
            if args.help:
                return benchmark.print_help()
            benchmark.error("the following arguments are required: --suite")
        if args.help:
            remaining.append("--help")
        return _benchmark(benchmark, args.suite, remaining)
    if remaining:
        parser.error(f"unrecognized arguments: {' '.join(remaining)}")
    if args.command == "init":
        return _init_project(init, args.template, args.directory)

    try:
        for plugin in args.plugin:
            load_plugin(plugin)
        if args.command == "check-model":
            from .testing import check_model

            details = check_model(args.name, args.task, pretrained_dir=args.pretrained_dir)
        elif args.command == "model-info":
            details = model_info(args.name)
        else:
            for name in list_models(args.task, interface=args.interface, requires=args.requires):
                print(name)
            return
        print(json.dumps(details, indent=2, ensure_ascii=False))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
