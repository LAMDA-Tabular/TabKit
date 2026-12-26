"""Command-line settings for Trainer's optional local reporters."""

from argparse import BooleanOptionalAction
from pathlib import Path


def tracking_arguments(parser, *, enabled):
    parser.add_argument("--trackio", action=BooleanOptionalAction, default=enabled)
    parser.add_argument("--log-jsonl", action="store_true")
    parser.add_argument("--project", default="tabkit")
    parser.add_argument("--run-name")


def tracking_options(args, *, report_to=(), **config):
    reporters = []
    if args.trackio:
        reporters.append("trackio")
    if args.log_jsonl or "jsonl" in report_to:
        reporters.append("jsonl")
    settings = {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()}
    return dict(
        report_to=tuple(reporters), trackio_project=args.project, run_name=args.run_name,
        trackio_config={**settings, **config},
    )
