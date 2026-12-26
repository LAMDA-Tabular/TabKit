"""Portable network construction without fitted-table or execution settings."""

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .configuration import TabConfig


def _network_fields(config):
    if config.architecture_fields is not None:
        return config.architecture_fields
    # Many families already keep all network parameters in one nested dictionary.
    names = {f.name for f in fields(config)}
    if names.intersection({"architecture", "network"}):
        return tuple(sorted(names.intersection({"size", "architecture", "network"})))
    # Flat, externally registered configs inherit only shared runtime fields.
    shared = {f.name for f in fields(TabConfig)}
    shared.update(("preprocessing", "postprocessing", "member_batch_size", "max_query_rows"))
    return tuple(sorted(names - shared))


@dataclass(frozen=True, kw_only=True)
class TabArchitectureConfig:
    """Only the model family, head task and parameters that construct its network."""

    model_type: str
    task: str = "classification"
    parameters: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.task not in ("classification", "regression"):
            raise ValueError("Unknown architecture task")
        if not isinstance(self.parameters, dict) or self.parameters.keys() & {"task", "model_type"}:
            raise ValueError("Specify the family and task outside architecture parameters")
        # Normalize tuple-valued dimensions to their portable JSON representation.
        values = json.loads(json.dumps(self.parameters, allow_nan=False))
        object.__setattr__(self, "parameters", values)

    @classmethod
    def from_config(cls, config: TabConfig):
        parameters = {name: getattr(config, name) for name in _network_fields(config)}
        return cls(model_type=config.model_type, task=config.task, parameters=parameters)

    def to_config(self, **options):
        """Attach optional processing or execution settings at construction time."""
        from .auto import AutoConfig, native_family

        family = native_family(self.model_type)
        if family is None:
            raise ValueError(f"Unknown architecture {self.model_type!r}")
        names = set(_network_fields(family.config))
        if extra := self.parameters.keys() - names:
            raise ValueError(f"Non-architecture parameters: {sorted(extra)}")
        if conflicts := options.keys() & (names | {"task", "model_type", "interface"}):
            raise ValueError(
                f"Set architecture parameters on the architecture: {sorted(conflicts)}"
            )
        return AutoConfig.for_model(
            self.model_type, interface="native", task=self.task, **self.parameters, **options
        )

    def save_pretrained(self, directory):
        self.to_config()
        path = Path(directory) / "architecture.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, allow_nan=False) + "\n", encoding="utf8")

    @classmethod
    def from_pretrained(cls, directory):
        path = Path(directory) / "architecture.json"
        config = cls(**json.loads(path.read_text(encoding="utf8")))
        config.to_config()
        return config
