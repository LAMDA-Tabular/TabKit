"""Portable, unfitted processing policies for native task heads."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

USE_SAVED = object()
PROCESSOR_FILE = "processor_config.json"
DECODER_FILE = "decoder_config.json"
INFERENCE_FILE = "inference_config.json"


def _write_policy(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / path.name
        tmp.write_bytes(payload)
        tmp.replace(path)


class ProcessingPolicy:
    """Only named, JSON-serializable operations travel with the model."""

    def _payload(self):
        text = json.dumps(asdict(self), indent=2, allow_nan=False) + "\n"
        return text.encode("utf8")

    def save_pretrained(self, directory):
        _write_policy(Path(directory) / self.config_filename, self._payload())

    @classmethod
    def from_pretrained(cls, directory, **hub_options):
        from .hub import resolve_pretrained

        path = resolve_pretrained(directory, **hub_options)
        return _read_policy(cls, path, _metadata(path))


class AutoProcessor:
    """Load the shared raw-table processor from a local or Hub head."""

    @classmethod
    def from_pretrained(cls, directory, **hub_options):
        from .hub import resolve_pretrained
        from .processing import TabProcessor

        path = resolve_pretrained(directory, **hub_options)
        metadata = _metadata(path)
        if metadata and PROCESSOR_FILE not in metadata and not (path / PROCESSOR_FILE).exists():
            return TabProcessor()
        return _read_policy(TabProcessor, path, metadata)


def _metadata(path):
    from safetensors import safe_open

    weights = path / "model.safetensors"
    if not weights.is_file():
        return {}
    with safe_open(weights, framework="pt") as snapshot:
        return snapshot.metadata() or {}


def _read_payload(name, path, metadata):
    expected = metadata.get(name)
    file = path / name
    if expected is not None and not file.is_file():
        raise ValueError(f"Missing {name} required by these weights")
    payload = file.read_bytes()
    if expected is not None and hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"{name} does not match the exported weights")
    return json.loads(payload)


def _read_policy(cls, path, metadata):
    return cls(**_read_payload(cls.config_filename, path, metadata))


def inference_payload(recipe):
    from .configuration import TabEstimatorConfig

    if recipe is None:
        return None
    config = TabEstimatorConfig(name=recipe.name, task=recipe.task, options=recipe.options)
    return (json.dumps(asdict(config), indent=2, allow_nan=False) + "\n").encode("utf8")


def _read_inference(path, metadata):
    from .configuration import TabEstimatorConfig

    if INFERENCE_FILE not in metadata:
        raise ValueError("This task head has no saved inference_recipe")
    return TabEstimatorConfig(**_read_payload(INFERENCE_FILE, path, metadata))


def load_head_estimator(path, *, optional=False):
    """Point a verified estimator policy at the colocated native weights."""
    metadata = _metadata(path)
    if optional and INFERENCE_FILE not in metadata:
        return None
    config = _read_inference(path, metadata)
    return replace(config, options={**config.options, "pretrained_dir": str(path.absolute())})


def export_policies(processor, decoder, recipe):
    from .decoding import TabOutputDecoder
    from .processing import TabProcessor

    # Hash and write the very same bytes, even if the caller edits nested options.
    payloads = {INFERENCE_FILE: inference_payload(recipe)}
    for policy, cls in ((processor, TabProcessor), (decoder, TabOutputDecoder)):
        if policy is not None and type(policy) is not cls:
            raise TypeError(f"Only {cls.__name__} is portable. Save custom hooks separately.")
        payloads[cls.config_filename] = None if policy is None else policy._payload()
    return payloads


def policy_digests(payloads):
    return {
        name: hashlib.sha256(data).hexdigest()
        for name, data in payloads.items()
        if data is not None
    }


def save_policies(path, payloads):
    for name, data in payloads.items():
        if data is None:
            # A new export in a reused directory must not inherit old transforms.
            (path / name).unlink(missing_ok=True)
        else:
            _write_policy(path / name, data)


def load_policies(model, path, metadata):
    from .auto import AutoModel
    from .decoding import TabOutputDecoder
    from .inference.loading import check_head_config
    from .processing import TabProcessor

    for cls, attribute in (
        (TabProcessor, "processing_class"),
        (TabOutputDecoder, "output_decoder"),
    ):
        if cls.config_filename in metadata or (path / cls.config_filename).is_file():
            setattr(model, attribute, _read_policy(cls, path, metadata))
    if INFERENCE_FILE in metadata:
        config = _read_inference(path, metadata)
        check_head_config(config.name, config.task, model.config)
        model.inference_recipe = AutoModel.from_config(config).recipe
