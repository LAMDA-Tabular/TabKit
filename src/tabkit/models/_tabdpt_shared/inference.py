"""Weight locations and inference settings shared by the TabDPT releases."""

from dataclasses import replace
from functools import partial

from ...batching import ServingBatchSizing
from ...inference import InferencePreset
from ...weights import HubWeights, release_file

REPO = "Layer6/TabDPT"
REVISIONS = {
    "1.1": "4462ffbd1d8dea25d4862d30beed4b70cd596ae5",
    "1.2": "4462ffbd1d8dea25d4862d30beed4b70cd596ae5",
    "1.3": "a5ca6e01c0fa09ec68c73e958e5199d1932abb3a",
}


def serving_batch_sizing(head, shape, classes, device):
    # TabDPT encodes each row as a single token, including in retrieval mode.
    return ServingBatchSizing.transformer(
        shape[0],
        head.config.num_estimators,
        elements_per_row=head.network.ninp,
        outputs=classes or head.network.n_out,
    )


def _checkpoint(task, source=None, *, version, allow_auto_download=True):
    if not allow_auto_download and (source is None or isinstance(source, HubWeights)):
        source = replace(source or HubWeights(), local_files_only=True)
    filename = f"tabdpt{version.replace('.', '_')}.safetensors"
    return release_file(source, REPO, filename, REVISIONS[version])


def preset(version):
    return InferencePreset(
        tensor_input=True,
        checkpoint=partial(_checkpoint, version=version),
        weight_resolver_options=("allow_auto_download",),
        independent_queries=True,
        serving_batch_sizing=serving_batch_sizing,
        cache_devices=("device", "cpu", "cpu_members"),
    )
