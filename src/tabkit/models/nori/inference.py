"""Pinned checkpoints and benchmark settings for both released sizes."""

from functools import partial

from ...inference import InferencePreset
from ...weights import release_file


RELEASES = {
    "6m": ("Synthefy/Nori", "1aca005143362552bb56c62e110ab77767cf4f77"),
    "30m": ("Synthefy/Nori-30M", "63c9f7facf9fb32c37ce3fc2fba331d524696318"),
}


def checkpoint(task, source=None, *, size):
    if task != "regression":
        raise ValueError("Nori weights support regression")
    repo, revision = RELEASES[size]
    return release_file(source, repo, "nori.pt", revision)


def preset(size):
    return InferencePreset(
        tensor_input=True,
        checkpoint=partial(checkpoint, size=size),
        cache_devices=("device", "cpu", "cpu_members"),
        max_context_rows=100_000,
    )
