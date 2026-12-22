from functools import partial
from pathlib import Path

from ...batching import ServingBatchSizing
from ...inference import InferencePreset
from ...weights import HubWeights


def serving_batch_sizing(head, shape, classes, device):
    arch = head.config.network_config()
    return ServingBatchSizing.row_encoder(
        shape,
        head.config.num_estimators,
        classes or arch.num_quantiles,
        device,
        cell_width=arch.embed_dim,
        row_width=arch.row_num_cls * arch.embed_dim,
        readouts=arch.row_num_cls,
        inducing_points=arch.col_num_inds,
        column_layers=arch.col_num_blocks,
        icl_layers=arch.icl_num_blocks,
    )


def resolve_weights(name, root=None, *, allow_download=True):
    if root is not None:
        root = Path(root)
        path = root / name if root.is_dir() else root
        if path.is_file() or not allow_download:
            return path
    from huggingface_hub import hf_hub_download

    if root is None:
        return Path(
            hf_hub_download("jingang/TabICL", name, local_files_only=not allow_download)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    downloaded = Path(hf_hub_download("jingang/TabICL", name, local_dir=path.parent))
    if downloaded.resolve() != path.resolve():
        from shutil import copyfileobj
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(dir=path.parent, delete=False) as target:
            pending = Path(target.name)
            try:
                with downloaded.open("rb") as source:
                    copyfileobj(source, target)
                target.close()
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
    return path


def benchmark_checkpoint(filename, root):
    if isinstance(root, HubWeights):
        return root.download("jingang/TabICL", filename)
    if root is None:
        return resolve_weights(filename)
    path = Path(root)
    return path if path.is_file() else path / filename


def member_count(rows, *, default):
    return 1 if rows >= 700_000 else default


def release_preset(checkpoint, count, *, reuse_validation_network=False):
    return InferencePreset(
        fit_offload=True,
        tensor_input=True,
        checkpoint=checkpoint,
        num_estimators=count,
        num_estimators_for_rows=partial(member_count, default=count),
        member_batch_size="auto",
        member_batch_for_shape=member_batch,
        independent_queries=True,
        serving_batch_sizing=serving_batch_sizing,
        cache_devices=("device", "cpu", "cpu_members"),
        reuse_validation_network=reuse_validation_network,
    )


def member_batch(rows, columns, members):
    cells = rows * columns
    for limit, size in ((4_000_000, 8), (6_000_000, 4), (500_000_000, 2)):
        if cells <= limit:
            return min(size, members)
    return 1


def stage_config(device, shape, *, offload_mode=None, memory_budget_mb=None, **options):
    from .._quantile_icl import stage_config as make_stage_config
    from .layers.inference_config import InferenceConfig, stage_budget_mb

    # Resolve once per fitted device. The forward loop can reuse this budget.
    if memory_budget_mb is None:
        memory_budget_mb = stage_budget_mb(device)
    return make_stage_config(
        InferenceConfig, device, shape, offload_mode=offload_mode,
        memory_budget_mb=memory_budget_mb, **options,
    )
