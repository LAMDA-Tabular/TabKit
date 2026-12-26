"""Use common member scheduling with Lattice's typed Fourier embedding and ECDF cache."""

import numpy as np
import torch

from ...configuration import resolve_view_recipe
from ...context import PreparedContext
from ...processing_config import PostprocessingConfig
from .._quantile_icl import QuantileICLContext
from .configuration_lattice import LatticeConfig
from .layers.inference_config import InferenceConfig
from .layers.kv_cache import LatticeCache


def stage_config(device, shape, **options):
    options.setdefault("use_fa3", False)
    return InferenceConfig.for_table(device, shape, **options)


class LatticeContext(QuantileICLContext):
    supports_query_windows = False  # Common views process one query batch at a time.
    stage_config = staticmethod(stage_config)
    default_postprocessing = PostprocessingConfig(**LatticeConfig.postprocessing_defaults)

    def cell_options(self, shuffles):
        keep = self.recipe.unique_filter_.features_to_keep_
        mask = self.encoder.categorical_mask_[keep]
        if not mask.any():
            return {}
        return {"cat_mask": torch.as_tensor(mask[np.asarray(shuffles)], device=self.device)}

    def predict_point(self, x):
        return self.statistics(x, "mean")

    pack_cache = staticmethod(LatticeCache.as_tensor_tree)
    unpack_cache = staticmethod(LatticeCache.from_tensor_tree)


def prepare_table_context(
    head, x, y, categorical_columns, *, cached, recipe, stream_from_cpu=False,
    cache_content="auto", **options
):
    """Fit the selected table recipe around the same pretrained network."""
    recipe = resolve_view_recipe(recipe, head.config.lattice_views)
    if cached:
        cached = head._cache_content(cache_content)
    if recipe == "official":
        from .official import OfficialContext

        state = OfficialContext(
            head, x, y, categorical_columns, cached, stream_from_cpu, **options
        )
    elif recipe == "common":
        state = LatticeContext(
            head,
            x,
            y,
            categorical_columns,
            cache=cached,
            stream_from_cpu=stream_from_cpu,
            **options,
        )
    else:
        raise ValueError(f"Unknown Lattice recipe {recipe!r}")
    return PreparedContext(state, kind=state.kind, rows=len(x), owner=head)
