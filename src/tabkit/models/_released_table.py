"""Shared checkpoint and fitted-table plumbing for released inference networks."""

from pathlib import Path

from ..configuration import validate_context_options
from ..context import CacheBlock, MemberBatchContext, PreparedContext
from ..estimator import TabEstimator, _FittedContext
from ..modeling_utils import SupportSetPredictionMixin, TabModel
from ._table_views import with_table_views


class _ReleasedContext(_FittedContext):
    def embedding_networks(self):
        head = self.model.head
        resolve = getattr(head, "table_embedding_networks", None)
        return resolve(self.model.backend_) if resolve is not None else (head.network,)

    def move_with_owner(self, device):
        # TabH2O keeps the fitted table on the host and uses the network's device
        # for each prediction. The other backends also move their fitted state.
        move = getattr(self.model.backend_, "move_with_owner", None)
        if move is not None:
            move(device)


class ReleasedMemberContext(_ReleasedContext, MemberBatchContext):
    """Fitted release estimator with an explicit member cache on its backend."""

    @property
    def cache(self):
        return self.model.backend_.member_cache

    def cache_blocks(self):
        for i, tree in enumerate(self.cache.resident_batches()):
            yield CacheBlock("member_context", tree, (i,))

    def move_cache(self, device):
        self.model.backend_.member_cache = self.cache.moved(device)

    def move_with_owner(self, device):
        super().move_with_owner(device)
        self.move_cache(device)

    def move_offloaded_with_owner(self, device):
        super().move_with_owner(device)


class _ReleasedTabEstimator(TabEstimator):
    def __init__(self, head, options):
        validate_context_options(options)
        super().__init__(task=head.config.task, **options)
        self.head = head
        self._preserve_tensor = getattr(head, "supports_tab_tensor", False)
        self.supports_distribution = head.supports_distribution

    def _make_backend(self, schema):
        return self.head.table_backend(**self.options)

    def _regression_distribution(self, frame, levels, grid_size):
        # Only the outer estimator expands the grid, after all member views
        # have been planned. Keep this internal adapter on the requested levels.
        return self.backend_.predict_distribution(frame, levels)


class ReleasedTabBackbone(SupportSetPredictionMixin, TabModel):
    supports_input_grad = True
    manages_autocast = True
    supports_distribution = True

    def __init__(self, config):
        super().__init__(config)
        self.network = self.build_network(config)

    @property
    def device(self):
        return next(self.network.parameters()).device

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        network_config, state = cls.read_checkpoint(Path(path))
        config = cls.config_class(task=cls.task, network=network_config, **options)
        return cls._from_network_state(config, state)

    @with_table_views
    def prepare_support(self, x_context, y_context, *, categorical_columns=None,
                        recipe="official", **options):
        if recipe != "official":
            raise ValueError(f"Unknown {self.config.model_type} recipe: {recipe!r}")
        fitted = _ReleasedTabEstimator(self, options).fit(
            x_context, y_context, categorical_columns=categorical_columns
        )
        return PreparedContext(_ReleasedContext(fitted), kind="support",
                               rows=len(x_context), owner=self)
