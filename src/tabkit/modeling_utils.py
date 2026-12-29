"""Common PyTorch model operations for tabular foundation models."""

import json
import os
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from filelock import FileLock
from safetensors.torch import save_file

from .hub import HubMixin
from .modeling_outputs import TabModelOutput, capture_layers, table_output
from .processing_io import USE_SAVED, export_policies, policy_digests, save_policies
from .tab_tensor import TabTensor
from .training import FineTuningMixin

_INPUT_GRAD = ContextVar("tabkit_input_grad", default=False)


def categorical_mask_for(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Resolve an omitted column mask as an all-numerical table."""
    shape = (*x.shape[:-2], x.size(-1))
    if mask is None:
        return x.new_zeros(shape, dtype=torch.bool)
    if mask.device == x.device and mask.shape == shape:
        return mask
    return mask.to(x.device).expand(shape)


def input_grad_enabled() -> bool:
    """Whether an outer tensor forward needs a graph through inference stages."""
    return torch.is_grad_enabled() and _INPUT_GRAD.get()


@contextmanager
def _track_input_grad():
    token = _INPUT_GRAD.set(True)
    try:
        yield
    finally:
        _INPUT_GRAD.reset(token)


class SupportSetPredictionMixin:
    """Predict a table episode with a family's uncached fitted support."""

    def _episode_support(self, task):
        return self.prepare_support(
            task.x_context, task.y_context, categorical_columns=task.categorical_columns
        )

    def predict(self, task, **options):
        with self._episode_support(task) as context:
            return context.predict(task.x_query, **options)

    def predict_point(self, task):
        with self._episode_support(task) as context:
            return context.predict_point(task.x_query)


class OptionalCacheMixin(SupportSetPredictionMixin):
    """Use one context builder for uncached support and cached queries."""

    def prepare_support(self, *args, **options):
        return self.prepare_context(*args, cache=False, **options)


class CachedSupportMixin(SupportSetPredictionMixin):
    """Promote fitted support to a member cache when that table permits reuse."""

    supports_member_cache = True

    @torch.no_grad()
    def prepare_context(self, *args, stream_from_cpu=False, **options):
        fitted = self.prepare_support(*args, **options)
        build = getattr(fitted._state, "build_cache", None)
        if build is not None:
            fitted.kind = build(stream_from_cpu)
        return fitted


class TabModel(torch.nn.Module, HubMixin, FineTuningMixin):
    """Base for native backbones and task heads with batched episodes and checkpoints."""

    config_class = None
    processing_class = None
    output_decoder = None
    inference_recipe = None
    supports_dense_tables = True
    supports_input_grad = False
    supports_missing_values = False
    # A fitted recipe must publish an aligned member axis before pooling.
    supports_member_scores = False
    can_capture_support = False
    # Minimal estimator options for cached tensor queries. None means unsupported.
    tensor_query_requires = None
    uses_categorical_mask = False
    row_embedding_site = None
    feature_embedding_site = None
    component_paths = {}
    icl_layer_path = None
    # Optional submodule exposing rows when the whole block returns a cell grid.
    icl_row_path = ""
    explicit_query_layers = False
    # Serial encoders expose one [rows, ...] tensor per table to their hooks.
    serial_table_layers = False
    quantized_key_readout = False
    row_embeddings_batch_first = True
    classification_output = "class_scores"
    regression_output = "regression_scores"

    def __init__(self, config):
        super().__init__()
        if self.config_class is not None and not isinstance(config, self.config_class):
            raise TypeError(
                f"{type(self).__name__} requires {self.config_class.__name__}"
            )
        if getattr(self, "task", config.task) != config.task:
            raise ValueError("Task head and model configuration disagree")
        self.config = config
        self._context_generation = 0

    @classmethod
    def _from_network_state(cls, config, weights, *, assign=False, whole_model=False):
        """Load a strictly matching network after the family decodes its checkpoint.

        Opt into meta initialization only when all inference buffers can be
        reconstructed and checkpoint dtypes should be kept without conversion.
        """
        with torch.device("meta") if assign else nullcontext():
            model = cls(config)
        # Some families register layers directly on the backbone.
        target = model if whole_model else model.network
        target.load_state_dict(weights, strict=True, assign=assign)
        return model.eval()

    def _component_paths(self):
        paths = {
            role: path[self.config.task] if isinstance(path, dict) else path
            for role, path in self.component_paths.items()
        }
        if self.icl_layer_path:
            paths["icl_layers"] = self.icl_layer_path
        return paths

    @property
    def components(self):
        """Resolve family roles to live modules without registering duplicate weights."""
        return {role: self.get_submodule(path) for role, path in self._component_paths().items()}

    def replace_component(self, role, module):
        """Install a compatible module, invalidate prepared contexts and return the old module."""
        paths = self._component_paths()
        if role not in paths:
            raise ValueError(f"Unknown component {role!r}. Available roles: {', '.join(paths)}")
        if not isinstance(module, torch.nn.Module):
            raise TypeError("A replacement component must be a torch.nn.Module")
        path = paths[role]
        previous = self.get_submodule(path)
        if previous is module:
            return previous
        parent = self.get_submodule(path.rpartition(".")[0])
        if any(child is parent for child in module.modules()):
            raise ValueError("A replacement component cannot contain its parent module")
        if isinstance(previous, torch.nn.ModuleList) and (
            not isinstance(module, torch.nn.ModuleList) or len(module) != len(previous)
        ):
            raise ValueError(f"{role} requires a ModuleList with {len(previous)} layers")
        for attr in ("in_features", "out_features"):
            size = getattr(previous, attr, None)
            if size is not None and getattr(module, attr, size) != size:
                raise ValueError(f"{role} requires {attr}={size}")
        self.set_submodule(path, module.train(previous.training), strict=True)
        self.invalidate_contexts()
        return previous

    def invalidate_contexts(self):
        """Invalidate previously prepared handles after out-of-band weight changes."""
        self._context_generation += 1

    def _context_buffers(self):
        return self.buffers()

    def _context_version(self):
        def stamp(t):
            version = None if torch.is_inference(t) else t._version
            return id(t), t.data_ptr(), t.device, t.dtype, version

        return (
            self._context_generation,
            self.training,
            tuple(stamp(t) for t in self.parameters()),
            tuple(stamp(t) for t in self._context_buffers()),
        )

    def output_levels(self, width, device):
        """Default open quantile grid. Families with a checkpoint grid override it."""
        return torch.arange(1, width + 1, device=device, dtype=torch.float32) / (width + 1)

    def output_borders(self, device):
        """The network's bin edges, before fitting or reversing table target transforms."""
        return None

    def _icl_rows(self, state):
        """Return an ICL layer's row tokens in batch-first order."""
        return state if self.row_embeddings_batch_first else state.transpose(0, 1)

    def forward_tables(
        self,
        x: torch.Tensor | TabTensor | list[TabTensor] | tuple[TabTensor, ...],
        y_context: torch.Tensor,
        categorical_mask: torch.Tensor | None = None,
        *,
        return_dict: bool = False,
        output_row_embeddings: bool = False,
        output_hidden_states: bool = False,
        output_feature_embeddings: bool = False,
        hidden_layers: tuple[str, ...] = (),
    ) -> torch.Tensor | TabModelOutput:
        """Run one member on encoded, batch-first tables without fitting a recipe.

        x: [batch, support + query rows, columns], or one or more equal-shaped TabTensor objects.
        y_context: [batch, support rows]. No query targets are accepted.
        categorical_mask: optional bool [batch, columns] for mask-aware networks.

        The leading output axes are [batch, query rows]. The remaining axes
        depend on the native task head. Request a structured result with
        return_dict, output_row_embeddings, output_hidden_states,
        output_feature_embeddings or named hidden_layers.

        For input gradients, pass floating-point x with requires_grad=True
        under normal PyTorch grad mode. This preserves the model's eval mode.
        """
        if not self.supports_dense_tables:
            raise TypeError(
                f"{self.config.model_type} requires tokenized named tables. "
                "Use prepare_support or forward(data)."
            )
        if isinstance(x, (TabTensor, list, tuple)):
            if categorical_mask is not None:
                raise ValueError("TabTensor already declares its categorical mask")
            tables = (x,) if isinstance(x, TabTensor) else x
            if y_context.ndim == 1:
                y_context = y_context.unsqueeze(0)
            if y_context.ndim != 2 or y_context.size(0) != len(tables):
                raise ValueError("TabTensor requires one support label vector per table")
            x, categorical_mask = TabTensor.stack(
                tables, dtype=next(self.parameters()).dtype, support_rows=y_context.size(1)
            )
        if x.ndim != 3 or y_context.ndim != 2 or x.shape[0] != y_context.shape[0]:
            raise ValueError(
                "Expected x [batch, rows, columns] and y_context [batch, support rows]"
            )
        if not 0 < y_context.size(1) < x.size(1):
            raise ValueError("Expected both support and query rows")
        if categorical_mask is not None and (
            categorical_mask.dtype != torch.bool
            or categorical_mask.shape != (x.size(0), x.size(2))
        ):
            raise ValueError("Expected a boolean categorical_mask [batch, columns]")
        capture = nullcontext()
        if (
            output_row_embeddings
            or hidden_layers
            or output_hidden_states
            or output_feature_embeddings
        ):
            capture = capture_layers(
                self, x, y_context,
                embeddings=output_row_embeddings, layers=hidden_layers,
                features=output_feature_embeddings, hidden=output_hidden_states,
            )
        # Training also needs saved activations when the input itself is constant.
        track = (self.training or x.requires_grad or y_context.requires_grad) and torch.is_grad_enabled()
        with _track_input_grad() if track else nullcontext(), capture as trace:
            output = self._forward_tables(x, y_context, categorical_mask)
        self._check_query_output(output, x, y_context)
        if return_dict or trace is not None:
            return table_output(self, output, trace)
        return output

    def _check_query_output(self, output, x, y_context=None):
        support = 0 if y_context is None else y_context.size(1)
        expected = (x.size(0), x.size(1) - support)
        if not isinstance(output, torch.Tensor) or output.shape[:2] != expected:
            raise ValueError(
                f"{type(self).__name__} must return a tensor with leading shape "
                f"{expected} for [batch, query rows]"
            )

    def _forward_tables(self, x, y_context, categorical_mask):
        """Adapt the common table layout only when the native forward needs it."""
        if self.uses_categorical_mask:
            return self(x, y_context, categorical_mask_for(x, categorical_mask))
        return self(x, y_context)

    def forward_episode(
        self, task, *, processing_class=USE_SAVED, output_decoder=USE_SAVED, return_dict=True, **options
    ):
        """Run a fresh episode, preserving support and query feature gradients.

        Like forward_batch, this encodes labels and fits feature statistics on
        support rows. It never uses query labels or a detached fitted cache.
        """
        from .batch import TabBatch
        from .task import TabTask

        if processing_class is USE_SAVED:
            processing_class = self.processing_class
        if output_decoder is USE_SAVED:
            output_decoder = self.output_decoder
        episode = TabTask(
            task.x_context, task.y_context, task.x_query, task.categorical_columns
        )
        batch = TabBatch.from_tasks(
            [episode], task=self.config.task, processing_class=processing_class
        )
        return self.forward_batch(
            batch, output_decoder=output_decoder, return_dict=return_dict, **options
        )[0]

    def forward_batch(
        self, batch, *, return_dict=False, output_row_embeddings=False,
        output_hidden_states=False, output_feature_embeddings=False, output_decoder=None,
    ):
        """Group equal shapes and return scores or structured results in input order."""
        if batch.task != self.config.task:
            raise ValueError("Batch task differs from model task")
        structured = (
            return_dict or output_row_embeddings or output_hidden_states or output_feature_embeddings
        )
        from .trainer_runtime import table_forward

        forward = table_forward(self)
        param = next(self.parameters())
        outputs = [None] * len(batch.episodes)
        for indices in batch.groups():
            episodes = [batch.episodes[i] for i in indices]
            x = torch.stack([e.x for e in episodes]).to(param)
            y = torch.stack([e.y_context for e in episodes]).to(param.device)
            if batch.task == "regression":
                y = y.to(param.dtype)
            cat = torch.stack([e.categorical for e in episodes]).to(param.device)
            out = forward(
                x, y, cat, return_dict=structured or output_decoder is not None,
                output_row_embeddings=output_row_embeddings,
                output_hidden_states=output_hidden_states,
                output_feature_embeddings=output_feature_embeddings,
            )
            for position, i in enumerate(indices):
                if not isinstance(out, TabModelOutput):
                    outputs[i] = out[position]
                    continue
                episode = episodes[position]
                result = out._episode(position, episode.classes)
                if output_decoder is not None:
                    result = result._decode_episode(output_decoder, episode)
                outputs[i] = result if structured else result.scores
        return tuple(outputs)

    def save_pretrained(
        self, directory, *, processing_class=USE_SAVED, output_decoder=USE_SAVED,
        inference_recipe=USE_SAVED,
    ):
        """Export a head and its optional unfitted policies. Pass None to omit a policy."""
        from .inference.recipe import head_recipe

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"model_type": self.config.model_type, **asdict(self.config)},
            allow_nan=False,
        )
        policies = export_policies(
            self.processing_class if processing_class is USE_SAVED else processing_class,
            self.output_decoder if output_decoder is USE_SAVED else output_decoder,
            head_recipe(
                self.inference_recipe if inference_recipe is USE_SAVED else inference_recipe,
                self.config,
            ),
        )
        metadata = {"config": payload, **policy_digests(policies)}
        tensors = {
            k: v.detach().cpu().contiguous().clone()
            for k, v in self.state_dict().items()
        }
        with NamedTemporaryFile(dir=path, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            save_file(tensors, tmp, metadata=metadata)
            with FileLock(path / ".save.lock"):
                save_policies(path, policies)
                self.config.save_pretrained(path)
                os.replace(tmp, path / "model.safetensors")
        finally:
            tmp.unlink(missing_ok=True)
