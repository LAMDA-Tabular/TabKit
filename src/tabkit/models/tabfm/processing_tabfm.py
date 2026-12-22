"""SDM's TabFM table recipe and member-wise classification or point regression."""

import numpy as np
import torch
from torch import nn

from ...preprocessing.columns import category_counts, ordinal_values, query_frame
from ...preprocessing.ensemble import EnsembleMember, class_shift_offsets, fit_feature_orders
from ...preprocessing.sklearn import OrdinalFrameEncoder
from ...preprocessing.targets import StandardizedTarget, support_targets
from ...preprocessing.transforms import NumericalViews, transform_member_views
from ...processing_config import PostprocessingConfig, PreprocessingConfig
from ...tab_tensor import TabTensor
from ...task import TabSchema, TabTask
from .._member_icl import MemberwiseKVContext
from .._numerical_support import HostTabSupport


class Member(EnsembleMember):
    def __setstate__(self, state):
        super().__setstate__(state)
        if "method" in self.__dict__:
            self.view_id = self.__dict__.pop("method")
        if "mask" in self._buffers:
            self.register_buffer("categorical_mask", self._buffers.pop("mask"))


class TabFMRecipe(nn.Module):
    def __init__(self, x, y, categorical_columns, config, device):
        super().__init__()
        self.schema, frame = TabSchema.fit(x, categorical_columns, preserve_tensor=True)
        policy = config.preprocessing or PreprocessingConfig(
            transforms=config.view_methods or ("identity", "power"),
            outlier_threshold=config.clip_sigma,
        )
        self.post = config.postprocessing or PostprocessingConfig(temperature=0.9)
        self.encoder, frame = OrdinalFrameEncoder.fit_optional(
            frame, self.schema, policy
        )
        categorical = self.schema.categorical if self.encoder is None else ()
        self.vocabs = {}
        for col in frame.columns:
            if col in categorical:
                vocab, counts = category_counts(frame, col, first_seen=True)
                self.vocabs[col] = vocab[counts >= 2]
        self.numeric = [c for c in frame.columns if c not in categorical]
        # SDM's categorical dispatch emits ordinal columns before untouched numerics.
        values = self.encode(frame, device)
        fill = values.masked_fill(~values.isfinite(), torch.nan).nanmean(0).nan_to_num()
        self.register_buffer("fill", fill)
        values = torch.where(values.isnan(), fill, values)
        keep = (
            torch.ones_like(fill, dtype=torch.bool)
            if len(frame) == 1
            else (values != values[:1]).any(0)
        )
        self.register_buffer("keep", keep.nonzero().flatten())
        values = values.index_select(-1, self.keep)
        categorical_mask = self.keep < len(self.vocabs)
        gen = torch.Generator(device=device).manual_seed(config.seed)
        num = config.num_estimators
        self.classes, target = support_targets(y, len(frame), config.task, device)
        if config.task == "classification":
            count = len(self.classes)
            if count > 10:
                raise ValueError(f"TabFM supports up to 10 classes, got {count}")
            offsets = class_shift_offsets(count, num, device=device, generator=gen)
        else:
            self.target = StandardizedTarget(target)
            target = self.target(target)
            offsets = target.new_zeros(num)
        fitted = NumericalViews(policy, num, seed=config.seed, share_custom=True).fit(values)
        self.views = fitted.views
        self.members = nn.ModuleList()
        for i, view_id in enumerate(fitted.view_ids):
            member = Member(i, view_id)
            member.register_buffer("offset", offsets[i])
            self.members.append(member)
        fit_feature_orders(
            self.members, [categorical_mask] * num, method=config.feature_shuffle,
            max_features=500, generator=gen,
        )
        self._context = values, target

    def __setstate__(self, state):
        super().__setstate__(state)
        # Snapshots store named views, indexed views or the fitted processor.
        if isinstance(self.views, NumericalViews):
            self.views = self.views.views

    def encode(self, frame, device):
        if isinstance(frame, TabTensor):
            return ordinal_values(frame, self.numeric, self.vocabs, dtype=torch.float32).to(device)
        num = frame[self.numeric].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
        cat = [vocab.get_indexer(frame[col]) for col, vocab in self.vocabs.items()]
        values = np.column_stack([*cat, num]) if cat else num
        return torch.as_tensor(values, dtype=torch.float32, device=device)

    def query(self, x, *, tensor=False):
        frame = query_frame(x, self.schema, self.encoder, tensor=tensor)
        values = self.encode(frame, self.fill.device)
        return (
            torch.where(values.isnan(), self.fill, values).index_select(-1, self.keep),
        )

    def take_context(self):
        result = self._context
        del self._context
        return result

    def scores(self, member, output):
        if self.classes is None:
            return self.target.inverse_transform(output.squeeze(-1).float())
        return member.align_scores(output, len(self.classes))


class TabFMContext(MemberwiseKVContext):
    recipe_class = TabFMRecipe

    def _transform_members(self, members, inputs):
        features, = inputs
        views = transform_member_views(self.recipe.views, features, (m.view_id for m in members))
        return [
            view.index_select(-1, member.order)
            for member, view in zip(members, views, strict=True)
        ]

    def _member_inputs(self, group, inputs, target):
        members = [self.recipe.members[i] for i in group]
        x = torch.stack(self._features(group, inputs))
        masks = torch.stack([m.categorical_mask for m in members])
        dtype = next(self.network.parameters()).dtype
        if target is None:
            y = None
        elif self.recipe.classes is not None:
            y = torch.stack(
                [m.shift_targets(target, len(self.recipe.classes)) for m in members]
            )
        else:
            y = target.to(dtype).expand(len(members), -1)
        return x.to(dtype), y, masks


class TabFMRawSupport(HostTabSupport):
    def __init__(self, head, x, y, categorical_columns):
        self.head = head
        self.x, self.y, self.categorical = x, y, categorical_columns

    def predict(self, query):
        return self.head.predict(TabTask(self.x, self.y, query, categorical_columns=self.categorical))
