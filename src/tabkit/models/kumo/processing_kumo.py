"""Kumo-Tabular table inference and per-context projected keys and values."""

import torch

from .._member_icl import MemberwiseKVContext
from .recipe import KumoRecipe, SampledSupport


class KumoContext(MemberwiseKVContext):
    squeeze_single_member = True
    recipe_class = KumoRecipe
    pool_in_first_member_order = True
    regression_score_width = 999

    @staticmethod
    def _transform_members(members, inputs):
        return [member.features(*inputs) for member in members]

    def _member_inputs(self, group, inputs, target):
        features, labels, masks = [], [], []
        sampled = isinstance(target, SampledSupport)
        values = None if sampled else self._features(group, inputs)
        for position, index in enumerate(group):
            member = self.recipe.members[index]
            if sampled:
                blocks, labels_in = target.for_member(index, inputs)
                x = member.features(*blocks)
            else:
                x, labels_in = values[position], target
            if labels_in is not None:
                y = self.recipe.targets(member, labels_in)
                labels.append(member.codebook[:, y] if member.codebook is not None else y)
            mask = member.categorical_mask
            if member.codebook is not None:
                tasks = member.codebook.size(0)
                x = x.expand(tasks, *x.shape)
                mask = mask.expand(tasks, -1)
            features.append(x)
            masks.append(mask)

        def combine(parts):
            return parts[0] if len(group) == 1 else torch.stack(parts)

        dtype = next(self.network.parameters()).dtype
        y = combine(labels) if labels else None
        if y is not None and y.is_floating_point():
            y = y.to(dtype)
        return combine(features).to(dtype), y, combine(masks)
