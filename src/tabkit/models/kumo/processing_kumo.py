"""Kumo-Tabular table inference and per-context projected keys and values."""

import torch

from .._member_icl import MemberwiseKVContext
from .recipe import KumoRecipe, SampledSupport


class KumoContext(MemberwiseKVContext):
    cache_mode = "kv"
    recipe_class = KumoRecipe
    pool_in_first_member_order = True
    regression_score_width = 999

    @staticmethod
    def _transform_members(members, inputs):
        return [member.features(*inputs) for member in members]

    def _run(self, group, inputs, target, state):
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
            y = (
                member.offset.new_empty(0)
                if labels_in is None
                else self.recipe.targets(member, labels_in)
            )
            mask = member.categorical_mask
            if member.codebook is not None:
                y = member.codebook[:, y]
                tasks = member.codebook.size(0)
                x = x.expand(tasks, *x.shape)
                mask = mask.expand(tasks, -1)
            features.append(x)
            labels.append(y)
            masks.append(mask)

        def combine(parts):
            return parts[0] if len(group) == 1 else torch.stack(parts)

        x, y, mask = combine(features), combine(labels), combine(masks)
        dtype = next(self.network.parameters()).dtype
        out = self.network(
            x.to(dtype), y.to(dtype) if y.is_floating_point() else y, mask, cache=state,
            cache_mode=self.cache_mode,
        )
        return (out,) if len(group) == 1 else out.unbind(0)
