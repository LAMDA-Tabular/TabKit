"""LightPFN context groups backed by the shared member cache."""

from itertools import islice

import torch

from ...context import MemberBatchContext
from .layers.tables import Context


class CachedMembers(MemberBatchContext):
    """Keep each release group's row/feature plans and one copy of its context."""

    def __init__(self, members, stream_from_cpu):
        self.plans = []

        def encode(member):
            self.plans.append(tuple(member[:-1]))
            return vars(member[-1])

        self.fit_groups(members, encode, stream_from_cpu=stream_from_cpu)

    def __len__(self):
        return len(self.plans)

    def __iter__(self):
        for plan, tree in self.resident_groups(self.plans):
            yield (*plan, Context(**tree))

    def __getitem__(self, index):
        # The release reads the first member's decoder keys to select binary subproblems.
        return next(islice(iter(self), index, None))

    def on(self, device):
        for plan, tree in self.replay_groups(self.plans, device=device, cpu_dtype=torch.float32):
            yield (*plan, Context(**tree))


def prediction_members(members, device):
    return members.on(device) if isinstance(members, CachedMembers) else members
