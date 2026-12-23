"""Stage member slices of a Lattice host cache through the common CUDA transfer stream."""

from ....diagnostics import record_staged_group
from ....member_cache import MemberBatchCache, iter_member_batches
from ..layers.kv_cache import LatticeCache


def staged_members(cache, offset, members, batch, device):
    starts = range(offset, members, batch)
    trees = (
        cache.slice_batch(start, min(start + batch, members)).as_tensor_tree()
        for start in starts
    )
    groups = MemberBatchCache.from_host_views(trees)
    for start, tree in iter_member_batches(starts, cache=groups, device=device):
        end = min(start + batch, members)
        record_staged_group(end - start)
        yield start, end, LatticeCache.from_tensor_tree(tree)
