"""Keep both column passes in the same member group as the ICL cache."""

from ...context import CacheBlock
from ...nn.kv_cache import KVCache, KVCacheEntry
from .._tabicl_shared.processing import TabICLContext
from .layers.kv_cache import TabAbaxCache


class TabAbaxContext(TabICLContext):
    blocks = ("column_attention", "second_column_attention", "icl_attention")

    @staticmethod
    def pack_cache(cache):
        return {
            "blocks": [
                {i: entry.as_tuple() for i, entry in block.kv.items()}
                for block in (cache.col_cache, cache.second_col_cache, cache.icl_cache)
            ],
            "train_shape": tuple(cache.train_shape),
            "num_classes": cache.num_classes,
        }

    @staticmethod
    def unpack_cache(tree):
        first, second, icl = (
            KVCache({i: KVCacheEntry(*pair) for i, pair in block.items()})
            for block in tree["blocks"]
        )
        return TabAbaxCache(
            col_cache=first, second_col_cache=second, icl_cache=icl,
            train_shape=tree["train_shape"], num_classes=tree["num_classes"],
        )

    def cache_blocks(self):
        for members, tree in self.resident_groups(self.groups):
            for name, block in zip(self.blocks, tree["blocks"], strict=True):
                for layer, pair in block.items():
                    yield CacheBlock(name, pair, members, layer)
