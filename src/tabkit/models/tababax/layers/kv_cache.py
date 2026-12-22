# This file is based on TabICL v2 and has been modified by TabAbax.
# https://github.com/soda-inria/tabicl
#
# Original copyright:
# Copyright (c) 2025, Soda team @ Inria
#
# TabAbax modifications:
# Copyright (c) 2026 TabAbax
#
# The original TabICL-derived portions remain under BSD-3-Clause.
# See NOTICE and LICENSES/BSD-3-Clause.txt.

"""The second column pass retains its own inducing states."""

from dataclasses import dataclass, field

from ....nn.kv_cache import KVCache
from ..._tabicl_shared.layers.kv_cache import TabICLCache


@dataclass
class TabAbaxCache(TabICLCache):
    second_col_cache: KVCache = field(default_factory=KVCache)
