"""lsm-store: an LSM-tree key-value store built from scratch.

Public API::

    from lsm_store import LSMStore

    with LSMStore("mydb") as store:
        store.put("hello", "world")
        assert store.get("hello") == "world"
        store.delete("hello")
        assert store.get("hello") is None
"""

from .bloom import BloomFilter, optimal_params
from .sstable import Entry, SSTable
from .store import LSMStore

__all__ = ["LSMStore", "BloomFilter", "optimal_params", "Entry", "SSTable"]
__version__ = "0.1.0"
