"""SSTable: an immutable, sorted run of key/value entries on disk.

An SSTable (Sorted String Table) is written once -- when the memtable
flushes, or when compaction merges older tables -- and never modified.
Immutability is the core LSM-tree idea: writes are always sequential
appends of whole new files, never in-place updates, which is what makes
the write path fast on real storage.

On-disk format (one JSON document per file, chosen for inspectability
over compactness -- see README "Limits")::

    {
      "meta":  {"id": 3, "count": 128, "min_key": "a", "max_key": "z",
                "min_seq": 41, "max_seq": 168, "tombstones": 5},
      "bloom": {"m_bits": ..., "k_hashes": ..., "bits_hex": "..."},
      "sparse_index": [["a", 0], ["m", 16], ...],   # every 16th key
      "entries": [{"key": ..., "value": ... | null,
                   "tombstone": false, "seq": 41}, ...]  # sorted by key
    }

Point lookup first consults the min/max key range and the embedded Bloom
filter (both can prove absence without touching entries), then binary
searches the sparse index to find the 16-entry block that could contain
the key and scans only that block -- the same shape as a real SSTable's
index block + data blocks, at toy scale.
"""

from __future__ import annotations

import bisect
import json
import os
from dataclasses import dataclass
from pathlib import Path

from .bloom import BloomFilter

#: Entries per block; the sparse index holds one key per block.
BLOCK_SIZE = 16


@dataclass(frozen=True)
class Entry:
    """One versioned key/value record.

    ``value`` is ``None`` exactly when ``tombstone`` is true (a delete
    marker).  ``seq`` is the store-wide monotonically increasing sequence
    number assigned at write time; higher wins when versions collide.
    """

    key: str
    value: str | None
    tombstone: bool
    seq: int

    def to_dict(self) -> dict:
        return {"key": self.key, "value": self.value, "tombstone": self.tombstone, "seq": self.seq}

    @classmethod
    def from_dict(cls, data: dict) -> "Entry":
        return cls(key=data["key"], value=data["value"], tombstone=bool(data["tombstone"]), seq=int(data["seq"]))


def _atomic_write_json(path: Path, payload: dict) -> None:
    """Write ``payload`` as JSON to ``path`` atomically.

    Writes a temp file in the same directory, fsyncs it, then
    ``os.replace``-renames over the target.  A crash leaves either the old
    file or the complete new file -- never a torn one.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class SSTable:
    """An immutable sorted table, loaded fully into memory (toy scale)."""

    def __init__(self, path: Path, table_id: int, entries: list[Entry], bloom: BloomFilter):
        self.path = Path(path)
        self.id = table_id
        # Entries are stored sorted by key; sort defensively so a hand-made
        # file cannot break the binary-search invariant.
        self.entries = sorted(entries, key=lambda e: e.key)
        self.bloom = bloom
        self._keys = [e.key for e in self.entries]
        self.sparse_index: list[tuple[str, int]] = [
            (self.entries[i].key, i) for i in range(0, len(self.entries), BLOCK_SIZE)
        ]

    # -- metadata ----------------------------------------------------------

    @property
    def count(self) -> int:
        return len(self.entries)

    @property
    def min_key(self) -> str | None:
        return self.entries[0].key if self.entries else None

    @property
    def max_key(self) -> str | None:
        return self.entries[-1].key if self.entries else None

    @property
    def min_seq(self) -> int | None:
        return min((e.seq for e in self.entries), default=None)

    @property
    def max_seq(self) -> int | None:
        return max((e.seq for e in self.entries), default=None)

    @property
    def tombstone_count(self) -> int:
        return sum(1 for e in self.entries if e.tombstone)

    @property
    def size_bytes(self) -> int:
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    def meta(self) -> dict:
        """Manifest-ready metadata for this table."""
        return {
            "file": self.path.name,
            "id": self.id,
            "count": self.count,
            "min_key": self.min_key,
            "max_key": self.max_key,
            "min_seq": self.min_seq,
            "max_seq": self.max_seq,
            "tombstones": self.tombstone_count,
        }

    # -- lookup ------------------------------------------------------------

    def might_contain(self, key: str) -> bool:
        """Cheap absence proof: outside [min, max] or Bloom-negative."""
        if not self.entries:
            return False
        if key < self.min_key or key > self.max_key:  # type: ignore[operator]
            return False
        return key in self.bloom

    def get(self, key: str) -> Entry | None:
        """Point lookup: sparse-index binary search, then one block scan."""
        if not self.might_contain(key):
            return None
        index_keys = [k for k, _ in self.sparse_index]
        block = bisect.bisect_right(index_keys, key) - 1
        start = self.sparse_index[block][1] if block >= 0 else 0
        for entry in self.entries[start : start + BLOCK_SIZE]:
            if entry.key == key:
                return entry
            if entry.key > key:
                break
        return None

    def range_iter(self, start: str | None = None, end: str | None = None):
        """Yield entries with ``start <= key <= end`` (bounds optional)."""
        lo = bisect.bisect_left(self._keys, start) if start is not None else 0
        hi = bisect.bisect_right(self._keys, end) if end is not None else len(self.entries)
        yield from self.entries[lo:hi]

    # -- persistence -------------------------------------------------------

    @classmethod
    def write(cls, path: Path, table_id: int, entries: list[Entry], bloom_fp_rate: float = 0.01) -> "SSTable":
        """Write ``entries`` as a new SSTable file (atomically) and return it."""
        entries = sorted(entries, key=lambda e: e.key)
        bloom = BloomFilter.from_keys([e.key for e in entries], bloom_fp_rate)
        table = cls(Path(path), table_id, entries, bloom)
        payload = {
            "meta": table.meta(),
            "bloom": bloom.to_dict(),
            "sparse_index": [[k, i] for k, i in table.sparse_index],
            "entries": [e.to_dict() for e in table.entries],
        }
        _atomic_write_json(Path(path), payload)
        return table

    @classmethod
    def load(cls, path: Path) -> "SSTable":
        """Load an SSTable previously written by :meth:`write`."""
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        entries = [Entry.from_dict(d) for d in payload["entries"]]
        bloom = BloomFilter.from_dict(payload["bloom"])
        return cls(Path(path), int(payload["meta"]["id"]), entries, bloom)
