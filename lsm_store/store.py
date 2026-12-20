"""LSMStore: a log-structured merge-tree key-value store.

Write path (the whole point of an LSM-tree -- writes never touch existing
data in place):

1. Append the operation to the write-ahead log (WAL) and ``fsync`` it.
   Only after the log is durable is the write acknowledged.
2. Apply it to the memtable, an in-memory dict of the newest version of
   each recently written key.
3. When the memtable reaches ``memtable_max_entries``, flush it: sort its
   entries and write them as a new immutable SSTable, record the table in
   the manifest, then truncate the WAL.

Read path: memtable first, then SSTables newest-to-oldest, skipping any
table whose key range or Bloom filter proves the key absent.  The first
version found wins; a tombstone (delete marker) means "deleted" and stops
the search -- older tables must not resurrect the key.

Compaction merges all SSTables into one, keeping only the newest version
of each key and dropping tombstones.  This is *full* compaction, a
deliberate simplification: production stores (LevelDB/RocksDB, Cassandra)
use tiered or leveled compaction to bound write amplification, merging
only some tables at a time.  Full compaction here is O(total data) per
call but trivially correct and easy to reason about.

Crash recovery is exact, by sequence numbers.  Every write gets a
monotonically increasing ``seq``.  The manifest records
``flushed_up_to_seq`` -- the highest seq known to be inside an SSTable.
On open, WAL entries with ``seq > flushed_up_to_seq`` are replayed into
the memtable; older ones (already flushed, e.g. a crash between the
manifest update and the WAL truncation) are skipped.  So no acknowledged
write is lost and none is applied twice.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .sstable import Entry, SSTable, _atomic_write_json

WAL_NAME = "wal.log"
MANIFEST_NAME = "manifest.json"


def _validate_key(key) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be str, got {type(key).__name__}")
    if key == "":
        raise ValueError("key must be non-empty")
    return key


def _validate_value(value) -> str:
    if not isinstance(value, str):
        raise TypeError(f"value must be str, got {type(value).__name__}")
    return value


class LSMStore:
    """A single-process LSM-tree store rooted at a directory.

    Keys and values are ``str`` only (the on-disk encoding is JSON).
    Not thread-safe and not multi-process safe -- see README "Limits".
    """

    def __init__(
        self,
        path: str | Path,
        memtable_max_entries: int = 128,
        bloom_false_positive_rate: float = 0.01,
    ):
        if memtable_max_entries < 1:
            raise ValueError("memtable_max_entries must be >= 1")
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.memtable_max_entries = memtable_max_entries
        self.bloom_fp_rate = bloom_false_positive_rate
        self._memtable: dict[str, Entry] = {}
        self._sstables: list[SSTable] = []  # newest first
        self._next_sstable_id = 1
        self._flushed_up_to_seq = 0
        self._next_seq = 1
        self._closed = False
        self._recover()

    # -- recovery / manifest ----------------------------------------------

    @property
    def _wal_path(self) -> Path:
        return self.dir / WAL_NAME

    @property
    def _manifest_path(self) -> Path:
        return self.dir / MANIFEST_NAME

    def _recover(self) -> None:
        """Load manifest + SSTables, then replay the unflushed WAL tail."""
        if self._manifest_path.exists():
            with open(self._manifest_path, encoding="utf-8") as fh:
                manifest = json.load(fh)
            self._next_sstable_id = int(manifest.get("next_sstable_id", 1))
            self._flushed_up_to_seq = int(manifest.get("flushed_up_to_seq", 0))
            for meta in manifest.get("sstables", []):  # stored newest-first
                self._sstables.append(SSTable.load(self.dir / meta["file"]))
        max_seq = self._flushed_up_to_seq
        for table in self._sstables:
            if table.max_seq is not None:
                max_seq = max(max_seq, table.max_seq)
        if self._wal_path.exists():
            with open(self._wal_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    seq = int(record["seq"])
                    max_seq = max(max_seq, seq)
                    if seq <= self._flushed_up_to_seq:
                        continue  # already in an SSTable; do not re-apply
                    tombstone = record["op"] == "delete"
                    self._memtable[record["key"]] = Entry(
                        key=record["key"],
                        value=None if tombstone else record["value"],
                        tombstone=tombstone,
                        seq=seq,
                    )
        self._next_seq = max_seq + 1

    def _write_manifest(self) -> None:
        _atomic_write_json(
            self._manifest_path,
            {
                "version": 1,
                "next_sstable_id": self._next_sstable_id,
                "flushed_up_to_seq": self._flushed_up_to_seq,
                "sstables": [t.meta() for t in self._sstables],  # newest first
            },
        )

    # -- write path ---------------------------------------------------------

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("store is closed")

    def _append_wal(self, op: str, key: str, value: str | None, seq: int) -> None:
        record = {"seq": seq, "op": op, "key": key, "value": value}
        with open(self._wal_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _write(self, key: str, value: str | None, tombstone: bool) -> None:
        self._check_open()
        seq = self._next_seq
        self._next_seq += 1
        # WAL first, fsynced, *then* the memtable: a crash after this point
        # replays the write on recovery, so it is never lost.
        self._append_wal("delete" if tombstone else "put", key, value, seq)
        self._memtable[key] = Entry(key=key, value=value, tombstone=tombstone, seq=seq)
        if len(self._memtable) >= self.memtable_max_entries:
            self.flush()

    def put(self, key: str, value: str) -> None:
        """Insert or overwrite ``key`` with ``value`` (both ``str``)."""
        self._write(_validate_key(key), _validate_value(value), tombstone=False)

    def delete(self, key: str) -> None:
        """Delete ``key`` by writing a tombstone.

        The tombstone is written even if the key does not currently exist:
        it must shadow any older version in SSTables, and checking first
        would cost a read on the write path.
        """
        self._write(_validate_key(key), None, tombstone=True)

    def flush(self) -> SSTable | None:
        """Flush the memtable to a new SSTable; no-op if it is empty.

        Order matters for crash exactness: write the SSTable file, then
        update the manifest (now pointing at it, with the new
        ``flushed_up_to_seq``), then truncate the WAL.  A crash anywhere
        in that sequence is safe -- recovery skips WAL entries at or below
        ``flushed_up_to_seq``, and an SSTable not yet in the manifest is
        simply an ignored orphan file.
        """
        self._check_open()
        if not self._memtable:
            return None
        entries = sorted(self._memtable.values(), key=lambda e: e.key)
        table_id = self._next_sstable_id
        self._next_sstable_id += 1
        path = self.dir / f"sst-{table_id:06d}.json"
        table = SSTable.write(path, table_id, entries, self.bloom_fp_rate)
        self._sstables.insert(0, table)  # newest first
        self._flushed_up_to_seq = max(self._flushed_up_to_seq, max(e.seq for e in entries))
        self._write_manifest()
        # Everything in the WAL is now flushed; start it over.  Atomic
        # replace with an empty file, so a crash cannot leave a half-WAL.
        tmp = self._wal_path.with_suffix(".log.tmp")
        tmp.write_text("", encoding="utf-8")
        os.replace(tmp, self._wal_path)
        self._memtable.clear()
        return table

    # -- read path ----------------------------------------------------------

    def get(self, key: str) -> str | None:
        """Return the newest value for ``key``, or ``None`` if absent/deleted."""
        self._check_open()
        _validate_key(key)
        entry = self._memtable.get(key)
        if entry is not None:
            return None if entry.tombstone else entry.value
        for table in self._sstables:  # newest first; first hit wins
            entry = table.get(key)  # range + Bloom skip inside
            if entry is not None:
                return None if entry.tombstone else entry.value
        return None

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None

    def scan(self, start: str | None = None, end: str | None = None) -> list[tuple[str, str]]:
        """All live ``(key, value)`` pairs with ``start <= key <= end``, sorted.

        Merges memtable over SSTables newest-wins and excludes tombstones.
        Bounds are inclusive; ``None`` means unbounded on that side.
        """
        self._check_open()
        if start is not None:
            _validate_key(start)
        if end is not None:
            _validate_key(end)
        merged: dict[str, Entry] = {}
        for table in reversed(self._sstables):  # oldest first...
            for entry in table.range_iter(start, end):
                merged[entry.key] = entry  # ...so newer tables overwrite
        for key, entry in self._memtable.items():
            if (start is None or key >= start) and (end is None or key <= end):
                merged[key] = entry  # memtable is newest of all
        return sorted(
            (key, entry.value)
            for key, entry in merged.items()
            if not entry.tombstone and entry.value is not None
        )

    # -- compaction ---------------------------------------------------------

    def compact(self) -> dict:
        """Merge all SSTables into one, dropping dead versions/tombstones.

        Full compaction (see module docstring).  The memtable and WAL are
        untouched -- unflushed writes stay unflushed.  Returns a report
        dict with before/after table and entry counts.  Safe to call with
        zero or one table (a single table still sheds its tombstones).
        """
        self._check_open()
        before_tables = len(self._sstables)
        before_entries = sum(t.count for t in self._sstables)
        if before_tables == 0:
            return {"tables_before": 0, "tables_after": 0, "entries_before": 0, "entries_after": 0}
        merged: dict[str, Entry] = {}
        for table in reversed(self._sstables):  # oldest first, newest wins
            for entry in table.entries:
                merged[entry.key] = entry
        live = [e for e in merged.values() if not e.tombstone]
        old_tables = self._sstables
        if live:
            table_id = self._next_sstable_id
            self._next_sstable_id += 1
            path = self.dir / f"sst-{table_id:06d}.json"
            new_table = SSTable.write(path, table_id, live, self.bloom_fp_rate)
            self._sstables = [new_table]
        else:
            self._sstables = []
        # Manifest first (atomically points at the new state), only then
        # delete the superseded files: a crash in between leaves harmless
        # orphans, never a manifest pointing at deleted data.
        self._write_manifest()
        for table in old_tables:
            try:
                table.path.unlink()
            except FileNotFoundError:
                pass
        return {
            "tables_before": before_tables,
            "tables_after": len(self._sstables),
            "entries_before": before_entries,
            "entries_after": len(live),
        }

    # -- stats / lifecycle --------------------------------------------------

    def stats(self) -> dict:
        """Snapshot of store shape: counts, sizes, sequence state."""
        self._check_open()
        wal_bytes = self._wal_path.stat().st_size if self._wal_path.exists() else 0
        return {
            "memtable_entries": len(self._memtable),
            "memtable_max_entries": self.memtable_max_entries,
            "sstable_count": len(self._sstables),
            "sstable_entries": sum(t.count for t in self._sstables),
            "sstable_tombstones": sum(t.tombstone_count for t in self._sstables),
            "sstable_bytes": sum(t.size_bytes for t in self._sstables),
            "wal_bytes": wal_bytes,
            "live_keys": len(self.scan()),
            # Full compaction keeps a single level; named to mirror the
            # L0/L1/... vocabulary of leveled stores.
            "levels": {"L0": len(self._sstables)},
            "flushed_up_to_seq": self._flushed_up_to_seq,
            "next_seq": self._next_seq,
        }

    def close(self) -> None:
        """Close the store.  Does NOT flush: the WAL is the durability
        mechanism, and reopening replays it -- exactly like crash recovery."""
        self._closed = True

    def __enter__(self) -> "LSMStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
