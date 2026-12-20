# lsm-store

A log-structured merge-tree (LSM-tree) key-value store built from scratch in
pure Python 3.12 (standard library only). It implements the same core design
as LevelDB/RocksDB and Cassandra's storage engine, at a scale small enough to
read in one sitting: a write-ahead log, a memtable, immutable sorted SSTables
with Bloom filters, tombstone deletes, crash recovery by WAL replay, and
compaction.

Keys and values are **strings** (the on-disk encoding is JSON). The store is
single-process: one `LSMStore` instance per directory at a time.

## Concepts

**Memtable.** Writes land in an in-memory dict holding the newest version of
each recently written key. When it reaches a size threshold it is sorted and
flushed to disk as a new SSTable. Writes therefore never update existing data
in place — they are always sequential appends of whole new files, which is
what makes LSM write throughput high on real storage.

**Write-ahead log (WAL).** Before a write touches the memtable it is appended
to `wal.log` (JSON lines) and `fsync`ed. Only then is the write acknowledged.
If the process crashes, reopening replays the WAL, so no acknowledged write
is lost.

**SSTable (Sorted String Table).** An immutable file of entries sorted by
key, each carrying a value (or a tombstone flag) and a sequence number. Each
table embeds a min/max key range, a sparse index (one key per 16-entry
block), and a Bloom filter, so most lookups for absent keys can skip the
table without reading its entries.

**Bloom filter.** A probabilistic set-membership structure: "absent" answers
are always correct (no false negatives), "present" answers are usually
correct (a tunable false-positive rate, default 1%). Sizing uses the standard
optimum for `n` expected items and target false-positive rate `p`:

```
m = -n * ln(p) / (ln 2)^2     bits
k = (m / n) * ln 2            hash functions
```

For example `n = 1000, p = 0.01` gives `m = 9586` bits (~1.2 KB) and `k = 7`.
Probes use double hashing — positions `(h1 + i*h2) mod m` from two 64-bit
halves of a SHA-256 digest — which performs like `k` independent hashes.

**Tombstones.** A delete does not erase anything; it writes a tombstone
record with a fresh sequence number. Reads stop at the newest version of a
key, so a tombstone hides all older versions in older SSTables. The space is
reclaimed later, by compaction.

**Compaction.** Overwrites and deletes leave dead versions behind. Compaction
merges SSTables, keeping only the newest version of each key and dropping
tombstones. This implementation does **full compaction** (merge *all* tables
into one) — a deliberate simplification. Production stores use tiered or
leveled compaction, merging subsets of tables to bound the cost per merge.

**Amplification, qualitatively.** LSM-trees trade read and space efficiency
for write speed. *Write amplification*: a key may be rewritten several times
as tables are compacted (worst here, since compaction is full). *Read
amplification*: a point lookup may check the memtable plus several SSTables
(Bloom filters and key ranges prune most of those checks). *Space
amplification*: dead versions occupy disk until compaction reclaims them.
B-tree stores make the opposite trade: in-place updates, one page per lookup,
but random writes.

**Crash recovery.** Every write gets a monotonically increasing sequence
number. The manifest records `flushed_up_to_seq`, the highest sequence known
to be inside an SSTable. On open, WAL entries above that watermark are
replayed into the memtable and older ones are skipped — so recovery is exact
even if the crash happened between updating the manifest and truncating the
WAL. SSTables and the manifest are written via temp file + `os.replace`, so
a crash leaves the old file or the complete new one, never a torn write.

## On-disk layout

```
<db>/
  wal.log            JSON lines: {"seq": 7, "op": "put"|"delete", "key": ..., "value": ...}
  manifest.json      {"version": 1, "next_sstable_id": ..., "flushed_up_to_seq": ...,
                      "sstables": [ {file, id, count, min/max key, min/max seq, tombstones},
                                    ... newest first ]}
  sst-000001.json    {"meta": ..., "bloom": {...}, "sparse_index": [[key, offset], ...],
                      "entries": [{"key", "value", "tombstone", "seq"}, ... sorted by key]}
  sst-000002.json
  ...
```

## Usage

Library:

```python
from lsm_store import LSMStore

with LSMStore("mydb", memtable_max_entries=128) as store:
    store.put("hello", "world")
    store.put("hello", "lsm")        # overwrite: newest version wins
    print(store.get("hello"))        # "lsm"
    store.delete("hello")            # tombstone
    print(store.get("hello"))        # None
    print(store.scan("a", "m"))      # inclusive bounds, sorted, live only
    store.flush()                    # force memtable -> SSTable
    print(store.compact())           # merge all SSTables, drop dead entries
    print(store.stats())
```

CLI:

```bash
python3 -m lsm_store --db mydb put hello world
python3 -m lsm_store --db mydb get hello        # prints: world
python3 -m lsm_store --db mydb get missing      # stderr + exit code 1
python3 -m lsm_store --db mydb scan --start a --end m
python3 -m lsm_store --db mydb delete hello
python3 -m lsm_store --db mydb compact
python3 -m lsm_store --db mydb stats
python3 -m lsm_store demo                       # self-contained demo in a temp dir
```

The demo writes 10 keys through a small memtable (several SSTables), then
overwrites two keys, deletes one, flushes, and compacts — showing the stored
entry count shrink as dead versions and the tombstone are reclaimed.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Covers put/get/overwrite/delete, flush thresholds, newest-wins across the
memtable and multiple SSTables, tombstone shadowing, range scans, WAL crash
recovery, Bloom-filter sizing/false-positive behaviour, compaction, stats,
and CLI smoke tests.

## Limits

- **Single process, not thread-safe.** No file locking; opening the same
  directory from two processes will corrupt state.
- **Full compaction only**, O(total data) per call; no tiered/leveled
  levels (stats report a single `L0`).
- **JSON encoding** for WAL, manifest, and SSTables: human-inspectable, but
  far larger and slower than a binary format. SSTables are loaded fully into
  memory on open.
- **String keys/values only**; no range-delete, transactions, TTLs, or
  snapshots.
- Durability relies on `fsync` of the WAL before acknowledging each write;
  directory-entry durability after renames is not separately synced.
