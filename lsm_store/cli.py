"""Command-line interface for lsm-store.

    python3 -m lsm_store --db DIR put KEY VALUE
    python3 -m lsm_store --db DIR get KEY          # exit 1 if missing
    python3 -m lsm_store --db DIR delete KEY
    python3 -m lsm_store --db DIR scan [--start K] [--end K]
    python3 -m lsm_store --db DIR compact
    python3 -m lsm_store --db DIR stats
    python3 -m lsm_store demo                      # self-contained demo

Keys and values are plain strings (argv already is).  ``--db`` may appear
before the subcommand (global) as shown above.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile

from .store import LSMStore


def _demo() -> int:
    """Build a throwaway database and show overwrite/delete/compaction."""
    with tempfile.TemporaryDirectory(prefix="lsm-store-demo-") as tmp:
        # Small memtable so a handful of writes produce several SSTables.
        store = LSMStore(tmp, memtable_max_entries=4)
        print(f"demo database: {tmp} (memtable flush threshold = 4)")
        for i in range(10):
            store.put(f"user:{i:02d}", f"v1-{i}")
        print(f"after 10 puts:      {store.stats()['sstable_count']} SSTables, "
              f"{store.stats()['sstable_entries']} stored entries")
        store.put("user:03", "v2-3")   # overwrite (newer version shadows v1)
        store.put("user:07", "v2-7")
        store.delete("user:05")        # tombstone shadows the flushed v1
        store.flush()
        before = store.stats()
        print(f"after 2 overwrites + 1 delete + flush: {before['sstable_count']} SSTables, "
              f"{before['sstable_entries']} stored entries, {before['live_keys']} live keys")
        print(f"get user:03 -> {store.get('user:03')!r}   (newest version wins)")
        print(f"get user:05 -> {store.get('user:05')!r}   (tombstone hides the old value)")
        report = store.compact()
        after = store.stats()
        print(f"compaction: {report['tables_before']} tables / {report['entries_before']} entries "
              f"-> {report['tables_after']} table / {report['entries_after']} entries "
              f"(reclaimed {report['entries_before'] - report['entries_after']} dead entries)")
        print(f"live keys after compaction: {after['live_keys']}")
        print("scan:")
        for key, value in store.scan():
            print(f"  {key}={value}")
        store.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lsm-store", description="LSM-tree key-value store")
    parser.add_argument("--db", help="database directory (required except for demo)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("put", help="insert or overwrite a key")
    p.add_argument("key")
    p.add_argument("value")

    p = sub.add_parser("get", help="print a key's value (exit 1 if missing)")
    p.add_argument("key")

    p = sub.add_parser("delete", help="delete a key (writes a tombstone)")
    p.add_argument("key")

    p = sub.add_parser("scan", help="print live key=value pairs in key order")
    p.add_argument("--start", help="inclusive lower bound")
    p.add_argument("--end", help="inclusive upper bound")

    sub.add_parser("compact", help="merge all SSTables, dropping dead entries")
    sub.add_parser("stats", help="print store statistics as JSON")
    sub.add_parser("demo", help="run a self-contained demo in a temp directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        return _demo()
    if not args.db:
        print("error: --db DIR is required for this command", file=sys.stderr)
        return 2
    with LSMStore(args.db) as store:
        if args.command == "put":
            store.put(args.key, args.value)
            print(f"put {args.key}={args.value}")
        elif args.command == "get":
            value = store.get(args.key)
            if value is None:
                print(f"error: key not found: {args.key}", file=sys.stderr)
                return 1
            print(value)
        elif args.command == "delete":
            store.delete(args.key)
            print(f"deleted {args.key}")
        elif args.command == "scan":
            for key, value in store.scan(args.start, args.end):
                print(f"{key}={value}")
        elif args.command == "compact":
            report = store.compact()
            print(f"compacted: {report['tables_before']} tables / {report['entries_before']} entries "
                  f"-> {report['tables_after']} tables / {report['entries_after']} entries")
        elif args.command == "stats":
            print(json.dumps(store.stats(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
