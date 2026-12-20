"""Tests for lsm-store (stdlib unittest; run from the project root):

    python3 -m unittest discover -s tests -v
"""

import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lsm_store import BloomFilter, LSMStore, optimal_params
from lsm_store.cli import main as cli_main


class StoreTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name) / "db"

    def tearDown(self):
        self._tmp.cleanup()

    def open(self, threshold=1000):
        return LSMStore(self.dir, memtable_max_entries=threshold)


class TestBasicOperations(StoreTestCase):
    def test_put_get(self):
        with self.open() as s:
            s.put("a", "1")
            self.assertEqual(s.get("a"), "1")

    def test_get_missing_returns_none(self):
        with self.open() as s:
            self.assertIsNone(s.get("nope"))

    def test_overwrite_newest_wins(self):
        with self.open() as s:
            s.put("k", "v1")
            s.put("k", "v2")
            self.assertEqual(s.get("k"), "v2")

    def test_delete_existing(self):
        with self.open() as s:
            s.put("k", "v")
            s.delete("k")
            self.assertIsNone(s.get("k"))

    def test_delete_missing_is_harmless(self):
        with self.open() as s:
            s.delete("ghost")
            self.assertIsNone(s.get("ghost"))

    def test_put_after_delete_resurrects(self):
        with self.open() as s:
            s.put("k", "v1")
            s.delete("k")
            s.put("k", "v2")
            self.assertEqual(s.get("k"), "v2")

    def test_empty_value_allowed(self):
        with self.open() as s:
            s.put("k", "")
            self.assertEqual(s.get("k"), "")

    def test_contains(self):
        with self.open() as s:
            s.put("k", "v")
            self.assertIn("k", s)
            self.assertNotIn("x", s)

    def test_non_string_key_rejected(self):
        with self.open() as s:
            with self.assertRaises(TypeError):
                s.put(123, "v")  # type: ignore[arg-type]

    def test_non_string_value_rejected(self):
        with self.open() as s:
            with self.assertRaises(TypeError):
                s.put("k", 123)  # type: ignore[arg-type]

    def test_empty_key_rejected(self):
        with self.open() as s:
            with self.assertRaises(ValueError):
                s.put("", "v")

    def test_unicode_roundtrip(self):
        with self.open() as s:
            s.put("kunci-🔑", "nilai-✓")
            s.flush()
            self.assertEqual(s.get("kunci-🔑"), "nilai-✓")


class TestFlushAndSSTables(StoreTestCase):
    def test_flush_threshold_creates_sstable(self):
        with self.open(threshold=3) as s:
            s.put("a", "1")
            s.put("b", "2")
            self.assertEqual(s.stats()["sstable_count"], 0)
            s.put("c", "3")  # reaches threshold -> flush
            self.assertEqual(s.stats()["sstable_count"], 1)
            self.assertEqual(s.stats()["memtable_entries"], 0)

    def test_get_after_flush(self):
        with self.open(threshold=2) as s:
            s.put("a", "1")
            s.put("b", "2")
            self.assertEqual(s.get("a"), "1")
            self.assertEqual(s.get("b"), "2")

    def test_manual_flush_empty_memtable_is_noop(self):
        with self.open() as s:
            self.assertIsNone(s.flush())
            self.assertEqual(s.stats()["sstable_count"], 0)

    def test_newest_wins_memtable_over_sstable(self):
        with self.open(threshold=2) as s:
            s.put("k", "old")
            s.put("x", "1")  # flush: k=old now in SSTable
            s.put("k", "new")  # memtable version must win
            self.assertEqual(s.get("k"), "new")

    def test_newest_wins_across_sstables(self):
        with self.open(threshold=1) as s:  # every write flushes
            s.put("k", "v1")
            s.put("k", "v2")
            s.put("k", "v3")
            self.assertEqual(s.stats()["sstable_count"], 3)
            self.assertEqual(s.get("k"), "v3")

    def test_tombstone_in_newer_sstable_hides_older_value(self):
        with self.open(threshold=1) as s:
            s.put("k", "v")
            s.delete("k")
            self.assertIsNone(s.get("k"))

    def test_sstable_files_and_manifest_exist(self):
        with self.open(threshold=1) as s:
            s.put("a", "1")
            self.assertTrue((self.dir / "manifest.json").exists())
            manifest = json.loads((self.dir / "manifest.json").read_text())
            self.assertEqual(len(manifest["sstables"]), 1)
            self.assertTrue((self.dir / manifest["sstables"][0]["file"]).exists())
            self.assertEqual(manifest["flushed_up_to_seq"], 1)


class TestScan(StoreTestCase):
    def test_scan_sorted_and_complete(self):
        with self.open() as s:
            for k in ["c", "a", "b"]:
                s.put(k, k.upper())
            self.assertEqual(s.scan(), [("a", "A"), ("b", "B"), ("c", "C")])

    def test_scan_bounds_inclusive(self):
        with self.open() as s:
            for i in range(10):
                s.put(f"k{i}", str(i))
            self.assertEqual([k for k, _ in s.scan("k2", "k4")], ["k2", "k3", "k4"])

    def test_scan_open_ended_bounds(self):
        with self.open() as s:
            for i in range(5):
                s.put(f"k{i}", str(i))
            self.assertEqual([k for k, _ in s.scan(start="k3")], ["k3", "k4"])
            self.assertEqual([k for k, _ in s.scan(end="k1")], ["k0", "k1"])

    def test_scan_merges_and_dedups_newest_wins(self):
        with self.open(threshold=2) as s:
            s.put("a", "1")
            s.put("b", "2")  # flush
            s.put("a", "1-new")
            s.delete("b")
            self.assertEqual(s.scan(), [("a", "1-new")])

    def test_scan_empty_store(self):
        with self.open() as s:
            self.assertEqual(s.scan(), [])


class TestRecovery(StoreTestCase):
    def test_reopen_replays_wal(self):
        s = self.open()
        s.put("a", "1")
        s.put("b", "2")
        del s  # simulated crash: no close, no flush
        with self.open() as s2:
            self.assertEqual(s2.get("a"), "1")
            self.assertEqual(s2.get("b"), "2")

    def test_recovery_after_flush_plus_wal_tail(self):
        s = self.open(threshold=2)
        s.put("a", "1")
        s.put("b", "2")  # flushed
        s.put("c", "3")  # WAL only
        s.delete("a")    # WAL only (threshold hits -> flush; either way exact)
        del s
        with self.open() as s2:
            self.assertIsNone(s2.get("a"))
            self.assertEqual(s2.get("b"), "2")
            self.assertEqual(s2.get("c"), "3")

    def test_recovery_does_not_reapply_flushed_entries(self):
        s = self.open(threshold=2)
        s.put("a", "1")
        s.put("b", "2")  # flush truncates WAL
        del s
        with self.open() as s2:
            # Memtable must be empty: flushed writes live in the SSTable only.
            self.assertEqual(s2.stats()["memtable_entries"], 0)
            self.assertEqual(s2.stats()["sstable_entries"], 2)

    def test_persistence_across_reopen(self):
        with self.open(threshold=2) as s:
            s.put("a", "1")
            s.put("b", "2")
        with self.open() as s2:
            self.assertEqual(s2.scan(), [("a", "1"), ("b", "2")])

    def test_sequence_numbers_keep_increasing_after_reopen(self):
        with self.open(threshold=1) as s:
            s.put("k", "v1")
        with self.open(threshold=1) as s2:
            s2.put("k", "v2")
            self.assertEqual(s2.get("k"), "v2")


class TestCompaction(StoreTestCase):
    def test_compaction_reduces_entries_preserves_live(self):
        with self.open(threshold=1) as s:
            s.put("a", "1")
            s.put("a", "2")
            s.put("b", "x")
            s.delete("b")
            s.put("c", "y")
            report = s.compact()
            self.assertEqual(report["entries_before"], 5)
            self.assertEqual(report["entries_after"], 2)
            self.assertEqual(s.scan(), [("a", "2"), ("c", "y")])

    def test_compaction_drops_tombstone(self):
        with self.open(threshold=1) as s:
            s.put("k", "v")
            s.delete("k")
            s.compact()
            self.assertEqual(s.stats()["sstable_tombstones"], 0)
            self.assertIsNone(s.get("k"))

    def test_compaction_all_deleted_leaves_no_tables(self):
        with self.open(threshold=1) as s:
            s.put("k", "v")
            s.delete("k")
            report = s.compact()
            self.assertEqual(report["tables_after"], 0)
            self.assertEqual(s.scan(), [])

    def test_compaction_empty_store(self):
        with self.open() as s:
            report = s.compact()
            self.assertEqual(report["entries_before"], 0)

    def test_compaction_does_not_flush_memtable(self):
        with self.open(threshold=1) as s:
            s.put("a", "1")
        with self.open() as s2:  # large threshold: next write stays in memtable
            s2.put("b", "2")
            s2.compact()
            self.assertEqual(s2.stats()["memtable_entries"], 1)
            self.assertEqual(s2.scan(), [("a", "1"), ("b", "2")])

    def test_data_survives_compaction_and_reopen(self):
        with self.open(threshold=1) as s:
            for i in range(5):
                s.put(f"k{i}", str(i))
            s.compact()
        with self.open() as s2:
            self.assertEqual(len(s2.scan()), 5)
            self.assertEqual(s2.stats()["sstable_count"], 1)


class TestBloomFilter(unittest.TestCase):
    def test_optimal_params_known_case(self):
        # n=1000, p=0.01: m = ceil(-1000*ln(0.01)/(ln2)^2) = 9586, k = 7.
        m, k = optimal_params(1000, 0.01)
        self.assertEqual(m, math.ceil(-1000 * math.log(0.01) / (math.log(2) ** 2)))
        self.assertEqual(m, 9586)
        self.assertEqual(k, 7)

    def test_optimal_params_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            optimal_params(0, 0.01)
        with self.assertRaises(ValueError):
            optimal_params(10, 1.5)

    def test_no_false_negatives(self):
        keys = [f"key-{i}" for i in range(500)]
        bf = BloomFilter.from_keys(keys, 0.01)
        for key in keys:
            self.assertIn(key, bf)

    def test_false_positive_rate_sane(self):
        bf = BloomFilter.from_keys([f"in-{i}" for i in range(1000)], 0.01)
        false_positives = sum(1 for i in range(10000) if f"out-{i}" in bf)
        rate = false_positives / 10000
        # Target 1%; allow generous slack, but it must be nowhere near 50%.
        self.assertLess(rate, 0.03)

    def test_serialization_roundtrip_dict_and_bytes(self):
        bf = BloomFilter.from_keys(["alpha", "beta", "gamma"], 0.01)
        for rebuilt in (BloomFilter.from_dict(bf.to_dict()), BloomFilter.from_bytes(bf.to_bytes())):
            self.assertEqual(rebuilt.m_bits, bf.m_bits)
            self.assertEqual(rebuilt.k_hashes, bf.k_hashes)
            for key in ["alpha", "beta", "gamma"]:
                self.assertIn(key, rebuilt)


class TestStatsAndLifecycle(StoreTestCase):
    def test_stats_sanity(self):
        with self.open(threshold=2) as s:
            s.put("a", "1")
            s.put("b", "2")
            s.put("c", "3")
            stats = s.stats()
            self.assertEqual(stats["sstable_count"], 1)
            self.assertEqual(stats["sstable_entries"], 2)
            self.assertEqual(stats["memtable_entries"], 1)
            self.assertEqual(stats["live_keys"], 3)
            self.assertEqual(stats["levels"], {"L0": 1})
            self.assertGreater(stats["sstable_bytes"], 0)

    def test_closed_store_rejects_operations(self):
        s = self.open()
        s.close()
        with self.assertRaises(ValueError):
            s.put("a", "1")


class TestCLI(StoreTestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli_main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_cli_put_get_scan(self):
        db = str(self.dir)
        code, _, _ = self.run_cli("--db", db, "put", "hello", "world")
        self.assertEqual(code, 0)
        code, out, _ = self.run_cli("--db", db, "get", "hello")
        self.assertEqual((code, out.strip()), (0, "world"))
        self.run_cli("--db", db, "put", "a", "1")
        code, out, _ = self.run_cli("--db", db, "scan")
        self.assertEqual(out.strip().splitlines(), ["a=1", "hello=world"])

    def test_cli_get_missing_exits_nonzero(self):
        code, _, err = self.run_cli("--db", str(self.dir), "get", "missing")
        self.assertNotEqual(code, 0)
        self.assertIn("not found", err)

    def test_cli_delete_compact_stats(self):
        db = str(self.dir)
        self.run_cli("--db", db, "put", "k", "v")
        code, out, _ = self.run_cli("--db", db, "delete", "k")
        self.assertEqual(code, 0)
        code, out, _ = self.run_cli("--db", db, "compact")
        self.assertEqual(code, 0)
        self.assertIn("compacted:", out)
        code, out, _ = self.run_cli("--db", db, "stats")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["live_keys"], 0)

    def test_cli_demo(self):
        code, out, _ = self.run_cli("demo")
        self.assertEqual(code, 0)
        self.assertIn("compaction:", out)
        self.assertIn("reclaimed", out)


if __name__ == "__main__":
    unittest.main()
