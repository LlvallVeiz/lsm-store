"""Bloom filter: a probabilistic set-membership structure.

A Bloom filter answers "is this key *possibly* in the set?" with:

* **No false negatives** -- if it says "absent", the key is definitely absent.
* **Some false positives** -- if it says "present", the key is *probably*
  present; the caller must verify (in an LSM-tree, by reading the SSTable).

That asymmetry is exactly what an LSM-tree wants: most point lookups for
missing keys can skip reading an SSTable entirely, at the cost of an
occasional wasted read.

Sizing (standard results, e.g. Broder & Mitzenmacher 2004).  For ``n``
expected items and a target false-positive probability ``p`` the optimal
bit-array size ``m`` and hash count ``k`` are::

    m = -n * ln(p) / (ln 2)^2        bits
    k = (m / n) * ln 2                hash functions

At the optimum roughly half the bits are set.  Worked example: n = 1000,
p = 0.01 gives m = 9585.06... -> 9586 bits (~1.2 KB, ~9.6 bits/item) and
k = 6.64... -> 7 hash functions.

Hashing uses *double hashing* (Kirsch & Mitzenmacher 2006): from two
independent 64-bit hashes ``h1`` and ``h2`` of the key, the ``k`` probe
positions are ``(h1 + i * h2) mod m`` for ``i = 0 .. k-1``.  This performs
as well as ``k`` independent hash functions in practice.  ``h1``/``h2`` are
taken from a single SHA-256 digest of the UTF-8 key.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass


def optimal_params(expected_items: int, false_positive_rate: float) -> tuple[int, int]:
    """Return the optimal ``(m_bits, k_hashes)`` for the given workload.

    ``m = ceil(-n * ln(p) / (ln 2)^2)`` and ``k = round((m / n) * ln 2)``,
    clamped so ``m >= 8`` and ``k >= 1`` (degenerate inputs still produce a
    usable filter).
    """
    if expected_items < 1:
        raise ValueError("expected_items must be >= 1")
    if not 0.0 < false_positive_rate < 1.0:
        raise ValueError("false_positive_rate must be in (0, 1)")
    m = math.ceil(-expected_items * math.log(false_positive_rate) / (math.log(2) ** 2))
    k = round((m / expected_items) * math.log(2))
    return max(m, 8), max(k, 1)


@dataclass
class BloomFilter:
    """A Bloom filter over string keys, backed by a ``bytearray`` bit array."""

    m_bits: int
    k_hashes: int
    bits: bytearray

    # -- construction ------------------------------------------------------

    @classmethod
    def create(cls, expected_items: int, false_positive_rate: float = 0.01) -> "BloomFilter":
        """Create an empty filter sized for ``expected_items`` at rate ``p``."""
        m, k = optimal_params(max(expected_items, 1), false_positive_rate)
        return cls(m_bits=m, k_hashes=k, bits=bytearray((m + 7) // 8))

    @classmethod
    def from_keys(cls, keys, false_positive_rate: float = 0.01) -> "BloomFilter":
        """Create a filter and insert every key in ``keys``."""
        keys = list(keys)
        bf = cls.create(len(keys), false_positive_rate)
        for key in keys:
            bf.add(key)
        return bf

    # -- core operations ---------------------------------------------------

    def _positions(self, key: str):
        """Yield the ``k`` bit positions for ``key`` via double hashing."""
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        h1 = int.from_bytes(digest[:8], "little")
        # Force h2 odd/non-zero so probes stride through the array instead of
        # collapsing onto one position when h2 happens to be 0.
        h2 = int.from_bytes(digest[8:16], "little") | 1
        for i in range(self.k_hashes):
            yield (h1 + i * h2) % self.m_bits

    def add(self, key: str) -> None:
        """Insert ``key`` (idempotent; there is no removal)."""
        for pos in self._positions(key):
            self.bits[pos // 8] |= 1 << (pos % 8)

    def __contains__(self, key: str) -> bool:
        """``True`` if ``key`` *might* be present, ``False`` if definitely not."""
        for pos in self._positions(key):
            if not (self.bits[pos // 8] >> (pos % 8)) & 1:
                return False
        return True

    def might_contain(self, key: str) -> bool:
        """Named alias for ``key in filter`` (reads better at call sites)."""
        return key in self

    # -- introspection / serialization -------------------------------------

    @property
    def bits_set(self) -> int:
        """Number of set bits (about ``m/2`` at the optimal load)."""
        return sum(bin(byte).count("1") for byte in self.bits)

    def to_dict(self) -> dict:
        """Serialize to a JSON-friendly dict (bits as hex)."""
        return {"m_bits": self.m_bits, "k_hashes": self.k_hashes, "bits_hex": bytes(self.bits).hex()}

    @classmethod
    def from_dict(cls, data: dict) -> "BloomFilter":
        """Rebuild a filter from :meth:`to_dict` output."""
        return cls(
            m_bits=int(data["m_bits"]),
            k_hashes=int(data["k_hashes"]),
            bits=bytearray(bytes.fromhex(data["bits_hex"])),
        )

    def to_bytes(self) -> bytes:
        """Serialize to bytes: 4-byte m, 4-byte k (big-endian), then the bits."""
        return self.m_bits.to_bytes(4, "big") + self.k_hashes.to_bytes(4, "big") + bytes(self.bits)

    @classmethod
    def from_bytes(cls, data: bytes) -> "BloomFilter":
        """Rebuild a filter from :meth:`to_bytes` output."""
        if len(data) < 8:
            raise ValueError("bloom filter bytes too short")
        return cls(
            m_bits=int.from_bytes(data[:4], "big"),
            k_hashes=int.from_bytes(data[4:8], "big"),
            bits=bytearray(data[8:]),
        )
