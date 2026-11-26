# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba state provenance, the scheduler's half (debug, off by default).

``B70_MAMBA_PROVENANCE`` makes the workers keep a ledger of who last wrote
each Mamba/GDN/PLE state block and check every initial-state read against it
(`vllm/v1/worker/mamba_provenance.py`). The ledger names a state by its
writer and position; whether two requests' states at one position are the
same content is the prefix-cache chain hash, which only the scheduler has.
This module ships those hashes to the workers inside the scheduler output:
for every request, the block hashes it has not shipped yet, as 64-bit
integers, plus a 64-bit tag of its cache salt.

Values of the switch:

* unset, ``0``, ``off``: nothing is built; the scheduler output carries
  ``mamba_provenance = None`` and no code of this feature runs.
* ``1``, ``on``: built, and the workers' ledger is armed from boot.
* ``standby``: built, the ledger disarmed until the runtime control
  operation ``mamba.provenance {"on": true}`` arms it.

Only ids, positions and hash integers cross the wire; never token ids or text.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Any

_OFF = ("", "0", "off", "false", "no")


def provenance_mode() -> str:
    """``off``, ``on`` or ``standby``, from ``B70_MAMBA_PROVENANCE``."""
    raw = os.environ.get("B70_MAMBA_PROVENANCE", "").strip().lower()
    if raw in _OFF:
        return "off"
    if raw == "standby":
        return "standby"
    return "on"


def hash_to_int(block_hash: Any) -> int:
    """A block hash as a signed 64-bit integer (its first eight bytes)."""
    if isinstance(block_hash, int):
        return ((block_hash + (1 << 63)) % (1 << 64)) - (1 << 63)
    raw = bytes(block_hash)
    return int.from_bytes(raw[:8], "little", signed=True)


def salt_tag(salt: str | None) -> int:
    if not salt:
        return 0
    digest = hashlib.sha256(salt.encode()).digest()
    return int.from_bytes(digest[:8], "little", signed=True)


@dataclass
class MambaProvenanceUpdate:
    """What one scheduler step tells the workers' ledgers."""

    hash_block_size: int
    # req_id -> (index of the first hash below, hashes as int64). Index 0
    # replaces whatever the worker held for that request.
    hashes: dict[str, tuple[int, list[int]]] = field(default_factory=dict)
    salts: dict[str, int] = field(default_factory=dict)
    # req_id -> (local hit tokens, tokens loaded by the KV connector): the
    # connector writes those state blocks, which the ledger cannot follow.
    external: dict[str, tuple[int, int]] = field(default_factory=dict)


class MambaProvenanceShipper:
    """Tracks, per live request, how many block hashes were shipped."""

    def __init__(self, hash_block_size: int) -> None:
        self.hash_block_size = hash_block_size
        # req_id -> (hashes shipped, the last one shipped)
        self._sent: dict[str, tuple[int, int]] = {}
        self._pending = MambaProvenanceUpdate(hash_block_size)

    def _ship(self, request: Any, out: MambaProvenanceUpdate) -> None:
        req_id = request.request_id
        hashes = request.block_hashes
        n = len(hashes)
        sent = self._sent.get(req_id)
        if sent is None:
            out.salts[req_id] = salt_tag(getattr(request, "cache_salt", None))
            start = 0
        else:
            count, last = sent
            # The hashes can be truncated and recomputed (a session reset):
            # ship them all again when the last one shipped changed.
            if n < count or (count and hash_to_int(hashes[count - 1]) != last):
                start = 0
            elif n == count:
                return
            else:
                start = count
        if n == 0:
            self._sent[req_id] = (0, 0)
            return
        values = [hash_to_int(h) for h in hashes[start:]]
        prev = out.hashes.get(req_id)
        if prev is not None and start != 0:
            prev[1].extend(values)
        else:
            out.hashes[req_id] = (start, values)
        self._sent[req_id] = (n, values[-1] if values else 0)

    def note_external(self, request_id: str, local: int, external: int) -> None:
        """An admission whose prefix the KV connector loads."""
        self._pending.external[request_id] = (int(local), int(external))

    def on_finished(self, request: Any) -> None:
        """A request leaves: ship what it has not shipped with the next step
        (another request may hit its blocks)."""
        if request.request_id in self._sent or request.block_hashes:
            self._ship(request, self._pending)
        self._sent.pop(request.request_id, None)

    def collect(self, requests: dict[str, Any]) -> MambaProvenanceUpdate:
        out, self._pending = (
            self._pending,
            MambaProvenanceUpdate(self.hash_block_size),
        )
        for request in requests.values():
            self._ship(request, out)
        return out


def make_shipper(hash_block_size: int) -> MambaProvenanceShipper | None:
    if provenance_mode() == "off":
        return None
    return MambaProvenanceShipper(hash_block_size)
