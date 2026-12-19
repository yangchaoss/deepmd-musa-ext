# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bounded per-stream scratch and explicit accounting for external device caches."""

from __future__ import annotations

import os
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from typing import Any, Hashable, Iterator

from .. import device as api

_GIB = 1 << 30


def _size(value: int, *, allow_zero: bool = False) -> int:
    if type(value) is not int or value < (0 if allow_zero else 1):
        raise ValueError("Expected an integer byte count in the allowed range")
    return value


@dataclass
class _Slot:
    storage: Any
    size: int
    stream: Any
    busy: bool = False


class WorkspaceManager:
    """Share one budget across scratch and external reservations.

    Borrowed memory is valid only inside its scope on the originating stream.
    Device allocator stream ordering protects work already queued on that stream.
    Graph owners must reserve private buffers for the entire captured lifetime.
    """

    def __init__(
        self,
        device: Any,
        *,
        budget_bytes: int | None = None,
        reserve_bytes: int = _GIB,
    ) -> None:
        self.device = device
        self.budget_bytes = None if budget_bytes is None else _size(budget_bytes)
        self.reserve_bytes = _size(reserve_bytes, allow_zero=True)
        self._lock = RLock()
        self._slots: OrderedDict[tuple[Hashable, int], _Slot] = OrderedDict()
        self._external: dict[Hashable, int] = {}
        self._used = self._peak = self._hits = self._misses = self._evicted = 0
        self._pressure = False
        self._pid = os.getpid()

    def _check(self) -> None:
        if os.getpid() != self._pid:
            raise RuntimeError("A device workspace cannot be inherited across fork")

    def _room(self, nbytes: int) -> bool:
        info = api.memory_info(self.device)
        if info is None:
            return False
        free, total = info
        cap = self.budget_bytes if self.budget_bytes is not None else total // 8
        if nbytes > cap:
            return False
        hysteresis = min(cap // 8, 64 << 20)
        minimum = self.reserve_bytes + nbytes + (hysteresis if self._pressure else 0)
        self._pressure = free < minimum
        for slot_key in list(self._slots):
            if not self._pressure and self._used + nbytes <= cap:
                break
            slot = self._slots[slot_key]
            if not slot.busy:
                self._drop(slot_key)
        return not self._pressure and self._used + nbytes <= cap

    def _drop(self, slot_key: tuple[Hashable, int]) -> None:
        self._used -= self._slots.pop(slot_key).size
        self._evicted += 1

    def _charge(self, nbytes: int) -> None:
        self._used += nbytes
        self._peak = max(self._peak, self._used)

    def reserve(self, key: Hashable, nbytes: int) -> bool:
        """Reserve bytes before an external allocation. The owner must release them."""
        nbytes = _size(nbytes)
        with self._lock:
            self._check()
            if key in self._external:
                raise ValueError(f"Duplicate workspace reservation: {key!r}")
            if not self._room(nbytes):
                return False
            self._external[key] = nbytes
            self._charge(nbytes)
            return True

    def release(self, key: Hashable) -> None:
        with self._lock:
            self._check()
            self._used -= self._external.pop(key)

    @contextmanager
    def acquire(
        self, key: Hashable, nbytes: int, *, stream: Any = None
    ) -> Iterator[Any | None]:
        """Borrow a flat uint8 scratch buffer, or yield None on prelaunch refusal."""
        nbytes = _size(nbytes)
        self._check()
        active = api.current_stream(self.device)
        if stream is not None and (
            stream.device != active.device or stream.musa_stream != active.musa_stream
        ):
            raise ValueError("Enter the requested stream context before acquiring")
        # A scratch address cannot outlive this lexical loan inside a captured
        # graph. Refuse both cache hits and allocations before touching storage.
        if api.is_current_stream_capturing() is not False:
            with self._lock:
                self._misses += 1
            yield None
            return
        slot_key = (key, int(active.musa_stream))
        with self._lock:
            slot = self._slots.get(slot_key)
            if slot is not None and slot.busy:
                slot = None
            elif slot is not None and slot.size >= nbytes:
                self._slots.move_to_end(slot_key)
                self._hits += 1
            else:
                if slot is not None:
                    self._drop(slot_key)
                slot = None
                if self._room(nbytes):
                    torch = api._torch()
                    storage = torch.empty(nbytes, dtype=torch.uint8, device=self.device)
                    slot = self._slots[slot_key] = _Slot(storage, nbytes, active)
                    self._charge(nbytes)
            if slot is None:
                self._misses += 1
            else:
                slot.busy = True
        try:
            if slot is None:
                yield None
            elif slot.size == nbytes:
                yield slot.storage
            else:
                yield slot.storage[:nbytes]
        finally:
            if slot is not None:
                with self._lock:
                    slot.busy = False

    def clear(self) -> None:
        """Evict idle scratch only, preserving outstanding external reservations."""
        with self._lock:
            self._check()
            for key in list(self._slots):
                if not self._slots[key].busy:
                    self._drop(key)

    def stats(self) -> dict[str, int | bool]:
        with self._lock:
            return dict(
                bytes=self._used,
                peak_bytes=self._peak,
                external_bytes=sum(self._external.values()),
                slots=len(self._slots),
                busy=sum(slot.busy for slot in self._slots.values()),
                hits=self._hits,
                refusals=self._misses,
                evictions=self._evicted,
                pressure=self._pressure,
            )


_MANAGERS: dict[tuple[int, str], WorkspaceManager] = {}
_LOCK = RLock()


def get_workspace(device: Any, **limits: int | None) -> WorkspaceManager:
    """Get one manager per process and indexed MUSA device. Reject conflicting caps."""
    torch = api._torch()
    device = torch.device(device)
    if device.type != "musa":
        raise ValueError("Expected a MUSA device")
    if device.index is None:
        device = torch.device("musa", torch.musa.current_device())
    if limits.keys() - {"budget_bytes", "reserve_bytes"}:
        raise TypeError("Unknown workspace configuration")
    key = (os.getpid(), str(device))
    with _LOCK:
        if key not in _MANAGERS:
            _MANAGERS[key] = WorkspaceManager(device, **limits)
        manager = _MANAGERS[key]
        if any(getattr(manager, k) != v for k, v in limits.items()):
            raise ValueError("Cannot replace an active workspace budget")
        return manager
