# SPDX-License-Identifier: LGPL-3.0-or-later
"""Mirror the single-frame DeePMD NPY reader without consuming its live state."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

ORIGIN = "nano_frame_origin"
_FIELDS = (
    ("coord", "coords", np.float64),
    ("box", "boxes", np.float64),
    ("type", "atypes", np.int32),
    ("energy", "energies", np.float64),
    ("force", "forces", np.float32),
)


def _matching(*groups):
    if len({len(group) for group in groups}) != 1:
        raise ValueError("different reader counts")
    return zip(*groups)


def _fingerprint(data, i, *, raw, pbc):
    """Match the already shuffled, normalized host arrays to their device IDs."""
    h = hashlib.sha256()
    for host, uploaded, dtype in _FIELDS:
        if host == "box" and not pbc:
            continue
        arr = np.asarray(data[uploaded if raw else host][i], dtype=dtype).reshape(-1)
        h.update(arr.tobytes())
    return h.digest()


def _capture(data, sets):
    readers = []
    offset = 0
    for ds, parts in _matching(data.data_systems, sets):
        count = int(ds.set_count)
        position = int(ds.iterator)
        order = []
        if hasattr(ds, "batch_set"):
            active = (count - 1) % len(parts)
            part = parts[active]
            first = offset + sum(d["nf"] for d in parts[:active])
            index = {
                _fingerprint(part, i, raw=True, pbc=ds.pbc): first + i
                for i in range(part["nf"])
            }
            if len(index) != part["nf"]:
                raise ValueError("ambiguous cached frame identity")
            try:
                order = [
                    index[_fingerprint(ds.batch_set, i, raw=False, pbc=ds.pbc)]
                    for i in range(len(ds.batch_set["coord"]))
                ]
            except KeyError as exc:
                raise ValueError(
                    "cached frame is absent from the uploaded data"
                ) from exc
        readers.append([count, position, order])
        offset += sum(d["nf"] for d in parts)
    return readers


def capture_origin(systems, raw, generator, seed):
    """Keep a compact start point, independent of run length and model weights."""
    name, keys, pos, cached, gaussian = generator.get_state()
    if name != "MT19937":
        raise ValueError("unsupported DeePMD random generator")
    return {
        "version": 1,
        "seed": seed,
        "random": [keys.tolist(), int(pos), int(cached), float(gaussian)],
        "readers": [
            _capture(system, data[0]) for system, data in _matching(systems, raw)
        ],
    }


class _Pool:
    def __init__(self, data: Any, sets: list, origin: list):
        self.probs = np.asarray(data.sys_probs)
        self.indices = np.arange(len(sets), dtype=np.int32)
        self.counts = []
        self.positions = []
        self.orders = []
        self.parts = []
        offset = 0
        if len(sets) != len(data.data_systems) or len(sets) != len(self.probs):
            raise ValueError("different data systems in sampler")
        for parts, (count, position, order) in _matching(sets, origin):
            originals = []
            for part in parts:
                n = part["nf"]
                if not n or not np.all(np.asarray(part["numb_copy"]) == 1):
                    raise ValueError("expected unit-copy, nonempty NPY frames")
                originals.append(np.arange(offset, offset + n, dtype=np.int32))
                offset += n
            ids = np.asarray(order, dtype=np.int32)
            if (
                type(count) is not int
                or count < 0
                or type(position) is not int
                or not 0 <= position <= len(ids)
                or (count == 0 and len(ids))
                or (
                    count
                    and not np.array_equal(
                        np.sort(ids), originals[(count - 1) % len(parts)]
                    )
                )
            ):
                raise ValueError("invalid checkpoint reader cursor")
            self.counts.append(count)
            self.positions.append(position)
            self.orders.append(ids)
            self.parts.append(originals)

    def draw(self, rng):
        system = int(rng.choice(self.indices, p=self.probs))
        order = self.orders[system]
        pos = self.positions[system]
        if pos == len(order):
            parts = self.parts[system]
            # DeepmdData._load_batch_set reuses the last permutation for one set.
            if len(parts) > 1 or not len(order):
                order = parts[self.counts[system] % len(parts)].copy()
            rng.shuffle(order)
            self.orders[system] = order
            self.counts[system] += 1
            pos = 0
        self.positions[system] = pos + 1
        return order[pos]


def frame_plan(systems, raw, origin, seed, steps, disp_freq):
    """Interleave validation at the same boundaries as the single-task host."""
    if origin.get("version") != 1 or origin.get("seed") != seed:
        raise ValueError("incompatible frame origin or seed")
    keys, pos, cached, gaussian = origin["random"]
    if len(keys) != 624 or not 0 <= pos <= 624 or cached not in (0, 1):
        raise ValueError("invalid sampler random state")
    rng = np.random.RandomState(0)
    rng.set_state(("MT19937", np.asarray(keys, dtype=np.uint32), pos, cached, gaussian))
    train, valid = (
        _Pool(d, parts[0], readers)
        for d, parts, readers in _matching(systems, raw, origin["readers"])
    )
    ids = np.empty(steps, dtype=np.int32)
    validation = {}
    for i in range(1, steps + 1):
        ids[i - 1] = train.draw(rng)
        if i == 1 or i % disp_freq == 0:
            validation[i] = np.array([valid.draw(rng)], dtype=np.int32)
    return ids, validation
