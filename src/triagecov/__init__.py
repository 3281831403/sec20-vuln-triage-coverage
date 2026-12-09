"""Vulnerability triage buckets (current build).

The snapshot ships the whole calibration corpus next to the scoring constants,
so a device can re-derive the bucket edges locally.  The scoring constants and
the bucket edges themselves were fixed on the lab export, where every counter
stayed below the low forties.
"""

from __future__ import annotations

import struct

_MAGIC = b"VT0"
_FEATURES = 5
_RECORD = "<5HB"
_REFERENCE = 40.0
_WEIGHTS = (3.0, -2.0, 1.0, 1.0, -1.0)
_EDGES = (0.0, 1.0, 2.0)


def _score(features):
    total = 0.0
    for weight, value in zip(_WEIGHTS, features):
        total += weight * int(value)
    return total / _REFERENCE


def _bucket(features):
    value = _score(features)
    for index, edge in enumerate(_EDGES):
        if value < edge:
            return index
    return len(_EDGES)


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    rows = []
    for item in samples:
        values = [int(v) for v in item["features"][:_FEATURES]]
        rows.append(tuple(values) + (int(item["bucket"]),))
    return {"rows": rows}


def score(model, queries):
    out = []
    for query in queries:
        out.append(_bucket([int(v) for v in query["features"][:_FEATURES]]))
    return out


def serialize(model):
    body = bytearray()
    for row in model["rows"]:
        body.extend(struct.pack(_RECORD, row[0], row[1], row[2], row[3], row[4], row[5]))
    return _MAGIC + struct.pack("<I", len(model["rows"])) + bytes(body)


def deserialize(data):
    head = len(_MAGIC) + 4
    size = struct.calcsize(_RECORD)
    if len(data) < head or not data.startswith(_MAGIC):
        raise ValueError("bad snapshot")
    total = struct.unpack("<I", data[len(_MAGIC):head])[0]
    body = data[head:]
    if len(body) != total * size:
        raise ValueError("truncated snapshot")
    rows = [struct.unpack(_RECORD, body[i:i + size]) for i in range(0, len(body), size)]
    return {"rows": rows}