#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import random
from typing import Any


def stratified_subset(
    rows: list[dict[str, Any]],
    limit: int,
    seed: int,
    namespace: str,
    source_index_key: str | None = None,
) -> list[dict[str, Any]]:
    """Select one deterministic random item from each equally sized index stratum."""
    if limit <= 0 or limit >= len(rows):
        if source_index_key is None:
            return rows
        return [dict(row, **{source_index_key: row.get(source_index_key, idx)}) for idx, row in enumerate(rows)]

    digest = hashlib.blake2b(f"{namespace}:{seed}".encode("utf-8"), digest_size=8).digest()
    rng = random.Random(int.from_bytes(digest, "little"))
    selected: list[dict[str, Any]] = []
    size = len(rows)
    for stratum in range(limit):
        start = stratum * size // limit
        end = (stratum + 1) * size // limit
        index = rng.randrange(start, end)
        row = rows[index]
        if source_index_key is not None:
            row = dict(row)
            row.setdefault(source_index_key, index)
        selected.append(row)
    return selected
