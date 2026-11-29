"""Lossless, atomic HDF5 episode storage."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Mapping, Tuple

import h5py
import numpy as np

from analysis1.constants import SCHEMA_VERSION


def _normalize_attr(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, (str, bytes, int, float, bool, np.number)):
        return value
    return json.dumps(value, sort_keys=True)


def save_episode(
    path: Path,
    attrs: Mapping[str, object],
    arrays: Mapping[str, np.ndarray],
    strings: Mapping[str, object] | None = None,
) -> None:
    """Write one episode atomically; an interrupted run leaves only a .partial file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    if partial.exists():
        partial.unlink()
    with h5py.File(partial, "w") as handle:
        handle.attrs["schema_version"] = SCHEMA_VERSION
        for key, value in attrs.items():
            handle.attrs[key] = _normalize_attr(value)
        for key, value in arrays.items():
            data = np.asarray(value)
            parent, _, name = key.rpartition("/")
            group = handle.require_group(parent) if parent else handle
            kwargs: Dict[str, object] = {}
            if data.ndim > 0 and data.size > 32:
                kwargs.update(compression="gzip", compression_opts=1, shuffle=True)
            group.create_dataset(name, data=data, **kwargs)
        if strings:
            utf8 = h5py.string_dtype(encoding="utf-8")
            for key, value in strings.items():
                parent, _, name = key.rpartition("/")
                group = handle.require_group(parent) if parent else handle
                if isinstance(value, (list, tuple, np.ndarray)):
                    group.create_dataset(name, data=np.asarray(value, dtype=utf8), dtype=utf8)
                else:
                    group.create_dataset(name, data=str(value), dtype=utf8)
        handle.flush()
    os.replace(partial, path)


def _read_group(group: h5py.Group, prefix: str, output: Dict[str, np.ndarray]) -> None:
    for name, item in group.items():
        key = f"{prefix}/{name}" if prefix else name
        if isinstance(item, h5py.Group):
            _read_group(item, key, output)
        else:
            value = item[()]
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            elif isinstance(value, np.ndarray) and value.dtype.kind in ("S", "O"):
                value = np.asarray(
                    [entry.decode("utf-8") if isinstance(entry, bytes) else str(entry) for entry in value]
                )
            output[key] = value


def load_episode(path: Path) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Load all attrs and datasets for an episode."""

    with h5py.File(path, "r") as handle:
        attrs = {
            key: (value.decode("utf-8") if isinstance(value, bytes) else value)
            for key, value in handle.attrs.items()
        }
        arrays: Dict[str, np.ndarray] = {}
        _read_group(handle, "", arrays)
    return attrs, arrays


def episode_complete(path: Path) -> bool:
    if not Path(path).exists():
        return False
    try:
        attrs, _ = load_episode(path)
    except (OSError, ValueError):
        return False
    return attrs.get("schema_version") == SCHEMA_VERSION
