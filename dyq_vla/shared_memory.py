"""Fixed-shape shared-memory request transport for local LIBERO inference."""

from __future__ import annotations

import ctypes
from multiprocessing import shared_memory
from typing import Dict

import numpy as np


LIBERO_SHM_SCHEMA = "dyq-libero-request-shm-v1"
LIBERO_RAW_SHM_SCHEMA = "dyq-libero-raw-request-shm-v1"
_ALIGNMENT = 64
_HEADER_BYTES = 64
_FIELDS = (
    ("observation/image", (224, 224, 3), np.dtype(np.uint8)),
    ("observation/wrist_image", (224, 224, 3), np.dtype(np.uint8)),
    ("observation/state", (8,), np.dtype(np.float32)),
    ("flow_noise", (10, 32), np.dtype(np.float32)),
)
_RAW_FIELDS = (
    ("observation/image", (256, 256, 3), np.dtype(np.uint8)),
    ("observation/wrist_image", (256, 256, 3), np.dtype(np.uint8)),
    ("observation/state", (8,), np.dtype(np.float32)),
    ("flow_noise", (10, 32), np.dtype(np.float32)),
)


def _align(value: int) -> int:
    return (value + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT


def _layout(
    fields: tuple[tuple[str, tuple[int, ...], np.dtype], ...],
) -> tuple[dict[str, tuple[int, tuple[int, ...], np.dtype]], int]:
    layout: dict[str, tuple[int, tuple[int, ...], np.dtype]] = {}
    cursor = _HEADER_BYTES
    for name, shape, dtype in fields:
        cursor = _align(cursor)
        layout[name] = (cursor, shape, dtype)
        cursor += int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    return layout, _align(cursor)


_LAYOUT, LIBERO_SHM_BYTES = _layout(_FIELDS)
_RAW_LAYOUT, LIBERO_RAW_SHM_BYTES = _layout(_RAW_FIELDS)


class LiberoRequestSharedMemory:
    """One-producer/one-consumer request buffer with ordered publication."""

    _schema = LIBERO_SHM_SCHEMA
    _layout = _LAYOUT
    _size = LIBERO_SHM_BYTES

    def __init__(self, memory: shared_memory.SharedMemory, *, owner: bool) -> None:
        if memory.size != self._size:
            memory.close()
            raise ValueError(
                f"LIBERO shared-memory size mismatch: "
                f"{memory.size} != {self._size}"
            )
        self._memory = memory
        self._owner = bool(owner)
        self._closed = False
        self._cuda_registered = False
        self._generation = np.ndarray(
            (1,), dtype=np.uint64, buffer=memory.buf, offset=0
        )
        self._views = {
            name: np.ndarray(shape, dtype=dtype, buffer=memory.buf, offset=offset)
            for name, (offset, shape, dtype) in self._layout.items()
        }
        image_offset, image_shape, image_dtype = self._layout[
            "observation/image"
        ]
        wrist_offset, wrist_shape, wrist_dtype = self._layout[
            "observation/wrist_image"
        ]
        image_bytes = int(np.prod(image_shape, dtype=np.int64)) * image_dtype.itemsize
        if (
            wrist_offset != image_offset + image_bytes
            or wrist_shape != image_shape
            or wrist_dtype != image_dtype
        ):
            raise RuntimeError(
                "LIBERO camera fields must remain adjacent for direct CUDA upload"
            )
        self._camera_pair = np.ndarray(
            (2, *image_shape),
            dtype=image_dtype,
            buffer=memory.buf,
            offset=image_offset,
        )

    @classmethod
    def create(cls) -> "LiberoRequestSharedMemory":
        memory = shared_memory.SharedMemory(create=True, size=cls._size)
        result = cls(memory, owner=True)
        result._generation[0] = np.uint64(0)
        return result

    @classmethod
    def attach(
        cls, name: str, size: int, schema: str
    ) -> "LiberoRequestSharedMemory":
        if schema != cls._schema:
            raise ValueError(f"unsupported LIBERO shared-memory schema: {schema}")
        if int(size) != cls._size:
            raise ValueError(
                f"LIBERO shared-memory descriptor size mismatch: "
                f"{size} != {cls._size}"
            )
        return cls(shared_memory.SharedMemory(name=str(name), create=False), owner=False)

    @property
    def descriptor(self) -> Dict[str, object]:
        return {
            "schema": self._schema,
            "name": self._memory.name,
            "size": self._size,
        }

    @property
    def cuda_registered(self) -> bool:
        return self._cuda_registered

    @property
    def camera_pair(self) -> np.ndarray:
        """Contiguous base/wrist view used by the registered direct-H2D path."""

        if self._closed:
            raise RuntimeError("LIBERO shared-memory request buffer is closed")
        return self._camera_pair

    def write(
        self, observation: Dict[str, object], flow_noise: np.ndarray
    ) -> int:
        if self._closed:
            raise RuntimeError("LIBERO shared-memory request buffer is closed")
        values = {
            "observation/image": observation["observation/image"],
            "observation/wrist_image": observation["observation/wrist_image"],
            "observation/state": observation["observation/state"],
            "flow_noise": flow_noise,
        }
        for name, target in self._views.items():
            source = np.asarray(values[name])
            if source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError(
                    f"LIBERO shared-memory field {name} changed: "
                    f"{source.shape}/{source.dtype} != "
                    f"{target.shape}/{target.dtype}"
                )
            np.copyto(target, source)
        generation = (int(self._generation[0]) + 1) & ((1 << 64) - 1)
        if generation == 0:
            generation = 1
        self._generation[0] = np.uint64(generation)
        return generation

    def read(
        self, expected_generation: int
    ) -> tuple[Dict[str, np.ndarray], np.ndarray]:
        if self._closed:
            raise RuntimeError("LIBERO shared-memory request buffer is closed")
        actual = int(self._generation[0])
        if actual != int(expected_generation):
            raise RuntimeError(
                f"LIBERO shared-memory generation mismatch: "
                f"{actual} != {expected_generation}"
            )
        observation = {
            "observation/image": self._views["observation/image"],
            "observation/wrist_image": self._views["observation/wrist_image"],
            "observation/state": self._views["observation/state"],
        }
        return observation, self._views["flow_noise"]

    def register_cuda_host(self) -> None:
        """Pin the existing POSIX mapping in place for direct CUDA copies."""

        if self._closed:
            raise RuntimeError("LIBERO shared-memory request buffer is closed")
        if self._cuda_registered:
            return
        import torch

        address = ctypes.addressof(ctypes.c_char.from_buffer(self._memory.buf))
        status = torch.cuda.cudart().cudaHostRegister(
            address, self._size, 1
        )
        if status != torch.cuda.cudart().cudaError.success:
            raise RuntimeError(f"cudaHostRegister failed: {status}")
        self._cuda_registered = True

    def unregister_cuda_host(self) -> None:
        if not self._cuda_registered:
            return
        import torch

        address = ctypes.addressof(ctypes.c_char.from_buffer(self._memory.buf))
        status = torch.cuda.cudart().cudaHostUnregister(address)
        if status != torch.cuda.cudart().cudaError.success:
            raise RuntimeError(f"cudaHostUnregister failed: {status}")
        self._cuda_registered = False

    def close(self) -> None:
        if self._closed:
            return
        self.unregister_cuda_host()
        self._closed = True
        self._views.clear()
        del self._camera_pair
        del self._generation
        self._memory.close()
        if self._owner:
            try:
                self._memory.unlink()
            except FileNotFoundError:
                pass

    def __enter__(self) -> "LiberoRequestSharedMemory":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class LiberoRawRequestSharedMemory(LiberoRequestSharedMemory):
    """Registered request arena carrying unresized 256x256 LIBERO cameras."""

    _schema = LIBERO_RAW_SHM_SCHEMA
    _layout = _RAW_LAYOUT
    _size = LIBERO_RAW_SHM_BYTES
