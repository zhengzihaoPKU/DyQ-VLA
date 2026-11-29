"""Deterministic msgpack WebSocket protocol shared by client and server."""

from __future__ import annotations

import logging
import os
import socket
import struct
import time
from typing import Dict, Iterable, Tuple

import numpy as np
import websockets.sync.client

from openpi_client import msgpack_numpy

from analysis1.constants import ACTION_HORIZON, MODEL_ACTION_DIM
from analysis1.shared_memory_transport import (
    LiberoRawRequestSharedMemory,
    LiberoRequestSharedMemory,
)


class _FramedUnixConnection:
    """Minimal length-prefixed local transport with the WebSocket send/recv API."""

    def __init__(self, path: str, timeout_s: float) -> None:
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._socket.settimeout(timeout_s)
        try:
            self._socket.connect(path)
        except BaseException:
            self._socket.close()
            raise

    def _receive_exact(self, size: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < size:
            chunk = self._socket.recv(size - len(chunks))
            if not chunk:
                raise ConnectionError("Unix policy socket closed mid-frame")
            chunks.extend(chunk)
        return bytes(chunks)

    def send(self, payload: bytes) -> None:
        self._socket.sendall(struct.pack("!I", len(payload)) + payload)

    def recv(self) -> bytes:
        size = struct.unpack("!I", self._receive_exact(4))[0]
        return self._receive_exact(size)

    def close(self) -> None:
        self._socket.close()


class DeterministicPolicyClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8001,
        timeout_s: float = 600.0,
        shared_memory_transport: bool = False,
        raw_shared_memory_transport: bool = False,
        unix_socket: str | None = None,
    ) -> None:
        if shared_memory_transport and raw_shared_memory_transport:
            raise ValueError(
                "processed and raw shared-memory transports are mutually exclusive"
            )
        self._uri = host if host.startswith("ws") else f"ws://{host}:{port}"
        self._unix_socket = unix_socket
        self._packer = msgpack_numpy.Packer()
        self._connection, self.metadata = self._wait_for_server(timeout_s)
        self._shared_memory: LiberoRequestSharedMemory | None = None
        self._raw_shared_memory = bool(raw_shared_memory_transport)
        if shared_memory_transport or raw_shared_memory_transport:
            metadata_key = (
                "raw_shared_memory_transport"
                if raw_shared_memory_transport
                else "shared_memory_transport"
            )
            if not bool(self.metadata.get(metadata_key, False)):
                raise RuntimeError(
                    f"policy server does not advertise {metadata_key}"
                )
            self._shared_memory = (
                LiberoRawRequestSharedMemory.create()
                if raw_shared_memory_transport
                else LiberoRequestSharedMemory.create()
            )
            request = {
                "op": "register_shared_memory",
                **self._shared_memory.descriptor,
            }
            self._connection.send(self._packer.pack(request))
            response = self._connection.recv()
            result = msgpack_numpy.unpackb(response)
            if not result.get("ok", False):
                self._shared_memory.close()
                self._shared_memory = None
                raise RuntimeError(
                    str(result.get("error", "shared-memory registration failed"))
                )

    def _wait_for_server(self, timeout_s: float) -> Tuple[object, Dict[str, object]]:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                connection = (
                    _FramedUnixConnection(self._unix_socket, timeout_s)
                    if self._unix_socket is not None
                    else websockets.sync.client.connect(
                        self._uri, compression=None, max_size=None, open_timeout=10
                    )
                )
                metadata = msgpack_numpy.unpackb(connection.recv())
                return connection, metadata
            except (ConnectionRefusedError, OSError):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Policy server did not become ready at {self._uri}")
                logging.info("Waiting for deterministic policy server at %s", self._uri)
                time.sleep(2.0)

    def infer(
        self,
        observation: Dict[str, object],
        flow_noise: np.ndarray,
        variants: Iterable[str] = ("fp",),
        monitor_qre: bool = True,
        monitor_latent: bool = False,
        monitor_visual: bool = False,
        monitor_flow_path: bool = False,
        monitor_signed_qdq: bool = False,
        activation_mask: str = "full",
        activation_alpha: float = 1.0,
        activation_bits_override: int | None = None,
        monitor_matched_flow: bool = False,
        monitor_action_attention: bool = False,
        monitor_language_visual_margin: bool = False,
        num_steps: int = 10,
        temporal_feedback_mode: str = "off",
        temporal_state_id: str = "",
        temporal_reset: bool = False,
        temporal_clone_from: str = "",
        temporal_drop_state_ids: Iterable[str] = (),
        temporal_storage_bits: int = 16,
        prefix_bits: int | None = None,
        flow_bits: int | None = None,
    ) -> Dict[str, object]:
        noise = np.asarray(flow_noise, dtype=np.float32)
        if noise.shape != (ACTION_HORIZON, MODEL_ACTION_DIM):
            raise ValueError(f"Expected flow noise (10, 32), got {noise.shape}")
        request = {
            "op": "infer",
            "variants": list(variants),
            "monitor_qre": bool(monitor_qre),
            "monitor_latent": bool(monitor_latent),
            "monitor_visual": bool(monitor_visual),
            "monitor_flow_path": bool(monitor_flow_path),
            "monitor_signed_qdq": bool(monitor_signed_qdq),
            "activation_mask": str(activation_mask),
            "activation_alpha": float(activation_alpha),
            "activation_bits_override": (
                None
                if activation_bits_override is None
                else int(activation_bits_override)
            ),
            "monitor_matched_flow": bool(monitor_matched_flow),
            "monitor_action_attention": bool(monitor_action_attention),
            "monitor_language_visual_margin": bool(
                monitor_language_visual_margin
            ),
            "num_steps": int(num_steps),
            "temporal_feedback_mode": str(temporal_feedback_mode),
            "temporal_state_id": str(temporal_state_id),
            "temporal_reset": bool(temporal_reset),
            "temporal_clone_from": str(temporal_clone_from),
            "temporal_drop_state_ids": [str(value) for value in temporal_drop_state_ids],
            "temporal_storage_bits": int(temporal_storage_bits),
            "prefix_bits": None if prefix_bits is None else int(prefix_bits),
            "flow_bits": None if flow_bits is None else int(flow_bits),
        }
        if self._shared_memory is None:
            request["observation"] = observation
            request["flow_noise"] = noise
        else:
            generation = self._shared_memory.write(observation, noise)
            prompt = observation.get("prompt")
            if prompt is None:
                raise ValueError("shared-memory LIBERO request requires a prompt")
            request["op"] = "infer_shm"
            request["raw_images"] = self._raw_shared_memory
            request["generation"] = generation
            request["prompt"] = str(
                prompt.item() if not isinstance(prompt, str) else prompt
            )
        self._connection.send(self._packer.pack(request))
        response = self._connection.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Policy server error:\n{response}")
        result = msgpack_numpy.unpackb(response)
        if not result.get("ok", False):
            raise RuntimeError(str(result.get("error", "unknown server error")))
        return result

    def register_benchmark_client(self, *, egl_ready: bool = False) -> Dict[str, object]:
        """Allow this process as the real LIBERO EGL benchmark peer."""

        request = {
            "op": "register_benchmark_client",
            "client_pid": os.getpid(),
            "egl_ready": bool(egl_ready),
        }
        self._connection.send(self._packer.pack(request))
        response = self._connection.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Policy server error:\n{response}")
        result = msgpack_numpy.unpackb(response)
        if not result.get("ok", False):
            raise RuntimeError(str(result.get("error", "unknown server error")))
        return result

    def close(self) -> None:
        try:
            self._connection.close()
        except Exception:
            pass
        if self._shared_memory is not None:
            self._shared_memory.close()
            self._shared_memory = None

    def temporal_state(
        self,
        *,
        clone_from: str = "",
        clone_to: str = "",
        reset_state_ids: Iterable[str] = (),
    ) -> Dict[str, object]:
        request = {
            "op": "temporal_state",
            "clone_from": str(clone_from),
            "clone_to": str(clone_to),
            "reset_state_ids": [str(value) for value in reset_state_ids],
        }
        self._connection.send(self._packer.pack(request))
        response = self._connection.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Policy server error:\n{response}")
        result = msgpack_numpy.unpackb(response)
        if not result.get("ok", False):
            raise RuntimeError(str(result.get("error", "unknown server error")))
        return result

    def __enter__(self) -> "DeterministicPolicyClient":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
