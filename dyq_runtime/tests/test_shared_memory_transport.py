from __future__ import annotations

import socket
import struct
import threading

import numpy as np
import pytest
import torch

from analysis1.protocol import _FramedUnixConnection
from analysis1.shared_memory_transport import (
    LIBERO_SHM_BYTES,
    LIBERO_SHM_SCHEMA,
    LiberoRawRequestSharedMemory,
    LiberoRequestSharedMemory,
)


def test_framed_unix_connection_handles_partial_frames(tmp_path) -> None:
    socket_path = tmp_path / "policy.sock"
    ready = threading.Event()
    errors: list[BaseException] = []

    def serve_one() -> None:
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            server.bind(str(socket_path))
            server.listen(1)
            ready.set()
            connection, _ = server.accept()
            with connection:
                size = struct.unpack("!I", connection.recv(4))[0]
                request = bytearray()
                while len(request) < size:
                    request.extend(connection.recv(size - len(request)))
                assert bytes(request) == b"request-payload"
                response = b"response-payload"
                frame = struct.pack("!I", len(response)) + response
                for byte in frame:
                    connection.sendall(bytes((byte,)))
        except BaseException as error:
            errors.append(error)
        finally:
            server.close()

    thread = threading.Thread(target=serve_one)
    thread.start()
    assert ready.wait(timeout=2.0)
    connection = _FramedUnixConnection(str(socket_path), timeout_s=2.0)
    try:
        connection.send(b"request-payload")
        assert connection.recv() == b"response-payload"
    finally:
        connection.close()
        thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert not errors


def _request(seed: int = 0) -> tuple[dict[str, object], np.ndarray]:
    rng = np.random.default_rng(seed)
    observation = {
        "observation/image": rng.integers(
            0, 256, (224, 224, 3), dtype=np.uint8
        ),
        "observation/wrist_image": rng.integers(
            0, 256, (224, 224, 3), dtype=np.uint8
        ),
        "observation/state": rng.standard_normal(8).astype(np.float32),
        "prompt": "test",
    }
    noise = rng.standard_normal((10, 32)).astype(np.float32)
    return observation, noise


def test_libero_shared_memory_round_trip_is_elementwise_exact() -> None:
    source = LiberoRequestSharedMemory.create()
    attached = LiberoRequestSharedMemory.attach(
        str(source.descriptor["name"]),
        LIBERO_SHM_BYTES,
        LIBERO_SHM_SCHEMA,
    )
    try:
        observation, noise = _request(7)
        generation = source.write(observation, noise)
        actual_observation, actual_noise = attached.read(generation)
        for key in (
            "observation/image",
            "observation/wrist_image",
            "observation/state",
        ):
            assert np.array_equal(actual_observation[key], observation[key])
        assert np.array_equal(actual_noise, noise)
    finally:
        attached.close()
        source.close()


def test_libero_shared_memory_rejects_stale_generation() -> None:
    source = LiberoRequestSharedMemory.create()
    attached = LiberoRequestSharedMemory.attach(
        str(source.descriptor["name"]),
        LIBERO_SHM_BYTES,
        LIBERO_SHM_SCHEMA,
    )
    try:
        observation, noise = _request(11)
        generation = source.write(observation, noise)
        with pytest.raises(RuntimeError, match="generation mismatch"):
            attached.read(generation + 1)
    finally:
        attached.close()
        source.close()


def test_libero_shared_memory_rejects_shape_or_dtype_change() -> None:
    source = LiberoRequestSharedMemory.create()
    try:
        observation, noise = _request(13)
        observation["observation/state"] = np.zeros(7, dtype=np.float32)
        with pytest.raises(ValueError, match="field observation/state changed"):
            source.write(observation, noise)
    finally:
        source.close()


def test_libero_raw_shared_memory_accepts_only_unresized_cameras() -> None:
    source = LiberoRawRequestSharedMemory.create()
    attached = LiberoRawRequestSharedMemory.attach(
        str(source.descriptor["name"]),
        int(source.descriptor["size"]),
        str(source.descriptor["schema"]),
    )
    try:
        observation, noise = _request(19)
        observation["observation/image"] = np.zeros(
            (256, 256, 3), dtype=np.uint8
        )
        observation["observation/wrist_image"] = np.ones(
            (256, 256, 3), dtype=np.uint8
        )
        generation = source.write(observation, noise)
        actual, actual_noise = attached.read(generation)
        assert attached.camera_pair.shape == (2, 256, 256, 3)
        assert np.array_equal(actual["observation/image"], observation["observation/image"])
        assert np.array_equal(
            actual["observation/wrist_image"],
            observation["observation/wrist_image"],
        )
        assert np.array_equal(actual_noise, noise)
    finally:
        attached.close()
        source.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_libero_shared_memory_cuda_registration_pins_existing_views() -> None:
    source = LiberoRequestSharedMemory.create()
    attached = LiberoRequestSharedMemory.attach(
        str(source.descriptor["name"]),
        LIBERO_SHM_BYTES,
        LIBERO_SHM_SCHEMA,
    )
    try:
        observation, noise = _request(17)
        generation = source.write(observation, noise)
        actual_observation, actual_noise = attached.read(generation)
        assert attached.camera_pair.shape == (2, 224, 224, 3)
        assert attached.camera_pair.flags.c_contiguous
        assert np.shares_memory(
            attached.camera_pair[0], actual_observation["observation/image"]
        )
        assert np.shares_memory(
            attached.camera_pair[1],
            actual_observation["observation/wrist_image"],
        )
        assert np.array_equal(
            attached.camera_pair[0], observation["observation/image"]
        )
        assert np.array_equal(
            attached.camera_pair[1], observation["observation/wrist_image"]
        )
        tensor = torch.from_numpy(actual_observation["observation/image"])
        pair_tensor = torch.from_numpy(attached.camera_pair)
        noise_tensor = torch.from_numpy(actual_noise)
        assert not tensor.is_pinned()
        assert not pair_tensor.is_pinned()
        assert not noise_tensor.is_pinned()
        attached.register_cuda_host()
        assert attached.cuda_registered
        assert tensor.is_pinned()
        assert pair_tensor.is_pinned()
        assert noise_tensor.is_pinned()
        attached.unregister_cuda_host()
        assert not attached.cuda_registered
        assert not tensor.is_pinned()
    finally:
        attached.close()
        source.close()
