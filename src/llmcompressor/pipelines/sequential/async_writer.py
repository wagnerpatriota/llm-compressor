# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Pipeline-owned asynchronous offloading and checkpoint saving."""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import uuid
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import torch
import torch.distributed as dist
from compressed_tensors.distributed import is_distributed, is_source_process
from compressed_tensors.offload import offload_module
from compressed_tensors.offload.cache import DiskCache
from compressed_tensors.offload.utils import send_tensors, to_tensor
from safetensors.torch import save_file


def _size_in_bytes(size: int | str) -> int:
    if isinstance(size, int):
        return size
    match = re.fullmatch(r"\s*(\d+)\s*(B|KB|MB|GB|TB)?\s*", size, re.IGNORECASE)
    if match is None:
        raise ValueError(f"Invalid max shard size: {size!r}")
    amount, unit = int(match.group(1)), (match.group(2) or "B").upper()
    return amount * 1024 ** ("B", "KB", "MB", "GB", "TB").index(unit)


class AsyncWriter:
    """Own D2H copies and write batches for one sequential pipeline call.

    Offloading installs ordinary CT caches and fills their CPU storage or cache
    files in the worker. Saving accumulates immutable CPU snapshots into checkpoint
    shards. No consumer accesses those caches until this writer has closed.
    """

    INDEX_NAME = "model.safetensors.index.json"
    SHARD_PREFIX = "model-streaming-"
    MODEL_ATTRIBUTE = "_llmcompressor_checkpoint"

    def __init__(
        self,
        max_queued_batches: int = 1,
        *,
        output_dir: str | os.PathLike | None = None,
        stage: str | None = None,
        streaming_save: bool = False,
        max_shard_size: int | str = "20GB",
    ):
        if max_queued_batches < 1:
            raise ValueError("max_queued_batches must be at least 1")
        if streaming_save and output_dir is None:
            raise ValueError("Streaming checkpoint saving requires output_dir")
        self.max_shard_size = _size_in_bytes(max_shard_size)
        if self.max_shard_size <= 0:
            raise ValueError("max shard size must be positive")
        self.streaming_save = streaming_save
        self.output_dir = Path(output_dir or ".")
        if stage is not None:
            self.output_dir /= stage
        self.output_dir = self.output_dir.expanduser().resolve()
        self.is_source = is_source_process()
        self.run_id = uuid.uuid4().hex[:12]
        if streaming_save and self.is_source:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="llmc-writer"
        )
        self._pending: deque[Future] = deque()
        self._max_pending = max_queued_batches + 1
        self._error: Exception | None = None
        self._streams: dict[torch.device, torch.Stream] = {}
        self._files: list[tuple[Path, dict[str, torch.Tensor]]] = []
        self._copies: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._shard: dict[str, torch.Tensor] = {}
        self._shard_size = 0
        self._shard_number = 0
        self._shard_path: Path
        self.weight_map: dict[str, str] = {}
        self._tensor_sizes: dict[str, tuple[int, int]] = {}
        self.closed = False
        self.published = False

    def _wait(self, future: Future) -> None:
        try:
            future.result()
        except Exception as error:
            self._error = self._error or error
        # Other ranks must reach the pipeline's completion collective too.
        if self._error is not None and not is_distributed():
            raise RuntimeError("Asynchronous offload failed") from self._error

    @contextlib.contextmanager
    def batch(self) -> Iterator[None]:
        """Bound pending batches before allocating their CPU snapshots."""
        while len(self._pending) >= self._max_pending:
            self._wait(self._pending.popleft())
        self._files, self._copies = [], []
        try:
            yield
        finally:
            events = [stream.record_event() for stream in self._streams.values()]
            if self._files or self._copies or events:
                self._pending.append(
                    self._executor.submit(
                        self._write_batch, self._files, self._copies, events
                    )
                )
            self._files, self._copies = [], []

    def _snapshot(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.detach()
        if tensor.device.type == "cpu":
            return tensor.to(device="cpu", copy=True).contiguous()
        stream = self._streams.get(tensor.device)
        if stream is None:
            stream = self._streams[tensor.device] = torch.Stream(device=tensor.device)
        stream.wait_stream(torch.accelerator.current_stream(tensor.device))
        snapshot = torch.empty_like(
            tensor, device="cpu", pin_memory=True, memory_format=torch.contiguous_format
        )
        with stream:
            snapshot.copy_(tensor, non_blocking=True)
            # Allow the model to release GPU storage as soon as D2H finishes,
            # without retaining it until an entire checkpoint shard is full.
            tensor.record_stream(stream)
        return snapshot

    @staticmethod
    def _index_tensor(tensor: torch.Tensor, path: Path, key: str) -> torch.Tensor:
        handle = send_tensors(tensor, device="meta")
        DiskCache.index[handle] = {
            "safetensors_file": str(path),
            "weight_name": key,
            "dtype": str(tensor.dtype).removeprefix("torch."),
        }
        return handle

    def offload(self, module: torch.nn.Module, settings: dict) -> None:
        """Populate ordinary CT CPU/disk caches after asynchronous D2H."""
        destination = str(settings["offload_device"])
        if destination not in ("cpu", "disk"):
            offload_module(module, **settings)
            return
        if destination == "disk":
            directory = Path(settings["offload_dir"])
            directory.mkdir(parents=True, exist_ok=True)
        copies = []
        for storage in ("_parameters", "_buffers"):
            mapping = getattr(module, storage)
            for name, tensor in list(mapping.items()):
                if tensor is None:
                    continue
                if not self.is_source:
                    mapping[name] = send_tensors(tensor, device="meta")
                    continue
                snapshot = self._snapshot(tensor)
                if destination == "disk":
                    handle = send_tensors(tensor, device="meta")
                    path = Path(DiskCache._get_ct_file_path(directory, handle))
                    self._files.append((path, {"weight": snapshot}))
                    DiskCache.index[handle] = {
                        "safetensors_file": str(path),
                        "weight_name": "weight",
                        "dtype": str(tensor.dtype).removeprefix("torch."),
                    }
                    mapping[name] = handle
                elif is_distributed():
                    # CT shares CPU storage between ranks during installation.
                    # Publish empty shared storage now and fill it after D2H.
                    mapping[name] = to_tensor(torch.empty_like(snapshot), tensor)
                    copies.append((storage, name, snapshot))
                else:
                    mapping[name] = to_tensor(snapshot, tensor)
        offload_module(module, **settings)
        for storage, name, snapshot in copies:
            cache = getattr(module, storage)
            self._copies.append((cache.offloaded_values[name], snapshot))

    def save(self, module_name: str, module: torch.nn.Module, settings: dict) -> None:
        """Assign final tensors to new shards, retaining CT's ordinary read handles."""
        settings = dict(settings, offload_device="disk")
        directory = Path(
            settings.get("offload_dir")
            or self.output_dir.parent / f".{self.output_dir.name}-offload"
        )
        settings["offload_dir"] = directory
        directory.mkdir(parents=True, exist_ok=True)
        for storage in ("_parameters", "_buffers"):
            mapping = getattr(module, storage)
            for name, tensor in list(mapping.items()):
                if tensor is None:
                    continue
                if not self.is_source:
                    mapping[name] = send_tensors(tensor, device="meta")
                    continue
                snapshot = self._snapshot(tensor)
                if storage == "_buffers" and name in module._non_persistent_buffers_set:
                    handle = send_tensors(tensor, device="meta")
                    path = Path(DiskCache._get_ct_file_path(directory, handle))
                    key = "weight"
                    self._files.append((path, {key: snapshot}))
                else:
                    key = f"{module_name}.{name}".lstrip(".")
                    size = snapshot.numel() * snapshot.element_size()
                    if self._shard and self._shard_size + size > self.max_shard_size:
                        self._finish_shard()
                    if not self._shard:
                        self._shard_number += 1
                        self._shard_path = self.output_dir / (
                            f"{self.SHARD_PREFIX}{self.run_id}-{self._shard_number:05d}.safetensors"
                        )
                    path = self._shard_path
                    self._shard[key] = snapshot
                    self._shard_size += size
                    self.weight_map[key] = path.name
                    self._tensor_sizes[key] = (snapshot.numel(), size)
                    if self._shard_size >= self.max_shard_size:
                        self._finish_shard()
                mapping[name] = self._index_tensor(tensor, path, key)
        offload_module(module, **settings)

    def _finish_shard(self) -> None:
        if self._shard:
            self._files.append((self._shard_path, self._shard))
            self._shard, self._shard_size = {}, 0

    @staticmethod
    @torch.no_grad()
    def _write_batch(files, copies, events) -> None:
        for event in events:
            event.synchronize()
        for destination, snapshot in copies:
            destination.copy_(snapshot)
        for path, tensors in files:
            AsyncWriter._write_atomically(path, tensors)

    @staticmethod
    def _write_atomically(path: Path, tensors: dict[str, torch.Tensor]) -> None:
        fd, temporary = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        os.close(fd)
        try:
            save_file(tensors, temporary, metadata={"format": "pt"})
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

    def close(self) -> None:
        """Finish D2H and file writes before any later pipeline or callback reads."""
        if self.closed:
            return
        try:
            if self._shard:
                with self.batch():
                    self._finish_shard()
            while self._pending:
                self._wait(self._pending.popleft())
        finally:
            self._executor.shutdown(wait=True)
            self._streams.clear()
            self.closed = True
        message = str(self._error) if self._error is not None else None
        if is_distributed():
            errors = [None] * dist.get_world_size()
            dist.all_gather_object(errors, message)
            message = next((error for error in errors if error is not None), None)
        if message is not None:
            raise RuntimeError(
                f"Asynchronous offload failed: {message}"
            ) from self._error

    def validate_coverage(self, names: set[str]) -> None:
        actual = set(self.weight_map)
        if names != actual:
            raise ValueError(
                "Streaming checkpoint tensors do not cover the model state: "
                f"missing={sorted(names - actual)[:5]}, "
                f"unexpected={sorted(actual - names)[:5]}"
            )

    @contextlib.contextmanager
    def saving(self, output_dir: str | os.PathLike):
        if Path(output_dir).expanduser().resolve() != self.output_dir:
            raise ValueError(f"Streaming checkpoint must be saved to {self.output_dir}")
        try:
            yield
        except BaseException:
            self.abort()
            raise

    def publish(self) -> None:
        """Publish the index only after metadata saving succeeds."""
        self.close()
        if not self.is_source:
            return
        index = {
            "metadata": {
                "total_parameters": sum(
                    count for count, _ in self._tensor_sizes.values()
                ),
                "total_size": sum(size for _, size in self._tensor_sizes.values()),
            },
            "weight_map": self.weight_map,
        }
        index_path = self.output_dir / self.INDEX_NAME
        temporary = index_path.with_name(f".{index_path.name}.{self.run_id}.tmp")
        try:
            temporary.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
            os.replace(temporary, index_path)
            self.published = True
        finally:
            temporary.unlink(missing_ok=True)
        keep = set(self.weight_map.values())
        for path in self.output_dir.glob(f"{self.SHARD_PREFIX}*.safetensors"):
            if path.name not in keep:
                path.unlink(missing_ok=True)
        for path in self.output_dir.glob("model-?????-of-?????.safetensors"):
            path.unlink(missing_ok=True)
        for name in (
            "model.safetensors",
            "model_mtp.safetensors",
            "model_backbone.safetensors",
        ):
            (self.output_dir / name).unlink(missing_ok=True)

    def abort(self) -> None:
        try:
            self.close()
        except Exception:
            pass
        if self.streaming_save and self.is_source and not self.published:
            for path in self.output_dir.glob(
                f"{self.SHARD_PREFIX}{self.run_id}-*.safetensors*"
            ):
                path.unlink(missing_ok=True)

    def __enter__(self) -> AsyncWriter:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_value is not None:
            self.abort()
        else:
            try:
                self.close()
            except BaseException:
                self.abort()
                raise
