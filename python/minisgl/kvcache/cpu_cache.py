"""
KVFlow CPU KV Cache Store.

Provides CPU-side pin_memory KV storage for evicted but workflow-valuable cache entries.
Supports async GPU→CPU backup and CPU→GPU restore operations.
"""

from __future__ import annotations

from typing import List, Tuple

import torch


class CPUKVStore:
    """CPU-side pinned-memory KV storage for evicted cache entries."""

    def __init__(
        self,
        max_tokens: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
    ):
        self.max_tokens = max_tokens
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype

        # Allocate CPU pinned-memory buffers
        # Shape: (num_layers, max_tokens, num_kv_heads, head_dim)
        self._k_buffer = torch.empty(
            (num_layers, max_tokens, num_kv_heads, head_dim),
            device="cpu",
            dtype=dtype,
            pin_memory=True,
        )
        self._v_buffer = torch.empty(
            (num_layers, max_tokens, num_kv_heads, head_dim),
            device="cpu",
            dtype=dtype,
            pin_memory=True,
        )

        # Free slot management
        self._free_slots = list(range(max_tokens))
        self._used_slots: set[int] = set()

    @property
    def available_slots(self) -> int:
        return len(self._free_slots)

    def _allocate_slots(self, n: int) -> List[int]:
        """Allocate n CPU slots. Returns list of slot indices."""
        if n > len(self._free_slots):
            raise RuntimeError(
                f"CPUKVStore: cannot allocate {n} slots, only {len(self._free_slots)} available"
            )
        slots = self._free_slots[:n]
        self._free_slots = self._free_slots[n:]
        self._used_slots.update(slots)
        return slots

    def store(
        self,
        gpu_kv_indices: torch.Tensor,
        kv_cache_pool: object,
        page_size: int,
    ) -> torch.Tensor:
        """
        Copy KV data from GPU to CPU (synchronous).

        Args:
            gpu_kv_indices: GPU-side token indices (flattened page indices).
            kv_cache_pool: The GPU KV cache pool (BaseKVCachePool).
            page_size: Page size for reshaping.

        Returns:
            cpu_indices: CPU slot indices where data was stored (as int32 tensor).
        """
        from .base import BaseKVCachePool

        assert isinstance(kv_cache_pool, BaseKVCachePool)

        n_tokens = len(gpu_kv_indices)
        if n_tokens == 0:
            return torch.empty(0, dtype=torch.int32)

        cpu_slots = self._allocate_slots(n_tokens)
        cpu_indices = torch.tensor(cpu_slots, dtype=torch.int32)

        # Copy layer by layer (synchronous)
        for layer_id in range(self.num_layers):
            k_cache = kv_cache_pool.k_cache(layer_id)
            v_cache = kv_cache_pool.v_cache(layer_id)

            # k_cache shape: (num_pages, page_size, num_kv_heads, head_dim)
            # Flatten to (num_pages * page_size, num_kv_heads, head_dim)
            storage_shape = (-1, self.num_kv_heads, self.head_dim)
            k_flat = k_cache.view(storage_shape)
            v_flat = v_cache.view(storage_shape)

            # Copy from GPU to CPU
            gpu_idx = gpu_kv_indices.long()
            self._k_buffer[layer_id, cpu_indices.long()] = k_flat[gpu_idx].cpu()
            self._v_buffer[layer_id, cpu_indices.long()] = v_flat[gpu_idx].cpu()

        return cpu_indices

    def load(
        self,
        cpu_indices: torch.Tensor,
        gpu_indices: torch.Tensor,
        kv_cache_pool: object,
        stream: torch.cuda.Stream | None = None,
    ) -> torch.cuda.Event | None:
        """
        Copy KV data from CPU to GPU (optionally async on a given stream).

        Args:
            cpu_indices: CPU slot indices to load from.
            gpu_indices: GPU slot indices to write to.
            kv_cache_pool: The GPU KV cache pool (BaseKVCachePool).
            stream: Optional CUDA stream for async transfer.

        Returns:
            event: CUDA event marking completion (None if sync).
        """
        from .base import BaseKVCachePool

        assert isinstance(kv_cache_pool, BaseKVCachePool)

        n_tokens = len(cpu_indices)
        if n_tokens == 0:
            return None

        device = kv_cache_pool.device
        ctx = torch.cuda.stream(stream) if stream else _nullcontext()

        with ctx:
            for layer_id in range(self.num_layers):
                k_cache = kv_cache_pool.k_cache(layer_id)
                v_cache = kv_cache_pool.v_cache(layer_id)
                storage_shape = (-1, self.num_kv_heads, self.head_dim)
                k_flat = k_cache.view(storage_shape)
                v_flat = v_cache.view(storage_shape)

                gpu_idx = gpu_indices.long().to(device)
                cpu_idx = cpu_indices.long()

                # Pin_memory → device with non_blocking
                k_flat[gpu_idx] = self._k_buffer[layer_id, cpu_idx].to(
                    device, non_blocking=True
                )
                v_flat[gpu_idx] = self._v_buffer[layer_id, cpu_idx].to(
                    device, non_blocking=True
                )

            if stream:
                event = torch.cuda.Event()
                event.record(stream)
                return event

        return None

    def free(self, cpu_indices: torch.Tensor) -> None:
        """Release CPU slots back to free list."""
        for idx in cpu_indices.tolist():
            idx = int(idx)
            if idx in self._used_slots:
                self._used_slots.discard(idx)
                self._free_slots.append(idx)


class _nullcontext:
    """Simple no-op context manager for when no stream is provided."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass
