"""
KVFlow Async Prefetch Manager.

Manages asynchronous CPU→GPU KV cache transfers on a dedicated CUDA stream.
When an agent finishes, the prefetch manager can trigger early loading of
the next agent's KV data from CPU to GPU, hiding transfer latency behind
computation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, Optional

import torch

if TYPE_CHECKING:
    from minisgl.kvcache.cpu_cache import CPUKVStore


class PrefetchManager:
    """Manages async CPU→GPU KV prefetch on a dedicated CUDA stream."""

    def __init__(
        self,
        cpu_store: CPUKVStore,
        device: torch.device,
        free_gpu_pages_fn: Callable[[torch.Tensor], None] | None = None,
    ):
        self.cpu_store = cpu_store
        self.device = device
        self.prefetch_stream = torch.cuda.Stream(device=device)
        # agent_key → (event, gpu_indices) for pending prefetches
        self.pending: Dict[str, PrefetchEntry] = {}
        # Callback to return GPU pages to CacheManager when prefetch is cancelled
        self._free_gpu_pages_fn = free_gpu_pages_fn

    def trigger(
        self,
        agent_key: str,
        cpu_indices: torch.Tensor,
        gpu_indices: torch.Tensor,
        kv_cache_pool: object,
        node: object | None = None,
        restore_fn: Callable | None = None,
    ) -> None:
        """
        Start async CPU→GPU transfer for the given agent's KV data.

        Args:
            agent_key: Unique key for the agent (e.g. "client_id:agent_id").
            cpu_indices: CPU slot indices to load from.
            gpu_indices: GPU slot indices to write to.
            kv_cache_pool: The GPU KV cache pool.
            node: The RadixTreeNode being prefetched (for status update on completion).
            restore_fn: Callback(node, gpu_indices) to call when transfer completes.
        """
        if len(cpu_indices) == 0:
            return

        event = self.cpu_store.load(
            cpu_indices=cpu_indices,
            gpu_indices=gpu_indices,
            kv_cache_pool=kv_cache_pool,
            stream=self.prefetch_stream,
        )

        self.pending[agent_key] = PrefetchEntry(
            event=event,
            gpu_indices=gpu_indices,
            cpu_indices=cpu_indices,
            node=node,
            restore_fn=restore_fn,
        )

    def is_ready(self, agent_key: str) -> bool:
        """Check if prefetch for the given agent has completed."""
        entry = self.pending.get(agent_key)
        if entry is None:
            return False
        if entry.event is None:
            return True
        return entry.event.query()

    def wait(self, agent_key: str) -> Optional[PrefetchEntry]:
        """Block until prefetch for the given agent completes. Returns the entry."""
        entry = self.pending.get(agent_key)
        if entry is None:
            return None
        if entry.event is not None:
            entry.event.synchronize()
        entry = self.pending.pop(agent_key)
        # Reintegrate into radix tree after transfer completes
        if entry.restore_fn is not None and entry.node is not None:
            entry.restore_fn(entry.node, entry.gpu_indices)
            # Free CPU slots after successful restore
            if entry.cpu_indices is not None:
                self.cpu_store.free(entry.cpu_indices)
        return entry

    def cancel(self, agent_key: str) -> None:
        """Cancel and clean up a pending prefetch, freeing both CPU and GPU resources."""
        entry = self.pending.pop(agent_key, None)
        if entry is not None:
            if entry.cpu_indices is not None:
                self.cpu_store.free(entry.cpu_indices)
            if self._free_gpu_pages_fn is not None and entry.gpu_indices is not None:
                self._free_gpu_pages_fn(entry.gpu_indices)

    def has_pending(self, agent_key: str) -> bool:
        """Check if there's a pending prefetch for the given agent."""
        return agent_key in self.pending


class PrefetchEntry:
    """Tracks a single in-flight prefetch operation."""

    __slots__ = ("event", "gpu_indices", "cpu_indices", "node", "restore_fn")

    def __init__(
        self,
        event: torch.cuda.Event | None,
        gpu_indices: torch.Tensor,
        cpu_indices: torch.Tensor,
        node: object | None = None,
        restore_fn: Callable | None = None,
    ):
        self.event = event
        self.gpu_indices = gpu_indices
        self.cpu_indices = cpu_indices
        self.node = node
        self.restore_fn = restore_fn
