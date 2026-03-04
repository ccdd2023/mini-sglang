from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, List, Tuple

import torch
from minisgl.core import Req
from minisgl.kvcache import BaseCacheHandle, MatchResult, create_prefix_cache
from minisgl.kvcache.cpu_cache import CPUKVStore
from minisgl.utils import div_ceil

if TYPE_CHECKING:
    from minisgl.kvcache import BaseKVCachePool

    from .utils import PendingReq


class CacheManager:
    def __init__(self, num_pages: int, page_size: int, page_table: torch.Tensor, type: str):
        # The `_free_slots` follows a page-aligned manner. For example, if page_size = 2,
        # the `_free_slots` may look like [0, 2, 4, 6, ...], and each slot represents a page.
        device = page_table.device
        self.free_slots = torch.arange(num_pages, dtype=torch.int32, device=device) * page_size
        self.prefix_cache = create_prefix_cache(device=device, type=type)
        self.device = device
        self.num_pages = num_pages
        self.page_table = page_table
        self.page_size = page_size

        # KVFlow: cache statistics
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.total_matched_tokens: int = 0
        self.total_prompt_tokens: int = 0
        self.cpu_hits: int = 0

        # KVFlow: CPU backup store (initialized via enable_cpu_backup)
        self.cpu_store: CPUKVStore | None = None

    def enable_cpu_backup(
        self,
        max_cpu_tokens: int,
        kv_cache_pool: BaseKVCachePool,
    ) -> None:
        """Enable CPU KV backup for workflow-valuable evicted entries."""
        from minisgl.kvcache.radix_cache import RadixPrefixCache

        pool = kv_cache_pool
        # Infer shape from the kv_cache_pool's buffer
        # MHAKVCache buffer shape: (2, num_layers, num_pages, page_size, num_kv_heads, head_dim)
        k_buf = pool.k_cache(0)  # (num_pages, page_size, num_kv_heads, head_dim)
        num_kv_heads = k_buf.shape[-2]
        head_dim = k_buf.shape[-1]
        self.cpu_store = CPUKVStore(
            max_tokens=max_cpu_tokens,
            num_layers=pool.num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=pool.dtype,
        )
        # Wire up the CPU store to the prefix cache
        if isinstance(self.prefix_cache, RadixPrefixCache):
            self.prefix_cache.cpu_store = self.cpu_store
            self.prefix_cache.kv_cache_pool = kv_cache_pool

    def match_req(self, req: PendingReq) -> MatchResult:
        input_len = req.input_len
        assert input_len > 0, "Input length must be greater than 0."
        workflow_metadata = None
        if req.client_id is not None or req.agent_id is not None:
            workflow_metadata = {
                "client_id": req.client_id,
                "agent_id": req.agent_id,
                "steps_to_execution": req.steps_to_execution,
            }
        result = self.prefix_cache.match_prefix(
            req.input_ids[: input_len - 1], workflow_metadata=workflow_metadata
        )

        # KVFlow Phase C3: CPU hit → synchronous restore to GPU
        if result.cpu_handle is not None:
            restored_handle = self._restore_cpu_match(
                result.cpu_handle, gpu_prefix_len=result.cuda_handle.cached_len
            )
            if restored_handle is not None:
                self.cpu_hits += 1
                result = MatchResult(
                    cuda_handle=restored_handle,
                    cpu_handle=None,
                )

        matched_len = result.cuda_handle.cached_len
        prompt_tokens = input_len - 1  # match_prefix uses input_ids[:input_len-1]
        self.total_prompt_tokens += prompt_tokens
        self.total_matched_tokens += matched_len
        if matched_len > 0:
            self.cache_hits += 1
        else:
            self.cache_misses += 1
        return result

    def _restore_cpu_match(
        self, cpu_handle: BaseCacheHandle, gpu_prefix_len: int
    ) -> BaseCacheHandle | None:
        """Synchronously restore a CPU-backed node (full or partial) to GPU.

        Args:
            cpu_handle: Handle pointing to the CPU node with cached_len = gpu_prefix_len + cpu_match_len.
            gpu_prefix_len: Tokens already matched on GPU (from cuda_handle.cached_len).
        Returns a new GPU handle on success, None on failure.
        """
        from minisgl.kvcache.radix_cache import RadixCacheHandle, RadixPrefixCache

        if not isinstance(cpu_handle, RadixCacheHandle):
            return None
        node = cpu_handle.node
        if node.cpu_indices is None or node.status not in ("CPU", "LOADING"):
            return None

        prefix_cache = self.prefix_cache
        if not isinstance(prefix_cache, RadixPrefixCache):
            return None
        if self.cpu_store is None or prefix_cache.kv_cache_pool is None:
            return None

        # Determine how many tokens to restore (may be partial)
        restore_tokens = cpu_handle.cached_len - gpu_prefix_len
        is_partial = restore_tokens < node.length
        n_pages = div_ceil(restore_tokens, self.page_size)

        # Allocate GPU pages (may trigger further eviction — safe because
        # CPU nodes are excluded from eviction candidates)
        try:
            gpu_pages = self._allocate(n_pages)
        except (RuntimeError, AssertionError):
            return None

        gpu_indices = self._page_to_token(gpu_pages)[:restore_tokens]

        # CPU→GPU transfer (synchronous) — only the matched portion
        restore_cpu_indices = node.cpu_indices[:restore_tokens]
        self.cpu_store.load(
            cpu_indices=restore_cpu_indices,
            gpu_indices=gpu_indices,
            kv_cache_pool=prefix_cache.kv_cache_pool,
        )

        if is_partial:
            # Partial restore: split the CPU node
            self.cpu_store.free(restore_cpu_indices)
            remaining_cpu_indices = node.cpu_indices[restore_tokens:]
            new_gpu_node = prefix_cache._partial_restore_cpu_node(
                node, gpu_indices, restore_tokens, remaining_cpu_indices
            )
            result_handle = RadixCacheHandle(cpu_handle.cached_len, new_gpu_node)
        else:
            # Full restore: free all CPU data
            self.cpu_store.free(node.cpu_indices)
            prefix_cache._restore_cpu_node(node, gpu_indices)
            result_handle = RadixCacheHandle(cpu_handle.cached_len, node)

        return result_handle

    @property
    def available_size(self) -> int:
        return self.prefix_cache.size_info.evictable_size + len(self.free_slots) * self.page_size

    def lock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=False)

    def unlock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=True)

    def allocate_paged(self, reqs: List[Req]) -> None:
        needed_pages = 0
        allocation_info: List[Tuple[int, int, int]] = []
        for req in reqs:
            first_page = div_ceil(req.cached_len, self.page_size)
            last_page = div_ceil(req.device_len, self.page_size)
            if last_page > first_page:
                needed_pages += last_page - first_page
                allocation_info.append((req.table_idx, first_page, last_page))
        if needed_pages > 0:
            allocated = self._page_to_token(self._allocate(needed_pages))
            _write_page_table(self.page_table, allocated, allocation_info, self.page_size)

    def cache_req(self, req: Req, *, finished: bool) -> None:
        # ==================================== valid cache region ====================================
        # [0, req.cached_len)                       This part is valid for attention kernel read/write.
        # [0, old_handle.cached_len)                This part is in the prefix cache before prefill.
        # [old_handle.cached_len, req.cached_len)   This part is allocated by cache manager for this request.
        # ================================== allocated cache region ==================================
        # [old_handle.cached_len, cached_len)       This part was not in the prefix cache when prefill,
        #                                           but later cached by other requests.
        #                                           We must free them to avoid memory leak.
        # [cached_len, new_handle.cached_len)       This part is newly inserted into the prefix cache.
        # [new_handle.cached_len, req.cached_len)   This part is tailing part that can not inserted into the prefix cache.
        #                                           We should free it if the request has finished.
        insert_ids = req.input_ids[: req.cached_len]
        page_indices = self.page_table[req.table_idx, : req.cached_len]
        old_handle = req.cache_handle
        workflow_metadata = None
        if req.client_id is not None or req.agent_id is not None:
            workflow_metadata = {
                "client_id": req.client_id,
                "agent_id": req.agent_id,
                "steps_to_execution": req.steps_to_execution,
            }
        cached_len, new_handle = self.prefix_cache.insert_prefix(
            insert_ids, page_indices, workflow_metadata=workflow_metadata
        )
        # unlock until all operations on handle is done
        self.unlock(old_handle)
        # this part is already in the prefix cache, free it
        self._free(page_indices[old_handle.cached_len : cached_len])
        if finished:  # this tail part should be freed
            self._free(page_indices[new_handle.cached_len :])
        else:  # keep the tail part, update the handle
            req.cache_handle = new_handle
            self.lock(new_handle)

    def get_stats(self) -> dict:
        # Token-level hit rate (SGLang style): matched_tokens / prompt_tokens
        hit_rate = (
            self.total_matched_tokens / self.total_prompt_tokens
            if self.total_prompt_tokens > 0
            else 0.0
        )
        stats = {
            "cache_hit_rate": hit_rate,
            "total_matched_tokens": self.total_matched_tokens,
            "total_prompt_tokens": self.total_prompt_tokens,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cpu_hits": self.cpu_hits,
            "evictable_size": self.prefix_cache.size_info.evictable_size,
            "protected_size": self.prefix_cache.size_info.protected_size,
            "cpu_size": self.prefix_cache.size_info.cpu_size,
            "free_slots": len(self.free_slots),
            "num_pages": self.num_pages,
        }
        if self.cpu_store is not None:
            stats["cpu_available_slots"] = self.cpu_store.available_slots
            stats["cpu_max_tokens"] = self.cpu_store.max_tokens
        return stats

    def check_integrity(self) -> None:
        self.prefix_cache.check_integrity()
        cache_pages = self.prefix_cache.size_info.total_size // self.page_size
        if len(self.free_slots) + cache_pages != self.num_pages:
            raise RuntimeError(
                "CacheManager integrity check failed:"
                f" free_pages({len(self.free_slots)}) +"
                f" cache_pages({cache_pages}) != num_pages({self.num_pages})"
            )
        if self.page_size > 1:
            assert torch.all(self.free_slots % self.page_size == 0)

    @contextmanager
    def lazy_free_region(self):
        def lazy_free(indices: torch.Tensor) -> None:
            lazy_free_list.append(indices[:: self.page_size])

        lazy_free_list: List[torch.Tensor] = []
        try:
            self._free = lazy_free
            yield
        finally:
            del self._free
            self.free_slots = torch.cat([self.free_slots] + lazy_free_list)

    def _allocate(self, needed_pages: int) -> torch.Tensor:
        if needed_pages > (free_pages := len(self.free_slots)):
            evicted = self.prefix_cache.evict((needed_pages - free_pages) * self.page_size)
            self.free_slots = torch.cat([self.free_slots, evicted[:: self.page_size]])
            assert len(self.free_slots) >= needed_pages, "Eviction did not free enough space."
        allocated = self.free_slots[:needed_pages]
        self.free_slots = self.free_slots[needed_pages:]
        return allocated

    def _free(self, indices: torch.Tensor) -> None:
        if len(indices) > 0:
            self.free_slots = torch.cat([self.free_slots, indices[:: self.page_size]])

    def _page_to_token(self, pages: torch.Tensor) -> torch.Tensor:
        if self.page_size == 1:
            return pages
        # [X * page_size] -> [X * page_size, ..., X * page_size + page_size - 1]
        offsets = torch.arange(self.page_size, device=self.device, dtype=torch.int32)
        return (pages.unsqueeze(1) + offsets).flatten()


def _write_page_table(
    page_table: torch.Tensor,
    allocated: torch.Tensor,
    allocation_info: List[Tuple[int, int, int]],
    page_size: int,
) -> None:
    needed_tokens = len(allocated)
    table_idx_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=True)
    positions_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=True)
    offset = 0
    for table_idx, first_page, last_page in allocation_info:
        first_pos, last_pos = first_page * page_size, last_page * page_size
        length = last_pos - first_pos
        table_idx_host[offset : offset + length].fill_(table_idx)
        torch.arange(first_pos, last_pos, out=positions_host[offset : offset + length])
        offset += length
    assert offset == needed_tokens, "Mismatch in allocated tokens and filled tokens."
    table_idxs = table_idx_host.to(page_table.device, non_blocking=True)
    offsets = positions_host.to(page_table.device, non_blocking=True)
    page_table[table_idxs, offsets] = allocated
