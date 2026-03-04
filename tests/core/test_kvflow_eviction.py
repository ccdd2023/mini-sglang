"""
Tests for KVFlow workflow-aware eviction in RadixPrefixCache.

Coverage matrix (4 configurations):
  Config 1 - SGLang baseline (LRU, GPU-only):
    TestLRUFallback, TestWorkflowAwareEviction.test_evict_no_workflow_falls_back_to_lru,
    TestCacheManagerLRUEviction, TestEvictReuseReinsert, TestChainEviction
  Config 2 - HiCache (LRU + CPU reactive):
    TestHiCacheCPUBackup, TestCPUStoreLoadRoundtrip, TestCPURestoreOnMatch,
    TestCPURestoreIntegration, TestLoadingStatus, TestTreeStructureChange
  Config 3 - KVFlow GPU-only (workflow-aware, no CPU):
    TestWorkflowAwareEviction, TestAssociatedAgents, TestSplitInheritance,
    TestNodeComparison, TestCacheManagerMixedWorkflowEviction, TestEvictReuseWithWorkflow
  Config 4 - KVFlow full (workflow-aware + CPU + prefetch):
    TestCPUBackupEvictIntegration, TestCPUStoreLoadGPU, TestPrefetchManager,
    TestSchedulerConfigCombinations, TestCPURestoreOnMatch, TestCPURestoreIntegration,
    TestChainEviction, TestLoadingStatus, TestTreeStructureChange
  Cross-config:
    TestCacheManagerStats, TestPageSizeCompatibility
"""

from __future__ import annotations

import time

import pytest
import torch

import minisgl.core as core
from minisgl.kvcache.base import BaseKVCachePool
from minisgl.kvcache.radix_cache import RadixPrefixCache, RadixTreeNode
from minisgl.scheduler.cache import CacheManager


@pytest.fixture(autouse=True)
def reset_global_ctx():
    """Reset global context before and after each test."""
    old_ctx = core._GLOBAL_CTX
    core._GLOBAL_CTX = None
    yield
    core._GLOBAL_CTX = old_ctx


def _make_cache(page_size: int = 1) -> RadixPrefixCache:
    """Create a RadixPrefixCache with the given page size."""
    ctx = core.Context(page_size=page_size)
    core.set_global_ctx(ctx)
    return RadixPrefixCache(device=torch.device("cpu"))


def _make_cache_manager(num_pages: int, page_size: int = 1) -> CacheManager:
    """Create a CacheManager with radix cache."""
    page_table = torch.zeros((num_pages, num_pages * page_size), dtype=torch.int32)
    ctx = core.Context(page_size=page_size)
    core.set_global_ctx(ctx)
    return CacheManager(num_pages, page_size, page_table, type="radix")


def _insert(cache: RadixPrefixCache, ids: list[int], workflow_metadata=None, base_idx=0):
    """Insert a prefix into the cache with optional workflow metadata."""
    input_ids = torch.tensor(ids, dtype=torch.int32)
    indices = torch.arange(base_idx, base_idx + len(ids), dtype=torch.int32)
    return cache.insert_prefix(input_ids, indices, workflow_metadata=workflow_metadata)


def _match(cache: RadixPrefixCache, ids: list[int], workflow_metadata=None):
    """Match a prefix in the cache with optional workflow metadata."""
    input_ids = torch.tensor(ids, dtype=torch.int32)
    return cache.match_prefix(input_ids, workflow_metadata=workflow_metadata)


class TestWorkflowAwareEviction:
    """Test that workflow-aware eviction preserves high-priority nodes."""

    def test_evict_preserves_low_steps_nodes(self):
        """Nodes with lower steps_to_execution should be evicted LAST."""
        cache = _make_cache(page_size=1)

        # Insert two prefixes with different workflow priorities
        _insert(
            cache,
            [1, 2, 3],
            workflow_metadata={"client_id": "c1", "agent_id": "a1", "steps_to_execution": 1},
        )
        _insert(
            cache,
            [4, 5, 6],
            base_idx=3,
            workflow_metadata={"client_id": "c1", "agent_id": "a2", "steps_to_execution": 10},
        )

        assert cache.evictable_size == 6

        # Evict 3 tokens - should evict the higher steps_to_execution node first
        evicted = cache.evict(3)
        assert len(evicted) == 3

        # The node with steps=10 (tokens 4,5,6 → indices 3,4,5) should be evicted first
        evicted_set = set(evicted.tolist())
        assert evicted_set == {3, 4, 5}
        # After eviction, the remaining should be the valuable node
        assert cache.evictable_size == 3

    def test_evict_no_workflow_falls_back_to_lru(self):
        """Without workflow metadata, eviction should use LRU (timestamp)."""
        cache = _make_cache(page_size=1)

        # Insert two prefixes without workflow metadata
        # First one is older (LRU - should be evicted first)
        _insert(cache, [1, 2, 3])
        time.sleep(0.001)  # ensure different timestamps
        _insert(cache, [4, 5, 6], base_idx=3)

        assert cache.evictable_size == 6

        # Evict 3 tokens - should evict the oldest (first inserted)
        evicted = cache.evict(3)
        assert len(evicted) == 3
        evicted_values = set(evicted.tolist())
        # First inserted tokens should be evicted
        assert evicted_values == {0, 1, 2}

    def test_mixed_workflow_and_no_workflow(self):
        """Nodes without workflow info (priority=inf) should be evicted before those with."""
        cache = _make_cache(page_size=1)

        # Node with workflow info
        _insert(
            cache,
            [1, 2, 3],
            workflow_metadata={"client_id": "c1", "agent_id": "a1", "steps_to_execution": 5},
        )
        # Node without workflow info (should be evicted first)
        _insert(cache, [4, 5, 6], base_idx=3)

        assert cache.evictable_size == 6

        evicted = cache.evict(3)
        evicted_values = set(evicted.tolist())
        # Node without workflow info (4,5,6 → indices 3,4,5) should be evicted first
        assert evicted_values == {3, 4, 5}


class TestAssociatedAgents:
    """Test associated_agents tracking and min logic."""

    def test_update_workflow_metadata(self):
        """Workflow metadata updates associated_agents correctly."""
        cache = _make_cache(page_size=1)
        _insert(
            cache,
            [1, 2, 3],
            workflow_metadata={"client_id": "c1", "agent_id": "a1", "steps_to_execution": 5},
        )

        # Walk to the node and check its metadata
        node, _, _, _ = cache._tree_walk(torch.tensor([1, 2, 3], dtype=torch.int32))
        assert "c1:a1" in node.associated_agents
        assert node.associated_agents["c1:a1"] == 5
        assert node.eviction_priority == 5.0

    def test_min_steps_on_shared_prefix(self):
        """Shared prefix nodes should take min of steps_to_execution."""
        cache = _make_cache(page_size=1)

        # First insert with steps=10
        _insert(
            cache,
            [1, 2, 3],
            workflow_metadata={"client_id": "c1", "agent_id": "a1", "steps_to_execution": 10},
        )
        # Match the same prefix with steps=3 (lower)
        _match(
            cache,
            [1, 2, 3],
            workflow_metadata={"client_id": "c1", "agent_id": "a1", "steps_to_execution": 3},
        )

        node, _, _, _ = cache._tree_walk(torch.tensor([1, 2, 3], dtype=torch.int32))
        # Should keep the minimum
        assert node.associated_agents["c1:a1"] == 3
        assert node.eviction_priority == 3.0

    def test_multiple_agents_on_same_node(self):
        """A node can be associated with multiple agents."""
        cache = _make_cache(page_size=1)

        _insert(
            cache,
            [1, 2, 3],
            workflow_metadata={"client_id": "c1", "agent_id": "a1", "steps_to_execution": 5},
        )
        # Different agent matches the same prefix
        _match(
            cache,
            [1, 2, 3],
            workflow_metadata={"client_id": "c1", "agent_id": "a2", "steps_to_execution": 2},
        )

        node, _, _, _ = cache._tree_walk(torch.tensor([1, 2, 3], dtype=torch.int32))
        assert "c1:a1" in node.associated_agents
        assert "c1:a2" in node.associated_agents
        # Priority should be min of all agents
        assert node.eviction_priority == 2.0


class TestSplitInheritance:
    """Test that split nodes inherit workflow metadata."""

    def test_split_inherits_workflow_info(self):
        """When a node is split, the new parent inherits workflow metadata."""
        cache = _make_cache(page_size=1)

        # Insert [1,2,3,4] with workflow info
        _insert(
            cache,
            [1, 2, 3, 4],
            workflow_metadata={"client_id": "c1", "agent_id": "a1", "steps_to_execution": 3},
        )

        # Now insert [1,2,5,6] which will cause a split at position 2
        _insert(
            cache,
            [1, 2, 5, 6],
            workflow_metadata={"client_id": "c1", "agent_id": "a2", "steps_to_execution": 7},
        )

        # Walk to [1,2] - this is the split point node
        node_12, prefix_len, _, _ = cache._tree_walk(torch.tensor([1, 2], dtype=torch.int32))
        assert prefix_len == 2
        # The split parent should have inherited the original workflow info
        assert "c1:a1" in node_12.associated_agents


class TestLRUFallback:
    """Test LRU fallback when no workflow metadata is provided."""

    def test_pure_lru_ordering(self):
        """Without any workflow metadata, eviction should be pure LRU."""
        cache = _make_cache(page_size=1)

        # Insert three prefixes with time delays
        _insert(cache, [1, 2])  # oldest, indices 0,1
        time.sleep(0.001)
        _insert(cache, [3, 4], base_idx=2)  # middle, indices 2,3
        time.sleep(0.001)
        _insert(cache, [5, 6], base_idx=4)  # newest, indices 4,5

        assert cache.evictable_size == 6

        # Evict 2 - should evict oldest first
        evicted = cache.evict(2)
        assert set(evicted.tolist()) == {0, 1}  # first inserted

        # Evict 2 more - should evict next oldest
        evicted = cache.evict(2)
        assert set(evicted.tolist()) == {2, 3}

    def test_access_updates_lru(self):
        """Accessing a node should update its timestamp (making it less likely to be evicted)."""
        cache = _make_cache(page_size=1)

        _insert(cache, [1, 2])  # initially oldest, indices 0,1
        time.sleep(0.001)
        _insert(cache, [3, 4], base_idx=2)  # indices 2,3

        # Access [1,2] to refresh its timestamp
        time.sleep(0.001)
        _match(cache, [1, 2])

        # Now [3,4] should be the oldest (evicted first)
        evicted = cache.evict(2)
        assert set(evicted.tolist()) == {2, 3}


class TestNodeComparison:
    """Test the __lt__ method on RadixTreeNode."""

    def test_both_no_workflow_uses_timestamp(self):
        """Two nodes without workflow info compare by timestamp."""
        key_fn = lambda x: x[0].item()
        n1 = RadixTreeNode(key_fn, tic=100)
        n2 = RadixTreeNode(key_fn, tic=200)
        # n1 has older timestamp, should come first in min-heap (evicted first in LRU)
        assert n1 < n2
        assert not (n2 < n1)

    def test_workflow_vs_no_workflow(self):
        """Node without workflow (inf priority) is evicted before node with workflow."""
        key_fn = lambda x: x[0].item()
        n_wf = RadixTreeNode(key_fn)
        n_wf.associated_agents = {"c:a": 5}
        n_wf.update_priority()

        n_no_wf = RadixTreeNode(key_fn)
        # n_no_wf has priority=inf, so it's "less than" n_wf in eviction order
        # (evicted first = comes first in min-heap)
        assert n_no_wf < n_wf

    def test_both_workflow_compares_by_priority(self):
        """Two nodes with workflow info compare by priority (higher priority evicted first)."""
        key_fn = lambda x: x[0].item()
        n_far = RadixTreeNode(key_fn)
        n_far.associated_agents = {"c:a": 10}  # far away
        n_far.update_priority()

        n_near = RadixTreeNode(key_fn)
        n_near.associated_agents = {"c:b": 2}  # near
        n_near.update_priority()

        # n_far has higher priority value (10) → evicted first
        assert n_far < n_near


class TestCacheManagerStats:
    """Test cache hit/miss statistics."""

    def test_stats_tracking(self):
        """CacheManager should track hits and misses."""
        cm = _make_cache_manager(num_pages=100, page_size=1)

        assert cm.cache_hits == 0
        assert cm.cache_misses == 0

        stats = cm.get_stats()
        assert stats["cache_hits"] == 0
        assert stats["cache_misses"] == 0
        assert stats["cache_hit_rate"] == 0.0

    def test_stats_after_insert_and_match(self):
        """Stats should update after insert and match operations."""
        cm = _make_cache_manager(num_pages=100, page_size=1)

        # Insert a prefix directly into the cache
        ids = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32)
        indices = torch.arange(5, dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids, indices)

        # Create a mock PendingReq-like object
        from minisgl.scheduler.utils import PendingReq
        from minisgl.core import SamplingParams

        req = PendingReq(
            uid=0,
            input_ids=torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32),
            sampling_params=SamplingParams(max_tokens=10),
        )

        result = cm.match_req(req)
        assert result.cuda_handle.cached_len == 5
        assert cm.cache_hits == 1
        assert cm.total_matched_tokens == 5


class TestCacheManagerLRUEviction:
    """Test LRU eviction triggered through CacheManager._allocate()."""

    def test_allocate_triggers_lru_eviction(self):
        """When free_slots exhausted, _allocate evicts oldest LRU entry."""
        cm = _make_cache_manager(num_pages=4, page_size=1)

        # Exhaust all free slots
        cm._allocate(4)
        assert len(cm.free_slots) == 0

        # Insert two prefixes into cache with different timestamps
        ids_a = torch.tensor([1, 2], dtype=torch.int32)
        idx_a = torch.tensor([0, 1], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids_a, idx_a)  # older

        time.sleep(0.001)

        ids_b = torch.tensor([3, 4], dtype=torch.int32)
        idx_b = torch.tensor([2, 3], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids_b, idx_b)  # newer

        assert cm.prefix_cache.evictable_size == 4

        # Allocate 2 pages → should evict the older entry [1,2] (indices 0,1)
        allocated = cm._allocate(2)
        assert len(allocated) == 2
        assert set(allocated.tolist()) == {0, 1}

        # Newer entry should still be in cache
        assert cm.prefix_cache.evictable_size == 2

    def test_allocate_evicts_workflow_order_through_cache_manager(self):
        """CacheManager._allocate respects KVFlow priority, not just LRU."""
        cm = _make_cache_manager(num_pages=6, page_size=1)

        # Exhaust all free slots
        cm._allocate(6)
        assert len(cm.free_slots) == 0

        # Insert: valuable node (steps=1) and less valuable node (steps=10)
        ids_val = torch.tensor([1, 2, 3], dtype=torch.int32)
        idx_val = torch.tensor([0, 1, 2], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(
            ids_val, idx_val,
            workflow_metadata={"client_id": "c1", "agent_id": "a1", "steps_to_execution": 1},
        )

        ids_far = torch.tensor([4, 5, 6], dtype=torch.int32)
        idx_far = torch.tensor([3, 4, 5], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(
            ids_far, idx_far,
            workflow_metadata={"client_id": "c1", "agent_id": "a2", "steps_to_execution": 10},
        )

        # Allocate 3 → should evict steps=10 node first (indices 3,4,5)
        allocated = cm._allocate(3)
        assert set(allocated.tolist()) == {3, 4, 5}

        # Valuable node still cached
        assert cm.prefix_cache.evictable_size == 3


class TestEvictReuseReinsert:
    """Test full cycle: insert → evict → reuse slots → reinsert → cache hit."""

    def test_evict_reinsert_match(self):
        """Evicted slots can be reused, and new prefix can be matched."""
        cm = _make_cache_manager(num_pages=4, page_size=1)

        # Use 2 pages for prefix A
        pages_a = cm._allocate(2)
        tokens_a = cm._page_to_token(pages_a)
        ids_a = torch.tensor([10, 20], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids_a, tokens_a)

        # Use remaining 2 pages for prefix B
        pages_b = cm._allocate(2)
        tokens_b = cm._page_to_token(pages_b)
        ids_b = torch.tensor([30, 40], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids_b, tokens_b)

        assert len(cm.free_slots) == 0
        assert cm.prefix_cache.evictable_size == 4
        cm.check_integrity()

        # Allocate 2 more → evicts oldest (prefix A)
        time.sleep(0.001)  # ensure B is newer
        pages_c = cm._allocate(2)
        tokens_c = cm._page_to_token(pages_c)
        assert len(pages_c) == 2

        # Insert prefix C into reused slots
        ids_c = torch.tensor([50, 60], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids_c, tokens_c)
        cm.check_integrity()

        # Match prefix C → should hit
        result = cm.prefix_cache.match_prefix(torch.tensor([50, 60], dtype=torch.int32))
        assert result.cuda_handle.cached_len == 2

        # Match prefix B → should still hit (not evicted)
        result = cm.prefix_cache.match_prefix(torch.tensor([30, 40], dtype=torch.int32))
        assert result.cuda_handle.cached_len == 2

        # Match prefix A → should miss (was evicted)
        result = cm.prefix_cache.match_prefix(torch.tensor([10, 20], dtype=torch.int32))
        assert result.cuda_handle.cached_len == 0

    def test_evict_reinsert_with_pages(self):
        """Full evict-reuse cycle with page_size > 1."""
        page_size = 4
        cm = _make_cache_manager(num_pages=4, page_size=page_size)

        # Allocate all 4 pages
        pages_a = cm._allocate(2)
        tokens_a = cm._page_to_token(pages_a)
        ids_a = torch.arange(page_size * 2, dtype=torch.int32)  # [0..7]
        cm.prefix_cache.insert_prefix(ids_a, tokens_a)

        pages_b = cm._allocate(2)
        tokens_b = cm._page_to_token(pages_b)
        ids_b = torch.arange(100, 100 + page_size * 2, dtype=torch.int32)  # [100..107]
        cm.prefix_cache.insert_prefix(ids_b, tokens_b)

        assert len(cm.free_slots) == 0
        cm.check_integrity()

        # Evict via allocate → reuse for prefix C
        time.sleep(0.001)
        pages_c = cm._allocate(2)
        tokens_c = cm._page_to_token(pages_c)
        ids_c = torch.arange(200, 200 + page_size * 2, dtype=torch.int32)  # [200..207]
        cm.prefix_cache.insert_prefix(ids_c, tokens_c)
        cm.check_integrity()

        # Prefix C should hit
        result = cm.prefix_cache.match_prefix(ids_c)
        assert result.cuda_handle.cached_len == page_size * 2


class TestCacheManagerMixedWorkflowEviction:
    """Test mixed workflow + LRU eviction through CacheManager allocation."""

    def test_no_workflow_evicted_before_workflow(self):
        """Entries without workflow metadata are evicted before those with."""
        cm = _make_cache_manager(num_pages=6, page_size=1)

        # Exhaust free slots
        cm._allocate(6)

        # Insert: no-workflow entry (should be evicted first)
        ids_nw = torch.tensor([1, 2, 3], dtype=torch.int32)
        idx_nw = torch.tensor([0, 1, 2], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids_nw, idx_nw)

        # Insert: workflow entry (should be preserved)
        ids_wf = torch.tensor([4, 5, 6], dtype=torch.int32)
        idx_wf = torch.tensor([3, 4, 5], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(
            ids_wf, idx_wf,
            workflow_metadata={"client_id": "c1", "agent_id": "a1", "steps_to_execution": 2},
        )

        # Allocate 3 → should evict the no-workflow entry
        allocated = cm._allocate(3)
        assert set(allocated.tolist()) == {0, 1, 2}

        # Workflow entry still in cache and matchable
        result = cm.prefix_cache.match_prefix(torch.tensor([4, 5, 6], dtype=torch.int32))
        assert result.cuda_handle.cached_len == 3

    def test_workflow_match_updates_priority_then_evict(self):
        """match_req with workflow metadata updates priority, affecting eviction order."""
        from minisgl.scheduler.utils import PendingReq
        from minisgl.core import SamplingParams

        cm = _make_cache_manager(num_pages=6, page_size=1)
        cm._allocate(6)

        # Insert two workflow entries with same priority
        ids_a = torch.tensor([1, 2, 3], dtype=torch.int32)
        idx_a = torch.tensor([0, 1, 2], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(
            ids_a, idx_a,
            workflow_metadata={"client_id": "c1", "agent_id": "a1", "steps_to_execution": 5},
        )

        ids_b = torch.tensor([4, 5, 6], dtype=torch.int32)
        idx_b = torch.tensor([3, 4, 5], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(
            ids_b, idx_b,
            workflow_metadata={"client_id": "c1", "agent_id": "a2", "steps_to_execution": 5},
        )

        # Now match entry B with lower steps → makes it more valuable
        req = PendingReq(
            uid=0,
            input_ids=torch.tensor([4, 5, 6, 7], dtype=torch.int32),
            sampling_params=SamplingParams(max_tokens=10),
            client_id="c1",
            agent_id="a2",
            steps_to_execution=1,
        )
        cm.match_req(req)

        # Allocate 3 → should evict entry A (steps=5) not B (now steps=1)
        allocated = cm._allocate(3)
        assert set(allocated.tolist()) == {0, 1, 2}

        # Entry B still cached
        result = cm.prefix_cache.match_prefix(torch.tensor([4, 5, 6], dtype=torch.int32))
        assert result.cuda_handle.cached_len == 3


class TestCPUKVStore:
    """Test CPU KV store operations (Phase C)."""

    def test_slot_allocation(self):
        """CPUKVStore should correctly manage free slots."""
        from minisgl.kvcache.cpu_cache import CPUKVStore

        store = CPUKVStore(
            max_tokens=100,
            num_layers=2,
            num_kv_heads=4,
            head_dim=64,
            dtype=torch.float16,
        )
        assert store.available_slots == 100

        # Allocate some slots
        slots = store._allocate_slots(10)
        assert len(slots) == 10
        assert store.available_slots == 90

        # Free them
        store.free(torch.tensor(slots, dtype=torch.int32))
        assert store.available_slots == 100

    def test_slot_allocation_overflow(self):
        """CPUKVStore should raise when allocating too many slots."""
        from minisgl.kvcache.cpu_cache import CPUKVStore

        store = CPUKVStore(
            max_tokens=10,
            num_layers=1,
            num_kv_heads=1,
            head_dim=16,
            dtype=torch.float16,
        )
        with pytest.raises(RuntimeError, match="cannot allocate"):
            store._allocate_slots(20)


class TestPageSizeCompatibility:
    """Test with page_size > 1."""

    def test_workflow_eviction_with_pages(self):
        """Workflow-aware eviction works correctly with page_size > 1."""
        cache = _make_cache(page_size=2)

        # Insert page-aligned prefixes
        _insert(
            cache,
            [1, 2, 3, 4],  # 2 pages
            workflow_metadata={"client_id": "c1", "agent_id": "a1", "steps_to_execution": 1},
        )
        _insert(
            cache,
            [5, 6, 7, 8],  # 2 pages
            base_idx=4,
            workflow_metadata={"client_id": "c1", "agent_id": "a2", "steps_to_execution": 10},
        )

        assert cache.evictable_size == 8

        # Evict 4 tokens (2 pages) - should evict higher steps first
        evicted = cache.evict(4)
        assert len(evicted) == 4
        # Remaining should be the valuable node
        assert cache.evictable_size == 4


# ══════════════════════════════════════════════════════════════════
# Mock KV cache pool for CPU backup tests
# ══════════════════════════════════════════════════════════════════


class _MockKVCachePool(BaseKVCachePool):
    """Minimal KV cache pool for testing CPU store/load operations."""

    def __init__(self, num_tokens, num_layers, num_kv_heads, head_dim, dtype, device="cpu"):
        self._num_layers = num_layers
        self._device = torch.device(device)
        self._dtype = dtype
        # Shape per layer: (num_tokens, 1, num_kv_heads, head_dim) simulates page_size=1
        self._k = [
            torch.randn(num_tokens, 1, num_kv_heads, head_dim, device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self._v = [
            torch.randn(num_tokens, 1, num_kv_heads, head_dim, device=device, dtype=dtype)
            for _ in range(num_layers)
        ]

    def k_cache(self, index):
        return self._k[index]

    def v_cache(self, index):
        return self._v[index]

    def store_kv(self, k, v, out_loc, layer_id):
        pass

    @property
    def device(self):
        return self._device

    @property
    def dtype(self):
        return self._dtype

    @property
    def num_layers(self):
        return self._num_layers


def _attach_cpu_store(cache, num_tokens=20, num_layers=1, num_kv_heads=2, head_dim=8):
    """Attach a CPUKVStore and MockKVCachePool to a RadixPrefixCache."""
    from minisgl.kvcache.cpu_cache import CPUKVStore

    pool = _MockKVCachePool(num_tokens, num_layers, num_kv_heads, head_dim, torch.float16)
    store = CPUKVStore(num_tokens, num_layers, num_kv_heads, head_dim, torch.float16)
    cache.cpu_store = store
    cache.kv_cache_pool = pool
    return store, pool


# ══════════════════════════════════════════════════════════════════
# Config 2: HiCache — CPU backup for nodes WITHOUT workflow metadata
# ══════════════════════════════════════════════════════════════════


class TestHiCacheCPUBackup:
    """Test HiCache mode: CPU backup works for nodes WITHOUT workflow metadata (Config 2)."""

    def test_evict_backs_up_no_workflow_node(self):
        """LRU-evicted node without workflow info should be backed up to CPU."""
        cache = _make_cache(page_size=1)
        store, pool = _attach_cpu_store(cache)

        # Insert node WITHOUT workflow metadata
        _insert(cache, [1, 2, 3])
        assert cache.evictable_size == 3

        evicted = cache.evict(3)
        assert len(evicted) == 3

        # Node should be backed up to CPU (no associated_agents requirement)
        assert len(cache._cpu_evicted_nodes) == 1
        node = list(cache._cpu_evicted_nodes.values())[0]
        assert node.cpu_indices is not None
        assert len(node.cpu_indices) == 3
        assert node.status == "CPU"
        assert store.available_slots == 17  # 20 - 3

    def test_evict_backs_up_both_workflow_and_non_workflow(self):
        """Both workflow and non-workflow nodes are backed up to CPU."""
        cache = _make_cache(page_size=1)
        store, pool = _attach_cpu_store(cache)

        # Workflow node
        _insert(
            cache, [1, 2, 3],
            workflow_metadata={"client_id": "c1", "agent_id": "a1", "steps_to_execution": 5},
        )
        # Non-workflow node (evicted first due to priority=inf)
        _insert(cache, [4, 5, 6], base_idx=3)

        evicted = cache.evict(6)
        assert len(evicted) == 6

        # Both nodes should be backed up
        assert len(cache._cpu_evicted_nodes) == 2
        for node in cache._cpu_evicted_nodes.values():
            assert node.status == "CPU"
        assert store.available_slots == 14  # 20 - 6

    def test_cpu_store_full_skips_backup(self):
        """When CPU store is full, eviction proceeds without backup."""
        cache = _make_cache(page_size=1)
        store, pool = _attach_cpu_store(cache, num_tokens=2)  # only 2 CPU slots

        _insert(cache, [1, 2, 3])  # 3 tokens, but only 2 CPU slots

        evicted = cache.evict(3)
        assert len(evicted) == 3
        # No backup because 3 > 2 available slots
        assert len(cache._cpu_evicted_nodes) == 0


# ══════════════════════════════════════════════════════════════════
# Config 4: CPU backup integration — evict() calls cpu_store.store()
# ══════════════════════════════════════════════════════════════════


class TestCPUBackupEvictIntegration:
    """Test CPU backup integration with RadixPrefixCache.evict()."""

    def test_evict_sets_cpu_indices_on_node(self):
        """Evicted node should have cpu_indices set when cpu_store available."""
        cache = _make_cache(page_size=1)
        store, pool = _attach_cpu_store(cache)

        _insert(
            cache, [1, 2, 3],
            workflow_metadata={"client_id": "c1", "agent_id": "a1", "steps_to_execution": 5},
        )
        evicted = cache.evict(3)
        assert len(evicted) == 3

        assert len(cache._cpu_evicted_nodes) == 1
        node = list(cache._cpu_evicted_nodes.values())[0]
        assert node.cpu_indices is not None
        assert node.status == "CPU"
        assert len(node.cpu_indices) == 3

    def test_evict_without_cpu_store_no_backup(self):
        """Without cpu_store, evicted nodes should not have cpu_indices."""
        cache = _make_cache(page_size=1)
        # No cpu_store attached

        _insert(cache, [1, 2, 3])
        evicted = cache.evict(3)
        assert len(evicted) == 3
        assert len(cache._cpu_evicted_nodes) == 0

    def test_evict_tracks_by_uuid(self):
        """_cpu_evicted_nodes tracks nodes by unique uuid."""
        cache = _make_cache(page_size=1)
        store, pool = _attach_cpu_store(cache)

        _insert(cache, [1, 2, 3])
        _insert(cache, [4, 5, 6], base_idx=3)

        evicted = cache.evict(6)
        assert len(evicted) == 6
        assert len(cache._cpu_evicted_nodes) == 2
        uuids = list(cache._cpu_evicted_nodes.keys())
        assert uuids[0] != uuids[1]


# ══════════════════════════════════════════════════════════════════
# CPU store/load data roundtrip
# ══════════════════════════════════════════════════════════════════


class TestCPUStoreLoadRoundtrip:
    """Test CPU store/load data integrity (CPU-mode)."""

    def test_store_load_data_matches(self):
        """Data stored to CPU and loaded back should match original."""
        from minisgl.kvcache.cpu_cache import CPUKVStore

        num_layers, num_kv_heads, head_dim = 2, 2, 4
        num_tokens = 8

        pool = _MockKVCachePool(num_tokens, num_layers, num_kv_heads, head_dim, torch.float32)
        store = CPUKVStore(num_tokens, num_layers, num_kv_heads, head_dim, torch.float32)

        gpu_indices = torch.tensor([0, 1, 2], dtype=torch.int32)

        # Save original data
        original_k = [
            pool.k_cache(l).view(-1, num_kv_heads, head_dim)[gpu_indices.long()].clone()
            for l in range(num_layers)
        ]
        original_v = [
            pool.v_cache(l).view(-1, num_kv_heads, head_dim)[gpu_indices.long()].clone()
            for l in range(num_layers)
        ]

        # Store GPU→CPU
        cpu_indices = store.store(gpu_indices, pool, page_size=1)
        assert len(cpu_indices) == 3
        assert store.available_slots == num_tokens - 3

        # Zero out pool data
        for l in range(num_layers):
            pool.k_cache(l).view(-1, num_kv_heads, head_dim)[gpu_indices.long()] = 0
            pool.v_cache(l).view(-1, num_kv_heads, head_dim)[gpu_indices.long()] = 0

        # Load CPU→GPU (sync)
        event = store.load(cpu_indices, gpu_indices, pool)
        assert event is None  # no stream = sync

        # Verify data matches
        for l in range(num_layers):
            restored_k = pool.k_cache(l).view(-1, num_kv_heads, head_dim)[gpu_indices.long()]
            restored_v = pool.v_cache(l).view(-1, num_kv_heads, head_dim)[gpu_indices.long()]
            assert torch.allclose(restored_k, original_k[l]), f"K mismatch at layer {l}"
            assert torch.allclose(restored_v, original_v[l]), f"V mismatch at layer {l}"

    def test_free_restores_slots(self):
        """free() should return slots to available pool."""
        from minisgl.kvcache.cpu_cache import CPUKVStore

        store = CPUKVStore(10, 1, 1, 4, torch.float16)
        slots = store._allocate_slots(5)
        assert store.available_slots == 5
        store.free(torch.tensor(slots, dtype=torch.int32))
        assert store.available_slots == 10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestCPUStoreLoadGPU:
    """Test CPU store/load with actual CUDA tensors."""

    def test_gpu_roundtrip_data_integrity(self):
        """GPU→CPU→GPU roundtrip preserves data."""
        from minisgl.kvcache.cpu_cache import CPUKVStore

        device = "cuda:0"
        num_layers, num_kv_heads, head_dim = 2, 2, 4
        num_tokens = 8

        pool = _MockKVCachePool(num_tokens, num_layers, num_kv_heads, head_dim, torch.float16, device=device)
        store = CPUKVStore(num_tokens, num_layers, num_kv_heads, head_dim, torch.float16)

        gpu_indices = torch.tensor([0, 1, 2], dtype=torch.int32)

        # Save original
        original_k = [
            pool.k_cache(l).view(-1, num_kv_heads, head_dim)[gpu_indices.long()].clone()
            for l in range(num_layers)
        ]

        # Store GPU→CPU
        cpu_indices = store.store(gpu_indices, pool, page_size=1)

        # Zero GPU data
        for l in range(num_layers):
            pool.k_cache(l).view(-1, num_kv_heads, head_dim)[gpu_indices.long()] = 0

        # Load CPU→GPU (sync)
        store.load(cpu_indices, gpu_indices, pool)

        # Verify
        for l in range(num_layers):
            restored = pool.k_cache(l).view(-1, num_kv_heads, head_dim)[gpu_indices.long()]
            assert torch.allclose(restored, original_k[l])


# ══════════════════════════════════════════════════════════════════
# PrefetchManager tests (requires CUDA)
# ══════════════════════════════════════════════════════════════════


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestPrefetchManager:
    """Test PrefetchManager operations."""

    def test_trigger_and_wait(self):
        """trigger() + wait() should complete a prefetch operation."""
        from minisgl.kvcache.cpu_cache import CPUKVStore
        from minisgl.scheduler.prefetch import PrefetchManager

        device = "cuda:0"
        num_tokens = 8
        store = CPUKVStore(num_tokens, 1, 2, 4, torch.float16)
        prefetch = PrefetchManager(cpu_store=store, device=torch.device(device))
        pool = _MockKVCachePool(num_tokens, 1, 2, 4, torch.float16, device=device)

        # Store some data to CPU first
        gpu_src = torch.tensor([0, 1], dtype=torch.int32)
        cpu_indices = store.store(gpu_src, pool, page_size=1)

        # Trigger prefetch to different GPU slots
        gpu_dst = torch.tensor([4, 5], dtype=torch.int32)
        prefetch.trigger("c1:a1", cpu_indices, gpu_dst, pool)

        assert prefetch.has_pending("c1:a1")

        # Wait for completion
        entry = prefetch.wait("c1:a1")
        assert entry is not None
        assert not prefetch.has_pending("c1:a1")

    def test_cancel_frees_resources(self):
        """cancel() should free both CPU and GPU resources."""
        from minisgl.kvcache.cpu_cache import CPUKVStore
        from minisgl.scheduler.prefetch import PrefetchManager

        device = "cuda:0"
        num_tokens = 8
        store = CPUKVStore(num_tokens, 1, 2, 4, torch.float16)

        freed_gpu = []

        def mock_free_gpu(indices):
            freed_gpu.append(indices)

        prefetch = PrefetchManager(
            cpu_store=store, device=torch.device(device), free_gpu_pages_fn=mock_free_gpu,
        )
        pool = _MockKVCachePool(num_tokens, 1, 2, 4, torch.float16, device=device)

        # Store and trigger
        gpu_src = torch.tensor([0, 1], dtype=torch.int32)
        cpu_indices = store.store(gpu_src, pool, page_size=1)
        initial_available = store.available_slots

        gpu_dst = torch.tensor([4, 5], dtype=torch.int32)
        prefetch.trigger("c1:a1", cpu_indices, gpu_dst, pool)

        # Cancel
        prefetch.cancel("c1:a1")
        assert not prefetch.has_pending("c1:a1")
        # CPU slots freed
        assert store.available_slots == initial_available + 2
        # GPU pages freed via callback
        assert len(freed_gpu) == 1

    def test_is_ready_after_sync(self):
        """is_ready() should return True after synchronization."""
        from minisgl.kvcache.cpu_cache import CPUKVStore
        from minisgl.scheduler.prefetch import PrefetchManager

        device = "cuda:0"
        num_tokens = 8
        store = CPUKVStore(num_tokens, 1, 2, 4, torch.float16)
        prefetch = PrefetchManager(cpu_store=store, device=torch.device(device))
        pool = _MockKVCachePool(num_tokens, 1, 2, 4, torch.float16, device=device)

        gpu_src = torch.tensor([0], dtype=torch.int32)
        cpu_indices = store.store(gpu_src, pool, page_size=1)
        gpu_dst = torch.tensor([3], dtype=torch.int32)
        prefetch.trigger("c1:a1", cpu_indices, gpu_dst, pool)

        torch.cuda.synchronize()
        assert prefetch.is_ready("c1:a1")


# ══════════════════════════════════════════════════════════════════
# Evict-reuse with workflow metadata
# ══════════════════════════════════════════════════════════════════


class TestEvictReuseWithWorkflow:
    """Test full evict-reuse cycle with workflow metadata (Config 3)."""

    def test_workflow_evict_preserves_valuable_on_reuse(self):
        """Valuable workflow nodes survive when less valuable ones are evicted for reuse."""
        cm = _make_cache_manager(num_pages=6, page_size=1)

        # Allocate all pages
        pages_val = cm._allocate(3)
        tokens_val = cm._page_to_token(pages_val)
        ids_val = torch.tensor([10, 20, 30], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(
            ids_val, tokens_val,
            workflow_metadata={"client_id": "c1", "agent_id": "a1", "steps_to_execution": 1},
        )

        pages_far = cm._allocate(3)
        tokens_far = cm._page_to_token(pages_far)
        ids_far = torch.tensor([40, 50, 60], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(
            ids_far, tokens_far,
            workflow_metadata={"client_id": "c1", "agent_id": "a2", "steps_to_execution": 10},
        )

        assert len(cm.free_slots) == 0
        cm.check_integrity()

        # Allocate 3 more → evicts steps=10 (far agent)
        pages_new = cm._allocate(3)
        tokens_new = cm._page_to_token(pages_new)
        ids_new = torch.tensor([70, 80, 90], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids_new, tokens_new)
        cm.check_integrity()

        # Valuable node (steps=1) should still be matchable
        result = cm.prefix_cache.match_prefix(torch.tensor([10, 20, 30], dtype=torch.int32))
        assert result.cuda_handle.cached_len == 3

        # Far node (steps=10) should be evicted
        result = cm.prefix_cache.match_prefix(torch.tensor([40, 50, 60], dtype=torch.int32))
        assert result.cuda_handle.cached_len == 0

        # New node should be matchable
        result = cm.prefix_cache.match_prefix(torch.tensor([70, 80, 90], dtype=torch.int32))
        assert result.cuda_handle.cached_len == 3


# ══════════════════════════════════════════════════════════════════
# Scheduler config combinations
# ══════════════════════════════════════════════════════════════════


class TestSchedulerConfigCombinations:
    """Test that all 4 config combinations produce correct SchedulerConfig."""

    def test_config_baseline(self):
        """Config 1: baseline — no CPU backup, no prefetch."""
        from minisgl.scheduler.config import SchedulerConfig
        from minisgl.distributed import DistributedInfo

        config = SchedulerConfig(
            model_path="test", tp_info=DistributedInfo(0, 1), dtype=torch.float16,
        )
        assert config.cpu_backup_tokens == 0
        assert config.enable_prefetch is True  # default, irrelevant when cpu_backup=0

    def test_config_hicache(self):
        """Config 2: HiCache — CPU backup enabled, prefetch disabled."""
        from minisgl.scheduler.config import SchedulerConfig
        from minisgl.distributed import DistributedInfo

        config = SchedulerConfig(
            model_path="test", tp_info=DistributedInfo(0, 1), dtype=torch.float16,
            cpu_backup_tokens=8192, enable_prefetch=False,
        )
        assert config.cpu_backup_tokens == 8192
        assert config.enable_prefetch is False

    def test_config_kvflow_gpu(self):
        """Config 3: KVFlow GPU-only — no CPU backup."""
        from minisgl.scheduler.config import SchedulerConfig
        from minisgl.distributed import DistributedInfo

        config = SchedulerConfig(
            model_path="test", tp_info=DistributedInfo(0, 1), dtype=torch.float16,
            cpu_backup_tokens=0,
        )
        assert config.cpu_backup_tokens == 0

    def test_config_kvflow_full(self):
        """Config 4: KVFlow full — CPU backup + prefetch."""
        from minisgl.scheduler.config import SchedulerConfig
        from minisgl.distributed import DistributedInfo

        config = SchedulerConfig(
            model_path="test", tp_info=DistributedInfo(0, 1), dtype=torch.float16,
            cpu_backup_tokens=8192, enable_prefetch=True,
        )
        assert config.cpu_backup_tokens == 8192
        assert config.enable_prefetch is True


# ══════════════════════════════════════════════════════════════════
# Phase C3: CPU Restore — Solution A (status-based) tests
# ══════════════════════════════════════════════════════════════════


class TestCPURestoreOnMatch:
    """Test CPU restore at RadixPrefixCache level (Phase C3 Solution A)."""

    def test_cpu_node_stays_in_tree_after_evict(self):
        """Evicted node with CPU backup stays in tree with status='CPU'."""
        cache = _make_cache(page_size=1)
        _attach_cpu_store(cache)

        _insert(cache, [1, 2, 3])
        assert cache.evictable_size == 3

        evicted = cache.evict(3)
        assert len(evicted) == 3

        # Node stays in tree with CPU status (Solution A)
        node, prefix_len, cpu_node, _cpu_match = cache._tree_walk(
            torch.tensor([1, 2, 3], dtype=torch.int32)
        )
        assert cpu_node is not None
        assert cpu_node.status == "CPU"
        assert cpu_node.cpu_indices is not None
        assert prefix_len == 0  # root is the last GPU node

    def test_match_returns_cpu_handle(self):
        """match_prefix returns cpu_handle when encountering a CPU node."""
        cache = _make_cache(page_size=1)
        _attach_cpu_store(cache)

        _insert(cache, [1, 2, 3])
        cache.evict(3)

        result = cache.match_prefix(torch.tensor([1, 2, 3], dtype=torch.int32))
        # cuda_handle points to root (last GPU node)
        assert result.cuda_handle.cached_len == 0
        # cpu_handle points to the CPU node
        assert result.cpu_handle is not None
        assert result.cpu_handle.cached_len == 3
        assert result.cpu_handle.node.status == "CPU"

    def test_match_partial_cpu_node_returns_partial_handle(self):
        """Partial match of CPU node returns cpu_handle with partial cached_len."""
        cache = _make_cache(page_size=1)
        _attach_cpu_store(cache)

        _insert(cache, [1, 2, 3])
        cache.evict(3)

        # Match with different suffix → partial match (2 out of 3 tokens)
        result = cache.match_prefix(torch.tensor([1, 2, 99], dtype=torch.int32))
        assert result.cuda_handle.cached_len == 0  # GPU stops at root
        assert result.cpu_handle is not None
        assert result.cpu_handle.cached_len == 2  # partial: 2 tokens matched
        assert result.cpu_handle.node.status == "CPU"

    def test_cpu_restore_flips_to_gpu(self):
        """_restore_cpu_node correctly changes node status to GPU."""
        cache = _make_cache(page_size=1)
        _attach_cpu_store(cache)

        _insert(cache, [1, 2, 3])
        cache.evict(3)

        cpu_node = list(cache._cpu_evicted_nodes.values())[0]
        assert cpu_node.status == "CPU"
        assert cache.cpu_size == 3
        assert cache.evictable_size == 0

        # Restore with new GPU indices
        new_gpu_indices = torch.tensor([10, 11, 12], dtype=torch.int32)
        cache._restore_cpu_node(cpu_node, new_gpu_indices)

        assert cpu_node.status == "GPU"
        assert cpu_node.cpu_indices is None
        assert torch.equal(cpu_node._value, new_gpu_indices)
        assert cache.cpu_size == 0
        assert cache.evictable_size == 3
        assert cpu_node.uuid not in cache._cpu_evicted_nodes

    def test_collect_leaves_skips_cpu_nodes(self):
        """CPU-status nodes should not be collected for eviction."""
        cache = _make_cache(page_size=1)
        _attach_cpu_store(cache)

        _insert(cache, [1, 2, 3])
        time.sleep(0.001)
        _insert(cache, [4, 5, 6], base_idx=3)

        # Evict one node (LRU: [1,2,3]) → goes to CPU
        cache.evict(3)

        leaves = cache._collect_leave_nodes_for_evict()
        assert len(leaves) == 1
        assert leaves[0].status == "GPU"

    def test_size_info_includes_cpu_size(self):
        """size_info.cpu_size tracks CPU-resident tokens."""
        cache = _make_cache(page_size=1)
        _attach_cpu_store(cache)

        _insert(cache, [1, 2, 3])
        assert cache.size_info.cpu_size == 0

        cache.evict(3)
        assert cache.size_info.cpu_size == 3
        # total_size is GPU-only (evictable + protected)
        assert cache.size_info.total_size == 0

    def test_insert_cleans_up_stale_cpu_node(self):
        """Inserting at a key occupied by a CPU node should clean it up."""
        cache = _make_cache(page_size=1)
        store, pool = _attach_cpu_store(cache)

        _insert(cache, [1, 2, 3])
        initial_cpu_available = store.available_slots

        cache.evict(3)
        assert store.available_slots == initial_cpu_available - 3
        assert cache.cpu_size == 3

        # Re-insert at the same key → should clean up CPU node
        _insert(cache, [1, 2, 3], base_idx=10)
        assert cache.cpu_size == 0
        assert store.available_slots == initial_cpu_available  # CPU slots freed
        assert len(cache._cpu_evicted_nodes) == 0


class TestCPURestoreIntegration:
    """Test CPU restore through CacheManager (Phase C3 end-to-end)."""

    def _make_cm_with_cpu(self):
        """Create CacheManager with CPU backup enabled."""
        cm = _make_cache_manager(num_pages=10, page_size=1)
        pool = _MockKVCachePool(10, 1, 2, 8, torch.float16)
        cm.enable_cpu_backup(20, pool)
        return cm, pool

    def test_match_req_triggers_cpu_restore(self):
        """match_req restores CPU-backed node and increments cpu_hits."""
        from minisgl.core import SamplingParams
        from minisgl.scheduler.utils import PendingReq

        cm, pool = self._make_cm_with_cpu()

        # Allocate pages and insert two prefixes
        pages_a = cm._allocate(3)
        tokens_a = cm._page_to_token(pages_a)
        ids_a = torch.tensor([10, 20, 30], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids_a, tokens_a)

        time.sleep(0.001)

        pages_b = cm._allocate(3)
        tokens_b = cm._page_to_token(pages_b)
        ids_b = torch.tensor([40, 50, 60], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids_b, tokens_b)

        # Evict prefix A (LRU) to CPU, return GPU slots to free pool
        evicted = cm.prefix_cache.evict(3)
        cm._free(evicted)

        assert cm.prefix_cache.cpu_size == 3
        assert cm.cpu_hits == 0

        # match_req should trigger CPU restore
        req = PendingReq(
            uid=0,
            input_ids=torch.tensor([10, 20, 30, 99], dtype=torch.int32),
            sampling_params=SamplingParams(max_tokens=10),
        )
        result = cm.match_req(req)

        assert result.cuda_handle.cached_len == 3
        assert result.cpu_handle is None  # restored, no longer CPU
        assert cm.cpu_hits == 1
        assert cm.prefix_cache.cpu_size == 0  # restored to GPU

    def test_restore_allocates_gpu_pages(self):
        """CPU restore consumes GPU pages from free pool."""
        from minisgl.core import SamplingParams
        from minisgl.scheduler.utils import PendingReq

        cm, pool = self._make_cm_with_cpu()

        pages = cm._allocate(3)
        tokens = cm._page_to_token(pages)
        ids = torch.tensor([10, 20, 30], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids, tokens)

        evicted = cm.prefix_cache.evict(3)
        cm._free(evicted)

        free_before = len(cm.free_slots)

        req = PendingReq(
            uid=0,
            input_ids=torch.tensor([10, 20, 30, 99], dtype=torch.int32),
            sampling_params=SamplingParams(max_tokens=10),
        )
        cm.match_req(req)

        # GPU pages consumed for restore
        assert len(cm.free_slots) == free_before - 3

    def test_restore_frees_cpu_slots(self):
        """After CPU restore, CPU slots should be freed."""
        from minisgl.core import SamplingParams
        from minisgl.scheduler.utils import PendingReq

        cm, pool = self._make_cm_with_cpu()

        pages = cm._allocate(3)
        tokens = cm._page_to_token(pages)
        ids = torch.tensor([10, 20, 30], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids, tokens)

        evicted = cm.prefix_cache.evict(3)
        cm._free(evicted)

        cpu_before = cm.cpu_store.available_slots

        req = PendingReq(
            uid=0,
            input_ids=torch.tensor([10, 20, 30, 99], dtype=torch.int32),
            sampling_params=SamplingParams(max_tokens=10),
        )
        cm.match_req(req)

        # CPU slots freed after restore
        assert cm.cpu_store.available_slots == cpu_before + 3


# ══════════════════════════════════════════════════════════════════
# LOADING status tests
# ══════════════════════════════════════════════════════════════════


class TestLoadingStatus:
    """Test that LOADING status (async prefetch in-flight) is handled correctly.

    LOADING nodes behave like CPU nodes in tree traversal but represent
    an in-flight CPU→GPU transfer triggered by the PrefetchManager.
    """

    def test_loading_treated_as_cpu_in_tree_walk(self):
        """_tree_walk returns LOADING node as cpu_node, same as CPU status."""
        cache = _make_cache(page_size=1)
        store, pool = _attach_cpu_store(cache)

        _insert(cache, [1, 2, 3])
        evicted = cache.evict(3)
        assert evicted.numel() == 3

        # Simulate PrefetchManager setting status to LOADING
        node, _, _, _ = cache._tree_walk(torch.tensor([1, 2, 3], dtype=torch.int32))
        # After eviction with CPU backup, the node is a child of root
        cpu_node = cache.root_node.children.get(1)
        assert cpu_node is not None
        assert cpu_node.status == "CPU"
        cpu_node.status = "LOADING"

        # _tree_walk should return LOADING node as cpu_node
        result = cache.match_prefix(torch.tensor([1, 2, 3], dtype=torch.int32))
        assert result.cpu_handle is not None
        assert result.cpu_handle.node.status == "LOADING"
        assert result.cpu_handle.cached_len == 3
        assert result.cuda_handle.cached_len == 0  # GPU match stops at root

    def test_loading_skipped_in_collect_leaves(self):
        """LOADING nodes should not appear in eviction candidates."""
        cache = _make_cache(page_size=1)
        store, pool = _attach_cpu_store(cache)

        _insert(cache, [1, 2, 3])
        _insert(cache, [4, 5, 6], base_idx=3)

        # Evict first prefix to CPU, then set LOADING
        evicted = cache.evict(3)
        assert evicted.numel() == 3
        loading_node = cache.root_node.children.get(1)
        assert loading_node is not None
        loading_node.status = "LOADING"

        # Collect leaves: LOADING node should be excluded
        leaves = cache._collect_leave_nodes_for_evict()
        leaf_uuids = {n.uuid for n in leaves}
        assert loading_node.uuid not in leaf_uuids

        # The other prefix (GPU, evictable) should still be a candidate
        gpu_node = cache.root_node.children.get(4)
        assert gpu_node is not None
        assert gpu_node.uuid in leaf_uuids

    def test_restore_from_loading_state(self):
        """_restore_cpu_node should work from LOADING status, flipping to GPU."""
        cache = _make_cache(page_size=1)
        store, pool = _attach_cpu_store(cache)

        _insert(cache, [1, 2, 3])
        evicted = cache.evict(3)

        node = cache.root_node.children.get(1)
        assert node is not None
        assert node.status == "CPU"
        node.status = "LOADING"  # simulate prefetch in-flight

        cpu_size_before = cache.cpu_size
        evictable_before = cache.evictable_size

        # Simulate prefetch completion: restore with new GPU indices
        new_gpu_indices = torch.tensor([10, 11, 12], dtype=torch.int32)
        cache._restore_cpu_node(node, new_gpu_indices)

        assert node.status == "GPU"
        assert node.cpu_indices is None
        assert torch.equal(node.value, new_gpu_indices)
        assert cache.cpu_size == cpu_size_before - 3
        assert cache.evictable_size == evictable_before + 3


# ══════════════════════════════════════════════════════════════════
# Chain eviction tests
# ══════════════════════════════════════════════════════════════════


class TestChainEviction:
    """Test chain eviction cascades in multi-level radix trees.

    When a leaf node is evicted (deleted from tree, no CPU backup),
    its parent may become a new leaf and get evicted in the same pass.
    With CPU backup, evicted children stay in the tree, blocking cascade.
    """

    def test_cascade_eviction_deletes_parent(self):
        """Evicting both leaves of a depth-2 tree cascades to delete the internal node."""
        cache = _make_cache(page_size=1)
        # No CPU store → evicted nodes are deleted from tree → cascade possible

        # Build a depth-2 tree:
        # root → [1,2,3,4,5]
        _insert(cache, [1, 2, 3, 4, 5])
        time.sleep(0.001)
        # Split: root → [1,2,3] → {[4,5], [6,7]}
        _insert(cache, [1, 2, 3, 6, 7], base_idx=5)

        # Verify tree structure: root has 1 child [1,2,3], which has 2 children
        internal = cache.root_node.children.get(1)
        assert internal is not None
        assert internal.length == 3
        assert len(internal.children) == 2

        # Evict all 7 tokens — both leaves (5 tokens) should cascade to internal (2 more)
        # then internal becomes leaf and is also evicted
        evicted = cache.evict(7)
        assert evicted.numel() == 7
        # Tree should be empty (only root remains)
        assert len(cache.root_node.children) == 0
        assert cache.evictable_size == 0

    def test_parent_becomes_leaf_after_partial_evict(self):
        """After evicting one leaf, the internal node is NOT yet a leaf (other child remains)."""
        cache = _make_cache(page_size=1)

        _insert(cache, [1, 2, 3, 4, 5])
        time.sleep(0.001)
        _insert(cache, [1, 2, 3, 6, 7], base_idx=5)

        # Evict just 2 tokens (one leaf)
        evicted = cache.evict(2)
        assert evicted.numel() == 2

        # Internal node [1,2,3] still has 1 child remaining — NOT a leaf
        internal = cache.root_node.children.get(1)
        assert internal is not None
        assert len(internal.children) == 1

        # Evict the remaining leaf (2 tokens) — internal becomes leaf and cascades
        evicted2 = cache.evict(2)
        assert evicted2.numel() == 2

        # Now internal is a leaf with ref_count=0, should be evictable
        leaves = cache._collect_leave_nodes_for_evict()
        assert len(leaves) == 1
        assert leaves[0].uuid == internal.uuid

    def test_cpu_children_make_parent_virtual_leaf(self):
        """With CPU backup, evicted children stay in tree → parent becomes virtual leaf."""
        cache = _make_cache(page_size=1)
        store, pool = _attach_cpu_store(cache)

        _insert(cache, [1, 2, 3, 4, 5])
        time.sleep(0.001)
        _insert(cache, [1, 2, 3, 6, 7], base_idx=5)

        internal = cache.root_node.children.get(1)
        assert internal is not None
        assert len(internal.children) == 2

        # Evict both leaves (4 tokens) — with CPU backup they stay as children
        evicted = cache.evict(4)
        assert evicted.numel() == 4

        # Both children should have status=CPU and remain in tree
        assert len(internal.children) == 2
        for child in internal.children.values():
            assert child.status == "CPU"

        # Internal node still has children → not a real leaf
        assert not internal.is_leaf()

        # But internal IS a virtual leaf (all children are CPU) → collected for eviction
        leaves = cache._collect_leave_nodes_for_evict()
        leaf_uuids = {leaf.uuid for leaf in leaves}
        assert internal.uuid in leaf_uuids

        # Evicting the virtual leaf cleans up CPU children and frees GPU slots
        evicted2 = cache.evict(3)  # internal node has 3 tokens [1,2,3]
        assert evicted2.numel() == 3


# ══════════════════════════════════════════════════════════════════
# Tree structure change tests
# ══════════════════════════════════════════════════════════════════


class TestTreeStructureChange:
    """Test that tree structure changes after eviction are handled correctly.

    When a CPU/LOADING node exists at a key and a new insert arrives at
    the same key, the stale node should be cleaned up and replaced.
    """

    def test_match_after_cpu_cleanup_hits_new_node(self):
        """Insert at same key as CPU node cleans up old, match returns new GPU node."""
        cache = _make_cache(page_size=1)
        store, pool = _attach_cpu_store(cache)

        # Insert and evict to CPU
        _insert(cache, [1, 2, 3])
        evicted = cache.evict(3)

        cpu_node = cache.root_node.children.get(1)
        assert cpu_node is not None
        assert cpu_node.status == "CPU"
        old_uuid = cpu_node.uuid

        cpu_avail_before = store.available_slots

        # Re-insert at same key with new indices
        _insert(cache, [1, 2, 3], base_idx=10)

        # Old CPU node should be cleaned up
        new_node = cache.root_node.children.get(1)
        assert new_node is not None
        assert new_node.uuid != old_uuid  # different node
        assert new_node.status == "GPU"
        assert cache.cpu_size == 0  # CPU accounting cleared

        # CPU slots should be freed
        assert store.available_slots == cpu_avail_before + 3

        # Match should hit the new GPU node
        result = cache.match_prefix(torch.tensor([1, 2, 3], dtype=torch.int32))
        assert result.cuda_handle.cached_len == 3
        assert result.cpu_handle is None

    def test_loading_node_cleaned_on_insert(self):
        """LOADING-status node is cleaned up when new insert arrives at same key."""
        cache = _make_cache(page_size=1)
        store, pool = _attach_cpu_store(cache)

        _insert(cache, [1, 2, 3])
        evicted = cache.evict(3)

        loading_node = cache.root_node.children.get(1)
        assert loading_node is not None
        loading_node.status = "LOADING"  # simulate in-flight prefetch
        old_uuid = loading_node.uuid

        cpu_avail_before = store.available_slots

        # Insert at same key — should clean up LOADING node
        _insert(cache, [1, 2, 3], base_idx=20)

        new_node = cache.root_node.children.get(1)
        assert new_node is not None
        assert new_node.uuid != old_uuid
        assert new_node.status == "GPU"
        assert cache.cpu_size == 0

        # CPU slots freed during cleanup
        assert store.available_slots == cpu_avail_before + 3


# ══════════════════════════════════════════════════════════════════
# Token-level cache hit rate tests
# ══════════════════════════════════════════════════════════════════


class TestTokenLevelHitRate:
    """Test SGLang-style token-level hit rate: matched_tokens / prompt_tokens."""

    def test_hit_rate_calculation(self):
        """cache_hit_rate = total_matched_tokens / total_prompt_tokens."""
        from minisgl.core import SamplingParams
        from minisgl.scheduler.utils import PendingReq

        cm = _make_cache_manager(num_pages=100, page_size=1)

        # Insert 5 tokens
        ids = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32)
        indices = torch.arange(5, dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids, indices)

        # Request with 10 input tokens (matches 5, prompt = 9 since input_len-1)
        req = PendingReq(
            uid=0,
            input_ids=torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.int32),
            sampling_params=SamplingParams(max_tokens=10),
        )
        cm.match_req(req)

        assert cm.total_matched_tokens == 5
        assert cm.total_prompt_tokens == 9  # input_len(10) - 1
        stats = cm.get_stats()
        assert abs(stats["cache_hit_rate"] - 5 / 9) < 1e-6

    def test_hit_rate_accumulates_across_requests(self):
        """Hit rate is global accumulation, not per-request average."""
        from minisgl.core import SamplingParams
        from minisgl.scheduler.utils import PendingReq

        cm = _make_cache_manager(num_pages=100, page_size=1)

        # Insert prefix [1, 2, 3]
        ids = torch.tensor([1, 2, 3], dtype=torch.int32)
        indices = torch.arange(3, dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids, indices)

        # Request 1: matches 3 tokens, prompt = 5
        req1 = PendingReq(
            uid=0,
            input_ids=torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32),
            sampling_params=SamplingParams(max_tokens=10),
        )
        cm.match_req(req1)
        assert cm.total_matched_tokens == 3
        assert cm.total_prompt_tokens == 5

        # Request 2: no match, prompt = 3
        req2 = PendingReq(
            uid=1,
            input_ids=torch.tensor([99, 88, 77, 66], dtype=torch.int32),
            sampling_params=SamplingParams(max_tokens=10),
        )
        cm.match_req(req2)
        assert cm.total_matched_tokens == 3  # no new match
        assert cm.total_prompt_tokens == 8  # 5 + 3

        stats = cm.get_stats()
        assert abs(stats["cache_hit_rate"] - 3 / 8) < 1e-6

    def test_miss_gives_zero_hit_rate(self):
        """No matches → hit rate = 0."""
        from minisgl.core import SamplingParams
        from minisgl.scheduler.utils import PendingReq

        cm = _make_cache_manager(num_pages=100, page_size=1)

        req = PendingReq(
            uid=0,
            input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
            sampling_params=SamplingParams(max_tokens=10),
        )
        cm.match_req(req)

        assert cm.total_matched_tokens == 0
        assert cm.total_prompt_tokens == 3
        assert cm.get_stats()["cache_hit_rate"] == 0.0


# ══════════════════════════════════════════════════════════════════
# Partial CPU restore tests
# ══════════════════════════════════════════════════════════════════


class TestPartialCPURestore:
    """Test partial CPU restore: when only part of a CPU node matches."""

    def _make_cm_with_cpu(self, num_pages=20):
        cm = _make_cache_manager(num_pages=num_pages, page_size=1)
        pool = _MockKVCachePool(num_pages, 1, 2, 8, torch.float16)
        cm.enable_cpu_backup(50, pool)
        return cm, pool

    def test_partial_restore_via_match_req(self):
        """match_req with partial CPU match restores matched portion, increments cpu_hits."""
        from minisgl.core import SamplingParams
        from minisgl.scheduler.utils import PendingReq

        cm, pool = self._make_cm_with_cpu()

        # Insert [10, 20, 30, 40, 50] as one node
        pages = cm._allocate(5)
        tokens = cm._page_to_token(pages)
        ids = torch.tensor([10, 20, 30, 40, 50], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids, tokens)

        time.sleep(0.001)

        # Insert another prefix to keep in cache
        pages_b = cm._allocate(3)
        tokens_b = cm._page_to_token(pages_b)
        cm.prefix_cache.insert_prefix(
            torch.tensor([60, 70, 80], dtype=torch.int32), tokens_b
        )

        # Evict first prefix (LRU) to CPU
        evicted = cm.prefix_cache.evict(5)
        cm._free(evicted)
        assert cm.prefix_cache.cpu_size == 5
        assert cm.cpu_hits == 0

        # Match with partial overlap: [10, 20, 30, 99] → matches 3 of 5 CPU tokens
        req = PendingReq(
            uid=0,
            input_ids=torch.tensor([10, 20, 30, 99, 88], dtype=torch.int32),
            sampling_params=SamplingParams(max_tokens=10),
        )
        result = cm.match_req(req)

        assert result.cuda_handle.cached_len == 3  # restored 3 tokens to GPU
        assert result.cpu_handle is None  # restored successfully
        assert cm.cpu_hits == 1

    def test_partial_restore_tree_structure(self):
        """After partial restore, tree has GPU prefix node + CPU remainder child."""
        cache = _make_cache(page_size=1)
        store, pool = _attach_cpu_store(cache)

        # Insert [1, 2, 3, 4, 5]
        _insert(cache, [1, 2, 3, 4, 5])
        cache.evict(5)

        cpu_node = cache.root_node.children.get(1)
        assert cpu_node is not None
        assert cpu_node.status == "CPU"
        assert cpu_node.length == 5

        # Partial restore: restore first 3 tokens
        new_gpu_indices = torch.tensor([20, 21, 22], dtype=torch.int32)
        remaining_cpu = cpu_node.cpu_indices[3:]
        new_gpu = cache._partial_restore_cpu_node(
            cpu_node, new_gpu_indices, 3, remaining_cpu
        )

        # New GPU node is child of root
        gpu_child = cache.root_node.children.get(1)
        assert gpu_child is new_gpu
        assert gpu_child.status == "GPU"
        assert gpu_child.length == 3
        assert torch.equal(gpu_child._value, new_gpu_indices)

        # Old CPU node is child of new GPU node
        assert cpu_node in gpu_child.children.values()
        assert cpu_node.status == "CPU"
        assert cpu_node.length == 2  # remaining 2 tokens
        assert len(cpu_node.cpu_indices) == 2

        # Accounting
        assert cache.evictable_size == 3  # GPU portion
        assert cache.cpu_size == 2  # remaining CPU

    def test_partial_restore_cpu_slots_accounting(self):
        """Partial restore frees matched CPU slots, keeps remainder."""
        from minisgl.core import SamplingParams
        from minisgl.scheduler.utils import PendingReq

        cm, pool = self._make_cm_with_cpu()

        pages = cm._allocate(5)
        tokens = cm._page_to_token(pages)
        ids = torch.tensor([10, 20, 30, 40, 50], dtype=torch.int32)
        cm.prefix_cache.insert_prefix(ids, tokens)

        evicted = cm.prefix_cache.evict(5)
        cm._free(evicted)

        cpu_avail_before = cm.cpu_store.available_slots

        # Partial match: 3 of 5
        req = PendingReq(
            uid=0,
            input_ids=torch.tensor([10, 20, 30, 99, 88], dtype=torch.int32),
            sampling_params=SamplingParams(max_tokens=10),
        )
        cm.match_req(req)

        # Only 3 CPU slots freed (not all 5)
        assert cm.cpu_store.available_slots == cpu_avail_before + 3

    def test_partial_restore_then_evict_then_full_restore(self):
        """After partial restore splits node, the GPU portion can be evicted
        and later fully restored from CPU."""
        cache = _make_cache(page_size=1)
        store, pool = _attach_cpu_store(cache)

        # Step 1: Insert [10, 20, 30, 40, 50] and evict to CPU
        _insert(cache, [10, 20, 30, 40, 50])
        cache.evict(5)
        assert cache.cpu_size == 5

        # Step 2: Partial restore first 3 tokens (use valid indices within mock pool size=20)
        gpu_indices = torch.tensor([10, 11, 12], dtype=torch.int32)
        cpu_node = cache.root_node.children.get(10)
        remaining = cpu_node.cpu_indices[3:]
        store.free(cpu_node.cpu_indices[:3])
        new_gpu = cache._partial_restore_cpu_node(cpu_node, gpu_indices, 3, remaining)
        assert cache.evictable_size == 3
        assert cache.cpu_size == 2  # [40,50] remainder

        # Step 3: Evict the GPU[10,20,30] back to CPU
        evicted = cache.evict(3)
        assert len(evicted) == 3
        # Virtual leaf cleanup removes CPU[40,50] first, then [10,20,30] backed up
        # cpu_size: was 2, cleanup removes 2, backup adds 3 → 3
        assert cache.cpu_size == 3

        # Step 4: Full restore of the clean 3-token node
        result = cache.match_prefix(torch.tensor([10, 20, 30, 77], dtype=torch.int32))
        assert result.cpu_handle is not None
        assert result.cpu_handle.cached_len == 3  # full match of 3-token node
        assert result.cpu_handle.node.status == "CPU"

        # Simulate the restore (use valid indices within mock pool size=20)
        gpu2 = torch.tensor([15, 16, 17], dtype=torch.int32)
        store.free(result.cpu_handle.node.cpu_indices)
        cache._restore_cpu_node(result.cpu_handle.node, gpu2)
        assert cache.cpu_size == 0
        assert cache.evictable_size == 3
