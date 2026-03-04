from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeAlias

import torch
from minisgl.core import get_global_ctx
from minisgl.utils import align_down

from .base import BaseCacheHandle, BasePrefixCache, InsertResult, MatchResult, SizeInfo

KEY_FN: TypeAlias = Callable[[torch.Tensor], Any]


class RadixTreeNode:
    counter: int = 0

    def __init__(self, key_fn: KEY_FN, tic: int | None = None) -> None:
        self.key_fn = key_fn
        self.children: Dict[Any, RadixTreeNode] = {}
        self._parent: RadixTreeNode | None = None
        self.ref_count: int = 0
        self.uuid = RadixTreeNode.counter
        RadixTreeNode.counter += 1
        self.timestamp = tic or time.monotonic_ns()

        # KVFlow: workflow-aware eviction priority
        self.eviction_priority: float = float("inf")  # inf = no workflow info, fall back to LRU
        self.associated_agents: Dict[str, int] = {}  # agent_key → steps_to_execution

        # KVFlow: CPU backup indices (Phase C)
        self.cpu_indices: torch.Tensor | None = None
        # KVFlow: node residency status (Phase C3)
        self.status: str = "GPU"  # "GPU" | "CPU" | "LOADING"

        # these fields should be updated later
        self._key: torch.Tensor
        self._value: torch.Tensor
        self._length: int

    def set_key_value(self, key: torch.Tensor, value: torch.Tensor) -> None:
        assert len(key) == len(value)
        self._key = key
        self._value = value
        self._length = len(key)

    def set_parent(self, parent: RadixTreeNode) -> None:
        self._parent = parent
        parent.children[self.key_fn(self._key)] = self

    @property
    def length(self) -> int:
        return self._length

    @property
    def parent(self) -> RadixTreeNode:
        assert self._parent is not None
        return self._parent

    @property
    def value(self) -> torch.Tensor:
        return self._value

    def is_root(self) -> bool:
        return self._parent is None

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def get_match_len(self, input_ids: torch.Tensor) -> int:
        from minisgl.kernel import fast_compare_key

        # compare key and input_ids, find the first diff
        return fast_compare_key(self._key, input_ids)

    def update_priority(self) -> None:
        """Update eviction priority from associated_agents.
        Lower steps_to_execution → lower priority value → evicted LAST (more valuable).
        Nodes with no workflow info keep priority=inf (LRU fallback).
        """
        if self.associated_agents:
            self.eviction_priority = float(min(self.associated_agents.values()))
        else:
            self.eviction_priority = float("inf")

    def update_workflow_metadata(self, workflow_metadata: Dict[str, Any] | None) -> None:
        """Update this node's workflow associations based on a request's metadata."""
        if workflow_metadata is None:
            return
        agent_id = workflow_metadata.get("agent_id")
        steps = workflow_metadata.get("steps_to_execution")
        if agent_id is not None and steps is not None:
            client_id = workflow_metadata.get("client_id", "")
            agent_key = f"{client_id}:{agent_id}"
            # Always update to latest value; priority = min() across all agents
            # handles shared prefixes correctly (multiple agents → keep min)
            self.associated_agents[agent_key] = steps
            self.update_priority()

    def split_at(self, pos: int) -> RadixTreeNode:
        assert 0 < pos < self.length
        parent = self.parent

        new_node = RadixTreeNode(self.key_fn, self.timestamp)
        new_node.set_key_value(self._key[:pos], self._value[:pos])
        new_node.set_parent(parent)
        new_node.ref_count = self.ref_count
        # Propagate workflow info to the split parent node
        new_node.associated_agents = dict(self.associated_agents)
        new_node.eviction_priority = self.eviction_priority

        self.set_key_value(self._key[pos:], self._value[pos:])
        self.set_parent(new_node)

        return new_node

    def __lt__(self, other: RadixTreeNode) -> bool:
        # KVFlow: workflow-aware comparison for eviction heap
        # Higher priority value → evicted first (less valuable)
        # When both have workflow info, compare by priority (steps_to_execution)
        # When neither has, fall back to LRU (timestamp)
        # When one has and other doesn't, the one without workflow info
        # (priority=inf) is evicted first
        s_has_wf = self.eviction_priority != float("inf")
        o_has_wf = other.eviction_priority != float("inf")
        if s_has_wf or o_has_wf:
            # Higher priority = evicted first; break ties with MRU
            if self.eviction_priority != other.eviction_priority:
                return self.eviction_priority > other.eviction_priority
            # MRU tiebreaker: most recently used evicted first.
            # For cyclic access patterns (round-robin agents), the oldest
            # cached entry is the one needed soonest (accessed N-1 steps ago,
            # will be needed in 1 step). LRU is worst-case for cycles; MRU
            # correctly keeps the entries closest to re-use.
            return self.timestamp > other.timestamp
        # Both have no workflow info: pure LRU
        return self.timestamp < other.timestamp


@dataclass(frozen=True)
class RadixCacheHandle(BaseCacheHandle):
    node: RadixTreeNode

    def get_matched_indices(self) -> torch.Tensor:
        node = self.node
        value_list: List[torch.Tensor] = []
        while not node.is_root():
            value_list.append(node.value)
            node = node.parent
        value_list.reverse()
        return torch.cat(value_list)


class RadixPrefixCache(BasePrefixCache):
    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device
        self.page_size = get_global_ctx().page_size
        self.key_fn = _get_key_fn(self.page_size)
        self.empty_tensor = torch.empty(0, dtype=torch.int32, device=device)
        self.evictable_size = 0
        self.protected_size = 0
        self.cpu_size = 0  # tokens in CPU-status nodes
        self.root_node = RadixTreeNode(self.key_fn)
        self.root_node.ref_count = 1  # root is always protected
        # KVFlow: CPU backup store (set externally by CacheManager)
        self.cpu_store: Optional[Any] = None
        self.kv_cache_pool: Optional[Any] = None
        # Map from cpu_indices tuple → evicted RadixTreeNode (for CPU match)
        self._cpu_evicted_nodes: Dict[int, RadixTreeNode] = {}  # node.uuid → node

    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:
        assert isinstance(handle, RadixCacheHandle)
        node = handle.node
        if unlock:
            while not node.is_root():
                node.ref_count -= 1
                assert node.ref_count >= 0
                if node.ref_count == 0:
                    self.evictable_size += node.length
                    self.protected_size -= node.length
                node = node.parent
        else:
            while not node.is_root():
                if node.ref_count == 0:
                    self.evictable_size -= node.length
                    self.protected_size += node.length
                node.ref_count += 1
                node = node.parent

    def match_prefix(
        self, input_ids: torch.Tensor, workflow_metadata: Dict[str, Any] | None = None
    ) -> MatchResult:
        gpu_node, gpu_prefix_len, cpu_node, cpu_match_len = self._tree_walk(
            input_ids, workflow_metadata=workflow_metadata
        )
        cuda_handle = RadixCacheHandle(gpu_prefix_len, gpu_node)
        cpu_handle = None
        if cpu_node is not None and cpu_match_len > 0:
            cpu_prefix_len = gpu_prefix_len + cpu_match_len
            cpu_handle = RadixCacheHandle(cpu_prefix_len, cpu_node)
        return MatchResult(cuda_handle, cpu_handle)

    def insert_prefix(
        self,
        input_ids: torch.Tensor,
        indices: torch.Tensor,
        workflow_metadata: Dict[str, Any] | None = None,
    ) -> InsertResult:
        insert_len = align_down(len(input_ids), self.page_size)
        input_ids, indices = input_ids[:insert_len], indices[:insert_len]
        node, prefix_len, _cpu_node, _cpu_match_len = self._tree_walk(
            input_ids, workflow_metadata=workflow_metadata
        )
        if prefix_len != insert_len:  # NOTE: prefix_len < insert_len
            # Clean up any stale CPU node at the insertion key before inserting
            new_key = self.key_fn(input_ids[prefix_len:])
            old_child = node.children.get(new_key)
            if old_child is not None and old_child.status in ("CPU", "LOADING"):
                self._cleanup_cpu_node(old_child)
                del node.children[new_key]

            new_node = RadixTreeNode(self.key_fn)
            new_node.set_key_value(input_ids[prefix_len:], indices[prefix_len:].clone())
            new_node.set_parent(node)
            new_node.update_workflow_metadata(workflow_metadata)
            self.evictable_size += new_node.length
            node = new_node
        return InsertResult(prefix_len, RadixCacheHandle(insert_len, node))

    def evict(self, size: int) -> torch.Tensor:
        if size == 0:
            return self.empty_tensor
        assert (
            size <= self.evictable_size
        ), f"Cannot evict {size}, only {self.evictable_size} is evictable"

        leave_nodes = self._collect_leave_nodes_for_evict()
        heapq.heapify(leave_nodes)
        evicted_indices: List[torch.Tensor] = []
        evicted_size = 0

        while evicted_size < size:
            assert (
                leave_nodes
            ), f"Cannot evict enough cache, need {size}, only {evicted_size} evicted"
            node = heapq.heappop(leave_nodes)

            # Virtual leaf: clean up CPU/LOADING children first
            if not node.is_leaf():
                for child_key in list(node.children.keys()):
                    child = node.children[child_key]
                    if child.status in ("CPU", "LOADING"):
                        self._cleanup_cpu_node(child)
                        del node.children[child_key]

            assert node.ref_count == 0 and node.is_leaf() and not node.is_root()

            # KVFlow/HiCache: backup evicted nodes to CPU if space available
            if (
                self.cpu_store is not None
                and self.kv_cache_pool is not None
                and self.cpu_store.available_slots >= node.length
            ):
                cpu_indices = self.cpu_store.store(
                    node.value, self.kv_cache_pool, self.page_size
                )
                node.cpu_indices = cpu_indices
                self._cpu_evicted_nodes[node.uuid] = node

            evicted_size += node.length
            evicted_indices.append(node.value)
            self.evictable_size -= node.length

            if node.cpu_indices is not None:
                # CPU-backed: keep node in tree with status=CPU (Solution A)
                node.status = "CPU"
                self.cpu_size += node.length
                # Check if parent becomes a virtual leaf (all children now CPU)
                parent = node.parent
                if (
                    not parent.is_root()
                    and parent.ref_count == 0
                    and parent.status == "GPU"
                    and all(
                        c.status in ("CPU", "LOADING")
                        for c in parent.children.values()
                    )
                ):
                    heapq.heappush(leave_nodes, parent)
            else:
                # No CPU backup: delete from tree as before
                parent = node.parent
                del parent.children[self.key_fn(node._key)]
                # NOTE: root is always protected, so won't be evicted
                if parent.is_leaf() and parent.ref_count == 0:
                    heapq.heappush(leave_nodes, parent)

        return torch.cat(evicted_indices)

    def reset(self) -> None:
        raise NotImplementedError("RadixManager.reset is not implemented")

    def _restore_cpu_node(
        self, node: RadixTreeNode, new_gpu_indices: torch.Tensor
    ) -> None:
        """Called after CPU→GPU transfer completes. Updates node status and accounting."""
        assert node.status in ("CPU", "LOADING")
        node._value = new_gpu_indices
        node.status = "GPU"
        node.cpu_indices = None
        self.cpu_size -= node.length
        self.evictable_size += node.length
        self._cpu_evicted_nodes.pop(node.uuid, None)

    def _partial_restore_cpu_node(
        self,
        node: RadixTreeNode,
        gpu_indices: torch.Tensor,
        restore_tokens: int,
        remaining_cpu_indices: torch.Tensor,
    ) -> RadixTreeNode:
        """Partially restore a CPU node: split into GPU prefix + CPU remainder.

        The first `restore_tokens` of the node become a GPU node (parent),
        and the rest stays as a CPU child node.

        Returns the new GPU node (caller should use this for the cache handle).
        """
        assert node.status in ("CPU", "LOADING")
        assert restore_tokens < node.length

        parent = node.parent

        # Create new GPU node for the restored portion
        new_gpu_node = RadixTreeNode(self.key_fn)
        new_gpu_node.set_key_value(node._key[:restore_tokens], gpu_indices)
        new_gpu_node.set_parent(parent)  # replaces node in parent.children
        new_gpu_node.status = "GPU"
        new_gpu_node.associated_agents = dict(node.associated_agents)
        new_gpu_node.eviction_priority = node.eviction_priority
        self.evictable_size += restore_tokens

        # Shrink the original CPU node to the remainder and re-parent under new GPU node
        node.set_key_value(node._key[restore_tokens:], node._value[restore_tokens:])
        node.cpu_indices = remaining_cpu_indices
        node.set_parent(new_gpu_node)

        # Accounting: the restored portion moves from cpu_size to evictable_size
        self.cpu_size -= restore_tokens
        # The remainder stays in cpu_size (already counted)
        return new_gpu_node

    def _cleanup_cpu_node(self, node: RadixTreeNode) -> None:
        """Free CPU resources for a stale CPU node being replaced by a new insert."""
        if node.cpu_indices is not None and self.cpu_store is not None:
            self.cpu_store.free(node.cpu_indices)
        self.cpu_size -= node.length
        self._cpu_evicted_nodes.pop(node.uuid, None)

    @property
    def size_info(self) -> SizeInfo:
        return SizeInfo(
            evictable_size=self.evictable_size,
            protected_size=self.protected_size,
            cpu_size=self.cpu_size,
        )

    def check_integrity(self) -> None:
        pass

    def _collect_leave_nodes_for_evict(self) -> List[RadixTreeNode]:
        nodes: List[RadixTreeNode] = [self.root_node]
        leave_nodes: List[RadixTreeNode] = []

        while len(nodes) > 0:
            node = nodes.pop()
            if node.is_root() or node.ref_count != 0 or node.status != "GPU":
                for child in node.children.values():
                    nodes.append(child)
                continue
            # True leaf (no children) or virtual leaf (all children are CPU/LOADING)
            if node.is_leaf() or all(
                c.status in ("CPU", "LOADING") for c in node.children.values()
            ):
                leave_nodes.append(node)
            else:
                for child in node.children.values():
                    nodes.append(child)

        return leave_nodes

    def _tree_walk(
        self,
        input_ids: torch.Tensor,
        workflow_metadata: Dict[str, Any] | None = None,
    ) -> Tuple[RadixTreeNode, int, Optional[RadixTreeNode], int]:
        """Walk the radix tree matching input_ids.

        Returns:
            (gpu_node, gpu_prefix_len, cpu_node, cpu_match_len):
            - gpu_node: last GPU-resident node matched
            - gpu_prefix_len: total tokens matched through GPU nodes
            - cpu_node: if a CPU-status child was found with a match, that node;
              otherwise None. The caller can trigger CPU→GPU restore.
            - cpu_match_len: how many tokens of cpu_node matched (may be < node.length
              for partial match). 0 if cpu_node is None.
        """
        prefix_len = 0
        indice_len = len(input_ids)
        node = self.root_node
        tic = time.monotonic_ns()

        while prefix_len < indice_len:
            child_node = node.children.get(self.key_fn(input_ids[prefix_len:]))
            if child_node is None:
                return node, prefix_len, None, 0

            # KVFlow Phase C3: handle CPU/LOADING nodes
            if child_node.status in ("CPU", "LOADING"):
                match_len = child_node.get_match_len(input_ids[prefix_len:])
                match_len = align_down(match_len, self.page_size)
                if match_len > 0:
                    # Full or partial match — return for potential restore
                    child_node.update_workflow_metadata(workflow_metadata)
                    return node, prefix_len, child_node, match_len
                else:
                    # No match at all — treat as miss
                    return node, prefix_len, None, 0

            node = child_node  # walk to child node (GPU)

            # NOTE: at least 1 page is matched, so match_len >= page_size
            match_len = node.get_match_len(input_ids[prefix_len:])
            match_len = align_down(match_len, self.page_size)
            prefix_len += match_len

            # need to split the node if not fully matched
            if match_len != node.length:
                node = node.split_at(match_len)
                # Update workflow metadata on the matched (parent) node
                node.update_workflow_metadata(workflow_metadata)
                return node, prefix_len, None, 0

            # update timestamp for accessed node
            node.timestamp = tic
            # KVFlow: update workflow associations on matched nodes
            node.update_workflow_metadata(workflow_metadata)

        return node, prefix_len, None, 0


def _get_key_fn(page_size: int) -> KEY_FN:
    if page_size == 1:
        return lambda x: x[0].item()
    return lambda x: tuple(x[:page_size].tolist())
