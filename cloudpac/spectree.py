"""Persistent speculative input tree.

Instead of forking depth-1 alternatives after every confirmed frame and throwing
them away, keep a standing tree of future emulator states. On each authoritative
tick:

1. If the real input matches a child of the root, promote that node (already
   stepped/rendered) and prune siblings.
2. Spend spare compute expanding missing children in BFS order so that after a
   promote, the next depth-1 frontier is often already warm.

The server can send patches for multiple levels, with parents before children.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import numpy as np


def edge_key(buttons: Sequence[int] | frozenset[int] | tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(int(b) for b in buttons))


@dataclass
class TreeNode:
    edge: tuple[int, ...]
    snapshot: Any
    rgb: np.ndarray
    tick: int
    depth: int
    children: dict[tuple[int, ...], TreeNode] = field(default_factory=dict)
    # Catalog branch_id (1-based) when this node is a direct child of root and
    # the edge matches an advertised preview_buttons entry.
    branch_id: int | None = None
    preview_sent: bool = False


class PredictionTree:
    """Standing speculative tree rooted at the last confirmed emulator state."""

    def __init__(
        self,
        *,
        branches: Sequence[Sequence[int]],
        stride: int = 1,
        max_depth: int = 2,
        max_nodes: int = 32,
    ) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        if max_nodes < 1:
            raise ValueError("max_nodes must be >= 1")
        self.branches = [tuple(int(b) for b in edge) for edge in branches]
        self._branch_id = {edge_key(edge): i + 1 for i, edge in enumerate(self.branches)}
        self.stride = stride
        self.root_held = frozenset()
        self.max_depth = int(max_depth)
        self.max_nodes = int(max_nodes)
        self.root: TreeNode | None = None
        self.nodes = 0

    def reset(self, snapshot: Any, rgb: np.ndarray, tick: int) -> TreeNode:
        """Replace the tree with a fresh root at the confirmed state."""
        self.root = TreeNode(
            edge=(),
            snapshot=snapshot,
            rgb=np.ascontiguousarray(rgb).copy(),
            tick=int(tick),
            depth=0,
        )
        self.nodes = 1
        return self.root

    def advance(
        self,
        source,
        buttons: Sequence[int] | frozenset[int],
        *,
        render: bool = True,
        keep_sent: bool = False,
    ) -> tuple[np.ndarray, bool]:
        """Apply authoritative input: promote a warm child or step cold.

        Returns (rgb, hit) where hit means the child was already in the tree.
        Leaves `source` on the new authoritative state and resets the root.
        """
        if self.root is None:
            source.step(buttons)
            rgb = source.render() if render else None
            if rgb is None:
                rgb = source.render()
            self.reset(source.snapshot(), rgb, source.tick)
            return self.root.rgb, False

        key = edge_key(buttons)
        child = self.root.children.get(key)
        if child is not None:
            source.restore(child.snapshot)
            # Promoted node becomes the new root; keep its subtree warm.
            child.edge = ()
            self.root = child
            self._redepth(child, 0, keep_sent)
            self.nodes = self._count(child)
            return child.rgb, True

        # The server already ran the intervening ticks with the previous hold.
        if self.stride == 1:
            source.restore(self.root.snapshot)
        source.step(buttons)
        rgb = source.render()
        self.reset(source.snapshot(), rgb, source.tick)
        return self.root.rgb, False

    def fork(self) -> PredictionTree:
        """Copy the mutable tree structure for expansion on a separate emulator."""
        def copy_node(node: TreeNode) -> TreeNode:
            return replace(node, children={edge: copy_node(child) for edge, child in node.children.items()})

        fork = PredictionTree(branches=self.branches, stride=self.stride,
                              max_depth=self.max_depth, max_nodes=self.max_nodes)
        fork.root = copy_node(self.root) if self.root is not None else None
        fork.root_held = self.root_held
        fork.nodes = self.nodes
        return fork

    def expand(
        self,
        source,
        *,
        order: Sequence[int] | None = None,
        budget_ms: float,
        cutoff: float,
        max_new: int | None = None,
    ) -> dict:
        """BFS-expand missing children until time/node budget is exhausted.

        Sibling edges under one parent are expanded together via
        ``source.expand_edges_parallel`` when available (mGBA worker pool).
        Restores the authoritative root snapshot before returning.
        """
        import time

        started = time.perf_counter()
        result = {
            "work_ms": 0.0,
            "branch_ms": [],
            "attempted": 0,
            "expanded": 0,
            "stop_reason": "all_branches",
            "new_nodes": [],  # TreeNode list expanded this call
        }
        if self.root is None or budget_ms <= 0:
            result["stop_reason"] = "compute_budget_disabled"
            return result

        indices = list(order) if order is not None else list(range(len(self.branches)))
        frontier = deque([self.root])

        def timed_out() -> bool:
            if time.monotonic() >= cutoff:
                return True
            return (time.perf_counter() - started) * 1000.0 >= budget_ms

        def attach(parent: TreeNode, key: tuple[int, ...], snap, rgb, tick, branch_ms: float) -> None:
            try:
                tick_i = int(tick)
            except (TypeError, ValueError):
                tick_i = parent.tick + self.stride
            child = TreeNode(
                edge=key,
                snapshot=snap,
                rgb=np.ascontiguousarray(rgb).copy(),
                tick=tick_i,
                depth=parent.depth + 1,
                branch_id=(self._branch_id.get(key) if parent.depth == 0 else None),
            )
            parent.children[key] = child
            self.nodes += 1
            result["expanded"] += 1
            result["new_nodes"].append(child)
            result["branch_ms"].append(branch_ms)

        try:
            while frontier:
                parent = frontier.popleft()
                if parent.depth >= self.max_depth:
                    continue
                if timed_out():
                    result["stop_reason"] = (
                        "tick_deadline_margin" if time.monotonic() >= cutoff else "compute_budget"
                    )
                    break

                missing: list[tuple[int, ...]] = []
                for index in indices:
                    if self.nodes + len(missing) >= self.max_nodes:
                        break
                    if max_new is not None and result["expanded"] + len(missing) >= max_new:
                        break
                    edge = self.branches[index]
                    key = edge_key(edge)
                    if key not in parent.children:
                        missing.append(edge)
                if not missing:
                    frontier.extend(parent.children.values())
                    continue
                if timed_out():
                    result["stop_reason"] = (
                        "tick_deadline_margin" if time.monotonic() >= cutoff else "compute_budget"
                    )
                    break

                result["attempted"] += len(missing)
                branch_started = time.perf_counter()
                # All siblings share the same k-1 ticks before the input boundary.
                prefix = parent.snapshot
                if self.stride > 1:
                    source.restore(prefix)
                    held = self.root_held if parent is self.root else parent.edge
                    for _ in range(self.stride - 1):
                        if timed_out():
                            result["stop_reason"] = "compute_budget"
                            return result
                        source.step(held)
                    prefix = source.snapshot()
                parallel = source.expand_edges_parallel(prefix, missing)
                if isinstance(parallel, list):
                    wall_ms = (time.perf_counter() - branch_started) * 1000.0
                    per = wall_ms / max(1, len(parallel))
                    for edge, snap, rgb, tick in parallel:
                        key = edge_key(edge)
                        if key in parent.children:
                            continue
                        if self.nodes >= self.max_nodes:
                            result["stop_reason"] = "node_cap"
                            return result
                        if max_new is not None and result["expanded"] >= max_new:
                            result["stop_reason"] = "max_new"
                            return result
                        attach(parent, key, snap, rgb, tick, per)
                else:
                    for edge in missing:
                        if timed_out():
                            result["stop_reason"] = (
                                "tick_deadline_margin" if time.monotonic() >= cutoff else "compute_budget"
                            )
                            return result
                        if self.nodes >= self.max_nodes:
                            result["stop_reason"] = "node_cap"
                            return result
                        if max_new is not None and result["expanded"] >= max_new:
                            result["stop_reason"] = "max_new"
                            return result
                        one_started = time.perf_counter()
                        source.restore(prefix)
                        source.step(edge)
                        rgb = source.render()
                        snap = source.snapshot()
                        attach(
                            parent,
                            edge_key(edge),
                            snap,
                            rgb,
                            source.tick,
                            (time.perf_counter() - one_started) * 1000.0,
                        )
                frontier.extend(parent.children.values())
                if max_new is not None and result["expanded"] >= max_new:
                    result["stop_reason"] = "max_new"
                    break
                if self.nodes >= self.max_nodes:
                    result["stop_reason"] = "node_cap"
                    break
        finally:
            source.restore(self.root.snapshot)
            if result["stop_reason"] == "node_cap" and self._fully_expanded():
                result["stop_reason"] = "all_branches"
            result["work_ms"] = (time.perf_counter() - started) * 1000.0
        return result

    def depth1_children(self) -> list[TreeNode]:
        if self.root is None:
            return []
        # Stable order by advertised branch_id when present.
        kids = list(self.root.children.values())
        kids.sort(key=lambda n: (n.branch_id is None, n.branch_id or 0, n.edge))
        return kids

    def _fully_expanded(self) -> bool:
        if self.root is None:
            return True
        # Every node below max_depth has all branch children.
        stack = [self.root]
        while stack:
            node = stack.pop()
            if node.depth >= self.max_depth:
                continue
            if len(node.children) < len(self.branches):
                return False
            stack.extend(node.children.values())
        return True

    def _redepth(self, node: TreeNode, depth: int, keep_sent: bool) -> None:
        node.depth = depth
        # A client that can rebase its cache already has the sent descendants.
        if not keep_sent or depth == 0:
            node.preview_sent = False
        if depth == 0:
            node.branch_id = None
        for child in node.children.values():
            child.branch_id = self._branch_id.get(child.edge) if depth == 0 else None
            self._redepth(child, depth + 1, keep_sent)

    def _count(self, node: TreeNode) -> int:
        return 1 + sum(self._count(c) for c in node.children.values())

    def summary(self) -> dict:
        depths: dict[int, int] = {}
        if self.root is not None:
            stack = [self.root]
            while stack:
                node = stack.pop()
                depths[node.depth] = depths.get(node.depth, 0) + 1
                stack.extend(node.children.values())
        return {
            "nodes": self.nodes,
            "max_depth": self.max_depth,
            "max_nodes": self.max_nodes,
            "depths": depths,
            "depth1": len(self.root.children) if self.root else 0,
        }
