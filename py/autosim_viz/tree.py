"""Top-down layout of the version tree.

Each version sits one row below its parent. Every subtree takes a contiguous block of columns, so
branches never cross. A parent is placed above its largest subtree when one subtree is strictly
the largest (the main line of descent stays straight), otherwise centered over its children. A
parent with more than ``wrap`` childless children places them in rows of ``wrap``. The layout is
for display only and never changes lineage facts: a parent that is not among the versions makes
its child a root.
"""

from __future__ import annotations


def tree_positions(order: list[str], parent_of: dict[str, str | None], wrap: int = 10) -> dict[str, tuple[float, int]]:
    """Return ``{version: (column, row)}`` for versions listed in search order."""
    known = set(order)
    rank = {v: i for i, v in enumerate(order)}
    parent = {v: (parent_of.get(v) if parent_of.get(v) in known and parent_of.get(v) != v else None) for v in order}
    # Break cycles: a version whose ancestry returns to itself becomes a root.
    for v in order:
        seen, walker = {v}, parent[v]
        while walker is not None:
            if walker in seen:
                parent[v] = None
                break
            seen.add(walker)
            walker = parent[walker]
    children: dict[str, list[str]] = {v: [] for v in order}
    for child, up in parent.items():
        if up is not None:
            children[up].append(child)
    for kids in children.values():
        kids.sort(key=rank.get)

    size: dict[str, int] = {}

    def measure(node: str) -> int:
        size[node] = 1 + sum(measure(kid) for kid in children[node])
        return size[node]

    roots = [v for v in order if parent[v] is None]
    for root in roots:
        measure(root)

    placed: dict[str, tuple[float, int]] = {}
    next_column = [0]

    def place(node: str, row: int) -> float:
        kids = children[node]
        if len(kids) > wrap and all(not children[kid] for kid in kids):
            for i, kid in enumerate(kids):
                placed[kid] = (next_column[0] + i % wrap, row + 1 + i // wrap)
            x = next_column[0] + (wrap - 1) / 2
            next_column[0] += wrap
        elif not kids:
            x = next_column[0]
            next_column[0] += 1
        else:
            xs = [place(kid, row + 1) for kid in kids]
            sizes = [size[kid] for kid in kids]
            largest = max(sizes)
            x = xs[sizes.index(largest)] if sizes.count(largest) == 1 and largest > 1 else (xs[0] + xs[-1]) / 2
        placed[node] = (x, row)
        return x

    tree_roots = [r for r in roots if children[r]]
    isolated = [r for r in roots if not children[r]]
    for root in tree_roots:
        place(root, 0)
    # Versions without parent and children (for example rejected attempts that declared no
    # parent) go in a grid below the trees, after one empty row.
    if isolated:
        columns = max(1, min(wrap, max(next_column[0], min(len(isolated), wrap))))
        first_row = (max(row for _, row in placed.values()) + 2) if placed else 0
        for i, node in enumerate(isolated):
            placed[node] = (i % columns, first_row + i // columns)
    return placed
