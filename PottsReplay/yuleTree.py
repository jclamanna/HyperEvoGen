import numpy as np
from typing import Optional, List


class Node:
    """
    Memory-lean node for large trees (e.g., 100k tips).
    - time: continuous time from root to this node (float)
    - int_time: integer time after scaling/quantization (int)
    - branch_length: length from parent -> this node (float or int depending on stage)
    """

    __slots__ = ("name", "children", "parent", "time", "int_time", "branch_length")

    def __init__(
        self,
        name: Optional[str] = None,
        parent: Optional["Node"] = None,
        time: float = 0.0,
    ):
        self.name = name
        self.children: List["Node"] = []
        self.parent = parent
        self.time = time
        self.int_time = 0
        self.branch_length = 0.0  # to parent; set later

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


def generate_yule_tree_conditioned_on_tips(
    num_tips: int,
    speciation_rate: float = 1.0,
    seed: Optional[int] = None,
) -> Node:
    """
    Forward-time Yule (pure-birth) process, conditioned on reaching exactly `num_tips` extant lineages.

    Process:
      - Start with one lineage at root (time=0).
      - While k < num_tips:
          Δt ~ Exp(rate = λ*k)
          t <- t + Δt
          choose one extant leaf uniformly
          split it into two new leaves born at time t

    Returns:
      root node with continuous-time 'time' fields set for all nodes (tips have time = final t).
      branch_length not finalized here (we finalize in a single post-pass).
    """
    if num_tips < 1:
        raise ValueError("num_tips must be >= 1")
    if speciation_rate <= 0:
        raise ValueError("speciation_rate (lambda) must be > 0")

    rng = np.random.default_rng(seed)

    root = Node(name=None, parent=None, time=0.0)
    active = [root]  # active extant lineages as leaf nodes
    t = 0.0
    next_tip_id = 0

    # Special case: 1 tip means root is also the sole tip
    if num_tips == 1:
        root.name = f"Tip_{next_tip_id}"
        return root

    while len(active) < num_tips:
        k = len(active)

        # Waiting time: Exp(rate = λ*k) => scale = 1/(λ*k)
        dt = rng.exponential(scale=1.0 / (speciation_rate * k))
        t += dt

        # Choose one extant lineage uniformly
        i = rng.integers(0, k)
        lineage = active[i]

        # Split: lineage becomes internal node at time t
        lineage.time = t  # time of speciation event for this internal node

        # Two new children (new extant lineages), born at time t
        c1 = Node(name=None, parent=lineage, time=t)
        c2 = Node(name=None, parent=lineage, time=t)
        lineage.children = [c1, c2]

        # Replace chosen lineage in active with one child, append the other (O(1))
        active[i] = c1
        active.append(c2)

    # Finalize: assign tip names and set tip times = final time t
    for leaf in active:
        leaf.name = f"Tip_{next_tip_id}"
        next_tip_id += 1
        leaf.time = t  # all extant tips end at the same final time (ultrametric)

    return root


def finalize_continuous_branch_lengths(root: Node) -> float:
    """
    Sets node.branch_length (float) from parent based on node.time - parent.time.
    Returns total tree height (continuous), which is the common root-to-tip distance.
    """
    # root.time is 0; all tips share the same final time in a Yule-conditioned ultrametric tree
    stack = [root]
    max_time = 0.0
    while stack:
        n = stack.pop()
        max_time = max(max_time, n.time)
        for c in n.children:
            c.branch_length = c.time - n.time
            if c.branch_length < -1e-12:
                raise RuntimeError(
                    "Negative continuous branch length detected (should not happen)."
                )
            stack.append(c)
    return max_time


def quantize_to_integer_steps_ultrametric(root: Node, max_total_distance: int) -> None:
    """
    Converts continuous node times to integer times and sets integer branch lengths such that:
      - root is at 0
      - every tip is exactly at max_total_distance
      - parent_time <= child_time for all edges (no negative lengths)

    Method:
      1) compute scale = max_total_distance / tree_height
      2) raw_int_time = round(node.time * scale)
      3) enforce monotonicity top-down: child_int_time >= parent_int_time
      4) clamp tips to max_total_distance exactly
      5) set branch_length = child_int_time - parent_int_time (integer)
    """
    if max_total_distance <= 0:
        raise ValueError("max_total_distance must be a positive integer")

    height = finalize_continuous_branch_lengths(root)
    if height <= 0:
        # Tree of a single tip has height 0; force the only node to be at max_total_distance?
        # Most workflows prefer a degenerate tree with 0 branch lengths; we keep it consistent:
        root.int_time = 0
        root.branch_length = 0
        return

    scale = max_total_distance / height

    # Top-down traversal enforces monotone integer times
    root.int_time = 0
    root.branch_length = 0

    stack = [root]
    while stack:
        n = stack.pop()
        parent_int = n.int_time

        for c in n.children:
            # raw rounded time
            raw = int(np.rint(c.time * scale))

            # clamp into [parent_int, max_total_distance]
            raw = max(raw, parent_int)
            raw = min(raw, max_total_distance)

            c.int_time = raw
            c.branch_length = c.int_time - parent_int  # integer
            stack.append(c)

    # Force *all* tips to exactly max_total_distance (preserves ultrametricity by construction)
    # and fix branch lengths accordingly (still nonnegative).
    stack = [root]
    while stack:
        n = stack.pop()
        if n.is_leaf:
            if n.int_time != max_total_distance:
                # push tip time up to max_total_distance, keep parent fixed
                n.int_time = max_total_distance
                p = n.parent
                if p is not None:
                    n.branch_length = n.int_time - p.int_time
        else:
            stack.extend(n.children)


def to_newick(node: Node) -> str:
    """
    Newick with branch lengths on nodes (node.branch_length is length to parent).
    Root's branch length is not printed.
    """
    # Iterative-ish recursion depth is typically ~O(log n) for Yule, so recursion is safe here.
    if node.is_leaf:
        name = node.name if node.name is not None else ""
        # Always print branch length for leaves (except if root is the only node)
        if node.parent is None:
            return f"{name}"
        return f"{name}:{int(node.branch_length)}"

    children_str = ",".join(to_newick(c) for c in node.children)
    label = ""  # internal node label omitted
    if node.parent is None:
        return f"({children_str}){label}"
    return f"({children_str}){label}:{int(node.branch_length)}"


def write_newick(root: Node, out_path: str) -> None:
    nwk = to_newick(root) + ";\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(nwk)


def compute_tip_distances_int(root: Node) -> np.ndarray:
    """Utility to verify integer ultrametricity: returns all root-to-tip sums."""
    dists = []
    stack = [(root, 0)]
    while stack:
        n, acc = stack.pop()
        if n.parent is not None:
            acc = acc  # already includes parent->n when pushed
        if n.is_leaf:
            dists.append(acc)
        else:
            for c in n.children:
                stack.append((c, acc + int(c.branch_length)))
    return np.asarray(dists, dtype=int)
