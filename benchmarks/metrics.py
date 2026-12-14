"""Scoring routines adapted from tree_metrics_five_runs_spearman_trajectory.py
and evogen_paper_outputs.py. See README for provenance and conventions."""

from pathlib import Path
from collections import OrderedDict, Counter
from io import StringIO
import math

QSAMPLE = 2_000_000  # Proposals/run; discard draws containing repeated tips.
RANDOM_SEED = 7  # Independent, reproducible seed RANDOM_SEED + run index.
KF_MODES = ("raw", "total", "mean", "median", "max")
# ========================================================================

import argparse
from collections import deque
import csv
import hashlib
import json
import os
import re

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

METRIC_COLUMNS = ("nRF", "Quartet", "MSD", "CID", "Path", "Spearman") + tuple(
    "KF_" + mode for mode in KF_MODES
)


def newick_tokens(text):
    """Single-tree Newick, with quoted labels and nested bracket comments."""
    tokens = []
    i = 0
    while i < len(text):
        char = text[i]
        if char.isspace():
            i += 1
        elif char == "[":
            depth = 1
            i += 1
            while i < len(text) and depth:
                depth += (text[i] == "[") - (text[i] == "]")
                i += 1
            if depth:
                raise ValueError("Unclosed Newick comment")
        elif char in "(),:;":
            tokens.append((char, char))
            i += 1
        elif char == "'":
            i += 1
            label = []
            while i < len(text):
                if text[i] == "'":
                    if i + 1 < len(text) and text[i + 1] == "'":
                        label.append("'")
                        i += 2
                    else:
                        i += 1
                        break
                else:
                    label.append(text[i])
                    i += 1
            else:
                raise ValueError("Unclosed quoted Newick label")
            tokens.append(("label", "".join(label)))
        else:
            start = i
            while i < len(text) and not text[i].isspace() and text[i] not in "(),:;[]'":
                i += 1
            if start == i:
                raise ValueError(f"Unexpected Newick character: {text[i]!r}")
            tokens.append(("label", text[start:i]))
    return tokens


def parse_newick(text):
    """Iterative parser: ladder-like trees do not need recursion-limit changes."""
    tokens = newick_tokens(text)
    parents = []
    root = None
    last = None
    expecting = True
    can_label = False
    i = 0
    while i < len(tokens):
        kind, value = tokens[i]
        if kind == "(" or (kind == "label" and expecting):
            if not expecting:
                raise ValueError("Missing separator before Newick subtree")
            node = {
                "children": [],
                "name": value if kind == "label" else None,
                "length": 0.0,
                "has_length": False,
            }
            if parents:
                parents[-1]["children"].append(node)
            elif root is None:
                root = node
            else:
                raise ValueError("Expected one Newick tree")
            last = node
            if kind == "(":
                parents.append(node)
                expecting = True
            else:
                expecting = False
            can_label = False
        elif kind == "label" and can_label:
            last["name"] = value
            can_label = False
        elif kind == ":" and not expecting and last is not None:
            if (
                last["has_length"]
                or i + 1 >= len(tokens)
                or tokens[i + 1][0] != "label"
            ):
                raise ValueError("Invalid Newick branch length")
            i += 1
            length = float(tokens[i][1])
            if not np.isfinite(length):
                raise ValueError("Newick branch lengths must be finite")
            last["length"] = length
            last["has_length"] = True
            can_label = False
        elif kind == "," and parents and not expecting:
            expecting = True
            last = None
            can_label = False
        elif kind == ")" and parents and not expecting:
            last = parents.pop()
            expecting = False
            can_label = True
        elif kind == ";" and not parents and not expecting and i == len(tokens) - 1:
            break
        else:
            raise ValueError(f"Invalid Newick syntax near token {value!r}")
        i += 1
    if root is None or parents or expecting:
        raise ValueError("Empty or incomplete Newick tree")
    return root


def collect(root):
    leaves, edges = [], []
    seen = set()
    internal_id = 0
    stack = [(root, None)]
    while stack:
        node, parent = stack.pop()
        if node["children"]:
            internal_id += 1
            ident = ("n", internal_id)
        else:
            name = node["name"]
            if not name or not name.strip():
                raise ValueError("Every tip must have a nonempty name")
            if name in seen:
                raise ValueError(f"Duplicate tip name: {name}")
            seen.add(name)
            leaves.append(name)
            ident = ("L", name)
        if parent is not None:
            edges.append((parent, ident, node["length"]))
        stack.extend((child, ident) for child in reversed(node["children"]))
    return leaves, edges


def build_unrooted(edges):
    adj = {}
    for left, right, weight in edges:
        adj.setdefault(left, {})[right] = weight
        adj.setdefault(right, {})[left] = weight
    pending = deque(node for node in adj if node[0] == "n" and len(adj[node]) <= 2)
    while pending:
        node = pending.popleft()
        if node not in adj or node[0] != "n" or len(adj[node]) > 2:
            continue
        neighbors = list(adj[node].items())
        for neighbor, _ in neighbors:
            del adj[neighbor][node]
        del adj[node]
        if len(neighbors) == 2:
            (left, a), (right, b) = neighbors
            adj[left][right] = a + b
            adj[right][left] = a + b
        pending.extend(neighbor for neighbor, _ in neighbors if neighbor[0] == "n")
    return adj


def load_tree(path, require_nonnegative=False):
    leaves, edges = collect(parse_newick(Path(path).read_text()))
    if len(leaves) < 4:
        raise ValueError(f"At least four named tips required: {path}")
    if require_nonnegative and any(weight < 0 for _, _, weight in edges):
        raise ValueError(f"Ground-truth branch lengths must be nonnegative: {path}")
    return leaves, build_unrooted(edges)


def leaf_dist(adj, leaf_index, weighted=False):
    result = np.zeros(
        (len(leaf_index), len(leaf_index)), dtype=np.float64 if weighted else np.int32
    )
    for name, row in leaf_index.items():
        stack = [(("L", name), None, 0)]
        while stack:
            node, parent, distance = stack.pop()
            if node[0] == "L":
                result[row, leaf_index[node[1]]] = distance
            stack.extend(
                (child, node, distance + (weight if weighted else 1))
                for child, weight in adj[node].items()
                if child != parent
            )
    if not np.all(np.isfinite(result)):
        raise ValueError("Nonfinite tree path distances")
    return result


def build_p_distance_tree(fasta_path, saved_path):
    try:
        from Bio import Phylo, SeqIO
        from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor
        from scipy.spatial.distance import cdist
    except ImportError as exc:
        raise ImportError(
            "p-distance FASTA generation needs biopython and scipy; "
            "install them or set files[run] to existing NJ trees."
        ) from exc
    records = list(SeqIO.parse(str(fasta_path), "fasta"))
    names = [record.id for record in records]
    sequences = [str(record.seq) for record in records]
    if len(names) < 4 or len(set(names)) != len(names):
        raise ValueError(f"FASTA requires at least four unique tip IDs: {fasta_path}")
    lengths = {len(sequence) for sequence in sequences}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError(f"FASTA sequences must be nonempty and aligned: {fasta_path}")
    encoded = np.array(
        [list(sequence.encode("ascii")) for sequence in sequences], dtype=np.uint8
    )
    # Gap characters count as states, matching the previous MRCA/AMI scripts.
    distances = cdist(encoded, encoded, metric="hamming")
    lower = [distances[i, : i + 1].tolist() for i in range(len(names))]
    tree = DistanceTreeConstructor().nj(DistanceMatrix(names, lower))
    temporary = Path(str(saved_path) + ".tmp")
    Phylo.write(tree, str(temporary), "newick")
    os.replace(temporary, saved_path)


def nrf(A, B, n):
    return len(A ^ B) / (2 * (n - 3))


def matching_split(A, B, n):
    A = list(A)
    B = list(B)
    full = (1 << n) - 1
    size = max(len(A), len(B))

    def sd(x, y):
        return min(bin(x ^ y).count("1"), bin(x ^ (full ^ y)).count("1"))

    def cc(x):
        c = bin(x).count("1")
        return min(c, n - c)

    C = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            if i < len(A) and j < len(B):
                C[i, j] = sd(A[i], B[j])
            elif i < len(A):
                C[i, j] = cc(A[i])
            elif j < len(B):
                C[i, j] = cc(B[j])
    r, c = linear_sum_assignment(C)
    raw = C[r, c].sum()
    norm = sum((cc(x) for x in A)) + sum((cc(x) for x in B))
    return raw / norm if norm else 0.0


def _boolmat(splits, n):
    X = np.zeros((len(splits), n), bool)
    for i, s in enumerate(splits):
        for b in range(n):
            if s >> b & 1:
                X[i, b] = True
    return X


def cid(A, B, n):
    XA = _boolmat(list(A), n).astype(np.float64)
    XB = _boolmat(list(B), n).astype(np.float64)
    a = XA.sum(axis=1)
    b = XB.sum(axis=1)
    Inter = XA @ XB.T

    def ent(sz):
        p = sz / n
        q = 1 - p
        e = np.zeros_like(p)
        for pr in (p, q):
            m = pr > 0
            e[m] += -pr[m] * np.log2(pr[m])
        return e

    hA = ent(a)
    hB = ent(b)
    n11 = Inter
    n10 = a[:, None] - Inter
    n01 = b[None, :] - Inter
    n00 = n - a[:, None] - b[None, :] + Inter

    def term(nij, mi, mj):
        p = nij / n
        pi = mi / n
        pj = mj / n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = p * np.log2(p / (pi * pj))
        return np.where(nij > 0, t, 0.0)

    MI = (
        term(n11, a[:, None], b[None, :])
        + term(n10, a[:, None], (n - b)[None, :])
        + term(n01, (n - a)[:, None], b[None, :])
        + term(n00, (n - a)[:, None], (n - b)[None, :])
    )
    r, c = linear_sum_assignment(-MI)
    shared = MI[r, c].sum()
    H1 = hA.sum()
    H2 = hB.sum()
    return (H1 + H2 - 2 * shared) / (H1 + H2) if H1 + H2 else 0.0


def kf(d1, d2, keys):
    return np.sqrt(sum(((d1.get(k, 0.0) - d2.get(k, 0.0)) ** 2 for k in keys)))


def quartet_pair(D, q):
    a = q[:, 0]
    b = q[:, 1]
    c = q[:, 2]
    d = q[:, 3]
    S = np.stack([D[a, b] + D[c, d], D[a, c] + D[b, d], D[a, d] + D[b, c]], axis=1)
    return (S.argmin(axis=1), (S == S.min(axis=1)[:, None]).sum(axis=1) == 1)


def quartet_distance(Dg, Dt, q):
    pg, rg = quartet_pair(Dg, q)
    pt, rt = quartet_pair(Dt, q)
    ndiff = (rg & rt & (pg != pt)).sum() + (rg ^ rt).sum()
    f = ndiff / len(q)
    return (f, np.sqrt(f * (1 - f) / len(q)))


def edge_splits(adj, leaf_index, include_terminals=False):
    """Canonical unrooted splits with summed branch lengths, without recursion."""
    n = len(leaf_index)
    full = (1 << n) - 1
    root = next(node for node in adj if node[0] == "n")
    parents, order = {root: None}, [root]
    for node in order:
        for child in adj[node]:
            if child != parents[node]:
                parents[child] = node
                order.append(child)
    masks, result = {}, {}
    for node in reversed(order):
        mask = (1 << leaf_index[node[1]]) if node[0] == "L" else 0
        for child in adj[node]:
            if parents.get(child) == node:
                mask |= masks[child]
        masks[node] = mask
        parent = parents[node]
        count = bin(mask).count("1")  # Works on Python versions before 3.10.
        if parent is not None and (
            2 <= count <= n - 2 or (include_terminals and min(count, n - count) == 1)
        ):
            key = min(mask, full ^ mask)
            result[key] = result.get(key, 0.0) + adj[node][parent]
    return result


def internal_splitset(edges, n):
    return {key for key in edges if 2 <= bin(key).count("1") <= n - 2}


def rescale(edges, mode):
    """Keep the source's positive-branch scaling; avoid empty/all-zero errors."""
    if mode == "raw":
        return dict(edges)
    positive = np.array([length for length in edges.values() if length > 0])
    if not len(positive):
        # No positive scale exists. Preserve raw lengths (all-zero trees stay zero).
        return dict(edges)
    if mode == "total":
        scale = positive.sum()
    elif mode == "mean":
        scale = positive.mean()
    elif mode == "median":
        scale = np.median(positive)
    elif mode == "max":
        scale = positive.max()
    else:
        raise ValueError(f"Unknown KF normalization: {mode}")
    return {key: length / scale for key, length in edges.items()}


def trajectory_graph(path):
    """Preserve the reference test's preorder IDs and postorder edge insertion.

    Use the robust Newick parser, but build the trajectory adjacency in the
    reference order so normalization and floating-point tie handling agree.
    An iterative walk avoids recursion failures for deep trees.
    """
    root = parse_newick(Path(path).read_text())
    edges, counter = [], 0
    stack = [("visit", root, None)]
    while stack:
        kind, node, parent = stack.pop()
        if kind == "edge":
            edges.append(node)
            continue
        if node["children"]:
            counter += 1
            ident = ("n", counter)
        else:
            ident = ("L", node["name"])
        if parent is not None:
            stack.append(("edge", (parent, ident, node["length"]), None))
        for child in reversed(node["children"]):
            stack.append(("visit", child, ident))
    return trajectory_build_unrooted(edges)


def trajectory_build_unrooted(edges):

    adj = {}

    def add(a, b, w):

        adj.setdefault(a, {})[b] = w

        adj.setdefault(b, {})[a] = w

    for u, v, w in edges:

        add(u, v, w)

    # Collapse degree-2 internal nodes.

    changed = True

    while changed:

        changed = False

        for nd in list(adj):

            if nd[0] == "L":

                continue

            if len(adj.get(nd, {})) == 2:

                (a, wa), (b, wb) = list(adj[nd].items())

                del adj[a][nd]

                del adj[b][nd]

                del adj[nd]

                if a != b:

                    add(a, b, wa + wb)

                changed = True

    return adj


def trajectory_patristic(adj, li, normalize=True):
    """

    Full leaf-leaf patristic distance matrix.

    If normalize=True, all branch lengths are divided by the total tree length.

    """

    n = len(li)

    tot = 1.0

    if normalize:

        seen = set()

        s = 0.0

        for x in adj:

            for y, w in adj[x].items():

                key = (min(str(x), str(y)), max(str(x), str(y)))

                if key not in seen:

                    seen.add(key)

                    s += w

        tot = s if s > 0 else 1.0

    D = np.zeros((n, n))

    for ln, i in li.items():

        st = ("L", ln)

        dist = {st: 0.0}

        dq = deque([st])

        while dq:

            x = dq.popleft()

            for y, w in adj[x].items():

                if y not in dist:

                    dist[y] = dist[x] + w / tot

                    dq.append(y)

        for ln2, j in li.items():

            D[i, j] = dist[("L", ln2)]

    return D


def patristic_spearman(gt_dist, inferred_dist):
    """Spearman rho of aligned unique tip pairs; ties use SciPy's average ranks.

    Inputs contain sums of saved branch lengths, with the same ordered tips.
    Never include the diagonal or duplicate a pair from the lower triangle.
    None denotes undefined correlation when either distance vector is constant.
    """
    if (
        gt_dist.shape != inferred_dist.shape
        or gt_dist.ndim != 2
        or gt_dist.shape[0] != gt_dist.shape[1]
    ):
        raise ValueError("Patristic distance matrices must have matching square shapes")
    pairs = np.triu_indices(gt_dist.shape[0], k=1)
    x, y = gt_dist[pairs], inferred_dist[pairs]
    if len(x) < 2 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError(
            "Spearman requires at least two finite aligned tip-pair distances"
        )
    if np.all(x == x[0]) or np.all(y == y[0]):
        return None
    rho = float(spearmanr(x, y)[0])
    if not np.isfinite(rho):
        raise ValueError(
            "Nonconstant patristic distances produced undefined Spearman correlation"
        )
    return rho


def evaluate_run(run, gt_path, tree_paths, seed, proposals=QSAMPLE):
    tips, gt_adj = load_tree(gt_path, require_nonnegative=True)
    leaf_index = {name: i for i, name in enumerate(sorted(tips))}
    n = len(tips)
    # Check every inferred tip set before costly distances/quartet sampling.
    trees = {}
    for label, path in tree_paths.items():
        inferred_tips, adj = load_tree(path)
        if set(inferred_tips) != set(tips):
            missing = sorted(set(tips) - set(inferred_tips))
            extra = sorted(set(inferred_tips) - set(tips))
            raise ValueError(
                f"{run}/{label}: taxa differ from ground truth; "
                f"missing={missing[:10]}, extra={extra[:10]}"
            )
        trees[label] = adj
    gt_dist = leaf_dist(gt_adj, leaf_index)
    gt_patristic = trajectory_patristic(trajectory_graph(gt_path), leaf_index)
    gt_patristic_raw = leaf_dist(gt_adj, leaf_index, weighted=True)
    gt_edges = edge_splits(gt_adj, leaf_index, include_terminals=True)
    gt_splits = internal_splitset(gt_edges, n)
    scaled_gt = {mode: rescale(gt_edges, mode) for mode in KF_MODES}
    rng = np.random.default_rng(seed)
    quartets = rng.integers(0, n, size=(proposals, 4))
    distinct = np.ones(len(quartets), dtype=bool)
    for i in range(4):
        for j in range(i + 1, 4):
            distinct &= quartets[:, i] != quartets[:, j]
    quartets = quartets[distinct]
    if not len(quartets):
        raise ValueError(f"{run}: no distinct-tip quartet draws; increase QSAMPLE")
    # Reuse the same proposals and GT pairing across all methods within a run.
    gt_pair, gt_resolved = quartet_pair(gt_dist, quartets)
    ctx = dict(
        run=run,
        labels=sorted(tips),
        metadata={},
        split_keys=list(gt_splits),
        split_size=np.array([min(x.bit_count(), n - x.bit_count()) for x in gt_splits]),
        split_bl=np.array([gt_edges[x] for x in gt_splits]),
    )
    a, b, c, d = quartets.T
    w = gt_patristic_raw
    sums = np.array([w[a, b] + w[c, d], w[a, c] + w[b, d], w[a, d] + w[b, c]])
    ctx["final"] = dict(
        pair=gt_pair,
        resolved=gt_resolved,
        qinternal=np.ptp(sums, axis=0) / 2,
        qdiv=sums.sum(axis=0) / 6,
    )
    prepare_multiscale_bins([ctx])
    from Bio import Phylo

    gt_index = PartitionIndex(Phylo.read(str(gt_path), "newick"), sorted(tips))
    requested_max = gt_index.max_depth
    context = ctx
    depths, partitions = [], []
    for depth in range(AMI_START_DEPTH, requested_max + 1):
        partition, stats = gt_index.partition(depth)
        if stats["all_singletons"]:
            continue
        if (
            AMI_MAX_GT_SINGLETON_FRACTION is not None
            and stats["singleton_fraction"] >= AMI_MAX_GT_SINGLETON_FRACTION
        ):
            continue
        depths.append(depth)
        partitions.append(partition)
    context["ami_depths"], context["ami_gt_partitions"] = depths, partitions
    context["ami_partition_cache"] = OrderedDict()

    results = []
    for label, adj in trees.items():
        dist = leaf_dist(adj, leaf_index)
        spearman = patristic_spearman(
            gt_patristic,
            trajectory_patristic(trajectory_graph(tree_paths[label]), leaf_index),
        )
        spearman_raw = patristic_spearman(
            gt_patristic_raw, leaf_dist(adj, leaf_index, weighted=True)
        )
        edges = edge_splits(adj, leaf_index, include_terminals=True)
        splits = internal_splitset(edges, n)
        pair, resolved = quartet_pair(dist, quartets)
        disagree = (gt_resolved & resolved & (gt_pair != pair)) | (
            gt_resolved ^ resolved
        )
        quartet = float(disagree.mean())
        row = {
            "run": run,
            "method": label,
            "n_taxa": n,
            "seed": seed,
            "n_quartet_draws": len(quartets),
            "n_gt_resolved_quartets": int(gt_resolved.sum()),
            "n_method_resolved_quartets": int(resolved.sum()),
            "n_quartet_disagreements": int(disagree.sum()),
            "n_gt_internal_splits": len(gt_splits),
            "n_method_internal_splits": len(splits),
            "nRF": float(nrf(gt_splits, splits, n)),
            "Quartet": quartet,
            "Quartet_SE": float(np.sqrt(quartet * (1 - quartet) / len(quartets))),
            "MSD": float(matching_split(gt_splits, splits, n)),
            "CID": float(cid(gt_splits, splits, n)),
            "Path": float(np.sqrt(np.square(gt_dist.astype(float) - dist).sum() / 2)),
            "Spearman": spearman,
            "Spearman_raw": spearman_raw,
            "Spearman_normalization_difference": (
                spearman - spearman_raw
                if spearman is not None and spearman_raw is not None
                else None
            ),
            "ground_truth_tree_path": str(gt_path),
            "inferred_tree_path": str(tree_paths[label]),
            "Spearman_status": (
                "defined" if spearman is not None else "undefined_constant_distances"
            ),
            "n_patristic_pairs": n * (n - 1) // 2,
        }
        for mode in KF_MODES:
            normalized = rescale(edges, mode)
            row["KF_" + mode] = float(
                kf(scaled_gt[mode], normalized, set(scaled_gt[mode]) | set(normalized))
            )
        if not all(
            np.isfinite(row[key]) for key in METRIC_COLUMNS if key != "Spearman"
        ):
            raise ValueError(f"{run}/{label}: nonfinite metric result")
        if spearman is None:
            print(
                f"  {run}/{label}: Spearman undefined because a patristic-distance vector is constant",
                flush=True,
            )
        row.update(multiscale_scores(splits, pair, resolved, ctx, "final"))
        row.update(ami_scores(Path(tree_paths[label]).read_text(), ctx))
        results.append(row)
        print(
            f"  {run}: scored {label}: nRF={row['nRF']:.4f}, "
            f"Quartet={row['Quartet']:.4f}",
            flush=True,
        )
    return results


MRCA_DIVERGENCE_EDGES = tuple(np.linspace(0, 1, 21))

MRCA_MIN_PAIRS_PER_BIN = 20


AMI_START_DEPTH = 1


AMI_MAX_GT_SINGLETON_FRACTION = 0.95

AMI_COMPUTE_BEST_DEPTH = True


AMI_PARTITION_CACHE_SIZE = 2048

MULTISCALE_MIN_SPLITS = 15

MULTISCALE_MIN_QUARTETS = 200

MULTISCALE_BRANCH_BINS = 10

MULTISCALE_QUARTET_BINS = 12

MULTISCALE_UNRESOLVED = "exclude"

SPLIT_SIZE_BREAKS = (2, 3, 5, 9, 17, 33, 65, 129, 257)

MULTISCALE_BIN_EDGES = {}

MULTISCALE_SCALES = {
    "recovery_vs_size": "split_size",
    "recovery_vs_bl": "split_bl",
    "quartet_vs_internal": "qinternal",
    "quartet_vs_divergence": "qdiv",
}


def leaf_map(tree):

    result = {}

    for leaf in tree.get_terminals():

        if leaf.name is None or not str(leaf.name).strip():

            raise ValueError("All tree tips must have names")

        if leaf.name in result:

            raise ValueError(f"Duplicate tip name: {leaf.name}")

        result[leaf.name] = leaf

    return result


class PartitionIndex:
    """Cache root-to-tip paths while preserving the supplied depth definition.

    Depth 0 is the whole tree; depth 1 uses children of the root. Once a

    selected tip's path terminates, it remains a singleton at deeper depths.

    Trees are not pruned when shared-taxon mode excludes tips, matching the

    original script's split-depth calculation on the written tree.

    """

    def __init__(self, tree, taxa):

        leaves = leaf_map(tree)

        self.taxa = tuple(taxa)

        missing = set(taxa) - set(leaves)

        if missing:

            raise ValueError(f"Taxa absent from tree: {sorted(missing)[:10]}")

        paths = {}

        stack = [(tree.root, ())]

        node_id = 0

        while stack:

            node, path = stack.pop()

            node_id += 1

            current_id = node_id

            if node.is_terminal():

                paths[node.name] = (path, current_id)

            for child in reversed(node.clades):

                # Assign the child's label when it is processed; path entries

                # refer to ancestors, including the root at position 0.

                stack.append((child, path + (current_id,)))

        # For a leaf path of length k, ancestors contain root + k-1 parents.

        # The partition at split d selects path[d] or the leaf at d == k.

        self.paths = [paths[taxon] for taxon in self.taxa]

        self.max_depth = max(len(path) for path, _ in self.paths)

        self.cache = {}

    def partition(self, depth):

        if depth < 0:

            raise ValueError("Split depth must be nonnegative")

        if depth not in self.cache:

            labels = [
                path[depth] if depth < len(path) else leaf_id
                for path, leaf_id in self.paths
            ]

            counts = Counter(labels)

            n_taxa = len(labels)

            n_clusters = len(counts)

            stats = {
                "n_taxa": n_taxa,
                "n_clusters": n_clusters,
                "singleton_fraction": sum(size for size in counts.values() if size == 1)
                / n_taxa,
                "largest_cluster": max(counts.values()),
                "mean_cluster_size": n_taxa / n_clusters,
                "all_singletons": n_clusters == n_taxa,
            }

            self.cache[depth] = (labels, stats)

        return self.cache[depth]


def prepare_multiscale_bins(contexts):
    edges_by_scale = {}
    maximum = max(len(context["labels"]) // 2 for context in contexts)
    for scale, feature in MULTISCALE_SCALES.items():
        if scale in MULTISCALE_BIN_EDGES:
            edges = np.asarray(MULTISCALE_BIN_EDGES[scale], dtype=float)
        elif feature == "split_size":
            edges = np.array(
                [x for x in SPLIT_SIZE_BREAKS if x <= maximum] + [maximum + 1],
                dtype=float,
            )
        else:
            values = []
            for context in contexts:
                if feature == "split_bl":
                    values.append(context[feature])
                else:
                    for stage in ("final",):
                        values.append(
                            context[stage][feature][context[stage]["resolved"]]
                        )
            pooled = np.concatenate(values)
            if not len(pooled):
                edges = np.array([0.0, 1.0])
            else:
                count = (
                    MULTISCALE_QUARTET_BINS
                    if feature.startswith("q")
                    else MULTISCALE_BRANCH_BINS
                )
                edges = np.unique(np.quantile(pooled, np.linspace(0, 1, count + 1)))
                if len(edges) == 1:
                    edges = np.repeat(edges, 2)
                edges[-1] = np.nextafter(edges[-1], np.inf)
        if (
            len(edges) < 2
            or not np.isfinite(edges).all()
            or (np.diff(edges) <= 0).any()
        ):
            raise ValueError(
                f"{scale}: bin edges must be finite and strictly increasing"
            )
        edges_by_scale[scale] = edges
    for context in contexts:
        context["multiscale_bins"] = edges_by_scale
        context["metadata"]["multiscale_bins"] = {
            k: v.tolist() for k, v in edges_by_scale.items()
        }
        for stage in ("final",):
            context[stage]["bin_memberships"] = {}
            for scale, feature in MULTISCALE_SCALES.items():
                qmetric = feature.startswith("q")
                values = context[stage][feature] if qmetric else context[feature]
                valid = (
                    context[stage]["resolved"]
                    if qmetric
                    else np.ones(len(values), dtype=bool)
                )
                edges = edges_by_scale[scale]
                indices = np.searchsorted(edges, values, side="right") - 1
                indices[values == edges[-1]] = len(edges) - 2
                context[stage]["bin_memberships"][scale] = [
                    np.flatnonzero(valid & (indices == i))
                    for i in range(len(edges) - 1)
                ]
    return edges_by_scale


def ami_scores(text, context):
    from Bio import Phylo
    from sklearn.metrics import adjusted_mutual_info_score

    index = PartitionIndex(
        Phylo.read(StringIO(text), "newick"), sorted(context["labels"])
    )
    depths = context["ami_depths"]
    if not depths:
        return {
            "AMI_same_depth": None,
            "AMI_best_depth": None,
            "AMI_n_depths": 0,
            "_ami_rows": [],
        }
    cache = context["ami_partition_cache"]

    def similarities(depth):
        labels, _ = index.partition(depth)
        _, codes = np.unique(labels, return_inverse=True)
        key = codes.astype(np.int32).tobytes()
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        values = [
            float(adjusted_mutual_info_score(gt, labels, average_method="arithmetic"))
            for gt in context["ami_gt_partitions"]
        ]
        cache[key] = values
        if len(cache) > AMI_PARTITION_CACHE_SIZE:
            cache.popitem(last=False)
        return values

    same = [similarities(depth)[i] for i, depth in enumerate(depths)]
    if AMI_COMPUTE_BEST_DEPTH:
        scanned = {
            depth: similarities(depth) for depth in range(1, index.max_depth + 1)
        }
    rows = []
    for i, depth in enumerate(depths):
        if AMI_COMPUTE_BEST_DEPTH:
            selected = max(scanned, key=lambda d: (scanned[d][i], -abs(d - depth), -d))
            best = scanned[selected][i]
        else:
            selected, best = None, None
        rows.append(
            {
                "run": context["run"],
                "gt_depth": depth,
                "AMI_same_depth": same[i],
                "AMI_best_depth": best,
                "best_test_depth": selected,
                "best_depth_offset": selected - depth if selected is not None else None,
                "gt_clusters": len(set(context["ami_gt_partitions"][i])),
                "comparison_clusters": index.partition(depth)[1]["n_clusters"],
                "gt_mean_clade_size": len(context["labels"])
                / len(set(context["ami_gt_partitions"][i])),
                "comparison_mean_clade_size": index.partition(depth)[1][
                    "mean_cluster_size"
                ],
                "matched_test_depth": min(
                    range(1, index.max_depth + 1),
                    key=lambda d: (
                        abs(
                            index.partition(d)[1]["n_clusters"]
                            - len(set(context["ami_gt_partitions"][i]))
                        ),
                        d,
                    ),
                ),
            }
        )
    return {
        "AMI_same_depth": float(np.mean(same)),
        "AMI_best_depth": (
            float(np.mean([row["AMI_best_depth"] for row in rows]))
            if AMI_COMPUTE_BEST_DEPTH
            else None
        ),
        "AMI_n_depths": len(depths),
        "_ami_rows": rows,
    }


def multiscale_scores(splits, pair, resolved, context, stage):
    sample = context[stage]
    recovery = np.array([key in splits for key in context["split_keys"]], dtype=bool)
    correct = resolved & (pair == sample["pair"])
    result, details = {}, []
    for scale, feature in MULTISCALE_SCALES.items():
        qmetric = feature.startswith("q")
        minimum = MULTISCALE_MIN_QUARTETS if qmetric else MULTISCALE_MIN_SPLITS
        values = []
        for i, members in enumerate(sample["bin_memberships"][scale]):
            count = len(members)
            if qmetric:
                n_resolved = int(resolved[members].sum())
                denominator = (
                    n_resolved if MULTISCALE_UNRESOLVED == "exclude" else count
                )
                n_correct = int(correct[members].sum())
            else:
                n_resolved, denominator = count, count
                n_correct = int(recovery[members].sum())
            eligible = count >= minimum
            # No resolved predictions in an eligible bin => zero accuracy for
            # optimization, not a missing bin that could reward non-resolution.
            accuracy = (
                n_correct / denominator
                if eligible and denominator
                else (0.0 if eligible else None)
            )
            if accuracy is not None:
                values.append(accuracy)
            edges = context["multiscale_bins"][scale]
            details.append(
                {
                    "run": context["run"],
                    "scale": scale,
                    "bin": i,
                    "bin_left": float(edges[i]),
                    "bin_right": float(edges[i + 1]),
                    "n_gt": count,
                    "n_resolved": n_resolved,
                    "n_scored": denominator,
                    "n_correct": n_correct,
                    "accuracy": accuracy,
                    "eligible": eligible,
                }
            )
        result["Multi_" + scale] = float(np.mean(values)) if values else None
        result["Multi_" + scale + "_n_bins"] = len(values)
    result["_multiscale_rows"] = details
    return result


def make_tree_uniform_ultrametric(tree):
    """
    Sets all internal edge lengths to 1 and adjusts terminal edges so tips end at same depth.
    """
    # Step 1: Set all branch lengths to 1
    for node in tree.postorder_node_iter():
        node.edge.length = 1.0

    # Step 2: Make all tips equidistant from root
    max_depth = max(leaf.distance_from_root() for leaf in tree.leaf_nodes())

    for leaf in tree.leaf_nodes():
        current_depth = leaf.distance_from_root()
        diff = max_depth - current_depth
        leaf.edge.length += diff


def lca_index(tree, labels):
    nodes = list(tree.preorder_node_iter())
    index = {node: i for i, node in enumerate(nodes)}
    parent, depth = np.zeros(len(nodes), dtype=np.int32), np.zeros(
        len(nodes), dtype=np.int32
    )
    for i, node in enumerate(nodes):
        parent[i] = index[node.parent_node] if node.parent_node is not None else i
        depth[i] = depth[parent[i]] + 1 if node.parent_node is not None else 0
    up = np.empty(
        (max(1, int(np.ceil(np.log2(len(nodes))))) + 1, len(nodes)), dtype=np.int32
    )
    up[0] = parent
    for level in range(1, len(up)):
        up[level] = up[level - 1, up[level - 1]]
    leaves = {node.taxon.label: i for i, node in enumerate(nodes) if node.is_leaf()}
    if set(leaves) != set(labels):
        raise ValueError("LCA tree taxa differ from dataset")
    return {
        "nodes": nodes,
        "leaves": np.array([leaves[label] for label in labels]),
        "depth": depth,
        "up": up,
        "parent": parent,
    }


def pair_lcas(index, pairs):
    a, b = index["leaves"][pairs[:, 0]].copy(), index["leaves"][pairs[:, 1]].copy()
    swap = index["depth"][a] < index["depth"][b]
    a[swap], b[swap] = b[swap].copy(), a[swap].copy()
    difference = index["depth"][a] - index["depth"][b]
    for level in range(len(index["up"])):
        mask = ((difference >> level) & 1).astype(bool)
        a[mask] = index["up"][level, a[mask]]
    for level in reversed(range(len(index["up"]))):
        mask = index["up"][level, a] != index["up"][level, b]
        a[mask], b[mask] = index["up"][level, a[mask]], index["up"][level, b[mask]]
    return np.where(a == b, a, index["parent"][a])


def mrca_scores(tree, context, stage, sequences=None, include_pairs=False):
    if sequences is None:
        raise ValueError("Supply reconstructed ancestors")
    index = lca_index(tree, context["labels"])
    sample = context[stage]
    inferred_ids = pair_lcas(index, sample["mrca_pairs"])
    arrays = np.stack(
        [
            np.frombuffer(sequences[node].encode("ascii"), dtype=np.uint8)
            for node in index["nodes"]
        ]
    )
    truth = context["mrca_gt_sequences"]
    errors = np.empty(len(inferred_ids), dtype=float)
    for start in range(0, len(errors), 50_000):
        stop = min(start + 50_000, len(errors))
        errors[start:stop] = (
            np.count_nonzero(
                arrays[inferred_ids[start:stop]]
                != truth[sample["mrca_gt_ids"][start:stop]],
                axis=1,
            )
            / context["sequence_length"]
        )
    root_error = float(
        np.count_nonzero(arrays[0] != truth[0]) / context["sequence_length"]
    )
    profiles, eligible = [], []
    divergence = sample["tip_divergence"]
    for i, (left, right) in enumerate(
        zip(MRCA_DIVERGENCE_EDGES[:-1], MRCA_DIVERGENCE_EDGES[1:])
    ):
        mask = (divergence >= left) & (
            (divergence < right)
            if i < len(MRCA_DIVERGENCE_EDGES) - 2
            else (divergence <= right)
        )
        values = errors[mask]
        mean = float(values.mean()) if len(values) else None
        valid = len(values) >= MRCA_MIN_PAIRS_PER_BIN
        if valid:
            eligible.append(mean)
        profiles.append(
            {
                "run": context["run"],
                "bin": i,
                "left": float(left),
                "right": float(right),
                "x": (
                    float(np.median(divergence[mask]))
                    if len(values)
                    else (left + right) / 2
                ),
                "n_pairs": len(values),
                "error": mean,
                "accuracy": 1 - mean if mean is not None else None,
                "within_pair_std": (
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0
                ),
                "eligible": valid,
            }
        )
    row = {
        "MRCA_error": float(errors.mean()),
        "MRCA_divergence_macro": float(np.mean(eligible)) if eligible else None,
        "MRCA_root_error": root_error,
        "MRCA_accuracy": float(1 - errors.mean()),
        "MRCA_n_pairs": len(errors),
        "MRCA_status": "complete",
        "_mrca_profile": profiles,
    }
    if include_pairs:
        row["_pair_arrays"] = {
            "pairs": sample["mrca_pairs"],
            "error": errors,
            "tip_divergence": divergence,
            "gt_mrca_id": sample["mrca_gt_ids"],
            "inferred_mrca_id": inferred_ids,
            "gt_node_names": np.array(
                [
                    (
                        node.taxon.label
                        if node.is_leaf()
                        else (node.label or f"_unnamed_GT_{i}")
                    )
                    for i, node in enumerate(context["mrca_gt_index"]["nodes"])
                ]
            ),
            "inferred_node_names": np.array(
                [
                    node.taxon.label if node.is_leaf() else node.label
                    for node in index["nodes"]
                ]
            ),
        }
        row["_ancestor_sequences"] = sequences
    return row


def ltt_curve(text, tips=None):
    import dendropy

    tree = dendropy.Tree.get(
        data=text, schema="newick", preserve_underscores=True, rooting="force-rooted"
    )
    make_tree_uniform_ultrametric(
        tree
    )  # Same display transformation as attached LTT script.
    if tips is not None:
        tree = tree.extract_tree_with_taxa_labels(tips)
    depth = {tree.seed_node: 0.0}
    for node in tree.preorder_node_iter():
        for child in node.child_node_iter():
            depth[child] = depth[node] + float(child.edge.length or 0.0)
    events = {}
    for node in tree.preorder_node_iter():
        if not node.is_leaf():
            events[depth[node]] = (
                events.get(depth[node], 0) + len(node.child_nodes()) - 1
            )
    times, counts = [0.0], [1]
    for time in sorted(events):
        times.append(time)
        counts.append(counts[-1] + events[time])
    end = max(depth[node] for node in tree.leaf_node_iter())
    if end > times[-1]:
        times.append(end)
        counts.append(counts[-1])
    if len(counts) and counts[-1] != len(list(tree.leaf_node_iter())):
        raise ValueError("LTT lineage count mismatch")
    return np.array(times), counts
