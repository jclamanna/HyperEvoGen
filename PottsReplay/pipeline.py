"""Reproducible PF00069 benchmark generator. Run python pipeline.py --help."""

from pathlib import Path
import argparse, csv, hashlib, json, platform, random, sys
from importlib.metadata import version
import numpy as np
from scipy.spatial.distance import cdist
import dendropy
import TreeMC as mc
import yuleTree as yule

HERE = Path(__file__).resolve().parent
ALPHABET = "-ACDEFGHIKLMNPQRSTVWY"


def fasta(path, records):
    with path.open("w") as f:
        for name, seq in records.items():
            f.write(f">{name}\n{seq}\n")


def read(path):
    result = {}
    for r in path.read_text().split(">")[1:]:
        name, *parts = r.splitlines()
        if name in result:
            raise ValueError("Duplicate label " + name)
        result[name] = "".join(parts)
    return result


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(p, x):
    p.write_text(json.dumps(x, indent=2, default=str) + "\n")


def tree(path):
    return dendropy.Tree.get(
        path=str(path),
        schema="newick",
        rooting="force-rooted",
        preserve_underscores=True,
    )


def groups(t):
    children = t.seed_node.child_nodes()
    if len(children) != 2 or any(len(n.child_nodes()) != 2 for n in children):
        raise ValueError(
            "Need two bifurcating root children for four groups. Choose another tree seed."
        )
    return [
        [x.taxon.label for x in n.leaf_iter()]
        for child in children
        for n in child.child_nodes()
    ]


def sample(ids, seqs, reps, k, block, rng):
    """One pass over within-group pairs. Each distance has a uniform k-pair reservoir per replicate."""
    n = len(ids)
    if n < 2:
        raise ValueError(
            "Group has fewer than two distinct tips. Increase --tips or change --tree-seed."
        )
    a = np.array([list(seqs[i].encode()) for i in ids], dtype=np.uint8)
    L = a.shape[1]
    counts = np.zeros(L + 1, dtype=np.int64)
    pools = [{} for _ in range(reps)]
    for start in range(0, n - 1, block):
        end = min(start + block, n - 1)
        d = cdist(a[start:end], a[start + 1 :], metric="hamming")
        np.rint(d * L, out=d)
        for j in range(end - start):
            d[j, :j] = 0
        flat = d.astype(np.int32).ravel()
        hist = np.bincount(flat, minlength=L + 1)
        order = np.argsort(flat, kind="stable")
        offsets = hist.cumsum() - hist
        for h in np.flatnonzero(hist[1:]) + 1:
            old = int(counts[h])
            added = int(hist[h])
            size = min(k, old + added)
            # Uniform number of new items in a sample from old + added.
            draws = rng.hypergeometric(added, old, size, size=reps)
            for pool, take in zip(pools, draws):
                if take == 0:
                    continue
                previous = pool.get(int(h), [])
                keep = [
                    previous[j]
                    for j in rng.choice(len(previous), size - int(take), replace=False)
                ]
                ix = order[offsets[h] + rng.choice(added, int(take), replace=False)]
                for q in ix:
                    x, y = divmod(int(q), d.shape[1])
                    keep.append((ids[start + x], ids[start + 1 + y]))
                pool[int(h)] = keep
        counts += hist
    if counts[1:].sum() != n * (n - 1) // 2:
        raise ValueError("Unexpected duplicate sequence or missing pair")
    return pools, counts


def split(data, panels, out, val_count, seed):
    held = set().union(*(set(d.values()) for d in panels))
    remaining = [k for k, v in data.items() if v not in held]
    if len(remaining) <= val_count:
        raise ValueError(
            f"{len(remaining)} tips left. Reduce --validation or panel size."
        )
    random.Random(seed).shuffle(remaining)
    blocks = {
        "train": remaining[val_count:],
        "validation": remaining[:val_count],
        "test": [k for k, v in data.items() if v in held],
    }
    for name, ids in blocks.items():
        fasta(out / (name + ".fa"), {k: data[k] for k in ids})
        (out / (name + ".txt")).write_text("".join(data[k] + "\n" for k in ids))
    return {name: len(ids) for name, ids in blocks.items()}


def subsample(source, out, args):
    t = tree(source / "attempts.nwk")
    allseq = read(source / "all_nodes.fa")
    seqs = {}
    seen = {}
    duplicates = []
    for leaf in t.leaf_node_iter():
        k = leaf.taxon.label
        s = allseq[k]
        if s in seen:
            duplicates.append((k, seen[s]))
        else:
            seen[s] = k
            seqs[k] = s
    fasta(out / "distinct.fa", seqs)
    with open(out / "duplicates.tsv", "w") as f:
        f.write("removed\tretained\n")
        for a, b in duplicates:
            f.write(a + "\t" + b + "\n")
    rng = np.random.default_rng(args.sample_seed)
    rows = [[] for _ in range(args.panels)]
    sizes = []
    for g, names in enumerate(groups(t), 1):
        ids = [k for k in names if k in seqs]
        print("Group", g, "distinct tips", len(ids), flush=True)
        sizes.append(len(ids))
        pools, counts = sample(ids, seqs, args.panels, args.pairs, args.block, rng)
        for records, pool in zip(rows, pools):
            for h, pairs in sorted(pool.items()):
                for a, b in pairs:
                    records.append((g, h, counts[h], a, b))
    panels = []
    for i, records in enumerate(rows, 1):
        folder = out / f"panel_{i:02d}"
        folder.mkdir()
        with open(folder / "pairs.tsv", "w") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["group", "mismatches", "available_pairs", "a", "b"])
            w.writerows(records)
        keep = {k for r in records for k in r[-2:]}
        tips = {k: seqs[k] for k in sorted(keep)}
        panels.append(tips)
        fasta(folder / "tips.fa", tips)
        for key in ["attempts", "accepted"]:
            # Extract the induced tree; DendroPy retains internal labels and sums collapsed edges.
            original = t if key == "attempts" else tree(source / "accepted.nwk")
            sub = original.extract_tree_with_taxa_labels(keep)
            if {x.taxon.label for x in sub.leaf_node_iter()} != keep:
                raise ValueError("Tree/FASTA mismatch")
            labels = [mc.get_node_label(x) for x in sub.preorder_node_iter()]
            if len(set(labels)) != 2 * len(keep) - 1:
                raise ValueError("Invalid induced tree")
            if key == "attempts":
                truth = labels
                fasta(folder / "all_nodes.fa", {k: allseq[k] for k in labels})
            elif labels != truth:
                raise ValueError("Inconsistent node IDs")
            mc.write_tree_newick(sub, str(folder / (key + ".nwk")))
            del original, sub
    counts = split(seqs, panels, out, args.validation, args.split_seed)
    dump(
        out / "summary.json",
        dict(
            distinct=len(seqs),
            duplicate_tips=len(duplicates),
            groups=sizes,
            panel_sizes=[len(d) for d in panels],
            union_split=counts,
        ),
    )
    print(counts)


ORIGINAL_SHA = "b97bba665f0ad927ef1779af9e5aa098ab8771b8e11d95b8a78a44405ca395c9"


def audit_depths(t):
    # Only edges below the root are simulated. The stem is not an MC branch.
    stack = [(t.seed_node, 0)]
    depths = []
    total = 0
    while stack:
        node, depth = stack.pop()
        if node.is_leaf():
            depths.append(depth)
        for child in node.child_node_iter():
            length = child.edge_length
            if length is None or length < 0 or not float(length).is_integer():
                raise ValueError("Expected nonnegative integer proposal counts")
            total += int(length)
            stack.append((child, depth + int(length)))
    return dict(tips=len(depths), min_depth=min(depths), max_depth=max(depths),
                mean_depth=sum(depths)/len(depths), total_proposals=total)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["all", "tree", "simulate", "sample"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tips", type=int)
    p.add_argument("--tree-mode", choices=("original", "ultrametric"),
                   help="Default: ultrametric. Later stages inherit the tree mode.")
    p.add_argument("--original-tree", type=Path, help="Archived tree_100ktips_4ksteps.nwk")
    p.add_argument(
        "--steps", type=int, default=4000, help="Proposal depth (maximum for original)"
    )
    p.add_argument("--tree-seed", type=int)
    p.add_argument("--mc-seed", type=int, default=17)
    p.add_argument("--sample-seed", type=int, default=31)
    p.add_argument("--split-seed", type=int, default=123)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--panels", type=int, default=1)
    p.add_argument(
        "--pairs",
        type=int,
        default=1,
        help="Pairs per observed integer Hamming count per group",
    )
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--validation", type=int, default=10)
    p.add_argument("--root", type=Path, default=HERE / "inputs/PF00069_init.txt")
    p.add_argument(
        "--couplings", type=Path, default=HERE / "inputs/PF00069_reshape.npy"
    )
    a = p.parse_args()
    if a.stage in ("tree", "all"):
        a.tree_mode = a.tree_mode or "ultrametric"
        if a.tree_mode == "original":
            if a.tips not in (None, 100000) or a.steps != 4000 or a.tree_seed is not None:
                p.error("Original is a fixed 100000-tip tree, max 4000 steps, no tree seed")
            a.tips = 100000
            if not a.original_tree or not a.original_tree.is_file() or sha(a.original_tree) != ORIGINAL_SHA:
                p.error("Supply --original-tree with the unmodified archived tree_100ktips_4ksteps.nwk")
        else:
            if a.original_tree:
                p.error("--original-tree requires --tree-mode original")
            a.tips = 256 if a.tips is None else a.tips
            a.tree_seed = 123 if a.tree_seed is None else a.tree_seed
    else:
        if a.original_tree:
            p.error("Supply the source tree only at tree creation")
        settings = a.out / "tree/settings.json"
        if not settings.is_file():
            p.error("Missing tree/settings.json")
        saved = json.loads(settings.read_text())["args"]
        mode = saved.get("tree_mode", "ultrametric")
        if a.tree_mode and a.tree_mode != mode:
            p.error("Requested mode conflicts with previously created tree")
        a.tree_mode = mode
        a.tips, a.steps, a.tree_seed = saved["tips"], saved["steps"], saved["tree_seed"]
    if min(a.block, a.pairs, a.panels, a.steps, a.validation) < 1 or a.tips < 8:
        p.error("Positive sizes, >=8 tips required")
    base = a.out
    for stage in ["tree", "simulate", "sample"]:
        if a.stage not in ["all", stage]:
            continue
        if stage != "tree":
            prior = base / ("tree" if stage == "simulate" else "simulate")
            marker = prior / "complete.json"
            if not marker.exists():
                p.error(f"Missing successful {prior} stage")
            for file, expected in json.loads(marker.read_text()).items():
                if sha(prior / file) != expected:
                    p.error(f"Upstream file changed: {file}")
        target = base / stage
        if target.exists():
            p.error(f"{target} exists. Use a fresh output directory.")
        target.mkdir(parents=True)
        paths = {
            "tree": [a.original_tree] if a.original_tree else [],
            "simulate": [base / "tree/input.nwk", a.root, a.couplings],
            "sample": [
                base / "simulate" / s
                for s in ["attempts.nwk", "accepted.nwk", "all_nodes.fa"]
            ],
        }[stage]
        meta = dict(
            stage=stage,
            args=vars(a),
            command=sys.argv,
            python=platform.python_version(),
            versions={x: version(x) for x in ["numpy", "scipy", "dendropy", "tqdm"]},
            hashes={str(f): sha(f) for f in paths + sorted(HERE.glob("*.py"))},
            alphabet=ALPHABET,
            dynamics="metropolis",
        )
        dump(target / "settings.json", meta)
        if stage == "tree":
            dest = target / "input.nwk"
            if a.tree_mode == "original":
                import shutil
                shutil.copyfile(a.original_tree, dest)
                if sha(dest) != ORIGINAL_SHA:
                    raise ValueError("Archive changed during copying")
            else:
                root = yule.generate_yule_tree_conditioned_on_tips(a.tips, 1.0, a.tree_seed)
                yule.quantize_to_integer_steps_ultrametric(root, a.steps)
                yule.write_newick(root, dest)
                del root
            t = tree(dest)
            stats = audit_depths(t)
            if stats["tips"] != a.tips or stats["max_depth"] != a.steps:
                raise ValueError("Incorrect tree size or maximum depth")
            if a.tree_mode == "original":
                if stats["min_depth"] != 166 or stats["total_proposals"] != 11213841:
                    raise ValueError("Historical tree failed depth audit")
            elif stats["min_depth"] != a.steps:
                raise ValueError("Expected equal proposal depths")
            stats.update(tree_mode=a.tree_mode, raw_clades=list(map(len, groups(t))))
            dump(target / "depths.json", stats)
            print("Tree audit:", stats, flush=True)
            del t
        if stage == "simulate":
            mc.run_tree_simulation(
                str(paths[1]),
                str(paths[0]),
                str(paths[2]),
                ALPHABET,
                a.temperature,
                "metropolis",
                str(target / "tips.fa"),
                str(target / "all_nodes.fa"),
                str(target / "branches.tsv"),
                str(target / "accepted.nwk"),
                str(target / "attempts.nwk"),
                a.mc_seed,
                True,
                5000,
                None,
                None,
            )
        if stage == "sample":
            subsample(base / "simulate", target, a)
        dump(
            target / "complete.json",
            {
                str(f.relative_to(target)): sha(f)
                for f in sorted(target.rglob("*"))
                if f.is_file()
            },
        )


if __name__ == "__main__":
    main()
