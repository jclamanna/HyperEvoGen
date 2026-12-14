"""Check leaf counts and identifiers; optionally compare unrooted splits."""
import argparse
from collections import Counter
from pathlib import Path

from Bio import Phylo, SeqIO

def read(path, ids, numeric):
    tree = Phylo.read(path, "newick")
    terminals = tree.get_terminals()
    labels = [x.name for x in terminals]
    expected = list(map(str, range(len(ids)))) if numeric else ids
    missing = list((Counter(expected) - Counter(labels)).elements())
    extra = list((Counter(labels) - Counter(expected)).elements())
    print(f"{path}: {len(labels)} tips; {len(set(labels))} unique; expected {len(ids)}")
    if missing or extra:
        raise SystemExit(f"Missing: {missing[:10]}; extra or duplicate: {extra[:10]}")
    if numeric:
        for tip in terminals:
            tip.name = ids[int(tip.name)]
    return tree


def splits(tree, names):
    result = set()
    for node in tree.get_nonterminals():
        subset = frozenset(t.name for t in node.get_terminals())
        if 1 < len(subset) < len(names)-1:
            result.add(subset if names[0] in subset else frozenset(names)-subset)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fasta", type=Path)
    p.add_argument("newick", type=Path)
    p.add_argument("--numeric", action="store_true", help="Tree uses zero-based FASTA row indices")
    p.add_argument("--reference", type=Path)
    p.add_argument("--reference-numeric", action="store_true")
    args = p.parse_args()
    ids = [r.id for r in SeqIO.parse(args.fasta, "fasta")]
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        p.error("Supply a FASTA with unique nonempty identifiers.")
    tree = read(args.newick, ids, args.numeric)
    if args.reference:
        ref = read(args.reference, ids, args.reference_numeric)
        diff = splits(tree, ids) ^ splits(ref, ids)
        print("Unrooted split symmetric difference (raw RF):", len(diff))
        if diff:
            raise SystemExit(1)
