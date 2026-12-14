"""Score existing trees; run from any directory with Python 3.10+."""

import argparse
import csv
import json
import re
from pathlib import Path

import dendropy
import numpy as np
from Bio import SeqIO
from scipy.spatial.distance import pdist
import metrics as m


def read_nodes(path, fasta, observed=None):
    tree = dendropy.Tree.get(
        path=str(path),
        schema="newick",
        rooting="force-rooted",
        preserve_underscores=True,
    )
    records = SeqIO.to_dict(SeqIO.parse(str(fasta), "fasta"))
    ids = [n.label for n in tree.internal_nodes()]
    tips = {n.taxon.label for n in tree.leaf_node_iter()}
    if not all(ids) or len(set(ids)) != len(ids) or tips.intersection(ids):
        raise ValueError(f"{path}: ASR needs unique internal labels distinct from tips")
    seqs = {}
    for node in tree.preorder_node_iter():
        key = node.taxon.label if node.is_leaf() else node.label
        if observed is not None and node.is_leaf():
            seqs[node] = observed[key]
            if key in records and str(records[key].seq).upper() != observed[key]:
                raise ValueError(f"{fasta}: conflicting tip {key}")
        elif key in records:
            seqs[node] = str(records[key].seq).upper()
        else:
            raise ValueError(f"{fasta}: missing {key}")
    return tree, seqs


def score_asr(run, gt, truth, path, prediction):
    ref, seqs = read_nodes(gt, truth)
    tips = {n.taxon.label: s for n, s in seqs.items() if n.is_leaf()}
    tree, inferred = read_nodes(path, prediction, tips)
    lengths = {len(x) for x in [*seqs.values(), *inferred.values()]}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("Expected matching aligned sequence lengths")
    labels = sorted(tips)
    index = m.lca_index(ref, labels)
    pairs = np.column_stack(np.triu_indices(len(labels), 1))

    def encode(strings):
        return np.stack(
            [np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in strings]
        )

    sample = dict(
        mrca_pairs=pairs,
        mrca_gt_ids=m.pair_lcas(index, pairs),
        tip_divergence=pdist(encode(tips[k] for k in labels), "hamming"),
    )
    ctx = dict(
        run=run,
        labels=labels,
        sequence_length=lengths.pop(),
        final=sample,
        mrca_gt_sequences=encode(seqs[n] for n in index["nodes"]),
    )
    return m.mrca_scores(tree, ctx, "final", sequences=inferred)


def table(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--proposals", type=int, default=m.QSAMPLE)
    ap.add_argument("--plots", action="store_true", help="Write PNGs and PDF after scoring")
    args = ap.parse_args()
    runs = json.loads(args.manifest.read_text())
    if not runs or args.proposals < 1:
        ap.error("Need runs and positive proposals")
    args.out.mkdir(parents=True, exist_ok=False)

    def resolve(name):
        return (args.manifest.resolve().parent / name).resolve()

    tables = {k: [] for k in ["scores", "ami", "multiscale", "mrca", "ltt", "summary"]}
    for i, case in enumerate(runs):
        run = case["run"]
        if not re.fullmatch("[A-Za-z0-9_.-]+", run) or run in [
            r["run"] for r in runs[:i]
        ]:
            raise ValueError("Use distinct simple run names")
        gt = resolve(case["reference"])
        methods = case.get("trees", {})
        paths = {k: resolve(v) for k, v in methods.items()}
        if case.get("nj_tips"):
            if "pNJ" in paths:
                raise ValueError("pNJ reserved for generated baseline")
            paths["pNJ"] = args.out / f"{run}_pNJ.nwk"
            m.build_p_distance_tree(resolve(case["nj_tips"]), paths["pNJ"])
        preds = case.get("ancestors", {})
        if not paths or "reference" in paths or set(preds) - set(paths):
            raise ValueError("Check tree names and ancestor mappings")
        rows = m.evaluate_run(run, gt, paths, args.seed + i, args.proposals)
        for name, path in {"reference": gt, **paths}.items():
            times, counts = m.ltt_curve(path.read_text())
            tables["ltt"].extend(
                dict(run=run, method=name, depth=t, lineages=c)
                for t, c in zip(times, counts)
            )
        for row in rows:
            name = row["method"]
            if name in preds:
                row.update(
                    score_asr(
                        run,
                        gt,
                        resolve(case["truth"]),
                        paths[name],
                        resolve(preds[name]),
                    )
                )
            for key, target in [
                ("_ami_rows", "ami"),
                ("_multiscale_rows", "multiscale"),
                ("_mrca_profile", "mrca"),
            ]:
                tables[target].extend(dict(method=name, **x) for x in row.pop(key, []))
            tables["scores"].append(row)
    for method in sorted({r["method"] for r in tables["scores"]}):
        for key in (
            *m.METRIC_COLUMNS,
            "Spearman_raw",
            "AMI_same_depth",
            "AMI_best_depth",
            "MRCA_error",
            "MRCA_root_error",
            "MRCA_accuracy",
            "MRCA_divergence_macro",
        ):
            v = [
                r[key]
                for r in tables["scores"]
                if r["method"] == method and r.get(key) is not None
            ]
            if v:
                tables["summary"].append(
                    dict(
                        method=method,
                        metric=key,
                        n=len(v),
                        mean=np.mean(v),
                        sd=np.std(v, ddof=1) if len(v) > 1 else None,
                    )
                )
    for name, rows in tables.items():
        table(args.out / (name + ".csv"), rows)
    (args.out / "settings.json").write_text(
        json.dumps(
            dict(
                runs=runs,
                base=str(args.manifest.resolve().parent),
                seed=args.seed,
                proposals=args.proposals,
            ),
            indent=2,
        )
    )

    if args.plots:
        from plot import render
        render(args.out)


if __name__ == "__main__":
    main()
