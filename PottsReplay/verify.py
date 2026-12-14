"""Audit one completed run and optionally prepare frozen EvoGen splits."""

import argparse, csv, json, shutil
from pathlib import Path
from pipeline import read, tree, sha, mc


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify(run):
    for stage in ["tree", "simulate", "sample"]:
        d = run / stage
        for name, h in json.loads((d / "complete.json").read_text()).items():
            check(sha(d / name) == h, "File changed: " + name)
    source = read(run / "simulate/all_nodes.fa")
    sets = [read(d / (label + ".fa")) for label in ("train", "validation", "test")]
    rows = [set(x.values()) for x in sets]
    check(
        sum(map(len, sets)) == len(set.union(*rows)),
        "Duplicate sequence in or across splits",
    )
    check(set.union(*rows) == set(read(d / "distinct.fa").values()), "Split coverage")
    for x in sets:
        check(all(source[k] == s for k, s in x.items()), "ID mismatch")
    included = set()
    for panel in sorted(d.glob("panel_*")):
        tips = read(panel / "tips.fa")
        full = read(panel / "all_nodes.fa")
        included.update(tips)
        check(all(sets[2].get(k) == v for k, v in tips.items()), "Panel not held out")
        for name in ["attempts", "accepted"]:
            t = tree(panel / (name + ".nwk"))
            check(
                set(tips) == {mc.get_node_label(x) for x in t.leaf_node_iter()},
                "Tip mismatch",
            )
            check(
                set(full) == {mc.get_node_label(x) for x in t.preorder_node_iter()},
                "Ancestor mismatch",
            )
            check(all(source[k] == s for k, s in full.items()), "Wrong ancestor state")
        ids = set()
        with open(panel / "pairs.tsv") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                a, b = r["a"], r["b"]
                ids.update([a, b])
                check(
                    sum(u != v for u, v in zip(tips[a], tips[b]))
                    == int(r["mismatches"]),
                    "Incorrect pair distance",
                )
        check(set(tips) == ids, "Pair membership mismatch")
    check(included == set(sets[2]), "Test is not union of panels")
    print("Verified train, validation, test:", *[len(s) for s in sets])
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--evogen", type=Path)
    p.add_argument("--name", default="PottsReplay")
    a = p.parse_args()
    d = verify(a.run)
    if a.evogen:
        if not a.name.isalnum() or not (a.evogen / "controller.py").is_file():
            p.error("Expected alphanumeric dataset name and EvoGen root")
        dest = a.evogen / "preprocessing" / a.name
        dest.mkdir(parents=True, exist_ok=False)
        for src, label, ratio in [
            ("train", "train", "0.7"),
            ("validation", "val", "0.1"),
            ("test", "test", "0.2"),
        ]:
            shutil.copyfile(d / (src + ".txt"), dest / f"{label}_{a.name}_split{ratio}")
        print(
            "Staged",
            dest,
            "; suffixes are lookup keys, not actual fractions. Use --no_preproc.",
        )
