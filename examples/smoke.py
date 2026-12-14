"""Run from the repo root. A tiny synthetic end-to-end check, not a benchmark."""
import argparse
from pathlib import Path
import random
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("version", choices=("hyperbolic", "euclidean"))
parser.add_argument("--evaluate", action="store_true")
args = parser.parse_args()
name = "Smoke" + args.version
out = Path("results") / name
out.mkdir(parents=True, exist_ok=False)
rng = random.Random(17)
records = [f">Seq_{i:03d} example\n" + "".join(rng.choices("ACDEFGHIKLMNPQRSTVWY", k=16)) + "\n"
           for i in range(100)]
alignment = out / "alignment.fa"
alignment.write_text("".join(records))
tips = out / "tips.fa"
tips.write_text("".join(records[:12]))


def run(*options):
    subprocess.run([sys.executable, "controller.py", "--version", args.version,
                    "--seed", "17", "--output", out, *options], check=True)


run("--train", alignment, "--dataset_name", name, "--fasta", "--no_test",
    "--batch_size", "16", "--epochs", "1", "--latent_dim", "5", "--num_workers", "0")
ckpt, = (out / "checkpoints").rglob("*.ckpt")
run("--load", ckpt, "--no_test", "--sequences", tips, "--mixture", "--mixture_vals", "10", "0.4", "0.6")
tree, = out.glob("*/NeighborJoining/neighbor_joining_" + args.version + ".nwk")
from Bio import Phylo
assert sorted(t.name for t in Phylo.read(tree, "newick").get_terminals()) == [
    f"Seq_{i:03d}" for i in range(12)]
run("--load", ckpt, "--no_test", "--asr", tips)
from Bio import SeqIO
ancestors, = out.glob("*/asr/*_reconSeqs.fa")
assert len(list(SeqIO.parse(ancestors, "fasta"))) == 11
ancestors.rename(ancestors.with_name("native.fa"))
run("--load", ckpt, "--no_test", "--asr", tips, "--newick", tree)
assert len(list(SeqIO.parse(ancestors, "fasta"))) == len(Phylo.read(tree, "newick").get_nonterminals())
if args.evaluate:
    import yaml
    config = yaml.safe_load(Path("metrics/config.yml").read_text())
    config["metricsConfig"].update(r20_pss="4", r20_end="3")
    config_path = out / "smoke.yml"
    config_path.write_text(yaml.safe_dump(config))
    run("--load", ckpt, "--metrics_config", config_path)
