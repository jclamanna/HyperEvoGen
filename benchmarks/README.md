# Phylogenetic evaluation

From the repository root, Python 3.10+, CPU only:

    python -m pip install -r benchmarks/requirements.txt
    python benchmarks/test_score.py
    python benchmarks/score.py benchmarks/demo.json --out benchmark_demo --proposals 20000

The last command requires the PottsReplay demo. It compares the reference to itself
(plumbing check only) and builds a p-distance NJ baseline. Use a fresh output path.
Test environment: Python 3.12, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0,
Biopython 1.88, DendroPy 5.1.3.

## Real comparisons

Save a JSON list like this in runs.json. Paths resolve relative to that file.

    [
      {
        "run": "panel_01",
        "reference": "kinase/sample/panel_01/accepted.nwk",
        "truth": "kinase/sample/panel_01/all_nodes.fa",
        "trees": {
          "HyperEvoGen": "hyper/asr/dendroPanel1Tree.nwk",
          "EucEvoGen": "euc/asr/dendroPanel1Tree.nwk",
          "IQTREE": "ml/panel1.treefile"
        },
        "ancestors": {
          "HyperEvoGen": "hyper/asr/Panel1_reconSeqs.fa",
          "EucEvoGen": "euc/asr/Panel1_reconSeqs.fa"
        },
        "nj_tips": "kinase/sample/panel_01/tips.fa"
      }
    ]

    python benchmarks/score.py runs.json --out evaluation --seed 7 --proposals 2000000

Replace example filenames. Add one object per panel in fixed order; use consistent
method names. Optional nj_tips builds Biopython NJ (slow on large panels); omit
it to use saved trees. Omit truth and ancestors for tree-only evaluation.
IQ-TREE state tables need conversion to aligned node FASTA before ASR scoring.
Match every tip ID exactly. Supply branch lengths, nonnegative for truth. Choose
accepted moves or attempted proposals deliberately; they differ. Root-sensitive
scores use the tree as written, even for NJ or unrooted inputs. Establish and
report a common rooting policy before interpreting them. Keep tree and ASR labels
paired. Each internal ID including root must be unique within its own tree.
Use identical alignment columns. Gaps count as states.

## Outputs and provenance

Adapted from tree_metrics_five_runs_spearman_trajectory.py (global scores and NJ)
and evogen_paper_outputs.py (depth partitions, multiscale, LTT and MRCA).
The manifest replaces lab paths and checkpoint discovery. This evaluates saved
predictions; it does not reproduce model fitting, figure styling or the historical split.

* scores.csv: unrooted nRF, sampled quartet disagreement, matching split and
  clustering information distances, path difference, Kuhner-Felsenstein distances,
  normalized and raw patristic Spearman. Two million quartet proposals by default;
  discard repeated-tip draws. Same draws per method, seed plus zero-based panel index.
* ami.csv: same and best matching split depth AMI. Exclude reference singleton
  fractions >=0.95. Best-depth is an exploratory maximum.
* multiscale.csv: split recovery by size/length and quartet accuracy by
  internal length/divergence. Bins use one panel's reference and shared draws,
  not pooled search and final samples. Compare bin edges before pooling.
* ltt.csv: lineage counts at branching events after uniform internal edges and
  extended terminal edges, in split depth, not elapsed time.
* mrca.csv (optional): all unordered tip pairs, each tree's own MRCA,
  aligned mismatch fraction by tip p-distance (width 0.05). Root error is
  separate. Pairs sharing ancestors are correlated.
* summary.csv: equal panel weights, sample SD where defined and contributing
  counts. Panels from one simulation are not independent evolutionary replicates.
  settings.json records the manifest, base path and sampling parameters.

## Figures

    python benchmarks/plot.py benchmark_demo
    python benchmarks/score.py benchmarks/demo.json --out new_demo --proposals 20000 --plots

Either command writes plots/benchmark_report.pdf and 300 dpi PNGs under the
results directory. The first command only reads saved tables. No display needed.
ASR pages require mrca.csv. MRCA profiles show all nonempty bins; the macro
score only uses eligible bins. Panel-specific plots are numbered in input order
because the bin boundaries can vary. Shading is sample SD, not a confidence interval.
Identity is a positive control; it is not an inferred method.
