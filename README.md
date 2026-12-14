# EvoGen

Train a variational autoencoder on an aligned protein family. Select `--version hyperbolic` for HyperEvoGen or `--version euclidean` for EucEvoGen. The CLI can also load a Lightning checkpoint for sequence generation, evaluation, tree inference, and ancestral sequence reconstruction.

## Install

Use Python 3.10 or newer in a virtual environment on Linux or WSL. Install the project dependencies and build the optional Hamming and r20 extensions with the same Python interpreter.

```bash
python -m pip install -r requirements.txt
(cd metrics/utils && python setup.py build_ext --inplace)
```

The extensions require a C compiler and Python development headers. They are built locally against the installed NumPy. Runs using `--no_test` can skip the native build. For an evaluation run without the extensions, disable `hams`, `loglog`, and `homs` in `metrics/config.yml`.

## Quick verification

From the repo root after building both extensions:
```bash
python -m unittest discover -s tests -v
python examples/smoke.py hyperbolic --evaluate
python examples/smoke.py euclidean --evaluate
```
The smoke scripts create synthetic examples, run one epoch, reload the checkpoint, check 12 named leaves and run both ASR routes. Use a fresh results folder for each invocation. Remove --evaluate to skip compiled metrics. For the tested Python 3.12 Linux CPU package versions, use requirements-smoke-cpu.txt with the PyTorch CPU wheel index as an extra index. This is not the paper environment. On clusters set SLURM_CPUS_PER_TASK for r20; fork support is required. Use CC=gcc LDSHARED="gcc -shared" if your interpreter expects an unavailable clang compiler.

## Train or load a model

Run commands from the repository root. Use `--fasta` for an aligned FASTA or omit it for a Stockholm alignment. To fetch a full Pfam alignment from InterPro, pass the accession as the value of `--train` and add `--pfam`.

```bash
python controller.py --help
python controller.py --version hyperbolic --train alignment.fasta --fasta --no_test
python controller.py --version euclidean --train alignment.fasta --fasta --no_test --no_preproc
```

HyperEvoGen is the default when training. Preprocessing writes the alignment mask and splits to `preprocessing/<dataset>/`. Use `--dataset_name` to set the directory name explicitly. To train both models on the same data, use `--no_preproc` for the second run and keep the dataset name and split ratios the same. The default split is 70% training, 10% validation, and 20% testing.

Training writes checkpoints to `results/checkpoints/<run>/` and learning curves to `results/<run>/plots/`. Use `--output` to change the results directory. The CLI infers the geometry from the checkpoint's run directory when `--version` is omitted.

```bash
python controller.py --load "$CHECKPOINT" --no_test
```

For a Euclidean checkpoint copied outside its original run directory, pass `--version euclidean`. Also supply `--dataset_name` and the original split ratios when an analysis needs the preprocessed splits.

## Training options

Both models train on one device and attempt five Adam updates on each minibatch. Every update uses the VAE loss, covariance loss, and weighted distance loss. Non-finite gradients skip the affected update.

| Option | HyperEvoGen | EucEvoGen |
|---|---|---|
| `--epochs` | 3500 | 2500 |
| `--latent_dim` | 7 | 5 |
| `--batch_size` | 1000 | 400 |
| `--learning_rate` | `2e-5` | `2e-5` |
| `--curvature` | 1.0 | Euclidean geometry |
| `--prior` / `--post` | Riemannian normal / wrapped normal | Standard normal / diagonal Gaussian |
| `--correlation_multiplier` | 1000 | 2 |
| `--num_divergence_strata` | 10 | 0 (shuffled batches) |
| Distance correlation target | Saturation-corrected p-distance | Raw p-distance |

The `--curvature`, `--prior`, and `--post` options apply to HyperEvoGen. To switch between shuffled and divergence-stratified batches, set `--num_divergence_strata` to 0 or a positive integer.

| Shared option | Default |
|---|---|
| `--pdist_threshold` | 0.3 on the fraction of mismatched sites. Set to 0 to disable the cutoff. |
| `--cov_loss_weight` | Batch size × alignment length |
| `--distance_loss_weight` | 1.0 |
| `--vae_updates` | 5 updates on the same minibatch |
| `--max_bad_gradient_updates` | 5 skipped updates before training stops |
| `--debug_anomaly` | Off. Enable to trace non-finite backward operations. |
| `--gap_token` | Unset. Pass 0 to exclude gaps from consensus-divergence stratification. |
| `--sampler_seed` | Random. Set an integer to reproduce batch ordering. |
| `--num_workers` | 2 |

Each training split must contain at least one full minibatch. For smaller datasets, lower `--batch_size`.

## Sequence evaluation

With evaluation enabled, the controller samples model-generated sequences and an independent per-site baseline. Use `metrics/config.yml` to select Hamming, covariance, and higher-order marginal plots. The p-distance plot divides mismatch counts by the actual alignment length. The r20 reference frequencies come from the held-out test alignment. The r20 natural baseline compares training frequencies to those held-out reference frequencies. Target in the other metrics is the test set. The generated and independent alignments are scored against the same reference.

## Tree inference and ASR

```bash
# Infer a latent-distance tree and a Hamming-distance comparison tree.
python controller.py --load model.ckpt --no_test --sequences tips.fasta

# Infer a tree and reconstruct its ancestors in the same run.
python controller.py --load model.ckpt --no_test --sequences tips.fasta --asr

# Reconstruct ancestors on a supplied tree.
python controller.py --load model.ckpt --no_test --sequences tips.fasta --asr --newick tree.nwk
```

The shorter `--asr tips.fasta` form and the `--ancestral_seq_recon` spelling are also supported. Both routes accept labeled FASTA or the plain aligned sequence format used by preprocessing. The model alignment length must match, and all tips are included. Use labeled FASTA when matching a supplied tree by name. The Newick tip names must match the alignment IDs exactly.

Standalone NJ uses Biotite with raw distances. Inferred ASR uses DendroPy by default, including when --asr and --sequences are combined. Override with --nj_backend biotite or --nj_backend dendropy. Hyperbolic ASR retains the legacy unit-ball, maximum-normalized scale before transformation. For other curvatures this differs from standalone inference. The CPU calculation replaces the original CuPy loop and can differ at floating-point precision. The optional legacy GPU helpers still require CuPy. Use `--mixture --mixture_vals SLOPE CUTOFF WINDOW` for the sigmoid mixture, with p-distance cutoff and calibration half-window in units of mismatches per site. `--exponent` applies the exponential transform before mixing or inference. A supplied Newick is used directly, so these distance options apply only when inferring a tree.

HyperEvoGen ASR uses density-aware midpoints and needs the preprocessed training and validation splits to build the reference graph. EucEvoGen decodes the arithmetic midpoint between child embeddings. ASR writes the labeled tree and reconstructed sequences under the run's `asr/` directory.

## Inputs, seeds and provenance

Use aligned proteins with alphabet `-ACDEFGHIKLMNPQRSTVWY`, gap index 0. Both tree metrics count gap differences as mismatches. FASTA IDs are the first whitespace-delimited token; use unique IDs. For legacy plain input without IDs, trees use zero-based row numbers. Preprocessing masks columns at or above the gap threshold and columns with lowercase insertions. Use the same filtered columns and order for inference. Length checks alone cannot detect a reordered mask.

Use `--seed 17` before preprocessing to replay Python, NumPy, Lightning and r20 sampling. An explicit --sampler_seed overrides only batch ordering. Without --seed we use PL_GLOBAL_SEED if set or generate a fresh seed. Optionally require deterministic kernels with --deterministic. Results across hardware, versions and backends can differ. Use separate --output paths for independent runs and distinct dataset names for distinct splits; preprocessed files are shared across outputs.

Each invocation adds a timestamped provenance directory inside the run: CLI arguments, model hparams, effective settings, hashes of available inputs, environment, Git state and, for training, the best monitored checkpoint. Training-time evaluation uses the in-memory final model; load the selected checkpoint explicitly to evaluate it. Named plots and trees can be replaced by subsequent analyses of the same checkpoint. Distance files are recomputed, never trusted by filename alone. Hybrid runs save the raw and scaled matrices, final distances and calibration information under hybrid/. Use --metrics_config FILE to override the evaluation YAML.

## Reproducing an existing analysis

Set CHECKPOINT, TIPS and TREE to your files. The following commands are separate examples. Archive each result before reusing its path.
```bash
python controller.py --load "$CHECKPOINT" --seed 17
python controller.py --load "$CHECKPOINT" --no_test --sequences "$TIPS" --mixture --mixture_vals 10 0.4 0.2
python controller.py --load "$CHECKPOINT" --no_test --asr "$TIPS" --newick "$TREE"
python audit_tree.py "$TIPS" "$TREE"
python audit_tree.py "$TIPS" new.nwk --reference old.nwk --reference-numeric
```
Numeric matching assumes the original FASTA row order. The audit checks names/counts and optionally compares unrooted splits; it does not validate branch lengths, rooting or ancestral states. A supplied Newick must match the tips exactly. Do not combine it with distance flags. ASR labels internal nodes in traversal order and uses the supplied seed node; check rooting before interpreting ancestral sequences.

See RELEASE_CHECKS.md for the original-paper verification procedure. CLI defaults are not a record of historical experiments.
