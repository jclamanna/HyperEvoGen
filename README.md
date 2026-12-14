# EvoGen

Train a variational autoencoder on an aligned protein family. Select `--version hyperbolic` for HyperEvoGen or `--version euclidean` for EucEvoGen. The CLI can also load a Lightning checkpoint for sequence generation, evaluation, tree inference, and ancestral sequence reconstruction.

## Train or load a model

Run commands from the repository root. Use `--fasta` for an aligned FASTA or omit it for a Stockholm alignment. To fetch a full Pfam alignment from InterPro, pass the accession as the value of `--train` and add `--pfam`.

```bash
python controller.py --help
python controller.py --version hyperbolic --train alignment.fasta --fasta --no_test
python controller.py --version euclidean --train alignment.fasta --fasta --no_test
```

HyperEvoGen is the default when training. Preprocessing writes the alignment mask and splits to `preprocessing/<dataset>/`. Use `--dataset_name` to set the directory name explicitly. To train both models on the same data, use `--no_preproc` for the second run and keep the dataset name and split ratios the same. The default split is 70% training, 10% validation, and 20% testing.

Training writes checkpoints to `results/checkpoints/<run>/` and learning curves to `results/<run>/plots/`. Use `--output` to change the results directory. The CLI infers the geometry from the checkpoint's run directory when `--version` is omitted.

```bash
python controller.py --load results/checkpoints/<run>/<file>.ckpt --no_test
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

## Evaluation and phylogeny

With evaluation enabled, the controller samples model-generated sequences and an independent per-site baseline, then uses `metrics/config.yml` to select Hamming, covariance, and higher-order marginal plots. Hamming and higher-order marginals use the native extensions in `metrics/utils/`. If the bundled binaries do not match the environment, rebuild them from that directory with `python setup.py build_ext --inplace` in an environment with `numpy.distutils` and a C compiler.

Use `--sequences` for neighbor joining and `--ancestral_seq_recon` for ASR. Each model uses distances in its latent geometry. HyperEvoGen reconstructs ancestors using density-aware midpoints, while EucEvoGen decodes the arithmetic midpoint between child embeddings. With ASR, `--newick` supplies an existing tree and the FASTA identifiers must match its leaf labels.
