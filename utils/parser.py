import argparse
from pathlib import Path

from utils.model_selection import MODEL_NAMES


VERSION_DEFAULTS = {
    "hyperbolic": dict(epochs=3500, latent_dim=7, batch_size=1000,
                       correlation_multiplier=1000.0, num_divergence_strata=10),
    "euclidean": dict(epochs=2500, latent_dim=5, batch_size=400,
                      correlation_multiplier=2.0, num_divergence_strata=0),
}

def hyperevogen_args():
    parser = argparse.ArgumentParser(description="Train or run EvoGen on aligned protein sequences.")
    parser.add_argument("-v", "--version", choices=MODEL_NAMES,
                        help="Latent geometry. Defaults to hyperbolic for training or infers it from a standard checkpoint path.")

    parser.add_argument("-o", "--output", default='./results',
                    help="Specify a path to a folder in which the outputs of model training will go. Creates a results folder in current dir by default.")

    # Mutually exclusive behavior: load or train model 
    group = parser.add_mutually_exclusive_group(required=True)

    group.add_argument("-l", "--load",  default=False, 
                       help="Loads a trained model checkpoint at specified path.")

    group.add_argument("-t", "--train", default=False, 
                         help="Train a new model by providing a path to an interpro alignment file.")
    
    parser.add_argument("--fasta", action="store_true",
                        help="Fasta format training set, skips Stockholm -> Fasta format conversion")

    parser.add_argument("--pfam", action="store_true",
                        help="Flags that training data should be directly downloaded from pfam")

    parser.add_argument("--no_preproc", action="store_true", 
                    help="Disable preprocessing.")
    
    parser.add_argument("--dataset_name", type=str, 
                    help="Set dataset name. Good to avoid conflicts when trying different training params.")
    
    parser.add_argument("--no_test", action="store_true", 
                    help="Skip testing step.")
    
    parser.add_argument("-s", "--sequences", default=False,
                    help="Infer trees for the aligned tips in a FASTA or plain sequence file.")
    
    parser.add_argument("--sweep_fragments", action="store_true",
                        help="Filter likely fragments before masking columns by gap percentage. Assumes lowercase insertions.")
    
    parser.add_argument("-gap", "--gap_threshold", type=int, default=20,
                    help="Specify the maximum percentage of gaps allowed for a column to be passed through preprocessing")
    
    parser.add_argument("-tr", "--train_ratio", type=float, default=0.7,
                    help="Specify the ratio of how much of the data will be used for training.")
    
    parser.add_argument("-vr", "--val_ratio", type=float, default=0.1,
                    help="Specify the ratio of how much of the data will be used for validation.")
    
    parser.add_argument("-ds", "--deg_similarity", type=float, default=0.2,
                    help="Specify the degree of similarity for filtering")

    # Initialize Hyperparameters
    parser.add_argument("-e", "--epochs", type=int,
                    help="Specify the number of training epochs")
    
    parser.add_argument("--prior", default='riemannian_normal',
                    help="Hyperbolic prior distribution")
    parser.add_argument("--post", default='wrapped_normal',
                    help="Hyperbolic posterior distribution")
    
    parser.add_argument("-c", "--curvature", type=float, default=1.0,
                    help="Hyperbolic curvature")
    
    parser.add_argument("-lr", "--learning_rate", type=float, default=2e-5,
                    help="Specify the learning rate")
        
    parser.add_argument("-ld", "--latent_dim", type=int,
                    help="Specify the dimension of the latent space")
    
    parser.add_argument("-bs", "--batch_size", type=int,
                    help="Specify the batch size")
    
    parser.add_argument("-dt", "--pdist_threshold", type=float, default=0.3,
                    help="Raw p-distance cutoff for the correlation loss (0 disables the cutoff).")

    parser.add_argument("--cov_loss_weight", type=float,
                        help="Covariance loss weight. Defaults to batch size times alignment length.")
    parser.add_argument("--distance_loss_weight", type=float, default=1.0,
                        help="Weight of the latent distance objective (default 1.0).")
    parser.add_argument("--correlation_multiplier", type=float,
                        help="Magnitude of the negative Pearson term (hyperbolic: 1000, euclidean: 2).")
    parser.add_argument("--vae_updates", type=int, default=5,
                        help="VAE optimizer updates per training minibatch (default 5).")
    parser.add_argument("--max_bad_gradient_updates", type=int, default=5,
                        help="Stop training after this many skipped non-finite gradient updates (default 5).")
    parser.add_argument("--debug_anomaly", action="store_true",
                        help="Raise on invalid backward operations with a PyTorch traceback.")
    parser.add_argument("--num_divergence_strata", type=int,
                        help="Number of consensus-divergence strata (hyperbolic: 10, euclidean: 0 for shuffled batches).")
    parser.add_argument("--gap_token", type=int, choices=[0],
                        help="Pass 0 to ignore gaps when computing consensus divergence. Gaps count by default.")
    parser.add_argument("--sampler_seed", type=int,
                        help="Seed for training batch order. Defaults to a random seed.")
    parser.add_argument("--num_workers", type=int, default=2,
                        help="Number of data loading workers (default 2).")

    parser.add_argument("-pd", "--pat_dist", action="store_true", 
                    help="Calculate patristic distances")
    
    parser.add_argument("-ed", "--embed_dist", action="store_true", 
                    help="Calculate embedding distances")
    
    parser.add_argument("-hd", "--ham_dist", action="store_true", 
                    help="Calculate hamming distances")
    
    parser.add_argument("-bl", "--branch_length", type=int, default=10,
                    help="Specify the branch length for metrics calculation")
    
    parser.add_argument("-td", "--tree_depth", type=int, default=4,
                    help="Specify the tree depth for metrics calculation")
    
    #ASR
    parser.add_argument("-asr", "--asr", "--ancestral_seq_recon", dest="ancestral_seq_recon",
                        nargs="?", const=True, metavar="TIPS",
                        help="Reconstruct ancestors for --sequences, or supply an alignment directly.")
    
    parser.add_argument("-nwk", "--newick", type=str,default=None, 
                        help='Path for Newick file containing tree to run ancestral sequence reconstruction along.')
    
    parser.add_argument("-exp","--exponent", action="store_true",
                        help="Exponentiate latent distances before tree inference.")
    
    parser.add_argument("-m", "--mixture", action="store_true",
                        help="Mix p-distances with latent distances before tree inference.")

    parser.add_argument("-m_val", "--mixture_vals", nargs=3, type=float, default=[10, 0.4, 0.2],
                        metavar=("SLOPE", "CUTOFF", "WINDOW"),
                        help="Sigmoid slope, p-distance cutoff, and calibration half-window (default 10 0.4 0.2).")
    parser.add_argument("--nj_backend", choices=["biotite", "dendropy"],
                        help="Default: DendroPy for ASR, Biotite otherwise.")
    parser.add_argument("--seed", type=int, help="Seed preprocessing, training, generation and r20.")
    parser.add_argument("--deterministic", action="store_true", help="Require deterministic PyTorch kernels.")
    parser.add_argument("--metrics_config", default="metrics/config.yml")
    args = parser.parse_args()
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if args.newick and (args.exponent or args.mixture or args.nj_backend):
        parser.error("Distance options cannot modify a supplied tree")
    if args.ancestral_seq_recon is True:
        if not args.sequences:
            parser.error("--asr requires a tip alignment or --sequences TIPS")
        args.ancestral_seq_recon = args.sequences
    elif args.ancestral_seq_recon and args.sequences:
        if Path(args.ancestral_seq_recon).resolve() != Path(args.sequences).resolve():
            parser.error("--asr and --sequences must use the same tip alignment")
    if args.newick and not args.ancestral_seq_recon:
        parser.error("--newick requires --asr")
    if args.load:
        run_name = Path(args.load).parent.name
        checkpoint_version = next(
            (version for version, name in MODEL_NAMES.items() if run_name.startswith(f"{name}-")),
            None,
        )
        if checkpoint_version and args.version and args.version != checkpoint_version:
            parser.error(f"Checkpoint directory indicates --version {checkpoint_version}")
        args.version = args.version or checkpoint_version
    args.version = args.version or "hyperbolic"
    for key, default in VERSION_DEFAULTS[args.version].items():
        if getattr(args, key) is None:
            setattr(args, key, default)

    if args.train and args.batch_size < 2:
        parser.error("--batch_size must be at least 2 for training")
    if min(args.vae_updates, args.max_bad_gradient_updates) < 1:
        parser.error("--vae_updates and --max_bad_gradient_updates must be positive")
    if min(args.num_workers, args.num_divergence_strata) < 0 or (args.sampler_seed is not None and args.sampler_seed < 0):
        parser.error("--num_workers, --num_divergence_strata, and --sampler_seed must be nonnegative")
    return args
