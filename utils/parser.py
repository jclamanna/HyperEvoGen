import argparse

def progen_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--version", type=float, choices=[4.8, 4.96, 4.98], default=4.98,
                    help="Choose between model version 4.8,4.96,4.98")
    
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
                    help="Specify path to a file of sequences to pass to model training")
    
    parser.add_argument("--sweep_fragments", action="store_true",
                    help="Attempt to sweep fragmentary sequences before munging columns by gap %. Assumes hmmer alignment and lowercase on insertions.")
    
    parser.add_argument("-gap", "--gap_threshold", type=int, default=20,
                    help="Specify the maximum percentage of gaps allowed for a column to be passed through preprocessing")
    
    parser.add_argument("-tr", "--train_ratio", type=float, default=0.7,
                    help="Specify the ratio of how much of the data will be used for training.")
    
    parser.add_argument("-vr", "--val_ratio", type=float, default=0.1,
                    help="Specify the ratio of how much of the data will be used for validation.")
    
    parser.add_argument("-ds", "--deg_similarity", type=float, default=0.2,
                    help="Specify the degree of similarity for filtering")

    # Initialize Hyperparameters
    parser.add_argument("-e", "--epochs", type=int, default=3500,
                    help="Specify the number of training epochs")
    
    parser.add_argument("--prior", default='riemannian_normal',
                    help="Specify the prior")
    parser.add_argument("--post", default='wrapped_normal',
                    help="Specify the post")
    
    parser.add_argument("-c", "--curvature", type=float, default=1.0,
                    help="Specify the curvature")
    
    parser.add_argument("-lr", "--learning_rate", type=float, default=2e-5,
                    help="Specify the learning rate")
        
    parser.add_argument("-ld", "--latent_dim", type=int, default=5,
                    help="Specify the dimension of the latent space")
    
    parser.add_argument("-bs", "--batch_size", type=int, default=400,
                    help="Specify the batch size")
    
    parser.add_argument("-dt", "--pdist_threshold", type=float, default=0.3,
                    help="For v4.98 only, specify the distance cuttoff for the correlation loss")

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
    parser.add_argument("-asr", "--ancestral_seq_recon", type=str,default=None, 
                        help='Path for fasta containing tip sequences for ancestral sequence reconstruction.')
    
    parser.add_argument("-nwk", "--newick", type=str,default=None, 
                        help='Path for Newick file containing tree to run ancestral sequence reconstruction along.')
    
    parser.add_argument("-exp","--exponent", action="store_true",
                        help='Apply the exponential function to the embedding distances when running ASR')
    
    parser.add_argument("-m", "--mixture", action="store_true", help="Enable the mixture model")

    parser.add_argument("-m_val", "--mixture_vals", nargs="*", type=float, default=[10,0.4,0.2],
    help="Tweak the mixture between hamming and embedding distance. Mixture is created using a" \
    "sigmoid. You may provide: a b window ; where a is the slope of the sigmoid cutoff," \
    " b is the p-dist mixture cutoff, and the window refers to size of the of the window around" \
    "the cuttoff to average over and scale the distances by."
)
    return parser.parse_args()