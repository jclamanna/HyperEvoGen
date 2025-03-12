import argparse
import os
import numpy as np
import subprocess

import seaborn as sns
colors = sns.color_palette('pastel')

import torch
torch.set_float32_matmul_precision('high')

from utils.seqload import loadSeqs
from utils.training import train
from utils.parser import progen_args
from utils.preProcessing import *
import re

from utils.loaderHelpers import *

import yaml

from metrics.Covars import make_covars
from metrics.Hams import plot_hams, plot_hams_loglog
from metrics.r20 import make_r20

def main():
    args = progen_args()

    if args.version == 4.8:
        from ProGenAT_v4_80 import ProGenAT
    else:
        from ProGenAT_v4_96 import ProGenAT

    # Constants
    ALPHA = "-ACDEFGHIKLMNPQRSTVWY"
    SEQ_DEPTH = len(ALPHA)
    ONE_HOT = np.eye(SEQ_DEPTH)
    
    if args.train:
        if "/" in args.train:
            if not os.path.exists(args.train):
                print(f"ERROR: {args.train} is not a valid filepath")
                exit(1)

            msa_file = args.train
            file_name = args.train.split('/')[-1]
            data_name = re.search(r"^[A-Za-z\d]+", file_name)
            data_name = data_name.group(0)
            print(data_name)
        else:
            data_name = args.train
            download_pfam_msa(data_name, alignment_type="full")

            msa_file = f"./data/{data_name}_msa"
            subprocess.run(f"gunzip {msa_file}.gz", shell=True, check=True) #see if there's a way to avoid this
        
        if args.train_ratio + args.val_ratio > 1.0:
            print("ERROR: sum of train and val ratios is greater than 1")
            exit(1)
            
        if not args.no_preproc:
            fasta = makeFasta(msa_file, data_name)
            mask = munge(fasta, data_name)
            filtered = filterMSA(mask, data_name, args.deg_similarity)
        

        train_ratio = args.train_ratio
        val_ratio = args.val_ratio
        test_ratio = 1-train_ratio-val_ratio
        ttv(filtered, data_name, train_ratio, test_ratio, val_ratio)

        train_path = "preprocessing/"+data_name+ "/train_" + data_name + "_split" + str(args.train_ratio)
        val_path = "preprocessing/"+data_name+ "/train_" + data_name + "_split" + str(args.val_ratio)

        # Read the data
        train_seqs = loadSeqs(train_path)[0].astype("int64")
        val_seqs = loadSeqs(val_path)[0].astype("int64")

        print(f"Data shape: {train_seqs.shape} {val_seqs.shape}")
        print(f"Data type: {train_seqs.dtype} {val_seqs.dtype}")
        
        training_results = train(args, data_name, train_seqs, val_seqs, SEQ_DEPTH)
        lightning_model = training_results[0]
        version = training_results[1]

    device = torch.device("cpu")

    if args.load:
        if os.path.exists(args.load):
                lightning_model = ProGenAT.load_from_checkpoint(args.load)
        else:
            print(f"ERROR: File {args.load} does not exist.")
            exit(1)

        results_save_dir = args.load.split('/')

        #Regex to get the model name, train/val ratios, and curvature value from the filename of the model checkpoint
        version = results_save_dir[-2]

        data_name = re.search(r"(?<=ProGenAT-)([A-Za-z\d]+)", results_save_dir[-2])
        data_name = str(data_name.group(0))
        print(data_name)

        curvature = re.search(r"(?<=-Curv)([\d.]+)", results_save_dir[-2])
        curvature = float(curvature.group(0))

        train_ratio = re.search(r"(?<=-TR)([\d.]+)", results_save_dir[-2])
        train_ratio = float(train_ratio.group(0))

        val_ratio = re.search(r"(?<=-VR)([\d.]+)", results_save_dir[-2])
        val_ratio = float(val_ratio.group(0))

        test_ratio = 1-train_ratio-val_ratio

        #Gets path to metric results by removing /checkpoint and checkpoint filename from path 
        del results_save_dir[-3]
        del results_save_dir[-1]
        results_save_dir= '/'.join(results_save_dir)

    lightning_model = lightning_model.to(device=device)
    trained_model = lightning_model.pvae.to(device=device)
    trained_model.eval()
    trained_model.encoder.eval()
    trained_model.decoder.eval()
    lightning_model.eval()

    if not args.no_test:
        train_path = f"./preprocessing/{data_name}/train_{data_name}_split{train_ratio}"
        train_set = loadSeqs(train_path)[0].astype("int64")

        val_path = f"./preprocessing/{data_name}/val_{data_name}_split{val_ratio}"
        val_set = loadSeqs(val_path)[0].astype("int64")

        test_path = f"./preprocessing/{data_name}/test_{data_name}_split{test_ratio}"
        test_set = loadSeqs(test_path)[0].astype("int64")

        if test_set.shape[0] > 10000:
             test_set = test_set[0:10000]

        test_set_len = test_set.shape[0]

        if not train_set.shape[-1] == test_set.shape[-1]:
            print("ERROR: Training and Testing sequences are of different length")
            exit(1)

        seq_len = train_set.shape[-1]
        print(seq_len)

        train_val_seqs_oh = ONE_HOT[np.vstack([train_set, val_set])]

        print("Generating Model Sequences...")
        generate_sequences(test_set_len, ALPHA, results_save_dir, trained_model, train_val_seqs_oh, seq_len, version)

        print("Generating Independent Sequences...")

        sequences = parse_file(test_path)
        frequency_model = create_frequency_model(sequences)
        generate_independent_sequences(frequency_model, test_set_len, results_save_dir)
        
        print("reading config_file: ")
        with open("./metrics/config.yml", 'r') as fp:
            conf = yaml.safe_load(fp)
        seqConfig = conf["seqConfig"]
        metricsConfig = conf["metricsConfig"]
        visConfig = conf["visConfig"]

        metricsConfig["name"] = version

        paths = {} 
        
        paths["out_path"] = f"./results/{version}/plots/"
        paths["vis_path"] = paths["out_path"] + "vis/"
        paths["r20_path"] = paths["out_path"] + "r20/"
        paths["data_path"] = results_save_dir
        paths["bvms_path"] = paths["out_path"] + "bvms/"
        paths["covars_path"] = paths["out_path"] + "covars/"
        paths["train_path"] = train_path
        paths["test_path"] = test_path
        paths["gen_path"]= results_save_dir+f"/gen_{version}"

        print(paths["vis_path"])

        for k,path in paths.items():
            if not os.path.exists(path):
                os.makedirs(path, exist_ok=True)

        trueLabels = []
        for seq in seqConfig:
            if seqConfig[seq]['run_model']:
                trueLabels.append(seq)
        print(trueLabels)

        if metricsConfig['which_vis']['hams']:
            plot_hams(trueLabels,paths,seqConfig,metricsConfig,visConfig)
        if metricsConfig['which_vis']['loglog']:
            plot_hams_loglog(trueLabels,paths,seqConfig,metricsConfig,visConfig)
        if metricsConfig['which_vis']['covars']:
            make_covars(paths, trueLabels,seqConfig, metricsConfig, visConfig)
        if metricsConfig['which_vis']['homs']:
            make_r20(paths, trueLabels, seqConfig, metricsConfig, visConfig)

    if args.sequences:
        if os.path.exists(args.sequences):
                sequences = args.sequences
        else:
            print(f"ERROR: File {args.sequences} does not exist.")
            exit(1)

        pat_save_dir = results_save_dir + "/PatristicDists"
        embed_save_dir = results_save_dir + "/EmbeddingDists"
        ham_save_dir = results_save_dir + "/HammingDists"

        for dir in [pat_save_dir, embed_save_dir, ham_save_dir]:
            if not os.path.exists(dir):
                os.makedirs(dir)

        #results_dir = os.listdir(results_save_dir)
        pat_dir = os.listdir(pat_save_dir)
        embed_dir = os.listdir(embed_save_dir)
        ham_dir = os.listdir(ham_save_dir)
        
        BRANCH_LENGTH = args.branch_length
        TREE_DEPTH = args.tree_depth

        tip_seqs = loadSeqs(sequences)[0].astype("int64")
        
        tip_seqs = tip_seqs[0:10] #remove later
        print(tip_seqs)

        tip_seqs_oh = ONE_HOT[tip_seqs]
        tip_seqs_tensor = torch.from_numpy(tip_seqs_oh).to(device=device, dtype=torch.float32)
        mu = trained_model.embed(tip_seqs_tensor).cpu().detach().numpy()
        print(mu)

        # Neighbor Joining

        hyperbolic = distance_matrix_hyperbolic(mu, curvature)
        pairwise = pairwise_hamming_distance_v2(tip_seqs_oh)
    
        neighbor_joining(hyperbolic, results_save_dir, "neighbor_joining_hyperbolic")
        neighbor_joining(pairwise, results_save_dir, "neighbor_joining_pairwise")

        # if args.pat_dist:
        #     if f"PatDists_BL{BRANCH_LENGTH}MD{TREE_DEPTH}.npy" in pat_dir:
        #         print("Loading Pat Dists...")
        #         patDists = np.load(pat_save_dir+f"/PatDists_BL{BRANCH_LENGTH}MD{TREE_DEPTH}.npy")
        #         print(patDists.shape)
        #         print("Done!")
        #     else:
        #         print("Computing Pat Dists...")
        #         patDists = calculate_tip_distances(TREE_DEPTH,BRANCH_LENGTH)
        #         np.save(pat_save_dir+f"/PatDists_BL{BRANCH_LENGTH}MD{TREE_DEPTH}.npy", patDists)
        #         print("Done!")

        # if args.embed_dist:
        #     if f"EmbeddingDists_BL{BRANCH_LENGTH}MD{TREE_DEPTH}.npy" in embed_dir:
        #         print("Loading Embedding Dists...")
        #         embeddingDistMatrix=np.load(embed_save_dir+f"/EmbeddingDists_BL{BRANCH_LENGTH}MD{TREE_DEPTH}.npy")
        #         print(embeddingDistMatrix.shape)
        #         print("Done!")
        #     else:
        #         print("Computing Embedding Dists...")
        #         embeddingDistMatrix = distance_matrix_hyperbolic(mu, curvature=curvature)
        #         np.save(embed_save_dir+f"/EmbeddingDists_BL{BRANCH_LENGTH}MD{TREE_DEPTH}.npy",embeddingDistMatrix)
        #         print("Done!")

        # if args.ham_dist:
        #     if f"HammingDists_BL{BRANCH_LENGTH}MD{TREE_DEPTH}.npy" in ham_dir:
        #         print("Loading Hamming Dists...")
        #         hammingDistMatrix=np.load(ham_save_dir+f"/HammingDists_BL{BRANCH_LENGTH}MD{TREE_DEPTH}.npy")
        #         print(hammingDistMatrix.shape)
        #         print("Done!")
        #     else:
        #         print("Computing Hamming Dists...")
        #         hammingDistMatrix = pairwise_hamming_distance_v2(tip_seqs_oh)
        #         np.save(ham_save_dir+f"/HammingDists_BL{BRANCH_LENGTH}MD{TREE_DEPTH}.npy",hammingDistMatrix)
        #         print("Done!")

        # if args.pat_dist and args.embed_dist and args.ham_dist:
        #     print("Plotting...")
        #     avgPlot(patDists, embeddingDistMatrix, hammingDistMatrix, results_save_dir+"/plots",f"MatrixCompare-BL{BRANCH_LENGTH}-MD{TREE_DEPTH}")
    


if __name__ == '__main__':
    main()
   