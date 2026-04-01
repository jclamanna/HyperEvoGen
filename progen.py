import argparse
import os
import numpy as np
import subprocess

from matplotlib import pyplot as plt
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
    elif args.version == 4.96:
        from ProGenAT_v4_96 import ProGenAT
    elif args.version == 4.98:
        from ProGenAT_v4_98 import ProGenAT

    # Constants
    ALPHA = "-ACDEFGHIKLMNPQRSTVWY"
    SEQ_DEPTH = len(ALPHA)
    ONE_HOT = np.eye(SEQ_DEPTH)
    
    if args.train:
        if args.pfam:
            data_name = args.train
            download_pfam_msa(data_name, alignment_type="full")
            msa_file = f"./data/{data_name}_msa"
            subprocess.run(f"gunzip {msa_file}.gz", shell=True, check=True)

        else:
            if not os.path.exists(args.train):
                print(f"ERROR: {args.train} is not a valid filepath")
                exit(1)

            msa_file = args.train
            file_name = args.train.split('/')[-1]
            if args.dataset_name:
                data_name = args.dataset_name
            else:
                data_name = re.search(r"^[A-Za-z\d]+", file_name)
                data_name = data_name.group(0)
            print(data_name)
        
        if args.train_ratio + args.val_ratio > 1.0:
            print("ERROR: sum of train and val ratios is greater than 1")
            exit(1)

        train_ratio = args.train_ratio
        val_ratio = args.val_ratio
        test_ratio = round(1-train_ratio-val_ratio, 2)
        
        output_dir = "./preprocessing/" + data_name
        os.makedirs(output_dir, exist_ok=True)

        
        if not args.no_preproc:
            if not args.fasta:
                msa_file = makeFasta(msa_file, data_name)
            threshold = args.gap_threshold if (args.gap_threshold and args.gap_threshold < 100)\
                else 20
            mask = munge(msa_file, data_name, gap_threshold=threshold, sweep_fragments=args.sweep_fragments)
            filtered = filterMSA(mask, data_name, args.deg_similarity)
            ttv(filtered, data_name, train_ratio, test_ratio, val_ratio)
    
        curvature = args.curvature
        lat_dim = args.latent_dim

        train_path = "preprocessing/"+data_name+ "/train_" + data_name + "_split" + str(args.train_ratio)
        val_path = "preprocessing/"+data_name+ "/val_" + data_name + "_split" + str(args.val_ratio)

        # Read the data
        train_seqs = loadSeqs(train_path)[0].astype("int64")
        val_seqs = loadSeqs(val_path)[0].astype("int64")

        print(f"Data shape: {train_seqs.shape} {val_seqs.shape}")
        print(f"Data type: {train_seqs.dtype} {val_seqs.dtype}")
        
        training_results = train(args, data_name, train_seqs, val_seqs, SEQ_DEPTH)
        lightning_model = training_results[0]
        version = training_results[1]

        results_save_dir = f"{args.output}/{version}"

    # device = torch.device("cpu")
    
    if torch.cuda.is_available():
        try:
            torch.cuda.get_device_properties(0)
            device = torch.device("cuda:0")
        except:
            try:
                torch.cuda.get_device_properties(1)
                device = torch.device("cuda:1")
            except:
                device = torch.device("cpu")
    else:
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
        if not args.dataset_name:
            data_name = re.search(r"(?<=ProGenAT-)([A-Za-z\d]+)", version)
            data_name = str(data_name.group(0))
        else:
            data_name = args.dataset_name
        print(data_name)
        
        train_path = "preprocessing/"+data_name+ "/train_" + data_name + "_split" + str(args.train_ratio)
        val_path = "preprocessing/"+data_name+ "/val_" + data_name + "_split" + str(args.val_ratio)

        # Read the data
        train_seqs = loadSeqs(train_path)[0].astype("int64")
        val_seqs = loadSeqs(val_path)[0].astype("int64")

        curvature = re.search(r"(?<=-Curv)([\d.]+)", version)
        curvature = float(curvature.group(0))

        lat_dim = re.search(r"(?<=-LD)([\d.]+)", version)
        lat_dim = int(lat_dim.group(0))

        train_ratio = re.search(r"(?<=-TR)([\d.]+)", version)
        train_ratio = float(train_ratio.group(0))

        val_ratio = re.search(r"(?<=-VR)([\d.]+)", version)
        val_ratio = float(val_ratio.group(0))

        test_ratio = round(1-train_ratio-val_ratio,2)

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

    test_path = f"./preprocessing/{data_name}/test_{data_name}_split{test_ratio}"
    test_set = loadSeqs(test_path)[0].astype("int64")

    if not args.no_test:
        train_path = f"./preprocessing/{data_name}/train_{data_name}_split{train_ratio}"
        train_set = loadSeqs(train_path)[0].astype("int64")

        val_path = f"./preprocessing/{data_name}/val_{data_name}_split{val_ratio}"
        val_set = loadSeqs(val_path)[0].astype("int64")

        if test_set.shape[0] > 10000:
             test_set = test_set[0:10000]

        test_set_len = test_set.shape[0]

        if not train_set.shape[-1] == test_set.shape[-1]:
            print("ERROR: Training and Testing sequences are of different length")
            exit(1)

        seq_len = train_set.shape[-1]
        print(seq_len)

        train_val_seqs_oh = ONE_HOT[np.vstack([train_set, val_set])]
        val_seqs_oh = ONE_HOT[val_set]
        torch_val_seqs = torch.from_numpy(val_seqs_oh).to(device=device, dtype=torch.float32)
        mu = trained_model.encoder(torch_val_seqs).embedding.cpu().detach().numpy()

        fig = plt.figure(figsize=(12,12))
        r = np.max(np.abs(mu))
        counter = 0
        for z1 in range(lat_dim):
            print('Var z{}: {}'.format(z1, np.var(mu[:, z1])))
            for z2 in range(z1+1,lat_dim):
                counter += 1
                fig.add_subplot(lat_dim-1,lat_dim-1,counter)

                plt.scatter(mu[:, z2], mu[:, z1],
                    # c=label,
                    # cmap=DarkBlue
                    )

                plt.xlim(-r,r)
                plt.ylim(-r,r)

                fs = 26
                if lat_dim <= 7:
                    fs *= 2
                if z1 == 0:
                    plt.xlabel('$z_{{{}}}$'.format(z2), fontsize=fs, labelpad=fs/2)
                    plt.gca().xaxis.set_label_position('top')
                if z2 == lat_dim -1:
                    plt.ylabel('$z_{{{}}}$'.format(z1), fontsize=fs)
                    plt.gca().yaxis.set_label_position('right')

                plt.xticks([])
                plt.yticks([])
            counter += z1+1

        plt.subplots_adjust(right=0.92, bottom=0.01, left=0.01, top=0.92)
        
        plt.tight_layout()
        plt.savefig(results_save_dir + f'/plots/LatentSpace-{version}.png')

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
        
        paths["out_path"] = f"{results_save_dir}/plots/"
        paths["vis_path"] = paths["out_path"] + "vis/"
        paths["r20_path"] = paths["out_path"] + "r20/"
        paths["data_path"] = results_save_dir
        paths["bvms_path"] = paths["out_path"] + "bvms/"
        paths["covars_path"] = paths["out_path"] + "covars/"
        paths["train_path"] = train_path
        paths["test_path"] = test_path
        paths["gen_path"] = results_save_dir+f"/gen_{version}"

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

    if args.ancestral_seq_recon:
        os.makedirs(results_save_dir+"/asr",exist_ok=True)
        os.makedirs(results_save_dir+"/asr/dendroDmats",exist_ok=True)
        os.makedirs(results_save_dir+"/asr/otherDmats",exist_ok=True)
        
        DENSITY_K_GRAPH = 40
        DENSITY_K_CAND = 400
        DENSITY_BETA = 1.0
        DENSITY_K = 50
        ATTACH_K = 20


        SAMPLING_NAME = args.ancestral_seq_recon.split("/")[-1].split(".")[0]
        sequences, labels, tip_dict = load_fasta(args.ancestral_seq_recon, ALPHA)
        SEQ_LEN = len(sequences[0])       
        both = np.concatenate([train_seqs,val_seqs,sequences], axis=0)
        both_oh = ONE_HOT[both]
        both_tensor = torch.from_numpy(both_oh).to(device=device, dtype=torch.float32)
        mu_both = trained_model.encoder(both_tensor).embedding.cpu().detach().numpy()

        cache = build_density_graph_cache(
            Z_ref=mu_both,
            trained_model=trained_model,
            curvature=curvature,
            k_graph=DENSITY_K_GRAPH,
            k_candidates=DENSITY_K_CAND,
            beta=DENSITY_BETA,
            density_k=DENSITY_K,
            device=device,
        )
        tip_seqs_oh = ONE_HOT[sequences]
        tips_tensor = torch.from_numpy(tip_seqs_oh).to(device=device, dtype=torch.float32)
        mu = trained_model.encoder(tips_tensor).embedding.cpu().detach().numpy()

        distance_matrix_e, distance_matrix_h = get_or_compute_distance_matrices(mu,tip_seqs_oh,curvature,SAMPLING_NAME, results_save_dir+"/asr/otherDmats")
        if args.mixture:
            if args.exponent:
                distance_matrix_e = np.exp(distance_matrix_e)
            distance_matrix, a = compute_hybrid_distance_matrix(distance_matrix_h,distance_matrix_e,SEQ_LEN,
                                                            a=args.mixture_vals[0],b=args.mixture_vals[1],window=args.mixture_vals[2])
        else:
            distance_matrix = distance_matrix_e
        
        np.savetxt(f"{results_save_dir}/asr/dendroDmats/dmat{SAMPLING_NAME}.csv", distance_matrix, delimiter=",")
        
        taxon_namespace = dendropy.TaxonNamespace(labels)
        
        if args.newick:
            generated_tree = dendropy.Tree.get(path=args.newick, schema="newick", preserve_underscores = True, taxon_namespace=taxon_namespace)
        else:
            tip_seqs_oh = ONE_HOT[sequences]
            tip_seqs_tensor = torch.from_numpy(tip_seqs_oh).to(device=device, dtype=torch.float32)
            mu = trained_model.encoder(tip_seqs_tensor).embedding.cpu().detach().numpy()

            distance_matrix_e, distance_matrix_h = get_or_compute_distance_matrices(mu,tip_seqs_oh,curvature,SAMPLING_NAME, results_save_dir+"/asr/otherDmats")
            if args.exponent:
                distance_matrix_e = np.exp(distance_matrix_e)
            distance_matrix, a = compute_hybrid_distance_matrix(distance_matrix_h,distance_matrix_e,SEQ_LEN, a=args.mixture[0],b=args.mixture[1],window=args.mixture[2])
            np.savetxt(f"{results_save_dir}/asr/dendroDmats/dmat{SAMPLING_NAME}.csv", distance_matrix, delimiter=",")
            generated_tree = construct_dendropy_tree(taxon_namespace, results_save_dir+"/asr/dendroDmats", SAMPLING_NAME)

        for idx, node in enumerate(generated_tree.internal_nodes()):
                node.label = f"Internal_{idx}"
                node.write_label = True

        generated_tree.write(path=f"{results_save_dir}/asr/dendro{SAMPLING_NAME}Tree.nwk", schema="newick",
                            suppress_rooting=True,
                            suppress_annotations=True,
                            unquoted_underscores=True,
                            suppress_internal_node_labels=False,
                            suppress_leaf_node_labels=False)
        
        attach_sequences_by_name(generated_tree,tip_dict,"original_sequence")
        generated_tree = reconstruct_nj(
            tree=generated_tree,
            ONE_HOT=ONE_HOT,
            alpha=ALPHA,
            trained_model=trained_model,
            device=device,
            cache=cache,
            attach_k=ATTACH_K,
        )
        save_annotated_sequences_to_fasta(generated_tree,"reconstructed_sequence", f"{results_save_dir}/asr/{SAMPLING_NAME}_reconSeqs.fa")


if __name__ == '__main__':
    main()
   
