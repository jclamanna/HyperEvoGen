import os
import re
import subprocess
from pathlib import Path

from utils.model_selection import MODEL_NAMES, get_model_class
from utils.parser import hyperevogen_args


def main():
    args = hyperevogen_args()
    model_name = MODEL_NAMES[args.version]
    is_hyperbolic = args.version == "hyperbolic"

    import numpy as np
    import torch

    from utils.seqload import loadSeqs
    from utils.provenance import manifest, dump
    import pytorch_lightning as L
    import secrets

    if args.seed is None:
        args.seed = int(os.environ.get("PL_GLOBAL_SEED", secrets.randbits(32)))
    L.seed_everything(args.seed, workers=True)
    if args.sampler_seed is None:
        args.sampler_seed = args.seed
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    inputs = dict(checkpoint=args.load, tips=args.ancestral_seq_recon or args.sequences,
                  tree=args.newick, metrics=args.metrics_config if not args.no_test else None)
    args.nj_backend = args.nj_backend or ("dendropy" if args.ancestral_seq_recon else "biotite")

    torch.set_float32_matmul_precision('high')

    # Constants
    ALPHA = "-ACDEFGHIKLMNPQRSTVWY"
    SEQ_DEPTH = len(ALPHA)
    ONE_HOT = np.eye(SEQ_DEPTH)
    
    if args.train:
        from utils.training import train

        if args.pfam:
            from utils.loaderHelpers import download_pfam_msa

            data_name = args.train
            os.makedirs("./data", exist_ok=True)
            download_pfam_msa(data_name, alignment_type="full")
            msa_file = f"./data/{data_name}_msa"
            subprocess.run(["gunzip", f"{msa_file}.gz"], check=True)

        else:
            if not os.path.exists(args.train):
                print(f"ERROR: {args.train} is not a valid filepath")
                exit(1)

            msa_file = args.train
            file_name = args.train.split('/')[-1]
            if args.dataset_name:
                data_name = args.dataset_name
            else:
                dataset_prefix = re.match(r"[A-Za-z\d]+", file_name)
                data_name = dataset_prefix.group(0) if dataset_prefix else Path(file_name).stem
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
            from utils.preProcessing import filterMSA, makeFasta, munge, ttv

            if not args.fasta:
                msa_file = makeFasta(msa_file, data_name)
            threshold = args.gap_threshold if (args.gap_threshold and args.gap_threshold < 100)\
                else 20
            mask = munge(msa_file, data_name, gap_threshold=threshold, sweep_fragments=args.sweep_fragments)
            filtered = filterMSA(mask, data_name, args.deg_similarity)
            ttv(filtered, data_name, train_ratio, test_ratio, val_ratio)
    
        curvature = args.curvature if is_hyperbolic else None
        lat_dim = args.latent_dim

        train_path = "preprocessing/"+data_name+ "/train_" + data_name + "_split" + str(args.train_ratio)
        val_path = "preprocessing/"+data_name+ "/val_" + data_name + "_split" + str(args.val_ratio)

        # Read the data
        train_seqs = loadSeqs(train_path)[0].astype("int64")
        val_seqs = loadSeqs(val_path)[0].astype("int64")

        print(f"Data shape: {train_seqs.shape} {val_seqs.shape}")
        print(f"Data type: {train_seqs.dtype} {val_seqs.dtype}")
        
        inputs.update(source=msa_file, train=train_path, validation=val_path,
                      test=f"{output_dir}/test_{data_name}_split{test_ratio}")
        training_results = train(args, data_name, train_seqs, val_seqs, SEQ_DEPTH, inputs)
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
        checkpoint = Path(args.load)
        if not checkpoint.is_file():
            print(f"ERROR: File {args.load} does not exist.")
            exit(1)

        model_class = get_model_class(args.version)
        lightning_model = model_class.load_from_checkpoint(checkpoint, map_location="cpu")
        curvature = lightning_model.hparams.curvature if is_hyperbolic else None
        lat_dim = lightning_model.hparams.latent_dim
        run_match = re.match(rf"{model_name}-(.+)-E\d+-TR(.+?)-VR(.+?)-(?:Curv|LD)", checkpoint.parent.name)
        train_ratio, val_ratio = args.train_ratio, args.val_ratio
        data_name = args.dataset_name
        if run_match:
            run_dataset, run_train, run_val = run_match.groups()
            data_name = data_name or run_dataset
            train_ratio, val_ratio = float(run_train), float(run_val)

        if run_match and checkpoint.parent.parent.name == "checkpoints":
            version = checkpoint.parent.name
            results_save_dir = str(checkpoint.parent.parent.parent / version)
        else:
            version = checkpoint.stem
            results_save_dir = str(Path(args.output) / version)

        if not args.no_test or (is_hyperbolic and args.ancestral_seq_recon):
            if not data_name:
                raise SystemExit("Use --dataset_name to find splits for this checkpoint.")
            train_path = f"preprocessing/{data_name}/train_{data_name}_split{train_ratio}"
            val_path = f"preprocessing/{data_name}/val_{data_name}_split{val_ratio}"
            train_seqs = loadSeqs(train_path)[0].astype("int64")
            val_seqs = loadSeqs(val_path)[0].astype("int64")

            inputs.update(train=train_path, validation=val_path,
                          test=f"preprocessing/{data_name}/test_{data_name}_split{round(1-train_ratio-val_ratio, 2)}")
        manifest(results_save_dir, args, lightning_model, inputs,
                 dataset=data_name, train_ratio=train_ratio, val_ratio=val_ratio)

    lightning_model = lightning_model.to(device=device).eval()
    trained_model = lightning_model.vae

    if not args.no_test:
        import yaml
        from matplotlib import pyplot as plt

        from utils.loaderHelpers import (
            create_frequency_model,
            generate_independent_sequences,
            generate_sequences,
            parse_file,
        )

        train_set = train_seqs
        val_set = val_seqs
        test_ratio = round(1 - train_ratio - val_ratio, 2)
        test_path = f"./preprocessing/{data_name}/test_{data_name}_split{test_ratio}"
        test_set = loadSeqs(test_path)[0].astype("int64")
        os.makedirs(f"{results_save_dir}/plots", exist_ok=True)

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
        with open(args.metrics_config, 'r') as fp:
            conf = yaml.safe_load(fp)
        seqConfig = conf["seqConfig"]
        metricsConfig = conf["metricsConfig"]
        visConfig = conf["visConfig"]

        metricsConfig["name"] = version
        metricsConfig["seed"] = args.seed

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

        for key in ("vis_path", "r20_path", "bvms_path", "covars_path"):
            os.makedirs(paths[key], exist_ok=True)

        trueLabels = [
            label for label, config in seqConfig.items()
            if config['run_model'] and (label == model_name or label not in MODEL_NAMES.values())
        ]
        print(trueLabels)

        from metrics.sequence_paths import sequence_path
        for label in trueLabels:
            if loadSeqs(str(sequence_path(label, paths)))[0].shape[1] != seq_len:
                raise ValueError(f"{label} alignment does not match {seq_len} columns")

        if metricsConfig['which_vis']['hams'] or metricsConfig['which_vis']['loglog']:
            from metrics.Hams import plot_hams, plot_hams_loglog

        if metricsConfig['which_vis']['hams']:
            plot_hams(trueLabels,paths,seqConfig,metricsConfig,visConfig)
        if metricsConfig['which_vis']['loglog']:
            plot_hams_loglog(trueLabels,paths,seqConfig,metricsConfig,visConfig)
        if metricsConfig['which_vis']['covars']:
            from metrics.Covars import make_covars

            make_covars(paths, trueLabels,seqConfig, metricsConfig, visConfig)
        if metricsConfig['which_vis']['homs']:
            from metrics.r20 import make_r20

            make_r20(paths, trueLabels, seqConfig, metricsConfig, visConfig)

    if args.sequences or args.ancestral_seq_recon:
        from utils.tree_inference import (
            distance_matrices,
            embed_alignment,
            infer_neighbor_joining,
            inference_distances,
            load_tip_alignment,
            read_asr_tree,
            save_neighbor_joining,
        )

        tip_path = args.ancestral_seq_recon or args.sequences
        tips, labels = load_tip_alignment(tip_path, ALPHA, lightning_model.hparams.input_shape[0])
        results_dir = Path(results_save_dir)
        sampling_name = Path(tip_path).stem

        if args.newick:
            tree = read_asr_tree(args.newick, labels)
        else:
            embeddings = embed_alignment(trained_model, tips, SEQ_DEPTH, device)
            # The historical ASR path used the unit ball and max normalization.
            legacy_scale = bool(args.ancestral_seq_recon and is_hyperbolic)
            latent, hamming = distance_matrices(tips, embeddings, 1.0 if legacy_scale else curvature)
            if legacy_scale:
                if latent.max() == 0:
                    raise ValueError("Cannot normalize identical ASR embeddings")
                latent = (latent / latent.max()).astype(np.float32)
            report = dict(backend=args.nj_backend, normalized_unit_ball=legacy_scale,
                          tip_ids=labels, length=tips.shape[1])
            distances = inference_distances(
                latent, hamming, tips.shape[1], exponent=args.exponent,
                mixture_vals=args.mixture_vals if args.mixture else None, report=report,
            )
            if args.mixture:
                dest = results_dir / "hybrid" / sampling_name
                dest.mkdir(parents=True, exist_ok=True)
                dump(dest / "hybrid_parameters.json", report)
                np.save(dest / "p_distance.npy", hamming / tips.shape[1])
                np.save(dest / "embedding_distance.npy", latent)
                transformed = latent
                if args.exponent:
                    transformed = np.exp(latent)
                    np.fill_diagonal(transformed, 0)
                np.save(dest / "scaled_embedding_distance.npy", transformed * report["multiplier"])
                np.save(dest / "hybrid_distance.npy", distances)
            tree = infer_neighbor_joining(distances, labels, args.nj_backend)
            if args.sequences:
                nj_dir = results_dir / "NeighborJoining"
                save_neighbor_joining(tree, nj_dir, f"neighbor_joining_{args.version}")
                pairwise_tree = infer_neighbor_joining(hamming, labels, args.nj_backend)
                save_neighbor_joining(pairwise_tree, nj_dir, "neighbor_joining_pairwise")
            if args.ancestral_seq_recon:
                raw_dir = results_dir / "asr" / "otherDmats"
                final_dir = results_dir / "asr" / "dendroDmats"
                raw_dir.mkdir(parents=True, exist_ok=True)
                final_dir.mkdir(parents=True, exist_ok=True)
                suffix = "embedding" if is_hyperbolic else "embedding_euclidean"
                np.save(raw_dir / f"{sampling_name}_{suffix}.npy", latent)
                np.save(raw_dir / f"{sampling_name}_hamming.npy", hamming)
                np.savetxt(final_dir / f"dmat{sampling_name}.csv", distances, delimiter=",")

        if args.ancestral_seq_recon:
            from utils.loaderHelpers import (
                build_density_graph_cache,
                reconstruct_nj,
                save_annotated_sequences_to_fasta,
            )

            asr_dir = results_dir / "asr"
            asr_dir.mkdir(parents=True, exist_ok=True)
            for idx, node in enumerate(tree.internal_nodes()):
                node.label = f"Internal_{idx}"
            tree.write(
                path=str(asr_dir / f"dendro{sampling_name}Tree.nwk"), schema="newick",
                suppress_rooting=not args.newick, suppress_annotations=True,
            )
            tip_sequences = dict(zip(labels, ("".join(ALPHA[i] for i in row) for row in tips)))
            for leaf in tree.leaf_node_iter():
                leaf.annotations.add_new("original_sequence", tip_sequences[leaf.taxon.label])

            cache = None
            if is_hyperbolic:
                reference = np.concatenate((train_seqs, val_seqs, tips), axis=0)
                cache = build_density_graph_cache(
                    Z_ref=embed_alignment(trained_model, reference, SEQ_DEPTH, device),
                    trained_model=trained_model, curvature=curvature, device=device,
                )
            reconstruct_nj(tree, ONE_HOT, ALPHA, trained_model, device, cache)
            save_annotated_sequences_to_fasta(
                tree, "reconstructed_sequence", asr_dir / f"{sampling_name}_reconSeqs.fa",
            )


if __name__ == '__main__':
    main()
