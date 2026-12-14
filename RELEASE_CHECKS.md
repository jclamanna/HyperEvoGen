# Release candidate verification

Base: b1f6a2aaecf61b453c9bbed80bc7c13d3683105d. The model classes and shared loss and optimization implementation are unchanged. This candidate is separate from any application study.

## Completed on synthetic data
- Built both native extensions locally with GCC and Python 3.12, then ran Hamming, covariance and r20 evaluation.
- Trained and reloaded both geometries twice on CPU (100 synthetic rows, length 16, seed 17, five latent dimensions, one epoch, five updates per minibatch). Corresponding model tensors were exactly equal between runs. r20 scores agreed within numerical tolerance. This small random alignment does not establish distance-loss performance.
- Tested 12-tip standalone NJ, hybrid inference, inferred and supplied tree ASR, and ID/branch-length checks on an additive matrix. Tested the legacy hybrid equation and invalid calibration windows.

## Required before tagging a paper release
1. From the original environment capture pip freeze, the CUDA/PyTorch versions, Git revision, preprocessing masks, ordered tip files, split files, actual per-figure arguments and checkpoint hashes. Do not infer missing paper settings from CLI defaults.
2. Run the original and candidate in separate directories on the exact same files. Use --no_preproc to retain existing splits. For pre-split input supply an existing --train file plus --dataset_name NAME; copy preprocessing/NAME/{train_NAME_split0.7,val_NAME_split0.1,test_NAME_split0.2} using the actual ratios. Never shuffle the paper dataset to approximate a missing split.
3. Check model tensors, deterministic embeddings and fixed-latent decoder outputs. Match random draws when comparing stochastic losses. Check trained and independent samples against the same split and r20 position sets, including the natural train versus test reference.
4. Verify expected tip count/IDs with audit_tree.py. Standalone main previously used only ten rows. Use the real benchmark inference scripts as the reference where applicable. Compare raw and transformed matrices, branch lengths and nontrivial splits. Biotite and DendroPy may break ties differently. The revised implementation uses SciPy vectorized distances; standalone curvature handling is geometric, while legacy hyperbolic ASR assumes curvature 1, scaled by its maximum. Compare numerical differences explicitly, particularly for --exponent.
5. Reconstruct on the identical rooted topology with identical child order. Compare ancestral sequences by descendant sets, not node numbers. Check nonbinary nodes carefully because midpoint folding follows child order.
6. Document differences, verify all figure settings, and only then create a release tag. Historical checkpoints, cluster environments and figure-specific job scripts are not included.
