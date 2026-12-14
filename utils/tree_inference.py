"""Tip loading, distance construction, and neighbor joining for EvoGen."""

from io import StringIO, TextIOWrapper
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.special import expit

from utils.seqload import Opener, loadSeqs


def load_tip_alignment(path, alphabet, expected_length):
    with Opener(str(path)) as handle:
        first_line = next((line for line in handle if line.strip()), b"")
        if not first_line:
            raise ValueError(f"No tip sequences found in {path}.")

        if first_line.startswith(b">"):
            from Bio import SeqIO

            handle.seek(0)
            with TextIOWrapper(handle, encoding="utf-8") as text:
                records = [(record.id, str(record.seq)) for record in SeqIO.parse(text, "fasta")]
            labels = [label for label, _ in records]
            if any(len(sequence) != expected_length for _, sequence in records):
                raise ValueError(f"Tip sequences in {path} must match the model alignment length {expected_length}.")
            codes = {residue: index for index, residue in enumerate(alphabet)}
            try:
                sequences = np.asarray([[codes[residue] for residue in seq] for _, seq in records])
            except KeyError as error:
                raise ValueError(f"Invalid residue {error.args[0]!r} in {path}.") from error
        else:
            sequences, identifiers, _ = loadSeqs(str(path), alpha=alphabet)
            labels = ([str(index) for index in range(len(sequences))] if identifiers is None
                      else [label.decode("utf-8").strip() for label in identifiers])

    if len(labels) < 2:
        raise ValueError(f"Expected at least two tip sequences in {path}.")
    if any(not label for label in labels) or len(set(labels)) != len(labels):
        raise ValueError(f"Tip identifiers in {path} must be nonempty and unique.")
    if sequences.shape[1] != expected_length:
        raise ValueError(f"Tip sequences in {path} must match the model alignment length {expected_length}.")
    return sequences, labels


def embed_alignment(trained_model, sequences, alphabet_size, device, batch_size=1024):
    import torch

    one_hot = np.eye(alphabet_size, dtype=np.float32)
    embeddings = []
    with torch.inference_mode():
        for offset in range(0, len(sequences), batch_size):
            batch = torch.from_numpy(one_hot[sequences[offset:offset + batch_size]]).to(device)
            embeddings.append(trained_model.encoder(batch).embedding.cpu().numpy())
    return np.concatenate(embeddings, axis=0)


def distance_matrices(sequences, embeddings, curvature=None):
    """Use Euclidean distances or geodesic distances on the Poincaré ball."""
    points = np.asarray(embeddings, dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError("Non-finite tip embeddings cannot be used for tree inference.")
    latent = squareform(pdist(points, metric="euclidean"))
    if curvature is not None:
        if not np.isfinite(curvature) or curvature <= 0:
            raise ValueError("Hyperbolic curvature must be finite and positive.")
        margin = 1.0 - curvature * np.einsum("ij,ij->i", points, points)
        if np.any(margin <= 0):
            raise ValueError("Tree inference received a tip embedding on or outside the Poincaré ball.")
        inverse_margin = 1 / np.sqrt(margin)
        latent *= np.sqrt(curvature) * inverse_margin[:, None]
        latent *= inverse_margin[None, :]
        # Equivalent to arccosh(1 + 2x²), with better behavior for close tips.
        np.arcsinh(latent, out=latent)
        latent *= 2 / np.sqrt(curvature)
        # Multiplication order can cause roundoff differences between symmetric entries.
        latent = (latent + latent.T) / 2

    hamming = squareform(pdist(sequences, metric="hamming"))
    np.rint(hamming * sequences.shape[1], out=hamming)
    return latent, hamming


def inference_distances(latent, hamming, seq_length, *, exponent=False, mixture_vals=None, report=None):
    """Apply the requested transform before inferring either tree."""
    if seq_length <= 0:
        raise ValueError("Sequence length must be positive.")
    if latent.shape != hamming.shape:
        raise ValueError("Mismatched distance matrices.")
    for matrix in (latent, hamming):
        if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
                or not np.isfinite(matrix).all() or np.any(matrix < 0)
                or np.any(matrix.diagonal()) or not np.allclose(matrix, matrix.T)):
            raise ValueError("Expected a symmetric finite distance matrix with zero diagonal.")
    if np.any(hamming > seq_length):
        raise ValueError("Hamming counts exceed alignment length.")
    if exponent:
        with np.errstate(over="ignore"):
            latent = np.exp(latent)
        np.fill_diagonal(latent, 0)
    if not np.isfinite(latent).all():
        raise ValueError("Non-finite latent distances after the requested distance transform.")
    if mixture_vals is None:
        return latent

    a, b, window = mixture_vals
    if not np.isfinite(mixture_vals).all() or not 0 < b <= 1 or window < 0:
        raise ValueError("Mixture values must be finite, with 0 < b <= 1 and window >= 0.")
    p_distance = hamming / seq_length
    calibration = (p_distance >= b - window) & (p_distance <= b + window)
    np.fill_diagonal(calibration, False)
    if not calibration.any():
        raise ValueError("No tip pairs in the mixture calibration window. Adjust b or window.")
    scale = latent[calibration].mean()
    if scale <= 0:
        raise ValueError("Latent distances in the mixture calibration window have zero mean.")
    if report is not None:
        report.update(slope=a, cutoff=b, half_window=window, exponent=exponent,
                      calibration_pairs=int(calibration.sum() // 2),
                      mean_embedding=float(scale), multiplier=float(b / scale))
    weights = expit(a * (p_distance - b))
    distances = (1 - weights) * p_distance + weights * (latent * (b / scale))
    if not np.isfinite(distances).all():
        raise ValueError("Non-finite distances after mixing latent and sequence distances.")
    return distances


def infer_neighbor_joining(distances, labels, backend="biotite"):
    """Keep Biotite for standalone trees and DendroPy for legacy ASR."""
    import dendropy

    if len(labels) != len(distances) or len(set(labels)) != len(labels):
        raise ValueError("Expected one unique label per matrix row.")
    if backend not in ("biotite", "dendropy"):
        raise ValueError("Unknown neighbor-joining backend")
    if backend == "dendropy" and len(labels) > 2:
        taxa = dendropy.TaxonNamespace(labels, is_case_sensitive=True)
        stream = StringIO()
        np.savetxt(stream, distances, delimiter=",")
        stream.seek(0)
        pdm = dendropy.PhylogeneticDistanceMatrix.from_csv(
            stream, taxa, is_first_row_column_names=False,
            is_first_column_row_names=False, delimiter=",")
        tree = pdm.nj_tree()
        tree.taxon_namespace = taxa
        return tree
    return _biotite_tree(distances, labels)


def _biotite_tree(distances, labels):
    import dendropy

    if len(labels) == 2:
        half = distances[0, 1] / 2
        newick = f"(0:{half},1:{half});"
    else:
        from biotite.sequence import phylo

        tree = phylo.neighbor_joining(distances)
        # Biotite supports both a legacy Tree and a graph-based API.
        newick = tree.to_newick() if hasattr(tree, "to_newick") else phylo.to_newick(tree)

    tree = dendropy.Tree.get(data=newick, schema="newick", rooting="force-unrooted")
    # Create a fresh namespace: numeric FASTA IDs may overlap Biotite indices.
    taxa = dendropy.TaxonNamespace(labels, is_case_sensitive=True)
    for leaf in tree.leaf_node_iter():
        leaf.taxon = taxa[int(leaf.taxon.label)]
    tree.taxon_namespace = taxa
    return tree


def read_asr_tree(path, labels):
    import dendropy

    tree = dendropy.Tree.get(
        path=path, schema="newick", preserve_underscores=True,
        case_sensitive_taxon_labels=True,
        taxon_namespace=dendropy.TaxonNamespace(is_case_sensitive=True),
    )
    tree_labels = [leaf.taxon.label for leaf in tree.leaf_node_iter()]
    if len(set(tree_labels)) != len(tree_labels):
        raise ValueError(f"Newick tree {path} has duplicate tip labels.")
    missing = sorted(set(labels) - set(tree_labels))
    extra = sorted(set(tree_labels) - set(labels))
    if missing or extra:
        raise ValueError(
            f"Newick tips do not match the alignment. Missing in tree: {missing[:5]}. "
            f"Missing in alignment: {extra[:5]}."
        )
    return tree


def save_neighbor_joining(tree, directory, filename):
    from Bio import Phylo
    from matplotlib import pyplot as plt

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    newick = tree.as_string(schema="newick", suppress_rooting=True, unquoted_underscores=False)
    path = directory / f"{filename}.nwk"
    path.write_text(newick, encoding="utf-8")
    read_asr_tree(path, [leaf.taxon.label for leaf in tree.leaf_node_iter()])
    fig, ax = plt.subplots(figsize=(10, 20), dpi=100)
    try:
        Phylo.draw(Phylo.read(StringIO(newick), "newick"), axes=ax, do_show=False)
        fig.savefig(directory / f"{filename}.png")
    finally:
        plt.close(fig)
