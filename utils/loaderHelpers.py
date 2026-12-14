import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from tqdm import tqdm
import seaborn as sns
import os
from multiprocessing import Pool
from joblib import Parallel, delayed
import plotly.express as px
import plotly.graph_objects as go
import datashader as ds
import datashader.transfer_functions as tf
from datashader import reductions as rd
from datashader.utils import export_image
from collections import Counter
import random
from collections import Counter
import dendropy
import torch
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix,bmat
from scipy.sparse.csgraph import dijkstra


from pythae.samplers import GaussianMixtureSampler, GaussianMixtureSamplerConfig

import biotite.sequence.phylo as phylo
from Bio import Phylo, SeqIO
from io import StringIO

def pairwise_hamming_distance_v2(points):
    num_points = points.shape[0]
    sequences = np.argmax(points, axis=-1)
    distance_matrix = np.zeros((num_points, num_points))

    for i in range(num_points):
        for j in range(i+1, num_points):
            distance_matrix[i, j] = np.count_nonzero(sequences[i] != sequences[j])
            distance_matrix[j, i] = distance_matrix[i, j]
    
    return distance_matrix

def poincare_distance_gpu(x, y, curvature=None):
    import cupy as cp

    norm_x = cp.linalg.norm(x)
    norm_y = cp.linalg.norm(y)
    norm_diff = cp.linalg.norm(x - y)
    
    denom = (1.0 - norm_x ** 2) * (1.0 - norm_y ** 2)
    if denom <= 0:
        return cp.inf
    arg = 1 + 2 * (norm_diff ** 2) / denom
    return cp.arccosh(arg)

def distance_matrix_hyperbolic_gpu(points, curvature=None):
    """Compute pairwise Poincaré distances using CuPy for speed."""
    import cupy as cp

    points_cp = cp.asarray(points)
    num_points = points_cp.shape[0]
    distance_matrix = cp.zeros((num_points, num_points), dtype=cp.float32)

    for i in tqdm(range(num_points), desc="Computing distance matrix"):
        pi = points_cp[i]
        for j in range(i + 1, num_points):
            pj = points_cp[j]
            d = poincare_distance_gpu(pi, pj, curvature)
            distance_matrix[i, j] = d
            distance_matrix[j, i] = d

    distance_matrix /= cp.max(distance_matrix)
    return cp.asnumpy(distance_matrix)
def poincare_distance(u, v, c=1.0):
    # Ensure curvature is positive for clarity (since hyperbolic space implies negative curvature)
    if c <= 0:
        raise ValueError("Curvature must be positive in this formulation (use absolute value).")

    # Squared norms
    uv_norm_sq = np.linalg.norm(u - v) ** 2
    u_norm_sq = np.linalg.norm(u) ** 2
    v_norm_sq = np.linalg.norm(v) ** 2

    # Compute numerator and denominator
    numerator = 2 * c * uv_norm_sq
    denominator = (1 - c * u_norm_sq) * (1 - c * v_norm_sq)

    # Ensure denominator is positive and avoid division by zero
    if denominator <= 0:
        raise ValueError("Points lie too close to the boundary of the Poincaré ball.")

    # Calculate the distance using arccosh
    dist_arg = 1 + numerator / denominator
    dist_arg = np.clip(dist_arg, 1, None)  # Ensure the argument is at least 1 for numerical stability
    return np.arccosh(dist_arg)

def euclidean_distance(point1, point2):
    """
    Calculate the Euclidean distance between two points in 2D space using NumPy.

    :param point1: A tuple or list representing the coordinates of the first point (x1, y1).
    :param point2: A tuple or list representing the coordinates of the second point (x2, y2).
    :return: The Euclidean distance between the two points.
    """
    point1 = np.array(point1)
    point2 = np.array(point2)
    distance = np.linalg.norm(point1 - point2)
    return distance

def spherical_distance(point1, point2, radius=1.0):
    """
    Calculate the spherical (great-circle) distance between two points on a hypersphere.
    
    :param point1: A tuple or list representing the coordinates of the first point in n-dimensional space.
    :param point2: A tuple or list representing the coordinates of the second point in n-dimensional space.
    :param radius: The radius of the hypersphere (default is 1 for a unit hypersphere).
    :return: The spherical distance between the two points.
    """
    point1 = np.array(point1)
    point2 = np.array(point2)

    # Normalize the points to ensure they lie on the hypersphere (if not already normalized)
    point1 = point1 / np.linalg.norm(point1)
    point2 = point2 / np.linalg.norm(point2)

    # Compute the dot product between the two points
    dot_product = np.dot(point1, point2)

    # Clip the dot product to avoid domain errors due to floating point precision
    epsilon = 1e-6
    dot_product = np.clip(dot_product, -1.0 + epsilon, 1.0 - epsilon)

    # Calculate the spherical distance using the arccos of the dot product
    distance = radius * np.arccos(dot_product)

    return distance

def distance_matrix_hyperbolic(points, curvature=None):
    """Create a pairwise distance matrix for a list of points in n-dimensional space."""
    num_points = len(points)
    distance_matrix = np.zeros((num_points, num_points))

    for i in range(num_points):
        for j in range(i+1, num_points):
            distance_matrix[i, j] = poincare_distance(points[i], points[j], curvature)
            distance_matrix[j, i] = distance_matrix[i, j]
    # distance_matrix /= np.max(distance_matrix)
    return distance_matrix

def distance_matrix_euclidiean(points):
    """Create a pairwise distance matrix for a list of points in n-dimensional space."""
    num_points = len(points)
    distance_matrix = np.zeros((num_points, num_points))

    for i in range(num_points):
        for j in range(i+1, num_points):
            distance_matrix[i, j] = euclidean_distance(points[i], points[j])
            distance_matrix[j, i] = distance_matrix[i, j]
    # distance_matrix /= np.max(distance_matrix)
    return distance_matrix

def distance_matrix_spherical(points, radius=1.0):
    """
    Create a pairwise distance matrix for a list of points on a hypersphere.
    
    :param points: A list of points in n-dimensional space.
    :param radius: The radius of the hypersphere (default is 1 for a unit hypersphere).
    :return: A matrix where each element [i, j] represents the spherical distance between points i and j.
    """
    num_points = len(points)
    distance_matrix = np.zeros((num_points, num_points))

    for i in range(num_points):
        for j in range(i+1, num_points):
            distance_matrix[i, j] = spherical_distance(points[i], points[j], radius)
            distance_matrix[j, i] = distance_matrix[i, j]
    
    return distance_matrix

def calculate_tip_distances(depth, branch_length):
    # Number of leaves (nodes at the deepest level of the tree)
    num_leaves = 2 ** depth
    # Initialize the matrix with zeros
    distance_matrix = np.zeros((num_leaves, num_leaves),dtype=int)
    # Function to compute the distance between two nodes in the binary tree
    def compute_distance(i, j):
        # Convert node numbers into binary representations
        binary_i = format(i, f'0{depth}b')
        binary_j = format(j, f'0{depth}b')
        # Find the common ancestor by comparing bits
        common_depth = 0
        for k in range(depth):
            if binary_i[k] == binary_j[k]:
                common_depth += 1
            else:
                break
        # Compute the distance based on the branch length and common depth
        return (depth - common_depth) * branch_length * 2
    # Fill the distance matrix
    for i in range(num_leaves):
        for j in range(i, num_leaves):
            distance = compute_distance(i, j)
            distance_matrix[i, j] = distance
            distance_matrix[j, i] = distance # Symmetric matrix
    
    return distance_matrix

def avgPlot(m1,m2,m3, save_path,sname):
    
    print("Getting upper triangle")
    m1_upper = m1[np.triu_indices_from(m1, k=1)]
    m2_upper = m2[np.triu_indices_from(m2, k=1)]
    m3_upper = m3[np.triu_indices_from(m3, k=1)]

    print("Flatten and vstack...")
    xx = np.vstack([m1_upper.flatten(), m1_upper.flatten()]).flatten()
    yy = np.vstack([m2_upper.flatten(), m3_upper.flatten()]).flatten()
    zz = np.vstack([np.array(["embedding" for _ in range(len(m1_upper.flatten()))]),
                     np.array(["hamming" for _ in range(len(m1_upper.flatten()))])]).flatten()
    
    print(xx.shape)
    print(yy.shape)
    print(zz.shape)
    
    print("Put in datafram and groupby...")
    df = pd.DataFrame({'X': xx, 'Y': yy, 'Distance':zz})
    df_pvae = df[df['Distance'] == 'embedding']
    df_hamming = df[df['Distance'] == 'hamming']
    avg_pvae = df_pvae.groupby('X')['Y'].mean()
    avg_hamming = df_hamming.groupby('X')['Y'].mean()
    std_pvae = df_pvae.groupby('X')['Y'].std()

    # Plotting
    print("Actually plotting...")
    fig, ax1 = plt.subplots()
    ax1.plot(avg_hamming.index[:-1], avg_hamming.values[:-1], 'r-', label='Average Hamming')
    ax1.set_xlabel('Patristic Distance')
    ax1.set_ylabel('Average Hamming', color='r')
    ax1.tick_params(axis='y', labelcolor='r')

    ax1.set_xticks(avg_pvae.index)
    ax1.set_xticklabels(avg_pvae.index)

    ax2 = ax1.twinx()
    ax2.plot(avg_pvae.index[:-1], avg_pvae.values[:-1], 'b-', label='Average Embedding')
    # ax2.errorbar(avg_pvae.index, avg_pvae.values, yerr=std_pvae.values, fmt='b-', label='Average Embedding', capsize=5)
    ax2.set_ylabel('Average Embedding', color='b')
    ax2.tick_params(axis='y', labelcolor='b')

    plt.savefig(f'{save_path}/{sname}.png')
    plt.close()

def plot_distance_scatter(embedding_distances, hamming_distances,save_path,sname):
    """
    Plot a scatterplot comparing embedding distances (x-axis) with Hamming distances (y-axis).

    Parameters:
    embedding_distances (numpy.ndarray): A pairwise distance matrix from embeddings (2D array).
    hamming_distances (numpy.ndarray): A pairwise Hamming distance matrix (2D array).
    """
    # Ensure the matrices are the same shape
    if embedding_distances.shape != hamming_distances.shape:
        raise ValueError("The distance matrices must have the same shape.")
    
    # Flatten the matrices to obtain the pairwise distances as vectors
    embedding_flat = embedding_distances.flatten()
    hamming_flat = hamming_distances.flatten()

    # Create the scatter plot
    plt.figure(figsize=(8, 6))
    plt.scatter(embedding_flat, hamming_flat, alpha=0.6, edgecolor='b', s=30)
    plt.title("Hamming vs Embedding Distances")
    plt.xlabel("Embedding Distances")
    plt.ylabel("Hamming Distances")

    plt.grid(True)
    plt.savefig(f'{save_path}/{sname}.png')

from scipy.stats import gaussian_kde

def scatter(m1,m2, save_path,sname):
    m1_upper = m1[np.triu_indices_from(m1, k=1)]
    m2_upper = m2[np.triu_indices_from(m2, k=1)]

    xy = np.vstack([m1_upper, m2_upper])
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()
    x, y, z = m1_upper[idx], m2_upper[idx], z[idx]

    # Creating the scatter plot
    plt.scatter(x, y, c=z, s=3, cmap='jet')
    plt.plot(np.unique(x), np.poly1d(np.polyfit(x, y, 1))(np.unique(x)), c='black')

    # Adding labels and title
    plt.title("Hamming vs Embedding Distances")
    plt.xlabel("Embedding Distances")
    plt.ylabel("Hamming Distances")

    plt.grid(True)
    plt.savefig(f'{save_path}/{sname}.png')

def neighbor_joining(distance_matrix, results_dir,filename):
    tree = phylo.neighbor_joining(distance_matrix)
    newick = tree.to_newick(include_distance=True)

    save_dir = results_dir + "/NeighborJoining"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    f = open(f"{save_dir}/{filename}.nwk", "w")
    f.write(newick)
    f.close()

    fig = plt.figure(figsize=(10, 20), dpi=100)

    handle = StringIO(newick)
    tree = Phylo.read(handle, "newick")
    Phylo.draw(tree, do_show=False)

    plt.savefig(f'{save_dir}/{filename}.png')

def generate_sequences(num_samples, alpha, results_save_dir, trained_model, train_val_seqs_oh, seq_len, version):
    gmm_sampler_config = GaussianMixtureSamplerConfig(n_components=len(train_val_seqs_oh)//100)
    
    sampler = GaussianMixtureSampler(
        sampler_config=gmm_sampler_config,
        model=trained_model
    )
    sampler.fit(train_val_seqs_oh)
    brnll = sampler.sample(
        num_samples=num_samples
    ).cpu().detach().numpy()

    brnll = np.clip(brnll, 1e-7, 1 - 1e-7)
    brnll = brnll / np.sum(brnll, axis=-1, keepdims=True)
    c = np.cumsum(brnll, axis=2)
    c = c/c[:,:,-1,None] # correct for fp error
    r = np.random.rand(num_samples, seq_len)

    seqs = np.sum(r[:,:,None] > c, axis=2, dtype='u1')
    seqList = list()
    for seq in seqs:
        newSeq=""
        for num in seq:
            newSeq+=alpha[num]
        seqList.append(newSeq)
        
    with open(results_save_dir+f"/gen_{version}", "w") as fout:
      fout.write("\n".join(seqList))

# def calculate_aa_frequencies(sequences, alpha):
#     seq_str = ""
#     for aa in sequences.flatten():
#         seq_str+=alpha[aa]

#     aa_counts = Counter(seq_str) 
#     total_aa = sequences.size 

#     # Normalize to get probabilities
#     aa_frequencies = {aa: count / total_aa for aa, count in aa_counts.items()}
#     return aa_frequencies

# def generate_independent_sequence(length, aa_frequencies):
#     """Generates a sequence of given length based on independent amino acid frequencies."""
#     amino_acids = list(aa_frequencies.keys())
#     probabilities = list(aa_frequencies.values())

#     # Sample amino acids independently
#     generated_seq = "".join(np.random.choice(amino_acids, size=length, p=probabilities))
#     return generated_seq

# def generate_independent_sequences(num_samples, seq_len, alpha, results_save_dir, sequences):
#     aa_frequencies = calculate_aa_frequencies(sequences, alpha)

#     seq_list = list()
#     for i in range(num_samples):
#         new_sequence = generate_independent_sequence(seq_len, aa_frequencies)
#         seq_list.append(new_sequence)

#     with open(results_save_dir+f"/indep", "w") as fout:
#       fout.write("\n".join(seq_list))

def parse_file(file_path):
    """Parse the file to extract protein sequences."""
    with open(file_path, 'r') as file:
        sequences = [line.strip() for line in file.readlines()]
    return sequences

def create_frequency_model(sequences):
    """Create an independent single site frequency model from the MSA."""
    num_positions = len(sequences[0])
    frequency_model = []
    
    # Iterate over each position
    for pos in range(num_positions):
        # Extract amino acids from all sequences at the current position
        amino_acids = [seq[pos] for seq in sequences]
        
        # Count the occurrence of each amino acid
        counts = Counter(amino_acids)
        
        # Calculate frequencies
        total = sum(counts.values())
        frequencies = {aa: count/total for aa, count in counts.items()}
        
        frequency_model.append(frequencies)
    
    return frequency_model

def generate_sequence(frequency_model):
    """Generate a new sequence based on the frequency model."""
    new_sequence = []
    for freqs in frequency_model:
        amino_acids, probabilities = zip(*freqs.items())
        chosen_aa = random.choices(amino_acids, probabilities)[0]
        new_sequence.append(chosen_aa)
    return ''.join(new_sequence)

def generate_independent_sequences(frequency_model, num_sequences, results_save_dir):
    """Generate multiple new sequences."""
    seq_list = [generate_sequence(frequency_model) for _ in range(num_sequences)]

    with open(results_save_dir+f"/indep", "w") as fout:
      fout.write("\n".join(seq_list))

def download_pfam_msa(pfam_id, alignment_type="full"):
    """
    Download MSA for a given Pfam family.
    - alignment_type: 'seed' (curated) or 'full' (all sequences).
    """
    msa_url = f"https://www.ebi.ac.uk/interpro/wwwapi//entry/pfam/{pfam_id}/?annotation=alignment:full&download"
    print(f"Fetching MSA from: {msa_url}")

    response = requests.get(msa_url, stream=True)
    if response.status_code == 200:
        filename = f"./data/{pfam_id}_msa.gz"
        with open(filename, "wb") as f:
            f.write(response.content)
        print(f"MSA saved to {filename} (GZipped)")
    else:
        print(f"Error retrieving MSA: {response.status_code} - {response.text}")
        exit(1)

def sequence_to_numeric_array(seq, alphabet):
    # Create mapping from character to index
    char_to_idx = {char: i for i, char in enumerate(alphabet)}
    try:
        return np.array([char_to_idx[c] for c in seq], dtype=np.int64)
    except KeyError as e:
        raise ValueError(f"Character {e} in sequence not found in alphabet {alphabet}")

def decode_sequence(seq,alpha):
    newSeq=""
    for num in seq:
        newSeq+=alpha[num]    
    return newSeq

def load_fasta(fasta_path, alphabet):
    sequences = []
    labels = []
    tip_dict = {}

    for i, record in enumerate(SeqIO.parse(fasta_path, "fasta")):
        label = record.id
        sequences.append(sequence_to_numeric_array(str(record.seq),alphabet))
        labels.append(label)
        tip_dict[label] = str(record.seq)

    return sequences, labels, tip_dict

def save_annotated_sequences_to_fasta(tree, annotation_key, output_fasta):
    with open(output_fasta, "w") as out_fp:
        for node in tree.postorder_node_iter():
            if node == tree.seed_node:
                print("\n\nROOT:")
            sequence = node.annotations.get_value(annotation_key)
            label = node.label
            if label and sequence:
                out_fp.write(f">{label}\n{sequence}\n")
                
def normalize_tree_labels(tree):
    for node in tree.nodes():
        if node.is_leaf():
            if node.taxon and node.taxon.label:
                node.taxon.label = node.taxon.label.replace(" ", "_")
        else:
            if node.label:
                node.label = node.label.replace(" ", "_")

def attach_sequences_by_name(tree, sequence_dict, anno):
    normalize_tree_labels(tree)
    for node in tree.nodes():
        label = node.taxon.label if node.is_leaf() else node.label
        if label and label in sequence_dict:
                node.annotations.add_new(anno, sequence_dict[label])

def get_or_compute_distance_matrices(sequences, tip_seqs_oh, curvature, sampling_name, base_path, *, geometry="hyperbolic"):
    # File paths
    embedding_suffix = "embedding_euclidean" if geometry == "euclidean" else "embedding"
    embedding_path = os.path.join(base_path, f"{sampling_name}_{embedding_suffix}.npy")
    hamming_path = os.path.join(base_path, f"{sampling_name}_hamming.npy")
    
    # Load or compute embedding matrix
    if os.path.exists(embedding_path):
        distance_matrix_e = np.load(embedding_path)
    else:
        if geometry == "euclidean":
            distance_matrix_e = distance_matrix_euclidiean(sequences)
        else:
            distance_matrix_e = distance_matrix_hyperbolic_gpu(sequences, curvature)
        np.save(embedding_path, distance_matrix_e)

    # Load or compute hamming matrix
    if os.path.exists(hamming_path):
        distance_matrix_h = np.load(hamming_path)
    else:
        distance_matrix_h = pairwise_hamming_distance_v2(tip_seqs_oh)
        np.save(hamming_path, distance_matrix_h)

    return distance_matrix_e, distance_matrix_h

def compute_hybrid_distance_matrix(hamming_matrix, embedding_matrix, seq_length,
                                                  a, b, window):
    # Normalize Hamming to p-distance
    p_distance = hamming_matrix / seq_length

    #Define bounds for scaling
    lower_bound = b - window
    upper_bound = b + window

    mask = (p_distance >= lower_bound) & (p_distance <= upper_bound)
    e_vals_window = embedding_matrix[mask]
    window_mean_embedding = np.mean(e_vals_window)
    scaled_embedding = (embedding_matrix / window_mean_embedding) * b
    sigmoid_weights = 1 / (1 + np.exp(-a * (p_distance - b)))

    hybrid_matrix = (1 - sigmoid_weights) * p_distance + sigmoid_weights * scaled_embedding
   
    return hybrid_matrix, window_mean_embedding

def construct_dendropy_tree(taxa, path, sampling_name):
    # taxa = dendropy.TaxonNamespace(labels)
    # Create the distance matrix object
    with open(f"{path}/dmat{sampling_name}.csv") as src:
        pdm = dendropy.PhylogeneticDistanceMatrix.from_csv(
            src,
            taxa,
            is_first_row_column_names = False,
            is_first_column_row_names = False,
            delimiter=","
        )
    # Build the Neighbor Joining tree
    tree = pdm.nj_tree()
    tree.taxon_namespace = taxa
    return tree

def _estimate_logp_knn_radius(Z: np.ndarray, k: int = 50, eps: float = 1e-12) -> np.ndarray:
    Z = np.asarray(Z, dtype=np.float32)
    if len(Z) < 3:
        return np.zeros((len(Z),), dtype=np.float32)
    k = int(min(max(2, k), len(Z) - 1))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1)
    nn.fit(Z)
    d, _ = nn.kneighbors(Z, return_distance=True)
    rk = np.maximum(d[:, -1], eps)
    return (-np.log(rk)).astype(np.float32)

def _proj_to_ball_curv(z: torch.Tensor, curvature: float, eps: float = 1e-5) -> torch.Tensor:
    r = (1.0 - eps) / np.sqrt(curvature) if curvature > 0 else (1.0 - eps)
    norm = torch.linalg.norm(z, dim=-1, keepdim=True).clamp_min(1e-12)
    factor = torch.minimum(torch.ones_like(norm), (r / norm))
    return z * factor

def _reconstruct_path_from_pred(pred: np.ndarray, src: int, tgt: int):
    path = []
    cur = int(tgt)
    while cur != src and cur != -9999:
        path.append(cur)
        cur = int(pred[cur])
    if cur == -9999:
        return None
    path.append(src)
    return path[::-1]

def build_density_graph_cache(
    Z_ref: np.ndarray,
    trained_model,
    curvature: float,
    k_graph: int = 40,
    k_candidates: int = 400,
    beta: float = 1.0,
    density_k: int = 50,
    device: str | torch.device = "cpu",
):
    Z_ref = np.asarray(Z_ref, dtype=np.float32)
    N, D = Z_ref.shape
    if N < 3:
        raise ValueError("Z_ref must have at least 3 points")

    manifold = trained_model.encoder.manifold
    logp = _estimate_logp_knn_radius(Z_ref, k=density_k)
    logp_max = float(np.max(logp))

    k_candidates = int(min(max(5, k_candidates), N))
    cand_nn = NearestNeighbors(n_neighbors=k_candidates, metric="euclidean", n_jobs=-1)
    cand_nn.fit(Z_ref)
    _, cand_idx = cand_nn.kneighbors(Z_ref, return_distance=True)

    k_graph = int(min(max(2, k_graph), N - 1))
    rows, cols, data = [], [], []
    Zt = torch.from_numpy(Z_ref).to(device=device)

    with torch.no_grad():
        for i in tqdm(range(N), desc="Building density-weighted kNN graph", unit="node"):
            candidates = cand_idx[i]
            candidates = candidates[candidates != i]
            if candidates.size == 0:
                continue

            zi = Zt[i]
            zj = Zt[candidates]
            dist = manifold.dist(zi.unsqueeze(0), zj).squeeze(0)
            dist = dist.detach().cpu().numpy().astype(np.float32)

            order = np.argsort(dist)
            top = candidates[order[:k_graph]]
            topd = dist[order[:k_graph]]

            avg_logp = 0.5 * (logp[i] + logp[top])
            penalty = (logp_max - avg_logp)
            w = topd + float(beta) * penalty
            w = np.maximum(w, 1e-8).astype(np.float32)

            rows.extend([i] * len(top))
            cols.extend(top.tolist())
            data.extend(w.tolist())

    G = csr_matrix((data, (rows, cols)), shape=(N, N), dtype=np.float32)
    G = G.maximum(G.transpose())
    G.eliminate_zeros()

    attach_nn = NearestNeighbors(n_neighbors=min(50, N), metric="euclidean", n_jobs=-1)
    attach_nn.fit(Z_ref)

    return {
        "Z_ref": Z_ref,
        "G": G,
        "attach_nn": attach_nn,
        "logp": logp,
        "logp_max": logp_max,
        "beta": float(beta),
        "manifold": manifold,
        "curvature": float(curvature),
        "device": device,
    }

def encode_sequence(seq: str, alpha: str) -> np.ndarray:
    aa_to_idx = {aa: idx for idx, aa in enumerate(alpha)}
    return np.fromiter((aa_to_idx[ch] for ch in seq), dtype=np.int64, count=len(seq))


def decode_sequence(seq_idx: np.ndarray, alpha: str) -> str:
    return "".join(alpha[int(i)] for i in seq_idx)

def density_aware_midpoint(zA: torch.Tensor, zB: torch.Tensor, cache: dict, k_attach: int = 20):
    Z_ref = cache["Z_ref"]
    G_ref = cache["G"]
    attach_nn = cache["attach_nn"]
    logp = cache["logp"]
    logp_max = cache["logp_max"]
    beta = cache["beta"]
    manifold = cache["manifold"]
    curvature = cache["curvature"]

    device = zA.device
    N, D = Z_ref.shape

    zA_np = zA.detach().cpu().numpy().astype(np.float32).reshape(1, D)
    zB_np = zB.detach().cpu().numpy().astype(np.float32).reshape(1, D)

    k_attach = int(min(max(2, k_attach), N))
    _, idxA = attach_nn.kneighbors(zA_np, n_neighbors=k_attach, return_distance=True)
    _, idxB = attach_nn.kneighbors(zB_np, n_neighbors=k_attach, return_distance=True)
    idxA = idxA[0]
    idxB = idxB[0]

    logpA = float(np.mean(logp[idxA]))
    logpB = float(np.mean(logp[idxB]))

    Zt = torch.from_numpy(Z_ref).to(device=device, dtype=zA.dtype)
    src = N
    tgt = N + 1

    rows, cols, data = [], [], []

    with torch.no_grad():
        for j in idxA:
            dj = float(manifold.dist(zA.unsqueeze(0), Zt[j].unsqueeze(0)).item())
            avg = 0.5 * (logpA + float(logp[j]))
            w = max(dj + beta * (logp_max - avg), 1e-8)
            rows += [src, int(j)]
            cols += [int(j), src]
            data += [w, w]

        for j in idxB:
            dj = float(manifold.dist(zB.unsqueeze(0), Zt[j].unsqueeze(0)).item())
            avg = 0.5 * (logpB + float(logp[j]))
            w = max(dj + beta * (logp_max - avg), 1e-8)
            rows += [tgt, int(j)]
            cols += [int(j), tgt]
            data += [w, w]

    G_extra = csr_matrix((data, (rows, cols)), shape=(N + 2, N + 2), dtype=np.float32)

    Zblock = csr_matrix((N, 2), dtype=np.float32)
    Bblock = csr_matrix((2, N), dtype=np.float32)
    Cblock = csr_matrix((2, 2), dtype=np.float32)

    G_aug = bmat([[G_ref, Zblock], [Bblock, Cblock]], format="csr").astype(np.float32)
    G_aug = G_aug + G_extra
    G_aug.eliminate_zeros()

    dist, pred = dijkstra(G_aug, directed=False, indices=src, return_predecessors=True)
    if np.isinf(dist[tgt]):
        return _proj_to_ball_curv(0.5 * (zA + zB), curvature=curvature)

    path = _reconstruct_path_from_pred(pred, src, tgt)
    if path is None or len(path) < 2:
        return _proj_to_ball_curv(0.5 * (zA + zB), curvature=curvature)

    def coord(node_id: int) -> torch.Tensor:
        if node_id == src:
            return zA
        if node_id == tgt:
            return zB
        return Zt[node_id]

    segL = []
    with torch.no_grad():
        for a, b in zip(path[:-1], path[1:]):
            segL.append(float(manifold.dist(coord(a).unsqueeze(0), coord(b).unsqueeze(0)).item()))

    total = float(np.sum(segL))
    half = 0.5 * total

    acc = 0.0
    for a, b, Lseg in zip(path[:-1], path[1:], segL):
        if acc + Lseg >= half:
            t = (half - acc) / max(Lseg, 1e-12)
            z_mid = (1.0 - t) * coord(a) + t * coord(b)
            return _proj_to_ball_curv(z_mid, curvature=curvature)
        acc += Lseg

    return _proj_to_ball_curv(coord(path[len(path) // 2]), curvature=curvature)

def reconstruct_nj(tree, ONE_HOT, alpha: str, trained_model, device, cache, attach_k: int = 20):
    c = 0
    internal_nodes = [n for n in tree.postorder_node_iter() if not n.is_leaf()]

    for node in tqdm(internal_nodes, desc="Reconstructing internal nodes", unit="node"):
        if node.label is None:
            node.label = f"Inner{c}"
            c += 1

        children = node.child_nodes()
        seqs = []
        for child in children:
            s = child.annotations.get_value("original_sequence") if child.is_leaf() else child.annotations.get_value("reconstructed_sequence")
            if not s:
                raise ValueError(f"Missing sequence for child under {node.label}")
            seqs.append(str(s))

        ancestor_encoded = encode_sequence(seqs[0], alpha)

        for next_seq in seqs[1:]:
            next_encoded = encode_sequence(next_seq, alpha)
            pair = np.asarray([ancestor_encoded, next_encoded], dtype=np.int64)
            pair_oh = ONE_HOT[pair].astype(np.float32)
            pair_tensor = torch.from_numpy(pair_oh).to(device=device, dtype=torch.float32)

            with torch.no_grad():
                zA = trained_model.encoder(pair_tensor[0].unsqueeze(0)).embedding[0]
                zB = trained_model.encoder(pair_tensor[1].unsqueeze(0)).embedding[0]

            z_mid = (zA + zB) / 2 if cache is None else density_aware_midpoint(zA, zB, cache, k_attach=attach_k)

            with torch.no_grad():
                dec_out = trained_model.decoder(z_mid.unsqueeze(0))
                probs = dec_out.reconstruction[0]
                ancestor_encoded = torch.argmax(probs, dim=-1).detach().cpu().numpy().astype(np.int64)

        node.annotations.add_new("reconstructed_sequence", decode_sequence(ancestor_encoded, alpha))

    return tree

