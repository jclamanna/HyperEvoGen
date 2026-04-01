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
import cupy as cp
import random
from collections import Counter
import dendropy
import torch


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

def get_or_compute_distance_matrices(sequences, tip_seqs_oh, curvature, sampling_name, base_path):
    # File paths
    embedding_path = os.path.join(base_path, f"{sampling_name}_embedding.npy")
    hamming_path = os.path.join(base_path, f"{sampling_name}_hamming.npy")
    
    # Load or compute embedding matrix
    if os.path.exists(embedding_path):
        distance_matrix_e = np.load(embedding_path)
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
    sigmoid_weights = 1 / (1 + np.exp(a * (p_distance - b)))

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

def reconstruct_nj(tree, ONE_HOT, alpha, trained_model, device):
    c=0
    for node in tree.postorder_node_iter():
        if not node.is_leaf():
            if node.label == None:
                node.label = f"Inner{c}"
                c+=1
            children = node.child_nodes()
            if len(children) < 2:
                raise ValueError(f"Node {node.label} has fewer than 2 children. Its descendents are: \n {node.leaf_nodes()}")
            elif len(children) > 2:
                if node == tree.seed_node:
                    print(f"[Info] Root node has {len(children)} children — continuing")
                    # continue
                else:
                    raise ValueError(f"Node {node.label} has {len(children)} children (expected 2)")

            seqs = []
            for child in children:
                if child.is_leaf():
                    seq = child.annotations.get_value("original_sequence")
                else:
                    seq = child.annotations.get_value("reconstructed_sequence")
                
                if not seq:
                    raise ValueError(f"Missing sequence for {child.taxon.label}, child of node {node.label}")
                
                seqs.append(seq)

            # Encode all
            encoded = [sequence_to_numeric_array(s,alpha) for s in seqs]

            # Iteratively interpolate
            ancestor_encoded = encoded[0]
            for next_encoded in encoded[1:]:
                pair = np.asarray([ancestor_encoded, next_encoded])
                pair_oh = ONE_HOT[pair]
                pair_tensor = torch.from_numpy(pair_oh).to(device=device, dtype=torch.float32)

                output = trained_model.interpolate(
                    pair_tensor[0].unsqueeze(0),
                    pair_tensor[1].unsqueeze(0),
                    granularity=100
                ).detach().cpu().numpy()
                ancestor_encoded = np.argmax(output, axis=-1)[0][49]  # shape: [L]
            
            # Decode final ancestor
            ancestor_str = decode_sequence(ancestor_encoded, alpha)
            node.annotations.add_new("reconstructed_sequence", ancestor_str)

    return tree

