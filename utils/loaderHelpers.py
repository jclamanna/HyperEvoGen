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

from pythae.samplers import GaussianMixtureSampler, GaussianMixtureSamplerConfig

import biotite.sequence.phylo as phylo
from Bio import Phylo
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

# def poincare_distance(u, v, c=1.0):
#     """
#     Calculate Riemannian distance in the Poincaré ball model.
#     Handles numerical stability issues.
#     """
#     uv_norm_sq = np.linalg.norm(u - v) ** 2
#     u_norm_sq = np.linalg.norm(u) ** 2
#     v_norm_sq = np.linalg.norm(v) ** 2
#     numerator = 2 * c * uv_norm_sq
#     denominator = (1 - c * u_norm_sq) * (1 - c * v_norm_sq)
#     return np.arccosh(1 + numerator / denominator)

# def poincare_distance(u, v, curvature=-1.0):
#     # Compute the norms of the points
#     norm_u = np.linalg.norm(u)
#     norm_v = np.linalg.norm(v)
    
#     # Compute the difference between the points
#     diff_uv = np.linalg.norm(u - v)
    
#     # Ensure curvature is negative for hyperbolic space
#     if curvature >= 0:
#         raise ValueError("Curvature must be negative for the Poincaré ball model.")

#     # Compute the distance using the Poincaré ball distance formula
#     numerator = 2 * np.sqrt(-curvature) * diff_uv
#     denominator = (1 - curvature * norm_u**2) * (1 - curvature * norm_v**2)
#     distance = np.arctanh(numerator / denominator) / np.sqrt(-curvature)
    
#     return distance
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
