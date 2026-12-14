#!/usr/bin/env python3
import argparse
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import dendropy
from tqdm import tqdm


def load_sequence(filename: str) -> List[str]:
    """Load initial sequence from file (single line of characters)."""
    with open(filename, "r") as f:
        seq = f.readline().strip()
    print("Initial (root) sequence:", seq)
    return list(seq)


def load_couplings(filename: str, L: int, q: int) -> np.ndarray:
    """
    Load coupling tensor of shape (L, L, q, q).
    Input .npy is Lq×Lq, upper-triangular couplings; symmetrize then reshape.
    """
    J_flat = np.load(filename, allow_pickle=False)
    if J_flat.shape != (L * q, L * q) or not np.isfinite(J_flat).all():
        raise ValueError("Expected a finite square Lq x Lq matrix")
    if np.any(np.tril(J_flat)):
        raise ValueError(
            "Expected strictly upper triangular coupling input; do not double symmetric values"
        )
    J_flat = J_flat + J_flat.T  # symmetrize
    J_reshaped = J_flat.reshape(L, q, L, q)
    J = np.transpose(J_reshaped, (0, 2, 1, 3))
    print("Couplings shape:", J.shape)
    if J.ndim != 4:
        raise ValueError(f"Coupling matrix must have shape (L, L, q, q), got {J.shape}")
    return J


def one_hot_encoding(seq: List[str], alphabet: List[str]) -> np.ndarray:
    """Return one-hot encoding of the sequence."""
    q = len(alphabet)
    L = len(seq)
    encoding = np.zeros((L, q), dtype=float)
    for i, s in enumerate(seq):
        if s not in alphabet:
            raise ValueError(f"Character {s} not in alphabet {alphabet}")
        encoding[i, alphabet.index(s)] = 1.0
    return encoding


def compute_energy(seq: List[str], alphabet: List[str], J: np.ndarray) -> float:
    """Compute total energy of the current sequence (pairwise Potts terms only)."""
    L = len(seq)
    E = 0.0
    for i in range(L):
        idx_i = alphabet.index(seq[i])
        for j in range(i + 1, L):
            idx_j = alphabet.index(seq[j])
            E -= J[i, j, idx_i, idx_j]
    return E


def compute_local_field(
    seq: List[str], alphabet: List[str], J: np.ndarray, i: int
) -> np.ndarray:
    """Compute the local field energy contribution for each possible letter at site i."""
    L = len(seq)
    q = len(alphabet)
    seq_oh = one_hot_encoding(seq, alphabet)
    h = np.zeros(q, dtype=float)
    for j in range(L):
        if j == i:
            continue
        s_j = int(np.argmax(seq_oh[j]))
        h -= J[i, j, :, s_j]
    return h


def compute_deltaE(
    seq: List[str], alphabet: List[str], J: np.ndarray, i: int, new_letter: str
) -> float:
    """Compute energy difference ΔE for a proposed single-site mutation."""
    # Preserve the original left-to-right summation; avoid building a full one-hot MSA.
    codes = np.fromiter(map(alphabet.index, seq), dtype=np.intp, count=len(seq))
    sites = np.arange(len(seq))
    delta = (
        J[i, sites, codes[i], codes] - J[i, sites, alphabet.index(new_letter), codes]
    )
    delta[i] = 0.0
    return np.cumsum(delta, dtype=np.float64)[-1]


def mc_step(
    seq: List[str],
    alphabet: List[str],
    J: np.ndarray,
    T: float,
    dynamics: str,
    current_energy: float,
) -> Tuple[List[str], float, bool, Optional[Tuple[int, str, str, float]]]:
    """
    Perform one Monte Carlo step and return updated (seq, energy, accepted?, mutation_info).

    mutation_info is (site_i, old_letter, new_letter, dE) if accepted else None.
    """
    L = len(seq)
    i = random.randrange(L)
    old_letter = seq[i]

    if dynamics == "gibbs":
        local_field = compute_local_field(seq, alphabet, J, i)
        probs = np.exp(-local_field / T)
        probs /= np.sum(probs)
        new_idx = np.random.choice(len(alphabet), p=probs)
        new_letter = alphabet[int(new_idx)]

        if new_letter != old_letter:
            dE = compute_deltaE(seq, alphabet, J, i, new_letter)
            seq[i] = new_letter
            current_energy += dE
            return seq, current_energy, True, (i, old_letter, new_letter, dE)

        return seq, current_energy, False, None

    # Metropolis or Glauber proposal
    new_letter = random.choice(alphabet)
    if new_letter == old_letter:
        return seq, current_energy, False, None

    dE = compute_deltaE(seq, alphabet, J, i, new_letter)

    if dynamics == "glauber":
        acc_prob = 1.0 / (1.0 + np.exp(dE / T))
    elif dynamics == "metropolis":
        acc_prob = 1.0 if dE <= 0 else np.exp(-dE / T)
    else:
        raise ValueError(f"Unknown dynamics type: {dynamics}")

    if random.random() < acc_prob:
        seq[i] = new_letter
        current_energy += dE
        return seq, current_energy, True, (i, old_letter, new_letter, dE)

    return seq, current_energy, False, None


def steps_from_branch_length_int(bl: Optional[float]) -> int:
    """
    Branch lengths in the input Newick are assumed to ALREADY be in integer attempted steps.
    We still defensively accept floats that are extremely close to an integer.
    """
    if bl is None or bl < 0:
        raise ValueError("Expected nonnegative lengths on every child edge")
    n = int(round(float(bl)))
    if abs(float(bl) - n) > 1e-6:
        raise ValueError(
            f"Branch length {bl} is not an integer step count (difference {abs(float(bl) - n)}). "
            "If your tree should contain integer step lengths, re-export it accordingly."
        )
    return max(0, n)


class AcceptedMoveLogger:
    """
    Logs every accepted move (and the resulting sequence) either into:
      - a single global TSV (--out-accepted-tsv), and/or
      - per-branch FASTA files (--out-accepted-fasta-dir), one file per parent->child edge.

    TSV columns:
      parent, child, attempt_idx, accept_idx, site, old, new, dE, energy, seq
    """

    def __init__(self, tsv_path: Optional[str], fasta_dir: Optional[str]):
        self.tsv_path = tsv_path
        self.fasta_dir = fasta_dir
        self._tsv_fh = None
        self._fasta_fhs: Dict[Tuple[str, str], object] = {}

        if self.fasta_dir is not None:
            os.makedirs(self.fasta_dir, exist_ok=True)

        if self.tsv_path is not None:
            self._tsv_fh = open(self.tsv_path, "w")
            self._tsv_fh.write(
                "parent\tchild\tattempt_idx\taccept_idx\tsite\told\tnew\tdE\tenergy\tseq\n"
            )

    def _branch_fasta_handle(self, parent: str, child: str):
        key = (parent, child)
        if key in self._fasta_fhs:
            return self._fasta_fhs[key]
        fname = f"{parent}__{child}.fa".replace("/", "_")
        path = os.path.join(self.fasta_dir, fname)
        fh = open(path, "w")
        self._fasta_fhs[key] = fh
        return fh

    def log(
        self,
        parent: str,
        child: str,
        attempt_idx: int,
        accept_idx: int,
        site: int,
        old: str,
        new: str,
        dE: float,
        energy: float,
        seq_str: str,
    ):
        if self._tsv_fh is not None:
            self._tsv_fh.write(
                f"{parent}\t{child}\t{attempt_idx}\t{accept_idx}\t{site}\t{old}\t{new}\t{dE:.6f}\t{energy:.6f}\t{seq_str}\n"
            )

        if self.fasta_dir is not None:
            fh = self._branch_fasta_handle(parent, child)
            fh.write(
                f">{parent}->{child} accept={accept_idx} attempt={attempt_idx} site={site} {old}->{new} dE={dE:.6f} E={energy:.6f}\n"
            )
            fh.write(seq_str + "\n")

    def close(self):
        if self._tsv_fh is not None:
            self._tsv_fh.close()
            self._tsv_fh = None
        for fh in self._fasta_fhs.values():
            fh.close()
        self._fasta_fhs.clear()


def evolve_along_branch(
    parent_seq: List[str],
    parent_energy: float,
    n_steps: int,
    alphabet: List[str],
    J: np.ndarray,
    T: float,
    dynamics: str,
    pbar=None,
    update_every: int = 5000,
    *,
    parent_label: Optional[str] = None,
    child_label: Optional[str] = None,
    accepted_logger: Optional[AcceptedMoveLogger] = None,
) -> Tuple[List[str], float, float, int]:
    """
    Evolve a copy of the parent sequence for n_steps attempted moves.
    Returns (child_seq, child_energy, acceptance_rate, accepted_moves).

    If accepted_logger is provided, logs EVERY accepted move (and the resulting sequence).
    """
    seq = parent_seq.copy()
    E = float(parent_energy)
    accepted = 0
    attempt_idx = 0

    if n_steps <= 0:
        return seq, E, 0.0, 0

    remaining = n_steps
    while remaining > 0:
        k = update_every if remaining >= update_every else remaining
        for _ in range(k):
            attempt_idx += 1
            seq, E, acc, mut = mc_step(seq, alphabet, J, T, dynamics, E)
            if acc:
                accepted += 1
                if (
                    accepted_logger is not None
                    and parent_label is not None
                    and child_label is not None
                    and mut is not None
                ):
                    site, old, new, dE = mut
                    accepted_logger.log(
                        parent=parent_label,
                        child=child_label,
                        attempt_idx=attempt_idx,
                        accept_idx=accepted,
                        site=site,
                        old=old,
                        new=new,
                        dE=dE,
                        energy=E,
                        seq_str="".join(seq),
                    )
        remaining -= k
        if pbar is not None:
            pbar.update(k)

    acc_rate = accepted / n_steps
    return seq, E, acc_rate, accepted


def write_fasta(records: List[Tuple[str, str]], out_fasta: str) -> None:
    with open(out_fasta, "w") as f:
        for name, seq in records:
            f.write(f">{name}\n{seq}\n")


def label_tree_internal_nodes(
    t: dendropy.Tree,
    root_label: str = "Root",
    internal_prefix: str = "Internal_",
) -> None:
    """
    Deterministically label internal nodes (and root) in preorder traversal.
    Leaves (tips) keep their existing taxon labels.
    """
    internal_counter = 0
    for node in t.preorder_node_iter():
        if node is t.seed_node:
            node.label = root_label
            continue
        if node.is_leaf():
            continue
        internal_counter += 1
        node.label = f"{internal_prefix}{internal_counter}"


def get_node_label(node: dendropy.Node) -> str:
    """
    Canonical node name for logging/FASTA:
      - leaf: taxon label (must exist)
      - internal: node.label (must exist after labeling)
    """
    if node.is_leaf():
        if node.taxon is None or not node.taxon.label:
            raise ValueError(
                "Found a leaf without a taxon label; cannot ensure stable IDs."
            )
        return node.taxon.label
    if not node.label:
        raise RuntimeError(
            "Internal node is missing label (labeling pass did not run?)"
        )
    return node.label


def write_tree_newick(t: dendropy.Tree, out_path: str) -> None:
    t.write(
        path=out_path,
        schema="newick",
        suppress_rooting=False,
        unquoted_underscores=True,
    )


def run_tree_simulation(
    seq_file: str,
    tree_file: str,
    J_file: str,
    alphabet_str: str,
    T: float,
    dynamics: str,
    out_fasta: str,
    out_internal_fasta: Optional[str],
    out_branch_log: Optional[str],
    out_tree_newick: Optional[str],
    out_tree_original_labeled: Optional[str],
    seed: Optional[int],
    force_rooted: bool,
    update_every: int,
    out_accepted_tsv: Optional[str],
    out_accepted_fasta_dir: Optional[str],
) -> None:
    if update_every < 1 or T <= 0 or not np.isfinite(T):
        raise ValueError("Positive temperature and update interval required")
    # Seed control for reproducibility
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    root_seq = load_sequence(seq_file)
    alphabet = list(alphabet_str)
    L = len(root_seq)
    q = len(alphabet)

    print("Sequence length:", L, "Alphabet length:", q)
    print("Alphabet:", alphabet)
    print(f"Running {dynamics} dynamics at T={T}")

    # Preserve your sign convention: J = -load_couplings(...)
    J = -load_couplings(J_file, L, q)

    # Parse tree
    t = dendropy.Tree.get(
        path=tree_file,
        schema="newick",
        rooting="force-rooted" if force_rooted else "default-rooted",
        preserve_underscores=True,
    )

    if t.seed_node is None:
        raise ValueError("Tree parsing failed: seed_node is None (invalid Newick?)")

    # Label internals deterministically, then write the original edge lengths before updating them
    label_tree_internal_nodes(t, root_label="Root", internal_prefix="Internal_")
    if out_tree_original_labeled is not None:
        write_tree_newick(t, out_tree_original_labeled)

    # Precompute total attempted steps for a global progress bar
    total_attempted = 0
    for node in t.preorder_node_iter():
        for child in node.child_node_iter():
            total_attempted += steps_from_branch_length_int(child.edge_length)
    print(f"Total attempted MC steps across tree: {total_attempted}")

    # Storage for sequences/energies at nodes
    node_seq: Dict[int, List[str]] = {}
    node_energy: Dict[int, float] = {}

    # Initialize root
    root_E = compute_energy(root_seq, alphabet, J)
    node_seq[id(t.seed_node)] = root_seq
    node_energy[id(t.seed_node)] = root_E
    print(f"Root energy: {root_E:.6f}")

    # Optional branch log rows
    branch_rows = []

    accepted_logger = None
    if out_accepted_tsv is not None or out_accepted_fasta_dir is not None:
        accepted_logger = AcceptedMoveLogger(out_accepted_tsv, out_accepted_fasta_dir)
        print("Accepted-move logging enabled:")
        if out_accepted_tsv is not None:
            print("  TSV:", out_accepted_tsv)
        if out_accepted_fasta_dir is not None:
            print("  FASTA dir:", out_accepted_fasta_dir)

    try:
        # Traverse with a progress bar
        with tqdm(total=total_attempted, unit="step", dynamic_ncols=True) as pbar:
            for parent in t.preorder_node_iter():
                pkey = id(parent)
                if pkey not in node_seq:
                    raise RuntimeError(
                        "Internal error: parent sequence missing during traversal."
                    )

                parent_s = node_seq[pkey]
                parent_E = node_energy[pkey]
                p_label = get_node_label(parent)

                for child in parent.child_node_iter():
                    original_bl = child.edge_length
                    n_steps = steps_from_branch_length_int(original_bl)
                    c_label = get_node_label(child)

                    child_s, child_E, acc_rate, accepted_moves = evolve_along_branch(
                        parent_seq=parent_s,
                        parent_energy=parent_E,
                        n_steps=n_steps,
                        alphabet=alphabet,
                        J=J,
                        T=T,
                        dynamics=dynamics,
                        pbar=pbar,
                        update_every=update_every,
                        parent_label=p_label,
                        child_label=c_label,
                        accepted_logger=accepted_logger,
                    )

                    # Save node state
                    node_seq[id(child)] = child_s
                    node_energy[id(child)] = child_E

                    # Overwrite edge length with accepted moves
                    child.edge_length = float(accepted_moves)

                    # Branch summary log
                    if out_branch_log is not None:
                        branch_rows.append(
                            (
                                p_label,
                                c_label,
                                original_bl if original_bl is not None else 0.0,
                                n_steps,
                                accepted_moves,
                                acc_rate,
                                child_E,
                            )
                        )
    finally:
        if accepted_logger is not None:
            accepted_logger.close()

    # Write tip FASTA
    tip_records: List[Tuple[str, str]] = []
    for leaf in t.leaf_node_iter():
        name = get_node_label(leaf)
        tip_records.append((name, "".join(node_seq[id(leaf)])))

    write_fasta(tip_records, out_fasta)
    print(f"Wrote {len(tip_records)} tip sequences to: {out_fasta}")

    # Optionally write internal+tips FASTA with stable labels matching the labeled tree
    if out_internal_fasta is not None:
        all_records: List[Tuple[str, str]] = []
        for node in t.preorder_node_iter():
            name = get_node_label(node)
            all_records.append((name, "".join(node_seq[id(node)])))
        write_fasta(all_records, out_internal_fasta)
        print(
            f"Wrote {len(all_records)} node sequences (incl. internal) to: {out_internal_fasta}"
        )

    # Optionally write branch log TSV
    if out_branch_log is not None:
        with open(out_branch_log, "w") as f:
            f.write(
                "parent\tchild\torig_branch_length\tn_steps\taccepted_moves\taccept_rate\tchild_energy\n"
            )
            for row in branch_rows:
                f.write(
                    f"{row[0]}\t{row[1]}\t{row[2]}\t{row[3]}\t{row[4]}\t{row[5]:.6f}\t{row[6]:.6f}\n"
                )
        print(f"Wrote branch log to: {out_branch_log}")

    # Optionally write the simulated tree as Newick (branch lengths = accepted moves)
    if out_tree_newick is not None:
        write_tree_newick(t, out_tree_newick)
        print(
            f"Wrote simulated tree with accepted-move branch lengths to: {out_tree_newick}"
        )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Potts model Monte Carlo evolution along a Newick tree.\n"
            "Input branch lengths are assumed to already be integer attempted step counts.\n"
            "Output tree (optional) has branch lengths set to accepted moves.\n"
            "Optionally log EVERY accepted move with the resulting sequence."
        )
    )
    parser.add_argument(
        "seq_file", type=str, help="Root/initial sequence file (single line)."
    )
    parser.add_argument(
        "tree_file",
        type=str,
        help="Newick tree file (branch lengths are integer attempted steps).",
    )
    parser.add_argument("J_file", type=str, help="Coupling matrix file (.npy, Lq×Lq).")

    parser.add_argument(
        "--alphabet", required=True, help="Alphabet order, e.g. -ACDEFGHIKLMNPQRSTVWY"
    )
    parser.add_argument("--T", type=float, default=1.0, help="Temperature.")
    parser.add_argument(
        "--dynamics",
        type=str,
        choices=["glauber", "metropolis", "gibbs"],
        default="glauber",
        help="Dynamics type.",
    )

    parser.add_argument(
        "--out-fasta",
        type=str,
        default="tips.fasta",
        help="Output FASTA for tip sequences.",
    )
    parser.add_argument(
        "--out-internal-fasta",
        type=str,
        default=None,
        help="Optional output FASTA including internal nodes (and tips). Names match labeled tree: Root/Internal_k/TipLabel",
    )
    parser.add_argument(
        "--out-branch-log",
        type=str,
        default=None,
        help="Optional TSV log per branch (includes accepted_moves). Node IDs match labeled tree.",
    )
    parser.add_argument(
        "--out-tree-newick",
        type=str,
        default=None,
        help="Optional output Newick: same topology, but branch lengths set to accepted moves (internal nodes labeled).",
    )
    parser.add_argument(
        "--out-tree-original-labeled",
        type=str,
        default=None,
        help="Optional output Newick: original input branch lengths, but internal nodes labeled (Root/Internal_k).",
    )

    parser.add_argument(
        "--out-accepted-tsv",
        type=str,
        default=None,
        help="Optional TSV logging EVERY accepted move across the whole simulation (includes resulting sequence).",
    )
    parser.add_argument(
        "--out-accepted-fasta-dir",
        type=str,
        default=None,
        help="Optional directory; writes one FASTA per branch, containing EVERY accepted state (resulting sequence).",
    )

    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--force-rooted",
        action="store_true",
        help="Force the Newick to be treated as rooted at its top-level split.",
    )

    parser.add_argument(
        "--progress-update-every",
        type=int,
        default=5000,
        help="Progress bar update granularity in attempted steps (larger = lower overhead).",
    )

    args = parser.parse_args()

    run_tree_simulation(
        seq_file=args.seq_file,
        tree_file=args.tree_file,
        J_file=args.J_file,
        alphabet_str=args.alphabet,
        T=args.T,
        dynamics=args.dynamics,
        out_fasta=args.out_fasta,
        out_internal_fasta=args.out_internal_fasta,
        out_branch_log=args.out_branch_log,
        out_tree_newick=args.out_tree_newick,
        out_tree_original_labeled=args.out_tree_original_labeled,
        seed=args.seed,
        force_rooted=args.force_rooted,
        update_every=args.progress_update_every,
        out_accepted_tsv=args.out_accepted_tsv,
        out_accepted_fasta_dir=args.out_accepted_fasta_dir,
    )


if __name__ == "__main__":
    main()
