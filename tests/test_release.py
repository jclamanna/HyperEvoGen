import tempfile
import unittest
from pathlib import Path

import numpy as np
from utils.tree_inference import (
    load_tip_alignment, distance_matrices, infer_neighbor_joining,
    inference_distances, read_asr_tree, save_neighbor_joining,
)


class ReleaseChecks(unittest.TestCase):
    def test_tip_identity(self):
        labels = [f"Tip_{i}" for i in range(9)] + ["a:b", "sp|23|Y", "3"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tips.fa"
            path.write_text("".join(f">{x} description\nA-\nCA\n" for x in labels))
            seqs, ids = load_tip_alignment(path, "-AC", 4)
            self.assertEqual(ids, labels)
            self.assertEqual(seqs.shape, (12, 4))
            # An additive distance matrix makes a leaf swap detectable.
            lengths = np.arange(1., 13.)
            distances = lengths[:, None] + lengths
            np.fill_diagonal(distances, 0)
            for backend in ("biotite", "dendropy"):
                tree = infer_neighbor_joining(distances, labels, backend)
                save_neighbor_joining(tree, tmp, backend)
                parsed = read_asr_tree(Path(tmp) / (backend + ".nwk"), ids)
                pdm = parsed.phylogenetic_distance_matrix()
                for i, label in enumerate(labels):
                    for j, other in enumerate(labels):
                        self.assertAlmostEqual(pdm(parsed.find_node_with_taxon_label(label).taxon,
                                                   parsed.find_node_with_taxon_label(other).taxon),
                                               distances[i, j], places=4)
            with self.assertRaises(ValueError):
                read_asr_tree(Path(tmp) / "biotite.nwk", ids[:-1])
            with self.assertRaises(ValueError):
                load_tip_alignment(path, "-AC", 5)
            path.write_text(">a\nAC\n>a\nCC\n")
            with self.assertRaises(ValueError):
                load_tip_alignment(path, "-AC", 2)

    def test_plain_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tips"
            path.write_text("AC-\nAAA\nCCC\n")
            rows, ids = load_tip_alignment(path, "-AC", 3)
            self.assertEqual(ids, ["0", "1", "2"])
            np.testing.assert_array_equal(rows[0], [1, 2, 0])

    def test_distances(self):
        seqs = np.array([[1, 2, 0], [1, 1, 1], [2, 2, 0]])
        for curvature in (None, 1.0, 0.5):
            x = np.array([[0.1, 0.2], [-0.2, 0.1], [0.3, 0.]])
            d, h = distance_matrices(seqs, x, curvature)
            np.testing.assert_array_equal(h, [[0, 2, 1], [2, 0, 3], [1, 3, 0]])
            for i, a in enumerate(x):
                for j, b in enumerate(x):
                    expected = np.linalg.norm(a - b)
                    if curvature:
                        c = curvature
                        expected = np.arccosh(1 + 2*c*expected**2 /
                            ((1-c*a.dot(a))*(1-c*b.dot(b)))) / np.sqrt(c)
                    self.assertAlmostEqual(d[i, j], expected)

    def test_hybrid_against_original(self):
        h = np.array([[0, 1, 4], [1, 0, 8], [4, 8, 0]])
        latent = np.array([[0., 2, 3], [2, 0, 7], [3, 7, 0]])
        p = h / 10
        w = 1 / (1 + np.exp(-10 * (p - 0.4)))
        expected = (1-w)*p + w*(latent/3)*0.4
        stats = {}
        result = inference_distances(latent, h, 10, mixture_vals=(10, .4, .2), report=stats)
        np.testing.assert_allclose(result, expected)
        self.assertEqual(stats["calibration_pairs"], 1)
        for matrix, cutoff in [(latent, .7), (latent*0, .4)]:
            with self.assertRaises(ValueError):
                inference_distances(matrix, h, 10, mixture_vals=(10, cutoff, .01))
