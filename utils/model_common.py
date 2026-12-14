"""Data loading and optimizer steps shared by the EvoGen models."""

import math
import warnings
from typing import Iterator, Optional, Sequence

import numpy as np
import pytorch_lightning as L
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from torchmetrics.classification import Accuracy


def check_finite(name, tensor):
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"{name} contains NaN/Inf; stopping before update.")
    return tensor


def check_encoder_output(module, inputs, output):
    # Read-only hook: retain the exact original encoder computations.
    for name in ("embedding", "log_covariance", "log_concentration"):
        if hasattr(output, name):
            check_finite(f"encoder {name}", getattr(output, name))


def check_decoder_input(module, inputs):
    check_finite("decoder latent sample", inputs[0])


def consensus_p_distance(
    seqs: np.ndarray,
    *,
    ignore_index: Optional[int] = None,
) -> np.ndarray:
    """Return each sequence's p-distance from the training-set consensus.

    Parameters
    ----------
    seqs
        Integer-encoded array with shape ``(n_sequences, sequence_length)``.
    ignore_index
        Optional token (usually the gap token) excluded from both consensus
        estimation and p-distance denominators.
    """
    seqs = np.asarray(seqs)
    if seqs.ndim != 2:
        raise ValueError(f"Expected a 2-D sequence array, got shape {seqs.shape}.")
    if seqs.shape[0] == 0 or seqs.shape[1] == 0:
        raise ValueError("Cannot compute divergence scores for an empty array.")
    if not np.issubdtype(seqs.dtype, np.integer):
        raise TypeError("Sequences must be integer encoded before one-hot conversion.")

    consensus = np.empty(seqs.shape[1], dtype=seqs.dtype)
    consensus_valid = np.ones(seqs.shape[1], dtype=bool)

    for position in range(seqs.shape[1]):
        column = seqs[:, position]
        if ignore_index is not None:
            column = column[column != ignore_index]

        if column.size == 0:
            consensus[position] = ignore_index if ignore_index is not None else 0
            consensus_valid[position] = False
        else:
            # np.unique also works when token IDs do not begin at zero.
            values, counts = np.unique(column, return_counts=True)
            consensus[position] = values[np.argmax(counts)]

    valid = np.broadcast_to(consensus_valid, seqs.shape).copy()
    if ignore_index is not None:
        valid &= seqs != ignore_index

    mismatches = (seqs != consensus[None, :]) & valid
    denominator = valid.sum(axis=1)
    scores = np.divide(
        mismatches.sum(axis=1),
        denominator,
        out=np.zeros(seqs.shape[0], dtype=np.float64),
        where=denominator > 0,
    )
    return scores


class DivergenceStratifiedBatchSampler(Sampler):
    """Interleave equal-population divergence strata within every batch.

    The sampler does not oversample. Apart from a possible incomplete final
    batch, every index appears exactly once per epoch.
    """

    def __init__(
        self,
        divergence_scores: Sequence[float],
        batch_size: int,
        *,
        num_strata: int = 10,
        drop_last: bool = True,
        seed: int = 0,
    ) -> None:
        scores = np.asarray(divergence_scores, dtype=np.float64)
        if scores.ndim != 1 or scores.size == 0:
            raise ValueError("divergence_scores must be a non-empty 1-D array.")
        if not np.isfinite(scores).all():
            raise ValueError("divergence_scores contains NaN or infinite values.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if num_strata <= 0:
            raise ValueError("num_strata must be positive.")

        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0
        self.scores = scores

        # Rank-based strata have nearly equal population. This avoids the
        # empty-bin problem produced by equal-width p-distance bins.
        n_strata = min(int(num_strata), scores.size, self.batch_size)
        sorted_indices = np.argsort(scores, kind="stable")
        self.strata = [
            part.astype(np.int64, copy=False)
            for part in np.array_split(sorted_indices, n_strata)
            if part.size
        ]

    def set_epoch(self, epoch: int) -> None:
        """Allow deterministic reshuffling when called by a training loop."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if self.drop_last:
            return self.scores.size // self.batch_size
        return math.ceil(self.scores.size / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        shuffled = [rng.permutation(stratum) for stratum in self.strata]

        # Round-robin interleaving makes consecutive batch_size-sized blocks
        # contain approximately the same number of members from every stratum.
        order: list[int] = []
        max_size = max(len(stratum) for stratum in shuffled)
        n_strata = len(shuffled)
        for row in range(max_size):
            start = (row + self.epoch) % n_strata
            for offset in range(n_strata):
                stratum = shuffled[(start + offset) % n_strata]
                if row < len(stratum):
                    order.append(int(stratum[row]))

        usable = len(order)
        if self.drop_last:
            usable = (usable // self.batch_size) * self.batch_size

        for start in range(0, usable, self.batch_size):
            batch = order[start : start + self.batch_size]
            if len(batch) == self.batch_size or not self.drop_last:
                yield batch

        self.epoch += 1


class MyDataModule(L.LightningDataModule):
    def __init__(
        self,
        batch_size: int,
        seq_depth: int,
        *,
        num_divergence_strata: int = 10,
        gap_token: Optional[int] = None,
        sampler_seed: int = 0,
        num_workers: int = 2,
    ) -> None:
        super().__init__()
        self.seq_depth = seq_depth
        self.batch_size = batch_size
        self.num_divergence_strata = num_divergence_strata
        self.gap_token = gap_token
        self.sampler_seed = sampler_seed
        self.num_workers = num_workers
        self.data = None

    class SeqDataset(Dataset):
        def __init__(self, seqs: np.ndarray, seq_depth: int) -> None:
            self.seq_depth = seq_depth
            self.model_in = seqs

        def __len__(self) -> int:
            return self.model_in.shape[0]

        def __getitem__(self, idx: int):
            # Direct conversion avoids an unnecessary add/squeeze dimension.
            encoded = torch.as_tensor(self.model_in[idx], dtype=torch.long)
            one_hot = F.one_hot(encoded, num_classes=self.seq_depth).float()
            return one_hot, one_hot

    def set_data(self, data) -> None:
        self.data = data

    def setup(self, stage: Optional[str] = None) -> None:
        if self.data is None:
            raise RuntimeError("Call set_data(data) before setup().")

        if stage in (None, "fit"):
            train_sequences = np.asarray(self.data["train"])
            self.train_set = self.SeqDataset(train_sequences, self.seq_depth)
            self.val_set = self.SeqDataset(
                np.asarray(self.data["valid"]), self.seq_depth
            )

            if self.num_divergence_strata:
                self.train_divergence_scores = consensus_p_distance(
                    train_sequences, ignore_index=self.gap_token
                )
                self.train_batch_sampler = DivergenceStratifiedBatchSampler(
                    self.train_divergence_scores,
                    self.batch_size,
                    num_strata=self.num_divergence_strata,
                    drop_last=True,
                    seed=self.sampler_seed,
                )

        if stage == "test" or (stage is None and "test" in self.data):
            self.test_set = self.SeqDataset(
                np.asarray(self.data["test"]), self.seq_depth
            )

    def _worker_options(self) -> dict:
        return {
            "num_workers": self.num_workers,
            "persistent_workers": self.num_workers > 0,
        }

    def train_dataloader(self) -> DataLoader:
        if not self.num_divergence_strata:
            return DataLoader(
                self.train_set,
                batch_size=self.batch_size,
                shuffle=True,
                drop_last=True,
                generator=torch.Generator().manual_seed(self.sampler_seed),
                **self._worker_options(),
            )
        # batch_sampler replaces batch_size, shuffle, sampler, and drop_last.
        return DataLoader(
            self.train_set,
            batch_sampler=self.train_batch_sampler,
            **self._worker_options(),
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            **self._worker_options(),
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_set,
            batch_size=self.batch_size,
            shuffle=False,
            **self._worker_options(),
        )


class EvoGenModel(L.LightningModule):
    """Common VAE objective and optimizer loop for either latent geometry."""

    def __init__(
        self,
        input_shape,
        vae_learning_rate,
        cov_loss_weight,
        p_dist_threshold,
        distance_loss_weight,
        correlation_multiplier,
        vae_updates,
        max_bad_gradient_updates,
    ):
        super().__init__()
        if vae_updates < 1 or max_bad_gradient_updates < 1:
            raise ValueError("Update count and bad-gradient limit must be positive")
        weights = (cov_loss_weight, distance_loss_weight, correlation_multiplier)
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("Loss weights and correlation multiplier must be finite and nonnegative")

        self.input_shape = input_shape
        self.vae_learning_rate = vae_learning_rate
        self.cov_loss_weight = cov_loss_weight
        self.p_dist_threshold = p_dist_threshold
        self.distance_loss_weight = distance_loss_weight
        self.correlation_multiplier = correlation_multiplier
        self.vae_updates = vae_updates
        self.max_bad_gradient_updates = max_bad_gradient_updates
        self.bad_gradient_updates = 0
        self.automatic_optimization = False
        self.mse_fn = torch.nn.MSELoss()
        self.accuracy_mc_fn = Accuracy(task="multiclass", num_classes=input_shape[1])

    def pairwise_hamming_distance(self, points):
        # Get the indices of the max values (categories) along the last dimension
        sequences = torch.argmax(points, dim=-1)

        # Calculate the pairwise differences (broadcasted)
        p_distance = sequences.unsqueeze(1) != sequences.unsqueeze(0)

        # Sum over the last dimension to get the total difference for each pair
        distance_matrix = torch.count_nonzero(p_distance, dim=-1)
        return distance_matrix/self.input_shape[0]

    def forward(self, x):
        check_finite("VAE input", x)
        outputs = self.vae({"data": x})

        # Inspect intermediate outputs before the combined loss.
        names = (
            "z",
            "recon_x",
            "recon_loss",
            "reg_loss",       # Pythae's KL contribution
            "loss",
        )

        bad = []
        for name in names:
            value = getattr(outputs, name, None)
            if value is not None and not torch.isfinite(value).all():
                bad.append(name)

        if bad:
            print("\n--- Non-finite VAE forward pass ---", flush=True)

            for name in names:
                value = getattr(outputs, name, None)
                if value is None:
                    continue

                value = value.detach()
                finite_mask = torch.isfinite(value)
                finite_values = value[finite_mask]

                limits = (
                    f"min={finite_values.min().item():.6g}, "
                    f"max={finite_values.max().item():.6g}"
                    if finite_values.numel()
                    else "no finite values"
                )

                print(
                    f"{name}: "
                    f"NaN={torch.isnan(value).sum().item()}, "
                    f"Inf={torch.isinf(value).sum().item()}, "
                    f"{limits}",
                    flush=True,
                )

            raise FloatingPointError(
                f"Non-finite VAE outputs: {', '.join(bad)}"
            )

        return outputs

    def compute_cov_loss(self, labels, predictions):
        preds_cov = torch.cov(torch.flatten(predictions, start_dim=1))
        gt_cov = torch.cov(torch.flatten(labels, start_dim=1))
        per_pos_loss = self.mse_fn(gt_cov, preds_cov)
        return per_pos_loss*self.cov_loss_weight

    def _vae_optimizer_step(self, loss, optimizer, batch_idx):
        check_finite(f"VAE loss at batch {batch_idx}", loss)
        self.manual_backward(loss)
        bad_gradients = [
            name for name, parameter in self.vae.named_parameters()
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
        ]
        if bad_gradients:
            optimizer.zero_grad(set_to_none=True)
            self.bad_gradient_updates += 1
            message = (
                f"Skipped VAE update at epoch {self.current_epoch}, batch {batch_idx}: "
                f"non-finite gradients in {bad_gradients[:5]}; "
                f"skips={self.bad_gradient_updates}. "
                "Use --debug_anomaly to locate the backward operation."
            )
            if self.bad_gradient_updates >= self.max_bad_gradient_updates:
                raise FloatingPointError(message)
            warnings.warn(message, RuntimeWarning)
            return

        optimizer.step()
        # Detect non-finite optimizer state or weights immediately after the update.
        for name, parameter in self.vae.named_parameters():
            check_finite(f"VAE parameter after step {name}", parameter)
        for state in optimizer.optimizer.state.values():
            for name, value in state.items():
                if torch.is_tensor(value):
                    check_finite(f"VAE Adam state after step {name}", value)

    def _batch_losses(self, inputs, targets, p_distances):
        outputs = self(inputs)
        covariance_loss = self.compute_cov_loss(targets, outputs.recon_x)
        check_finite("weighted covariance loss", covariance_loss)
        embeddings = self.vae.encoder(inputs).embedding
        latent_distances = torch.relu(self.latent_distances(embeddings))
        distance_loss = self.correlation_loss(latent_distances, p_distances)
        return outputs, covariance_loss, distance_loss

    def _log_batch(self, stage, outputs, targets, covariance_loss, distance_loss):
        accuracy = self.accuracy_mc_fn(
            outputs.recon_x.argmax(dim=-1), targets.argmax(dim=-1)
        )
        self.log_dict(
            {
                f"{stage}_elbo_loss": outputs.loss,
                f"{stage}_vae_acc": accuracy,
                f"{stage}_cov_loss": covariance_loss,
                f"{stage}_embed_dist_loss": distance_loss,
                f"{stage}_elbo_dist_loss": outputs.loss + self.distance_loss_weight * distance_loss,
            },
            on_step=False,
            on_epoch=True,
            prog_bar=stage == "train",
            batch_size=targets.shape[0],
        )

    def training_step(self, batch, batch_idx):
        inputs, targets = batch
        optimizer = self.optimizers()
        p_distances = self.pairwise_hamming_distance(inputs)

        # Each update recomputes the forward pass on the same minibatch.
        for _ in range(self.vae_updates):
            optimizer.zero_grad()
            outputs, covariance_loss, distance_loss = self._batch_losses(
                inputs, targets, p_distances
            )
            loss = outputs.loss + covariance_loss + self.distance_loss_weight * distance_loss
            self._vae_optimizer_step(loss, optimizer, batch_idx)

        self._log_batch("train", outputs, targets, covariance_loss, distance_loss)

    def validation_step(self, batch, batch_idx):
        inputs, targets = batch
        p_distances = self.pairwise_hamming_distance(inputs)
        outputs, covariance_loss, distance_loss = self._batch_losses(
            inputs, targets, p_distances
        )
        self._log_batch("val", outputs, targets, covariance_loss, distance_loss)

    def configure_optimizers(self):
        return torch.optim.Adam(self.vae.parameters(), lr=self.vae_learning_rate)
