import random
from pathlib import Path

import matplotlib.pyplot as plt
import pytorch_lightning as L
import torch

from utils.model_common import MyDataModule
from utils.model_selection import MODEL_NAMES, get_model_class


LEARNING_CURVES = {
    "elbo_loss": "ELBO loss",
    "vae_acc": "Reconstruction accuracy",
    "cov_loss": "Covariance loss",
    "embed_dist_loss": "Embedding distance loss",
    "elbo_dist_loss": "ELBO + weighted distance loss",
}


class MetricTracker(L.Callback):
    def __init__(self):
        self.collection = {
            f"{stage}_{metric}": []
            for stage in ("train", "val")
            for metric in LEARNING_CURVES
        }

    def _record(self, trainer, stage):
        for metric in LEARNING_CURVES:
            key = f"{stage}_{metric}"
            self.collection[key].append(trainer.callback_metrics[key].item())

    def on_train_epoch_end(self, trainer, pl_module):
        self._record(trainer, "train")

    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self._record(trainer, "val")


def train(args, data_name, train_seqs, val_seqs, seq_depth, inputs=None):
    seq_len = train_seqs.shape[1]
    if train_seqs.shape[0] < args.batch_size:
        raise ValueError(
            f"Training split has {train_seqs.shape[0]} sequences. "
            "Set --batch_size to fit at least one full minibatch."
        )
    if val_seqs.shape[0] == 0 or val_seqs.shape[1] != seq_len:
        raise ValueError("Validation requires a nonempty alignment matching the training length.")

    cov_loss_weight = args.cov_loss_weight
    if cov_loss_weight is None:
        cov_loss_weight = args.batch_size * seq_len

    model_name = MODEL_NAMES[args.version]
    geometry_tag = f"-Curv{args.curvature}" if args.version == "hyperbolic" else ""
    run_name = (
        f"{model_name}-{data_name}-E{args.epochs}-TR{args.train_ratio}-VR{args.val_ratio}"
        f"{geometry_tag}-LD{args.latent_dim}-LR{args.learning_rate}"
        f"-BS{args.batch_size}-CLW{cov_loss_weight:g}-PD{args.pdist_threshold:g}"
        f"-DW{args.distance_loss_weight:g}-CM{args.correlation_multiplier:g}-U{args.vae_updates}"
    )
    output = Path(args.output)
    plot_dir = output / run_name / "plots"
    checkpoint_dir = output / "checkpoints" / run_name
    plot_dir.mkdir(parents=True, exist_ok=True)

    sampler_seed = args.sampler_seed
    if sampler_seed is None:
        sampler_seed = random.randrange(100000)
    print(f"Training {run_name} with sampler seed {sampler_seed}")

    data = MyDataModule(
        batch_size=args.batch_size,
        seq_depth=seq_depth,
        num_divergence_strata=args.num_divergence_strata,
        gap_token=args.gap_token,
        sampler_seed=sampler_seed,
        num_workers=args.num_workers,
    )
    data.set_data({"train": train_seqs, "valid": val_seqs})
    model_class = get_model_class(args.version)
    geometry_options = {}
    if args.version == "hyperbolic":
        geometry_options = dict(curvature=args.curvature, posterior=args.post, prior=args.prior)
    model = model_class(
        input_shape=(seq_len, seq_depth),
        latent_dim=args.latent_dim,
        vae_learning_rate=args.learning_rate,
        cov_loss_weight=cov_loss_weight,
        p_dist_threshold=args.pdist_threshold,
        distance_loss_weight=args.distance_loss_weight,
        correlation_multiplier=args.correlation_multiplier,
        vae_updates=args.vae_updates,
        max_bad_gradient_updates=args.max_bad_gradient_updates,
        **geometry_options,
    )

    from utils.provenance import manifest, dump
    record = manifest(output / run_name, args, model, inputs or {}, dataset=data_name,
                      sampler_seed=sampler_seed, cov_loss_weight=cov_loss_weight,
                      train_shape=train_seqs.shape, validation_shape=val_seqs.shape,
                      monitor="val_elbo_loss")
    tracker = MetricTracker()
    trainer = L.Trainer(
        max_epochs=args.epochs,
        deterministic=True if getattr(args, "deterministic", False) else None,
        devices=1,
        default_root_dir=str(output),
        callbacks=[
            tracker,
            L.callbacks.ModelCheckpoint(dirpath=checkpoint_dir, monitor="val_elbo_loss"),
        ],
    )
    with torch.autograd.set_detect_anomaly(args.debug_anomaly):
        trainer.fit(model, data)

    best = trainer.checkpoint_callback
    dump(record / "checkpoint.json", {"best": best.best_model_path,
         "val_elbo_loss": float(best.best_model_score) if best.best_model_score is not None else None})
    fig, axes = plt.subplots(len(LEARNING_CURVES), 1, figsize=(12, 16))
    for ax, (metric, title) in zip(axes, LEARNING_CURVES.items()):
        ax.set_title(title)
        for stage in ("train", "val"):
            values = tracker.collection[f"{stage}_{metric}"]
            ax.plot(range(1, len(values) + 1), values, label=stage)
        ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "learning_curves.png")
    plt.close(fig)

    return model, run_name
