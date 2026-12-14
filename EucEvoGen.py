"""EucEvoGen model with a Euclidean latent space."""

import math

import torch
import torch.nn as nn
from pythae.models import VAE, VAEConfig
from pythae.models.base.base_utils import ModelOutput
from pythae.models.nn import BaseDecoder, BaseEncoder
from torch.nn.utils.parametrizations import spectral_norm

from utils.model_common import EvoGenModel, check_decoder_input, check_encoder_output, check_finite


class Encoder(BaseEncoder):
    def __init__(self, args,
                 activation=nn.ELU, device=None):
        super(Encoder, self).__init__()
        self.enc = nn.Sequential(
            spectral_norm(nn.Linear(math.prod(args.input_dim), 200)),
            activation(),
            nn.Dropout(0.3),
            spectral_norm(nn.Linear(200, 200)),
            activation(),
            nn.BatchNorm1d(200),
            spectral_norm(nn.Linear(200, 200)),
            activation(),
        )

        self.fc21 = spectral_norm(nn.Linear(200, args.latent_dim))
        self.fc22 = spectral_norm(nn.Linear(200, args.latent_dim))

        # Initialize weights
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Xavier/Glorot initialization
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        e = self.enc(x.reshape(x.shape[0], -1))
        mu = self.fc21(e)
        log_var = self.fc22(e)
        return ModelOutput(
            embedding=mu,
            log_covariance=log_var,
        )


class Decoder(BaseDecoder):
    """Map Euclidean latent coordinates to per-site residue probabilities."""
    def __init__(self, args,
                 activation=nn.ELU):
        super(Decoder, self).__init__()
        self.input_dim = args.input_dim
        self.dec = nn.Sequential(
            nn.Linear(args.latent_dim, 200),
            activation(),
            spectral_norm(nn.Linear(200, 200)),
            activation(),
            nn.Dropout(0.3),
            spectral_norm(nn.Linear(200, 200)),
            activation(),
            nn.Linear(200, math.prod(self.input_dim)),
        )
        self.activation_out = nn.Softmax(dim=-1)
        # Initialize weights
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Xavier/Glorot initialization
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, z):
        out = self.dec(z).reshape((z.shape[0],) + self.input_dim)  # reshape data
        out = self.activation_out(out)
        return ModelOutput(
            reconstruction=out
        )


class EucEvoGen(EvoGenModel):
    def __init__(
        self,
        input_shape,
        latent_dim,
        vae_learning_rate=2e-5,
        cov_loss_weight=1.0,
        p_dist_threshold=0.3,
        distance_loss_weight=1.0,
        correlation_multiplier=2.0,
        vae_updates=5,
        max_bad_gradient_updates=5,
    ):
        super().__init__(
            input_shape, vae_learning_rate, cov_loss_weight, p_dist_threshold,
            distance_loss_weight, correlation_multiplier, vae_updates, max_bad_gradient_updates,
        )
        self.save_hyperparameters()
        config = VAEConfig(
            input_dim=input_shape,
            latent_dim=latent_dim,
            reconstruction_loss="bce",
        )
        self.svae = VAE(model_config=config, encoder=Encoder(config), decoder=Decoder(config))
        self.svae.encoder.register_forward_hook(check_encoder_output)
        self.svae.decoder.register_forward_pre_hook(check_decoder_input)

    @property
    def vae(self):
        return self.svae

    def latent_distances(self, embeddings):
        return torch.cdist(embeddings, embeddings, p=2)

    def correlation_loss(self, latent_distances, p_distances):
        """Correlate Euclidean distance with the fraction of mismatched sites."""
        x = check_finite("correlation latent distances", latent_distances.reshape(-1))
        y = check_finite("correlation target distances", p_distances.reshape(-1))
        if self.p_dist_threshold > 0:
            mask = y < self.p_dist_threshold
            x, y = x[mask], y[mask]
        if x.numel() < 3:
            return x[:0].sum()

        x, y = x - x.mean(), y - y.mean()
        variance_x, variance_y = x.square().mean(), y.square().mean()
        check_finite("correlation latent variance", variance_x)
        check_finite("correlation target variance", variance_y)
        if variance_x.detach() == 0 or variance_y == 0:
            return x[:0].sum()
        correlation = (x * y).mean() / (variance_x.sqrt() * variance_y.sqrt() + 1e-6)
        return -self.correlation_multiplier * correlation
