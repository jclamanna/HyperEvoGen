"""HyperEvoGen model with a Poincaré latent space."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from pythae.models import PoincareVAE, PoincareVAEConfig
from pythae.models.base.base_utils import ModelOutput
from pythae.models.nn import BaseDecoder, BaseEncoder
from pythae.models.pvae.pvae_utils import PoincareBall
from torch.nn.utils.parametrizations import spectral_norm

from utils.model_common import EvoGenModel, check_decoder_input, check_encoder_output, check_finite


class RiemannianLayer(nn.Module):
    def __init__(self, in_features, out_features, manifold, over_param, weight_norm):
        super(RiemannianLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.manifold = manifold
        self._weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.over_param = over_param
        self.weight_norm = weight_norm
        self._bias = nn.Parameter(torch.Tensor(out_features, 1))
        self.reset_parameters()

    @property
    def weight(self):
        return self.manifold.transp0(self.bias, self._weight) # weight \in T_0 => weight \in T_bias

    @property
    def bias(self):
        if self.over_param:
            return self._bias
        else:
            return self.manifold.expmap0(self._weight * self._bias) # reparameterisation of a point on the manifold

    def reset_parameters(self):
        nn.init.kaiming_normal_(self._weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self._weight)
        bound = 4 / math.sqrt(fan_in+1e-3)
        nn.init.uniform_(self._bias, -bound, bound)
        if self.over_param:
            with torch.no_grad(): self._bias.set_(self.manifold.expmap0(self._bias))


class GeodesicLayer(RiemannianLayer):
    def __init__(self, in_features, out_features, manifold, over_param=False, weight_norm=False):
        super(GeodesicLayer, self).__init__(in_features, out_features, manifold, over_param, weight_norm)

    def forward(self, input):
        input = input.unsqueeze(0)
        input = input.unsqueeze(-2).expand(*input.shape[:-(len(input.shape) - 2)], self.out_features, self.in_features)
        res = self.manifold.normdist2plane(input, self.bias, self.weight,
                                               signed=True, norm=self.weight_norm)
        return res


class Encoder(BaseEncoder):
    def __init__(self, args,
                 activation=nn.ELU, device=None):
        super(Encoder, self).__init__()
        '''
        Use nn.ModuleList if you want to generate a variable number of layers
        and apply them manually in a for loop inside the forward pass
        '''
        # self.linear_layers = nn.ModuleList([for _ in range(num_layers)])
        self.manifold = PoincareBall(dim=args.latent_dim, c=args.curvature)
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
        mu = self.manifold.expmap0(mu)
        return ModelOutput(
            embedding=mu,
            log_covariance=torch.log(torch.clamp(F.softplus(self.fc22(e)), min=1e-3)),
            log_concentration=torch.log(F.softplus(self.fc22(e)) + 1e-3),
        )


class Decoder(BaseDecoder):
    """ First layer is a Hypergyroplane followed by usual decoder """
    def __init__(self, args,
                 activation=nn.ELU):
        super(Decoder, self).__init__()
        self.input_dim = args.input_dim
        self.manifold = PoincareBall(dim=args.latent_dim, c=args.curvature)
        self.dec = nn.Sequential(
            GeodesicLayer(args.latent_dim, 200, self.manifold),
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


class KLStablePoincareVAE(PoincareVAE):
    """Original reconstruction loss; double-precision KL evaluation."""

    def loss_function(self, recon_x, x, z, qz_x):
        # Preserve Pythae's original reconstruction calculation.
        if self.model_config.reconstruction_loss == "bce":
            recon_loss = F.binary_cross_entropy(
                recon_x.reshape(x.shape[0], -1),
                x.reshape(x.shape[0], -1),
                reduction="none",
            ).sum(dim=-1)

        elif self.model_config.reconstruction_loss == "mse":
            recon_loss = 0.5 * F.mse_loss(
                recon_x.reshape(x.shape[0], -1),
                x.reshape(x.shape[0], -1),
                reduction="none",
            ).sum(dim=-1)

        else:
            raise ValueError("Unsupported reconstruction loss")

        # Cast BEFORE evaluating densities; casting a NaN afterward cannot help.
        # These casts preserve the gradient connection.
        z64 = z.double()
        mu64 = qz_x.loc.double()
        scale64 = qz_x.scale.double()

        curvature = float(self.model_config.curvature)

        for name, points in (("sample z", z64), ("posterior mean", mu64)):
            check_finite(name, points)
            margin = 1.0 - curvature * points.square().sum(dim=-1)

            if (margin <= 0).any():
                raise FloatingPointError(
                    f"{name} is on/outside the Poincare ball: "
                    f"min(1-c*||z||²)={margin.min().item():.8g}"
                )

        check_finite("posterior scale", scale64)
        if (scale64 <= 0).any():
            raise FloatingPointError("Posterior scale must be positive")

        # Rebuild distributions in double precision. Do not resample or project.
        posterior64 = self.posterior(
            loc=mu64,
            scale=scale64,
            manifold=self.latent_manifold,
        )

        prior64 = self.prior(
            loc=self._pz_mu.double(),
            scale=self._pz_logvar.double().exp(),
            manifold=self.latent_manifold,
        )

        log_q = posterior64.log_prob(z64)
        log_p = prior64.log_prob(z64)

        check_finite("float64 posterior log_prob", log_q)
        check_finite("float64 prior log_prob", log_p)

        # Preserve Pythae's original reduction.
        kld = (log_q - log_p).sum(-1).squeeze(0)
        check_finite("float64 per-sample KL", kld)

        total = (recon_loss.double() + kld).mean()
        check_finite("float64 total VAE loss", total)

        return total, recon_loss.mean(), kld.mean()


class HyperEvoGen(EvoGenModel):
    def __init__(
        self,
        input_shape,
        latent_dim,
        vae_learning_rate=2e-5,
        curvature=1.0,
        posterior="wrapped_normal",
        prior="riemannian_normal",
        cov_loss_weight=1.0,
        p_dist_threshold=0.3,
        distance_loss_weight=1.0,
        correlation_multiplier=1000.0,
        vae_updates=5,
        max_bad_gradient_updates=5,
    ):
        super().__init__(
            input_shape, vae_learning_rate, cov_loss_weight, p_dist_threshold,
            distance_loss_weight, correlation_multiplier, vae_updates, max_bad_gradient_updates,
        )
        self.save_hyperparameters()
        self.curvature = curvature
        model_config = PoincareVAEConfig(
            input_dim=input_shape,
            latent_dim=latent_dim,
            reconstruction_loss="bce",
            prior_distribution=prior,
            posterior_distribution=posterior,
            curvature=curvature,
        )
        self.pvae = KLStablePoincareVAE(
            model_config=model_config,
            encoder=Encoder(model_config),
            decoder=Decoder(model_config),
        )
        self.pvae.encoder.register_forward_hook(check_encoder_output)
        self.pvae.decoder.register_forward_pre_hook(check_decoder_input)

    @property
    def vae(self):
        return self.pvae

    def latent_distances(self, u):
        pball = self.pvae.encoder.manifold
        distance_matrix = pball.dist(u.unsqueeze(1), u)
        return distance_matrix

    def correlation_loss(self, poincare_dists, p_dists):
        """
        Negative Pearson correlation between latent-space distance and the
        saturation-corrected p-distance.

        Degenerate batches with too few valid pairs or nearly zero variance
        contribute zero correlation loss instead of producing NaNs.
        """
        pmax = 20.0 / 21.0
        transform_eps = 1e-6
        variance_eps = 1e-8
        min_pairs = 3
        mult = self.correlation_multiplier

        # reshape() is safer than view() for non-contiguous tensors
        x = poincare_dists.reshape(-1)
        p_raw = p_dists.reshape(-1)

        # Do not mask invalid upstream geometry and pretend the batch was valid.
        check_finite("correlation latent distances", x)
        check_finite("correlation target distances", p_raw)
        finite_mask = torch.isfinite(x) & torch.isfinite(p_raw)

        # The threshold should be applied to raw p-distance, not to the
        # saturation-corrected distance.
        if self.p_dist_threshold > 0:
            finite_mask = finite_mask & (p_raw < self.p_dist_threshold)

        x = x[finite_mask]
        p_raw = p_raw[finite_mask]

        # Pearson correlation is not meaningful with fewer than three pairs.
        if x.numel() < min_pairs:
            return x[:0].sum()

        # Saturation correction, protected from log(0)
        y = torch.clamp(
            p_raw,
            min=0.0,
            max=pmax - transform_eps,
        )
        y = -pmax * torch.log1p(-y / pmax)

        # Center both variables
        x_centered = x - x.mean()
        y_centered = y - y.mean()

        # Compute variances
        variance_x = torch.mean(x_centered.square())
        variance_y = torch.mean(y_centered.square())

        check_finite("correlation variance_x", variance_x)
        check_finite("correlation variance_y", variance_y)
        # Correlation is undefined if either vector is effectively constant.
        if (
            variance_x.detach().item() <= variance_eps
            or variance_y.detach().item() <= variance_eps
        ):
            return x[:0].sum()

        # Stable Pearson correlation
        denominator = torch.sqrt(
            variance_x.clamp_min(variance_eps)
            * variance_y.clamp_min(variance_eps)
        )

        covariance = torch.mean(x_centered * y_centered)
        correlation = covariance / denominator
        correlation = correlation.clamp(min=-1.0, max=1.0)

        # Preserve your existing objective: maximize correlation by minimizing -r
        return -mult * correlation
