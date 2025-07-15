import os
import math

import numpy as np
from pytorch_lightning import Callback

from scipy.stats import gaussian_kde
import seaborn as sns

import seaborn as sns
colors = sns.color_palette('pastel')
from matplotlib import pyplot as plt

import torch
torch.set_float32_matmul_precision('high')
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.nn.utils.parametrizations import spectral_norm
import pytorch_lightning as L
from torch.utils.data import DataLoader

from torchmetrics.classification import MulticlassAccuracy
from torchmetrics.classification import Accuracy
from torchmetrics.classification import BinaryAccuracy

from pythae.models import PoincareVAE, PoincareVAEConfig
from pythae.models.nn import BaseEncoder, BaseDecoder

from pythae.models.base.base_utils import ModelOutput
from pythae.models.pvae.pvae_utils import PoincareBall

class MyDataModule(L.LightningDataModule):
    def __init__(self, batch_size, seq_depth):
        super(MyDataModule, self).__init__()
        self.seq_depth = seq_depth
        self.batch_size = batch_size

    class SeqDataset(torch.utils.data.Dataset):
        def __init__(self, seqs, seq_depth):
            self.seq_depth = seq_depth
            self.model_in = seqs

        def __len__(self):
            return self.model_in.shape[0]

        def __getitem__(self, idx):
            ds = torch.unsqueeze(torch.from_numpy(self.model_in[idx]), 0).long()
            ds_onehot = F.one_hot(ds, num_classes=self.seq_depth).type(torch.FloatTensor)
            ds_onehot = torch.squeeze(ds_onehot, dim=0)
            return ds_onehot, ds_onehot

    def set_data(self, data):
        self.data = data

    def setup(self, stage):
        # Assign train/val datasets for use in dataloaders
        if stage == 'fit':
            self.train_set = self.SeqDataset(self.data['train'], self.seq_depth)
            self.val_set = self.SeqDataset(self.data['valid'], self.seq_depth)
        if stage == 'test':
            self.test_set = self.SeqDataset(self.data['test'], self.seq_depth)

    def train_dataloader(self):
        return DataLoader(self.train_set, self.batch_size, shuffle=True, drop_last=True,
                          num_workers=2, persistent_workers=True)

    def val_dataloader(self):
        return DataLoader(self.val_set, self.batch_size, shuffle=False, num_workers=2,
                          persistent_workers=True)

    def test_dataloader(self):
        return DataLoader(self.test_set, self.batch_size, shuffle=False)

# Layers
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
        bound = 4 / math.sqrt(fan_in)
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
    
# Model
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
            log_covariance=torch.log(F.softplus(self.fc22(e)) + 1e-5), # expects log_covariance
            log_concentration=torch.log(F.softplus(self.fc22(e)) + 1e-5) # for Riemannian Normal
        )
    
### Define paper decoder network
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



class Discriminator(nn.Module):
    def __init__(self, intput_shape,
                 activation=nn.ELU, device=None):
        super(Discriminator, self).__init__()
        '''
        Use nn.ModuleList if you want to generate a variable number of layers
        and apply them manually in a for loop inside the forward pass
        '''
        # self.linear_layers = nn.ModuleList([for _ in range(num_layers)])
        layers = [
            nn.Linear(math.prod(intput_shape), 200),
            activation(),
            nn.Dropout(0.3),
            spectral_norm(nn.Linear(200, 200)),
            activation(),
            nn.BatchNorm1d(200),

            spectral_norm(nn.Linear(200, 200)),
            activation(),
            nn.Dropout(0.3),
            spectral_norm(nn.Linear(200, 200)),
            activation(),
            nn.BatchNorm1d(200),

            nn.Linear(200, 1)
        ]
        self.enc = nn.Sequential(
            *layers
        )

    def forward(self, x):
        return self.enc(x.reshape(x.shape[0], -1))



class ProGenAT(L.LightningModule):
    def __init__(self, input_shape,
               latent_dim,
               vae_learning_rate=1e-4,
               adv_learning_rate=1e-5,
               curvature=0.6,
               posterior='wrapped_normal',
               prior='riemannian_normal',
               cov_loss_weight=1,
               p_dist_threshold=0.1):
        
        super(ProGenAT, self).__init__()
        self.input_shape = input_shape
        self.vae_learning_rate = vae_learning_rate
        self.adv_learning_rate = adv_learning_rate
        self.cov_loss_weight = cov_loss_weight
        self.curvature = curvature
        model_config = PoincareVAEConfig(
            input_dim=input_shape,
            latent_dim=latent_dim,
            reconstruction_loss="bce",
            prior_distribution=prior,
            posterior_distribution=posterior,
            curvature=curvature
        )
        self.mse_fn = torch.nn.MSELoss()
        self.pvae = PoincareVAE(
            model_config=model_config,
            encoder=Encoder(model_config),
            decoder=Decoder(model_config)
        )
        # self.distance_coeff = nn.Parameter(
        #     torch.zeros(1), requires_grad=True
        # ) # did not work to scale
        self.discriminator = Discriminator(input_shape)
        self.metric = MulticlassAccuracy(num_classes=input_shape[1],
                                          average='micro')
        self.accuracy_mc_fn = Accuracy(task="multiclass", num_classes=input_shape[1])
        self.accuracy_binary_fn = BinaryAccuracy(threshold=0.5)
        self.rec_fn = nn.CrossEntropyLoss()
        self.automatic_optimization = False
        self.save_hyperparameters()


    def euclidian_distance(self, u):
        # Reshape x to treat each (L, M) sequence as a single point in L*M dimensional space
        # New shape of x will be (B, L*M)
        u_flat = u.view(u.shape[0], -1)

        return torch.cdist(u_flat, u_flat, 2)
    
    def pairwise_hamming_distance(self, points):
        # Get the indices of the max values (categories) along the last dimension
        sequences = torch.argmax(points, dim=-1)

        # Find positions where both sequences have non-zero elements
        # non_zero_mask = sequences.unsqueeze(1).expand(-1, sequences.size(0), -1) * \
        #                 sequences.unsqueeze(0).expand(sequences.size(0), -1, -1)

        # Calculate the pairwise differences (broadcasted)
        pairwise_diff = sequences.unsqueeze(1) != sequences.unsqueeze(0)

        # Calculate the Hamming distance only where both elements are non-zero
        # hamming_distance = pairwise_diff * non_zero_mask

        # Sum over the last dimension to get the total difference for each pair
        distance_matrix = torch.count_nonzero(pairwise_diff, dim=-1)
        return distance_matrix/1.0
    
    def poincare_distance(self, u):
        pball = self.pvae.encoder.manifold
        distance_matrix = pball.dist(u.unsqueeze(1), u)
        return distance_matrix

    # Function to compute pair-wise distances
    def pairwise_distances(self, points, distance_func):
        return distance_func(points)

    def correlation_loss(self, poincare_dists, euclidean_dists):
        # Flatten the distance matrices
        x = poincare_dists.view(-1)
        y = euclidean_dists.view(-1)

        # Compute means
        mean_x = torch.mean(x)
        mean_y = torch.mean(y)

        # Compute covariance and variances
        covariance = torch.nanmean((x - mean_x) * (y - mean_y))
        variance_x = torch.nanmean((x - mean_x) ** 2)
        variance_y = torch.nanmean((y - mean_y) ** 2)

        # Pearson's correlation coefficient
        correlation = covariance / (torch.sqrt(variance_x) * torch.sqrt(variance_y) + 1e-6)

        # Since we want to maximize correlation, minimize the negative correlation
        return -correlation*2
    
    def forward(self, x):
        return self.pvae({'data': x})

    def discriminator_loss_fn(self, real_seq, fake_seq):
        real_loss = torch.nanmean(real_seq, dim=1)
        fake_loss = torch.nanmean(fake_seq, dim=1)
        return torch.nanmean(fake_loss - real_loss)

    def generator_loss_fn(self, fake_seq):
        return -torch.nanmean(fake_seq)
    

    def compute_cov_loss(self, labels, predictions):
        preds_cov = torch.cov(torch.flatten(predictions, start_dim=1))
        gt_cov = torch.cov(torch.flatten(labels, start_dim=1))
        per_pos_loss = self.mse_fn(gt_cov, preds_cov)
        return per_pos_loss*self.cov_loss_weight

    def training_step(self, batch, batch_idx):
        input, target_seq = batch
        batch_size = input.shape[0]
        vae_optimizer, gan_optimizer = self.optimizers()
        euclidian_distances = self.pairwise_distances(input, self.pairwise_hamming_distance)
        # Backward pass
        gan_optimizer.zero_grad()

        real_label = torch.ones((batch_size, 1), device=self.device)
        fake_label = torch.zeros((batch_size, 1), device=self.device)

        outputs = self(input)
        ##########################
        # Optimize GAN #
        ##########################
        
        real_prob = self.discriminator(input)
        fake_prob = self.discriminator(outputs.recon_x)

        disc_loss = self.discriminator_loss_fn(real_prob, fake_prob)
        gen_loss = self.generator_loss_fn(fake_prob)
        gan_loss = disc_loss + gen_loss

        real_acc = self.accuracy_binary_fn(real_prob, real_label)
        fake_acc = self.accuracy_binary_fn(fake_prob, fake_label)
        disc_acc = (real_acc+fake_acc)/2

        self.manual_backward(gan_loss)
        self.clip_gradients(gan_optimizer, gradient_clip_val=0.1, gradient_clip_algorithm="norm")
        gan_optimizer.step()


        ######################
        # Optimize VAE #
        ######################
        for it in range(15):
            if it % 5 != 2:
                vae_optimizer.zero_grad()
                embeddings = self.pvae.encoder(input).embedding
                embedding_distances = self.pairwise_distances(embeddings, self.poincare_distance)#  * self.distance_coeff
                # Ensure distances are non-negative
                embedding_distances = torch.relu(embedding_distances)
                euclidian_distances = torch.relu(euclidian_distances)
                dist_loss = self.correlation_loss(embedding_distances, euclidian_distances)
                self.manual_backward(dist_loss)
                vae_optimizer.step()
            else:
                vae_optimizer.zero_grad()
                outputs = self(input)
                loss_vae = outputs.loss
                covars_loss = self.compute_cov_loss(target_seq, outputs.recon_x)
                self.manual_backward(loss_vae + covars_loss)
                vae_optimizer.step()

    
    
        acc = self.accuracy_mc_fn(torch.argmax(outputs.recon_x, dim=-1),
                             torch.argmax(target_seq, dim=-1))
        
        self.log_dict({
            'train_elbo_loss': outputs.loss,
            'train_vae_acc': acc,
            'train_embed_dist_loss': dist_loss,
            'train_disc_loss': disc_loss,
            'train_gen_loss': gen_loss,
            'train_disc_acc': disc_acc,
            'train_cov_loss': covars_loss,
        }, prog_bar=True)

    def validation_step(self, batch, batch_idx):
        input, target_seq = batch
        batch_size = input.shape[0]
        real_label = torch.ones((batch_size, 1), device=self.device)
        fake_label = torch.zeros((batch_size, 1), device=self.device)
        euclidian_distances = self.pairwise_distances(input, self.pairwise_hamming_distance)
        with torch.no_grad():
            outputs = self(input)
            # GAN Forward Discriminator
            real_prob = self.discriminator(input)
            fake_prob = self.discriminator(outputs.recon_x)

            disc_loss = self.discriminator_loss_fn(real_prob, fake_prob)
            gen_loss = self.generator_loss_fn(fake_prob)

            real_acc = self.accuracy_binary_fn(real_prob, real_label)
            fake_acc = self.accuracy_binary_fn(fake_prob, fake_label)
            disc_acc = (real_acc + fake_acc) / 2


            # model parameters for VAE
            loss_vae = outputs.loss
            embeddings = self.pvae.encoder(input).embedding
            embedding_distances = self.pairwise_distances(embeddings, self.poincare_distance)# * self.distance_coeff

            # Ensure distances are non-negative
            embedding_distances = torch.relu(embedding_distances)
            euclidian_distances = torch.relu(euclidian_distances)

            dist_loss = self.correlation_loss(embedding_distances, euclidian_distances)
            # dist_loss = self.rank_loss(embedding_distances, euclidian_distances)
            # Compute dist_loss with added stability
            # dist_loss = torch.mean(torch.sum((embedding_distances - euclidian_distances)**2, 1)) * 10
            covars_loss = self.compute_cov_loss(target_seq, outputs.recon_x)
            acc = self.accuracy_mc_fn(torch.argmax(outputs.recon_x, dim=-1),
                                torch.argmax(target_seq, dim=-1))
        self.log_dict({
            'val_elbo_loss': loss_vae,
            'val_vae_acc': acc,
            'val_embed_dist_loss': dist_loss,
            'val_disc_loss': disc_loss,
            'val_gen_loss': gen_loss,
            'val_disc_acc': disc_acc,
            'val_cov_loss': covars_loss,
        }, prog_bar=False)

    def configure_optimizers(self):
      vae_optimizer = torch.optim.Adam(self.pvae.parameters(), lr=self.vae_learning_rate)
      gan_optimizer = torch.optim.Adam(self.parameters(), lr=self.adv_learning_rate)
      # vae_scheduler = torch.optim.lr_scheduler.ExponentialLR(enc_optimizer,
      #                                                        gamma=self.gamma)
      # disc_scheduler = torch.optim.lr_scheduler.ExponentialLR(enc_optimizer,
      #                                                        gamma=self.gamma)
      return [vae_optimizer, gan_optimizer], []#, [enc_scheduler, dec_optimizer]


class MetricTracker(Callback):
    def __init__(self):
        self.collection = {}
        for k in ['elbo_loss', 'vae_acc', 'disc_loss', 'gen_loss', 'disc_acc', 'cov_loss', 'embed_dist_loss']:
            self.collection[f'train_{k}'] = []
            self.collection[f'val_{k}'] = []


    def on_train_epoch_end(self, trainer: "L.Trainer", pl_module: "L.LightningModule") -> None:
        history = trainer.logged_metrics
        for k in history.keys():
            self.collection[k].append(history[k].cpu().detach().numpy())

    def on_validation_epoch_end(self, trainer: "L.Trainer", pl_module: "L.LightningModule") -> None:
        history = trainer.logged_metrics
        for k in history.keys():
            self.collection[k].append(history[k].cpu().detach().numpy())

def pairwise_hamming_distance_v2(points):
    num_points = points.shape[0]
    sequences = np.argmax(points, axis=-1)
    distance_matrix = np.zeros((num_points, num_points))

    for i in range(num_points):
        for j in range(i+1, num_points):
            distance_matrix[i, j] = np.count_nonzero(sequences[i] != sequences[j])
            distance_matrix[j, i] = distance_matrix[i, j]
    
    return distance_matrix

def scatter(m1,m2, pname, y_axis_label='Phylogenetic tree Distances', save_path =""):
    
    m1_upper = m2[np.triu_indices_from(m2, k=1)]
    m2_upper = m1[np.triu_indices_from(m1, k=1)]

    xy = np.vstack([m1_upper, m2_upper])
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()
    x, y, z = m1_upper[idx], m2_upper[idx], z[idx]
    # Creating the scatter plot
    plt.scatter(x, y, c=z, s=3, cmap='jet')
    plt.plot(np.unique(x), np.poly1d(np.polyfit(x, y, 1))(np.unique(x)), c='black')
    # Adding labels and title
    plt.ylabel('Embedding distances in *AE')
    plt.xlabel(y_axis_label)
    # plt.xlabel('Distances in Hamming')
    # plt.ylabel('Distances from Lisa')
    plt.title(f'Scatter Plot of {pname}')
    plt.grid(True)
    m_save_path = f'{save_path}'
    if not os.path.exists(m_save_path):
        os.makedirs(m_save_path)
    plt.savefig(f'{m_save_path}/{pname}.png')
    plt.close()

def poincare_distance(u, v, c= 1.0):
    """
    Calculate Riemannian distance in the Poincaré ball model.
    Handles numerical stability issues.
    """
    uv_norm_sq = np.linalg.norm(u - v) ** 2
    u_norm_sq = np.linalg.norm(u) ** 2
    v_norm_sq = np.linalg.norm(v) ** 2
    numerator = 2 * c * uv_norm_sq
    denominator = (1 - c * u_norm_sq) * (1 - c * v_norm_sq)
    return np.arccosh(1 + numerator / denominator)

def hyperbolic_distance_matrix(points, curvature):
    """Create a pairwise hyperbolic distance matrix for a list of points in n-dimensional space."""
    num_points = len(points)
    distance_matrix = np.zeros((num_points, num_points))

    for i in range(num_points):
        for j in range(i+1, num_points):
            distance_matrix[i, j] = poincare_distance(points[i], points[j], c=curvature)
            distance_matrix[j, i] = distance_matrix[i, j]
    # distance_matrix /= np.max(distance_matrix)
    return distance_matrix