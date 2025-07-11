import os

import seaborn as sns
colors = sns.color_palette('pastel')
from matplotlib import pyplot as plt
import torch
torch.set_float32_matmul_precision('high')
import pytorch_lightning as L

from utils.seqload import loadSeqs
from utils.preProcessing import *

def train(args, data_name, train_seqs, val_seqs, seq_depth):
    if args.version == 4.8:
        from ProGenAT_v4_80 import MyDataModule, MetricTracker, ProGenAT
    elif args.version == 4.96:
        from ProGenAT_v4_96 import MyDataModule, MetricTracker, ProGenAT
    elif args.version == 4.98:
        from ProGenAT_v4_98 import MyDataModule, MetricTracker, ProGenAT
        P_DIST_THRESHOLD = args.pdist_threshold

    SEQ_LEN = train_seqs.shape[-1]

    # Hyperparameters
    EPOCHS = args.epochs
    PRIOR = args.prior
    POSTERIOR = args.post
    LATENT_DIM = args.latent_dim
    LEARNING_RATE = args.learning_rate
    BATCH_SIZE = args.batch_size # This is batch_size per replica. Best performance we got was using global batch size of 400
    curvature = args.curvature

    COV_LOSS_WEIGHT = BATCH_SIZE * SEQ_LEN
    
    VERSION = f"ProGenAT-{data_name}-E{EPOCHS}-TR{args.train_ratio}-VR{args.val_ratio}-Curv{curvature}-LD{LATENT_DIM}-LR{LEARNING_RATE}-BS{BATCH_SIZE}-CLW{COV_LOSS_WEIGHT}-v{args.version}"

    results_save_dir = f"{args.output}/{VERSION}/plots/"
    model_save_dir = f"{args.output}/checkpoints/{VERSION}"
    print("##################################################")
    print("##################################################")
    print("version:", VERSION)
    print("##################################################")
    print("##################################################")
    for dir in [results_save_dir, model_save_dir]:
        if not os.path.exists(dir):
            os.makedirs(dir)

    torch.cuda.empty_cache()
    metric_tracker = MetricTracker()
    dm = MyDataModule(BATCH_SIZE, seq_depth)
    dm.set_data(data={'train': train_seqs, 'valid': val_seqs})
    dm.setup(stage='fit')


    lightning_model = ProGenAT(
        input_shape=(SEQ_LEN, seq_depth),
        latent_dim=LATENT_DIM,
        vae_learning_rate=LEARNING_RATE,
        adv_learning_rate=LEARNING_RATE/10,
        curvature=curvature,
        posterior=POSTERIOR,
        prior=PRIOR,
        cov_loss_weight=COV_LOSS_WEIGHT,
        p_dist_threshold=P_DIST_THRESHOLD
    )

    trainer = L.Trainer(
        max_epochs=EPOCHS,
        enable_checkpointing=True,
        enable_progress_bar=True,
        
        callbacks=[
            metric_tracker,
            L.callbacks.ModelCheckpoint(dirpath=model_save_dir, monitor='val_elbo_loss'),
        ]
    )
    trainer.fit(lightning_model, dm)

    # Accessing training and validation loss
    history = metric_tracker.collection
    """## Plot"""
    fig = plt.figure(figsize=(12, 22))
    # red dashes, blue squares and green triangles
    num_plots = 7
    effective_epochs = len(history['train_elbo_loss'])
    plt.subplot(num_plots, 1, 1)
    plt.title("ELBO Loss")
    plt.plot(range(effective_epochs), history['train_elbo_loss'])
    plt.plot(range(effective_epochs), history['val_elbo_loss'][:-1])
    plt.subplot(num_plots, 1, 2)
    plt.title("VAE Acc")
    plt.plot(range(effective_epochs), history['train_vae_acc'])
    plt.plot(range(effective_epochs), history['val_vae_acc'][:-1])
    plt.subplot(num_plots, 1, 3)
    plt.title("Disc. Loss")
    plt.plot(range(effective_epochs), history['train_disc_loss'])
    plt.plot(range(effective_epochs), history['val_disc_loss'][:-1])
    plt.subplot(num_plots, 1, 4)
    plt.title("Generative loss")
    plt.plot(range(effective_epochs), history['train_gen_loss'])
    plt.plot(range(effective_epochs), history['val_gen_loss'][:-1])
    plt.subplot(num_plots, 1, 5)
    plt.title("Disc. Acc")
    plt.plot(range(effective_epochs), history['train_disc_acc'])
    plt.plot(range(effective_epochs), history['val_disc_acc'][:-1])
    plt.subplot(num_plots, 1, 6)
    plt.title("Covars Loss")
    plt.plot(range(effective_epochs), history['train_cov_loss'])
    plt.plot(range(effective_epochs), history['val_cov_loss'][:-1])
    plt.subplot(num_plots, 1, 7)
    plt.title("Embedding Dist Loss")
    plt.plot(range(effective_epochs), history['train_embed_dist_loss'])
    plt.plot(range(effective_epochs), history['val_embed_dist_loss'][:-1])
    plt.savefig(results_save_dir + f"LearningCurve-{VERSION}.png")

    return lightning_model, VERSION
