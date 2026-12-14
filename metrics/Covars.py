import numpy as np
import pandas as pd
import os
#from mi3gpu.utils.seqload import loadSeqs
from metrics.utils.seqload import loadSeqs
import matplotlib.pyplot as plt
# import matplotlib as mpl
import argparse
import sys

from scipy.stats import pearsonr, spearmanr
import pylab
import matplotlib.patches as mpatches

def make_covars(paths, labels, seqConfig, metricsConfig,visConfig):
    bvms_dir = os.listdir(paths["bvms_path"])
    covars_dir = os.listdir(paths["covars_path"])

    print("\t\tmaking covars")
    print("computing all bvms")
    for label in labels:
        if label.lower() in {"hyperevogen", "eucevogen"}:
            get_bvms(label, paths["gen_path"], paths, metricsConfig)
        elif label.lower() == "target":
            get_bvms(label, paths["test_path"], paths, metricsConfig)
        else:
            get_bvms(label, paths["data_path"] + "/" + label.lower(), paths, metricsConfig)
    
    print("computing all covars")
    for label in labels:
            if label.lower() in {"hyperevogen", "eucevogen"}:
                get_covars(label, metricsConfig["name"], paths, paths["bvms_path"] + "bvms_" + metricsConfig["name"]+ ".npy")
            else: 
                get_covars(label, metricsConfig["name"], paths, paths["bvms_path"] + "bvms_" + label + ".npy")

    print("\n\t\tplotting covars")
    plot_covars(labels,paths,metricsConfig["name"],seqConfig,visConfig)
    print("\t\tcompleted: making covars")
    
def get_bvms(label, msa_file, paths, metricsConfig):
    print("bvms for: ", label) 
    if label.lower() in {"hyperevogen", "eucevogen"}:
        save_name = paths["bvms_path"] + "bvms_" + metricsConfig['name'] 
    else:
        save_name = paths["bvms_path"] + "bvms_" + label

    msa = loadSeqs(msa_file)[0][:metricsConfig['keep_covars']]
    output = compute_bvms(msa, metricsConfig['A'], '0')
    np.save(save_name, output)
    print("\t\t\t\tfinished computing bvms for:\t", label)
    print("output saved to:" + save_name)

def compute_bvms(seqs, q, weights, nrmlz=True):
    nSeq, L = seqs.shape

    if weights == '0':
        weights = None
    
    if q > 16: # the x + q*y operation below may overflow for u1
        seqs = seqs.astype('i4')

    if nrmlz:
        nrmlz = lambda x: x/np.sum(x, axis=-1, keepdims=True)
    else:
        nrmlz = lambda x: x

    def freqs(s, bins):
        return np.bincount(s, minlength=bins, weights=weights)

    ff = nrmlz(np.array([freqs(seqs[:,j] + q*seqs[:,i], q*q) \
        for i in range(L-1) for j in range(i+1, L)]))
    return ff

def get_covars(label, name, paths, bvms_file):
    print("covars for: ", label)

    if label.lower() in {"hyperevogen", "eucevogen"}:
        save_name = paths["covars_path"] + "covars_" + name 
    else:
        save_name = paths["covars_path"] + "covars_" + label

    bimarg = np.load(bvms_file)
    C = bimarg - indepF(bimarg)
    np.save(save_name, C)
    
    print("completed covars for:\t" + label)

def getL(size):
    return int(((1+np.sqrt(1+8*size))//2) + 0.5)

def getLq(J):
    return getL(J.shape[0]), int(np.sqrt(J.shape[1]) + 0.5)

def indepF(fab):
    L, q = getLq(fab)
    fabx = fab.reshape((fab.shape[0], q, q))
    fa1, fb2 = np.sum(fabx,axis=2), np.sum(fabx,axis=1)
    fafb = np.array([np.outer(fa, fb).flatten() for fa,fb in zip(fa1, fb2)])
    return fafb


def plot_covars(labels, paths, name, seqConfig, visConfig):
    print("\t\t\t\tplotting covars:\t")
    fig, ax = plt.subplots(figsize=(visConfig['fig_size'],visConfig['fig_size']))
    start = -0.2
    end = 0.25

    x_tick_range = np.arange(start, end, 0.05)
    y_tick_range = np.arange(start, end, 0.05)
    box_props = dict(boxstyle=visConfig['box_style'], facecolor=visConfig['face_color'])

    covars_dir = os.listdir(paths["covars_path"])
    rho_labels = []
    patches = []
    for label in labels:
        print("\t\t\t\t\tcovar corrs for:\ttest\t\tvs\t\t", label)
        if label.lower() in {"hyperevogen", "eucevogen"}:
            covars = np.load(paths["covars_path"]+"covars_"+name+".npy")
        for cov in covars_dir:
            if label.lower() in cov.lower():
                covars = np.load(paths["covars_path"] + cov)
            if "target" in cov.lower():
                print(cov)
                target_covars = np.load(paths["covars_path"] + cov)
                
        
        if label == "indep":
            target_masked = target_covars[:10000]
            covars_masked = covars[:10000]
        else:
            covars_masked = np.ma.masked_inside(covars, -0.02, 0.02).ravel()
            target_masked = np.ma.masked_inside(target_covars, -0.02, 0.02).ravel()
            # covars_masked = covars
            # target_masked = target_covars

        pearson_r, pearson_p = pearsonr(target_covars.ravel(), covars.ravel())
        c = seqConfig[label]['color_set']
        marker_size = visConfig['marker_size'] - 4

        if label != "Target":
            marker_size = marker_size * 2.5
        # if label == "Val":
        #     marker_size = marker_size * 2.5
        # if label == "sVAE":
        #     marker_size = marker_size * 4
        # if label == "Indep":
        #     marker_size = marker_size * 5

        print(pearson_r, pearson_p)
        label_text = label + ", " + r"$\rho$ = " + str(round(pearson_r, visConfig['stats_sf']))    # orig with rho
        rho_labels.append(label_text)
        patches.append(mpatches.Patch(color=seqConfig[label]['color_set'], label=label_text))
        ax.plot(target_masked, covars_masked, 'o', markersize=marker_size, color=c, label=label_text, zorder=seqConfig[label]['z_order'], alpha=0.5)
    
    
    ax.set_rasterization_zorder(0)
    title_text = "Covariance Correlations Scatterplot\n"
    box_y = 0.10
    box_x = -0.10
    xlabel = "Target Covariances"
    pylab.xlabel(xlabel, fontsize=visConfig['label_size'])
    pylab.ylabel("Other Covariances", fontsize=visConfig['label_size'])
    pylab.xticks(x_tick_range, rotation=visConfig['tick_rotation'], fontsize=visConfig['tick_size'])
    pylab.yticks(y_tick_range, fontsize=visConfig['tick_size'])
    pylab.tick_params(direction='in', axis='both', which='major', labelsize=visConfig['tick_size'], length=visConfig['tick_length'], width=visConfig['tick_width'])
    lim_start = -0.2
    lim_end = 0.2
    pylab.xlim((lim_start, lim_end))
    pylab.ylim((lim_start, lim_end))
    pylab.tight_layout()
    leg_fontsize = visConfig['tick_size'] - 2
    pylab.legend(fontsize=leg_fontsize-2, loc="upper left", title_fontsize=leg_fontsize-2, labels=rho_labels )
    # pylab.legend(fontsize=leg_fontsize-2, loc="upper left", title_fontsize=leg_fontsize-2, handles=patches )
    save_name = paths["vis_path"] + "covarsFull_" + name + ".png"
    if visConfig["show_hp"]:
        fig.suptitle(name, fontsize = 8)
    pylab.savefig(save_name, dpi=visConfig['dpi'], format='png', bbox_inches='tight')
    pylab.close()
    print("\t\tcompleted: plotting covars")