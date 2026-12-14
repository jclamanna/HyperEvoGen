import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pylab

from os import listdir
from metrics.utils.seqload import loadSeqs
from metrics.utils.seqtools import histsim

def norm_x(hams, freqs):
    y_max = max(freqs)
    index = freqs.index(y_max)
    x_max =  hams[index]
    return [np.log(x) - np.log(x_max) for x in hams]

def norm_y(freqs):
    y_max = max(freqs)
    return [np.log(y) - np.log(y_max) for y in freqs]

def nomax_norm_x(hams):
    return [x/167 for x in hams]

def nomax_norm_y(freqs):
    return [np.log10(y) for y in freqs]
    
def plot_hams(labels, paths, seqConfig, metricsConfig,visConfig):
    print("\n\nmaking normal hams")
    fig, ax = pylab.subplots(figsize=(visConfig['fig_size'], visConfig['fig_size']))
    box_font = visConfig['box_font_size']

    # axes labels
    xlabel = r"$d$"
    ylabel = "f"
        
    all_freqs = dict()

    for label in labels:
        print("computing hams for:\t", label)
        if label.lower() in {"hyperevogen", "eucevogen"}:
            seqs = loadSeqs(paths["gen_path"], names=metricsConfig['ALPHA'])[0][0:metricsConfig['keep_hams']]
        elif label.lower() == "target":
            seqs = loadSeqs(paths["test_path"])[0][0:metricsConfig['keep_hams']]
        else:
            seqs = loadSeqs(paths["data_path"] + "/" + label.lower(), names=metricsConfig['ALPHA'])[0][0:metricsConfig['keep_hams']]

        h = histsim(seqs).astype(float)
        h = h/np.sum(h)
        all_freqs[label] = h
        rev_h = h[::-1]
        line_style = "solid"
        if label == "Target":
            line_style = "dashed"
            ax.plot(rev_h, linestyle=line_style, linewidth=visConfig['line_width'],
                alpha=1.0, color=seqConfig[label]['color_set'], label=label, zorder=seqConfig[label]['z_order'])
        elif label == "Indep":
            line_style = "dashed"
            ax.plot(rev_h, linestyle=line_style, linewidth=visConfig['line_width'],
                alpha=0.85, color=seqConfig[label]['color_set'], label=label, zorder=12)
        else:
            ax.plot(rev_h, linestyle=line_style, linewidth=visConfig['line_width'],
                alpha=visConfig['line_alpha'], color=seqConfig[label]['color_set'], label=label, zorder=seqConfig[label]['z_order'])

    y_tick_range = np.arange(0.0, 0.08, 0.02)
    pylab.ylabel(ylabel, fontsize=visConfig['label_size'])
    pylab.xlabel(xlabel, fontsize=visConfig['label_size'])
    x_tick_range = np.arange(0, 201, 20)
    pylab.xticks(x_tick_range, rotation=45)
    pylab.yticks(y_tick_range)
    pylab.tick_params(direction='in',axis='both', which='major', labelsize=visConfig['tick_size'], 
        length=visConfig['tick_length'], width=visConfig['tick_width'])
    #my_title = "Hamming Distance Distributions\n" + parent_dir_name
    file_name = "ham_" + metricsConfig['name'] + ".pdf"
    #pylab.title(which_size, fontsize=title_size)
    pylab.tight_layout()
    pylab.legend(fontsize=visConfig['tick_size']-2, loc="upper left")
    save_name = paths['vis_path'] + file_name
    if visConfig["show_hp"]:
        ax.set_title(metricsConfig['name'], fontsize = 12)
    pylab.savefig(save_name, dpi=visConfig['dpi'], format='pdf', bbox_inches='tight')
    pylab.close()

def plot_hams_loglog(labels, paths, seqConfig, metricsConfig,visConfig):
    print("\n\nmaking loglog hams")
    # make list of labels, filenames
    fig, ax = pylab.subplots(figsize=(visConfig['fig_size'], visConfig['fig_size']))
    # xlabel = r"ln($d$/$d_{Mo}$)"
    # ylabel = r"ln($f$/$f_{max}$)"
    xlabel = "p"
    ylabel = "f"

    for label in labels:      
        print("computing hams for:\t", label)
        if label.lower() in {"hyperevogen", "eucevogen"}:
            seqs = loadSeqs(paths["gen_path"], names=metricsConfig['ALPHA'])[0][0:metricsConfig['keep_hams']]
        elif label.lower() == "target":
            seqs = loadSeqs(paths["test_path"])[0][0:metricsConfig['keep_hams']]
        else:
            seqs = loadSeqs(paths["data_path"] + "/" + label.lower(), names=metricsConfig['ALPHA'])[0][0:metricsConfig['keep_hams']]

        h = histsim(seqs).astype(float)[::-1][1:].tolist()
        # print(h)
        h = h/np.sum(h)
        hams = np.arange(1, len(h)+1, 1)
        # print(hams)
        
        d_norm_x = nomax_norm_x(hams)
        # d_norm_y = nomax_norm_y(h)
        d_norm_y = h
        x_mask = list()
        y_mask = list()
        #if label == "Target":
        # rev_h = hams[::-1]
        line_style = "solid"
        
        if label == "Target":
            line_style = "dashed"
            ax.plot(d_norm_x, d_norm_y, linestyle=line_style, linewidth=visConfig['line_width'],
                alpha=1.0, color=seqConfig[label]['color_set'], label=label, zorder=seqConfig[label]['z_order'])
        # elif label == "erfan1":
        #     ax.plot(d_norm_x, d_norm_y, linestyle=line_style, linewidth=line_width-1,
        #         alpha=line_alpha, color=color_set[label], label=label, zorder=z_order[label])
        # elif label == "erfan2":
        #     ax.plot(d_norm_x, d_norm_y, linestyle=line_style, linewidth=line_width-1,
        #         alpha=line_alpha, color=color_set[label], label=label, zorder=z_order[label])
        else:
            ax.plot(d_norm_x, d_norm_y, linestyle=line_style, linewidth=visConfig['line_width'],
                alpha=visConfig['line_alpha'], color=seqConfig[label]['color_set'], label=label, zorder=seqConfig[label]['z_order'])
    
    pylab.yscale("log")
    pylab.ylim(10e-8, 0.1)
    pylab.xlim(0.2, 1.0)
    pylab.ylabel(ylabel, fontsize=visConfig['label_size']-1)
    pylab.xlabel(xlabel, fontsize=visConfig['label_size']-1)
    # x_tick_range = np.arange(-0.5, 0.5, 0.25)
    # y_tick_range = np.arange(-8, 1, 2) 
    # pylab.xticks(x_tick_range, rotation=45)
    # pylab.yticks(y_tick_range)
    pylab.tick_params(direction='in',axis='both', which='major', labelsize=visConfig['tick_size'], 
        length=visConfig['tick_length'], width=visConfig['tick_width'])
    file_name = "loglogham_" + metricsConfig['name'] + ".pdf"        #pylab.title(which_size, fontsize=title_size)
    pylab.tight_layout()
    # pylab.legend(fontsize=visConfig['tick_size']-2, loc="best")
    save_name = paths['vis_path'] + file_name
    if visConfig["show_hp"]:
        ax.set_title(metricsConfig['name'], fontsize = 12)
    print("Saving to:"+save_name)
    pylab.savefig(save_name, dpi=visConfig['dpi'], format='pdf')
    print("LOGLOG DONE")
    pylab.close()