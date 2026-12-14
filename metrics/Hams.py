from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from metrics.sequence_paths import sequence_path
from metrics.utils.seqload import loadSeqs


def _plot_hamming(labels, paths, seq_config, metrics_config, vis_config, *, fractional):
    from metrics.utils.seqtools import histsim

    fig, ax = plt.subplots(figsize=(vis_config["fig_size"], vis_config["fig_size"]))
    try:
        for label in labels:
            sequences = loadSeqs(str(sequence_path(label, paths)), names=metrics_config["ALPHA"])[0]
            sequences = np.ascontiguousarray(sequences[:metrics_config["keep_hams"]])
            length = sequences.shape[1]
            counts = histsim(sequences)[::-1]
            distances = np.arange(length + 1)
            if fractional:
                # Retain the frequency distribution conditional on nonzero distance.
                counts = counts[1:]
                distances = distances[1:] / length
            count = counts.sum()
            if count == 0:
                print(f"Skipping {label} Hamming series with no eligible sequence pairs.")
                continue

            frequencies = counts / count
            keep = frequencies > 0 if fractional else slice(None)
            style = seq_config[label]
            ax.plot(
                distances[keep],
                frequencies[keep],
                label=label,
                color=style["color_set"],
                zorder=style["z_order"],
                linewidth=vis_config["line_width"],
                linestyle="--" if label == "Target" or (label == "Indep" and not fractional) else "-",
                alpha=1.0 if label == "Target" else vis_config["line_alpha"],
            )

        if fractional:
            ax.set_yscale("log")
            ax.set_xlim(0, 1)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("p-distance" if fractional else "Hamming distance", fontsize=vis_config["label_size"])
        ax.set_ylabel("Frequency", fontsize=vis_config["label_size"])
        ax.tick_params(direction="in", labelsize=vis_config["tick_size"],
                       length=vis_config["tick_length"], width=vis_config["tick_width"])
        if ax.lines:
            ax.legend(fontsize=vis_config["tick_size"] - 2)
        if vis_config["show_hp"]:
            ax.set_title(metrics_config["name"], fontsize=12)
        prefix = "loglogham" if fractional else "ham"
        fig.tight_layout()
        fig.savefig(Path(paths["vis_path"]) / f"{prefix}_{metrics_config['name']}.pdf",
                    dpi=vis_config["dpi"], bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_hams(labels, paths, seqConfig, metricsConfig, visConfig):
    _plot_hamming(labels, paths, seqConfig, metricsConfig, visConfig, fractional=False)


def plot_hams_loglog(labels, paths, seqConfig, metricsConfig, visConfig):
    _plot_hamming(labels, paths, seqConfig, metricsConfig, visConfig, fractional=True)
