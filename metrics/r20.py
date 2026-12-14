from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

from metrics.sequence_paths import sequence_path
from metrics.utils.seqload import loadSeqs


HOM_SCRIPT = Path(__file__).resolve().parent / "utils" / "HOM_r20.py"


def make_r20(paths, labels, seqConfig, metricsConfig, visConfig):
    if not labels:
        return

    test_path = sequence_path("Target", paths)
    length = loadSeqs(str(test_path))[0].shape[1]
    start = int(metricsConfig["r20_start"])
    end = min(int(metricsConfig["r20_end"]), length)
    if not 1 <= start <= end:
        raise ValueError(f"Invalid r20 order range {start}–{end} for alignment length {length}.")

    base_path = Path(paths["r20_path"])
    db_path = base_path / metricsConfig["name"]
    scores_path = base_path / "r20_mi"
    command = [sys.executable, str(HOM_SCRIPT)]
    subprocess.run(
        [*command, "make_db", str(db_path), str(metricsConfig["r20_pss"]),
         str(test_path), "--npos", f"{start}-{end}", "--seed", str(metricsConfig["seed"])],
        check=True,
    )
    subprocess.run(
        [*command, "count", str(db_path), str(scores_path),
         *(str(paths["train_path"] if label == "Target" else sequence_path(label, paths)) for label in labels)],
        check=True,
    )

    scores = np.load(scores_path.with_suffix(".npy"))
    counts = np.isfinite(scores).sum(axis=1)
    means = np.divide(np.nansum(scores, axis=1), counts,
                      out=np.full(counts.shape, np.nan), where=counts > 0)
    orders = np.arange(start, end + 1)
    fig, ax = plt.subplots(figsize=(3, 3))
    for index, label in enumerate(labels):
        style = seqConfig[label]
        ax.plot(orders, means[:, index], color=style["color_set"], marker="o",
                label="Natural (train vs test)" if label == "Target" else label, zorder=style["z_order"])
    ax.set(xlabel="Marginal order", ylabel="r20", xticks=orders)
    ax.tick_params(direction="in", labelsize=visConfig["tick_size"])
    ax.legend(fontsize=visConfig["tick_size"] - 2, loc="lower left")
    if visConfig["show_hp"]:
        ax.set_title(metricsConfig["name"])
    fig.tight_layout()
    fig.savefig(Path(paths["vis_path"]) / f"HOMr20_{metricsConfig['name']}.pdf",
                dpi=visConfig["dpi"], bbox_inches="tight")
    plt.close(fig)
