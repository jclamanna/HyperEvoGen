"""Render saved benchmark tables on a CPU, including headless clusters."""

import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D


def render(folder):
    folder = Path(folder)

    def read(key):
        path = folder / (key + ".csv")
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf8") as f:
            return list(csv.DictReader(f))

    scores = read("scores")
    if not scores:
        raise ValueError(f"No scores in {folder}")
    out = folder / "plots"
    out.mkdir(exist_ok=True)
    names = list(dict.fromkeys(r["method"] for r in scores))
    colors = dict(
        zip(
            names,
            (
                ["#106E97", "#D76024", "#00866A", "#985493", "#AC8119", "#5346AE"]
                + list(plt.get_cmap("tab20").colors)
            )
            * len(names),
        )
    )
    colors["reference"] = "#222F39"
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bbc7cf",
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "text.color": "#193446",
            "font.size": 10,
            "pdf.fonttype": 42,
        }
    )

    def page(title, subtitle, n=2, cols=2):
        rows = (n + cols - 1) // cols
        f, axes = plt.subplots(rows, cols, figsize=(12, 2 + 3.15 * rows), squeeze=False)
        f.text(0.075, 0.96, title, fontsize=19, weight="bold", va="top")
        f.text(
            0.075, 0.96 - 0.44 / f.get_figheight(), subtitle, color="#496377", va="top"
        )
        f.subplots_adjust(
            left=0.08,
            right=0.96,
            top=1 - 1.32 / f.get_figheight(),
            bottom=0.85 / f.get_figheight(),
            hspace=0.57,
            wspace=0.26,
        )
        for ax in axes.flat:
            ax.grid(axis="y", color="#dae4eb", lw=0.7)
            ax.set_axisbelow(True)
        for ax in list(axes.flat)[n:]:
            ax.remove()
        return f, list(axes.flat)

    def save(key, f, legend=()):
        if legend:
            f.legend(
                handles=[
                    Line2D(
                        [],
                        [],
                        color=colors[m],
                        label=m,
                        ls="--" if m == "reference" else "-",
                    )
                    for m in legend
                ],
                loc="lower center",
                ncol=min(6, len(legend)),
                frameon=False,
            )
        pdf.savefig(f, bbox_inches="tight")
        f.savefig(out / (key + ".png"), dpi=300, bbox_inches="tight")
        plt.close(f)

    def dots(key, title, metrics):
        f, axes = page(
            title,
            "Each dot is one panel. Diamonds show the mean; bars show ±1 sample SD across panels.",
            len(metrics),
            3,
        )
        for ax, (col, label) in zip(axes, metrics):
            ax.set_title(label, fontsize=11)
            methods = [
                m for m in names if any(r["method"] == m and r.get(col) for r in scores)
            ]
            for j, m in enumerate(methods):
                v = [float(r[col]) for r in scores if r["method"] == m and r.get(col)]
                ax.scatter(
                    v,
                    j + np.linspace(-0.13, 0.13, len(v)) if len(v) > 1 else [j],
                    color=colors[m],
                    alpha=0.45,
                )
                ax.errorbar(
                    np.mean(v),
                    j,
                    xerr=np.std(v, ddof=1) if len(v) > 1 else None,
                    fmt="D",
                    color=colors[m],
                    capsize=4,
                )
            ax.set_yticks(range(len(methods)), methods, fontsize=8)
            ax.set_ylim(len(methods) - 0.45, -0.55)
            ax.grid(axis="x", alpha=0.2)
            if not methods:
                ax.text(0.5, 0.5, "Undefined", transform=ax.transAxes)
        f.subplots_adjust(wspace=0.65, left=0.13)
        save(key, f)

    def curve(ax, x, y, m):
        ax.plot(x, y, color=colors[m], marker="o", ms=4, lw=1.8)

    with PdfPages(out / "benchmark_report.pdf") as pdf:
        dots(
            "global",
            "Tree recovery",
            [
                ("nRF", "Normalized RF ↓"),
                ("Quartet", "Quartet disagreement ↓"),
                ("Spearman", "Patristic Spearman ↑"),
                ("MSD", "Matching split ↓"),
                ("CID", "Clustering information ↓"),
                ("Path", "Path difference ↓"),
            ],
        )
        dots(
            "branches",
            "Branch lengths",
            [
                ("KF_" + k, "KF · " + k + " ↓")
                for k in ["raw", "total", "mean", "median", "max"]
            ]
            + [("Spearman_raw", "Raw Spearman ↑")],
        )
        for key, title, metrics in [
            (
                "ami",
                "Clade agreement",
                [
                    ("AMI_same_depth", "Same depth"),
                    ("AMI_best_depth", "Best matching depth"),
                ],
            ),
            (
                "mrca",
                "Ancestral reconstruction",
                [("accuracy", "MRCA accuracy"), ("error", "MRCA error")],
            ),
        ]:
            data = read(key)
            if not data:
                continue
            f, axes = page(
                title,
                "Mean ±1 sample SD across contributing panels. "
                + (
                    "Bins use midpoint; gaps count as states. All nonempty bins shown."
                    if key == "mrca"
                    else "Best depth is selected separately for each reference depth."
                ),
            )
            methods = list(dict.fromkeys(r["method"] for r in data))
            for ax, (col, label) in zip(axes, metrics):
                ax.set_title(label)
                ax.set_xlabel(
                    "Tip p-distance" if key == "mrca" else "Reference split depth"
                )
                for m in methods:
                    groups = {}
                    for r in data:
                        if r["method"] != m:
                            continue
                        x = (
                            float(r["gt_depth"])
                            if key == "ami"
                            else (float(r["left"]) + float(r["right"])) / 2
                        )
                        v = groups.setdefault(x, [])
                        if r[col]:
                            v.append(float(r[col]))
                    x = sorted(groups)
                    y = np.array(
                        [np.mean(groups[i]) if groups[i] else np.nan for i in x]
                    )
                    sd = np.array(
                        [
                            np.std(groups[i], ddof=1) if len(groups[i]) > 1 else 0
                            for i in x
                        ]
                    )
                    curve(ax, x, y, m)
                    ax.fill_between(x, y - sd, y + sd, color=colors[m], alpha=0.15)
            save(key, f, methods)
        if read("mrca"):
            dots(
                "ancestors",
                "Ancestor scores",
                [
                    ("MRCA_accuracy", "Pair-weighted accuracy ↑"),
                    ("MRCA_root_error", "Root error ↓"),
                    ("MRCA_divergence_macro", "Mean eligible-bin error ↓"),
                ],
            )
        multi, ltt = read("multiscale"), read("ltt")
        for idx, run in enumerate(dict.fromkeys(r["run"] for r in scores), 1):
            methods = [r["method"] for r in scores if r["run"] == run]
            f, axes = page(
                "Recovery by scale  /  " + run,
                "Reference bin midpoints. Missing scores indicate insufficient support. Branch units follow the reference tree.",
                4,
            )
            for ax, (scale, label) in zip(
                axes,
                [
                    ("recovery_vs_size", "Smaller split size"),
                    ("recovery_vs_bl", "Internal branch length"),
                    ("quartet_vs_internal", "Quartet internal length"),
                    ("quartet_vs_divergence", "Mean quartet divergence"),
                ],
            ):
                ax.set_title(label)
                ax.set_ylabel(
                    "Quartet accuracy"
                    if scale.startswith("quartet")
                    else "Split recovery"
                )
                for m in methods:
                    rows = [
                        r
                        for r in multi
                        if r["run"] == run and r["method"] == m and r["scale"] == scale
                    ]
                    curve(
                        ax,
                        [
                            (float(r["bin_left"]) + float(r["bin_right"])) / 2
                            for r in rows
                        ],
                        [float(r["accuracy"] or "nan") for r in rows],
                        m,
                    )
                ax.set_ylim(-0.04, 1.04)
                if not any(np.isfinite(line.get_ydata()).any() for line in ax.lines):
                    ax.text(
                        0.5,
                        0.5,
                        "No eligible bins",
                        ha="center",
                        transform=ax.transAxes,
                    )
            save(f"scale_{idx:02}", f, methods)
            f, axes = page(
                "Lineages through time  /  " + run,
                "Uniform internal edges and extended terminal edges. Depth measures splits, not elapsed time.",
            )
            for ax, mode in zip(axes, ["linear", "log"]):
                ax.set_title("Lineages · " + mode)
                ax.set_xlabel("Split depth")
                ax.set_yscale(mode)
                for m in methods + ["reference"]:
                    rows = [r for r in ltt if r["run"] == run and r["method"] == m]
                    ax.step(
                        [float(r["depth"]) for r in rows],
                        [int(r["lineages"]) for r in rows],
                        where="post",
                        color=colors[m],
                        ls="--" if m == "reference" else "-",
                    )
            save(f"ltt_{idx:02}", f, methods + ["reference"])
    print("Plots:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
