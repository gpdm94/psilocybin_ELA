"""FDR correction and box plots for the MEM top-/bottom-switching and between-network
models (Figure 2, Figures S6-S8).

Inputs, from the MEM scripts in ../mem_ising/ (per task, in <task>_schaefer300/):
  <network>_top/, <network>_bottom/, between_network/
      dynamics.csv      metric per subject and session
      paired_stats.csv  Wilcoxon signed-rank p-value per metric (p_wilcoxon), and for
                        between_network its per-model BH-FDR q-value (p_wilcoxon_fdr)

FDR families:
  - top/bottom-switching: per task and network, the 3 metrics x 2 node selections
    (top + bottom) are corrected together (family of 6);
  - between-network: per task, the 3 metrics of the model (family of 3; taken from
    paired_stats.csv).

Outputs, in <MEM output>/topbottom_switching_figures_pooled6_fdr/:
  topbottom_pooled6_fdr_qvalues.csv          raw p and q for every task x network x selection x metric
  fig_topbottom_switching_<task>.png         Figure 2 (rest, panels B-D) and S6-S8
  fig_between_network_boxplots_all_tasks.png Figure 2A
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import (RESULTS_ROOT, TASKS, NETWORK_GRID_ORDER, NETWORK_DISPLAY, MEM_METRICS,
                    MEM_METRIC_LABELS, COND_LABELS, COND_COLORS, PUB_RC, bh_fdr, sig_stars)

OUT_DIR = os.path.join(RESULTS_ROOT, "topbottom_switching_figures_pooled6_fdr")
SWITCHES = ["top", "bottom"]
SWITCH_LABEL = {"top": "Top switching", "bottom": "Bottom switching"}
PANEL_LETTER = {m: letter for letter, m in zip("BCD", MEM_METRICS)}         # rest (Figure 2)
PANEL_LETTER_FROM_A = {m: letter for letter, m in zip("ABC", MEM_METRICS)}  # other tasks (S6-S8)
BETWEEN_NETWORK_PANEL_LETTER = "A"
# The published figures were drawn with seaborn's "talk" context (font_scale 0.8),
# which elapy sets when imported; set it here explicitly so the figures match.
sns.set_context("talk", font_scale=0.8)
PANEL_LETTER_FONTSIZE = 24
METRIC_NAME_FONTSIZE = 15


# ---------------------------------------------------------------------------
# data and statistics
# ---------------------------------------------------------------------------
def _model_dir(task, model):
    return os.path.join(RESULTS_ROOT, f"{task}_schaefer300", model)


def load_wide(task, network, switch, metric):
    df = pd.read_csv(os.path.join(_model_dir(task, f"{network}_{switch}"), "dynamics.csv"))
    return df.pivot(index="subject", columns="session", values=metric).dropna()


def load_wide_between(task, metric):
    df = pd.read_csv(os.path.join(_model_dir(task, "between_network"), "dynamics.csv"))
    return df.pivot(index="subject", columns="session", values=metric).dropna()


def load_between_qvalue(task, metric):
    ps = pd.read_csv(os.path.join(_model_dir(task, "between_network"), "paired_stats.csv"))
    return ps.loc[ps.metric == metric, "p_wilcoxon_fdr"].iloc[0]


def pooled6_qvalues():
    """One BH-FDR family per (task, network): 3 metrics x {top, bottom}."""
    rows = []
    for task in TASKS:
        for net in NETWORK_GRID_ORDER:
            fam = []
            for sw in SWITCHES:
                ps = pd.read_csv(os.path.join(_model_dir(task, f"{net}_{sw}"), "paired_stats.csv"))
                for metric in MEM_METRICS:
                    fam.append(dict(task=task, network=net, selection=sw, metric=metric,
                                    p_wilcoxon=ps.loc[ps.metric == metric, "p_wilcoxon"].iloc[0]))
            q = bh_fdr([r["p_wilcoxon"] for r in fam])
            for r, qq in zip(fam, q):
                r["q_pooled6"] = qq
            rows += fam
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# drawing helpers
# ---------------------------------------------------------------------------
def draw_box(ax, wide, show_ylabel=None, show_xticklabels=True):
    ses01, ses02 = wide["ses-01"].values, wide["ses-02"].values
    bp = ax.boxplot([ses01, ses02], positions=(1, 2), patch_artist=True,
                    medianprops=dict(color="black"), widths=0.6)
    for patch, cond in zip(bp["boxes"], ["ses-01", "ses-02"]):
        patch.set_facecolor(COND_COLORS[cond])
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.set_xticks((1, 2))
    if show_xticklabels:
        labels = ax.set_xticklabels([COND_LABELS["ses-01"], COND_LABELS["ses-02"]], fontsize=8)
        for lab in labels:
            lab.set_rotation(30)
            lab.set_ha("right")
            lab.set_rotation_mode("anchor")
    else:
        ax.set_xticklabels(["", ""])
    if show_ylabel:
        ax.set_ylabel(show_ylabel, fontsize=9)
    return ses01, ses02


def add_sig_bracket(ax, x1, x2, ymax_local, ymin_local, stars):
    yr = ymax_local - ymin_local
    bar_y = ymax_local + 0.09 * yr
    star_y = bar_y + 0.035 * yr
    ax.plot([x1, x1, x2, x2], [bar_y, bar_y + 0.02 * yr, bar_y + 0.02 * yr, bar_y],
            color="black", lw=0.8, clip_on=False)
    ax.text((x1 + x2) / 2, star_y, stars, ha="center", va="bottom", fontsize=8, clip_on=False)
    return star_y + 0.14 * yr


def place_vcentered_text(fig, x, y_center, s, **kwargs):
    """Rotated figure text centred on y_center (matplotlib's own rotated centring is
    offset, so the text is placed, measured and shifted by the measured offset)."""
    txt = fig.text(x, y_center, s, va="center", rotation=90, rotation_mode="anchor", **kwargs)
    fig.canvas.draw()
    tb = txt.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    actual_center = (tb.y0 + tb.y1) / 2
    txt.set_position((x, y_center + (y_center - actual_center)))
    return txt


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def make_task_figure_topbottom(task, q, panel_letters):
    with plt.rc_context(PUB_RC):
        n_net = len(NETWORK_GRID_ORDER)
        fig = plt.figure(figsize=(2.6 * n_net, 4.5 * len(MEM_METRICS)))
        outer_gs = fig.add_gridspec(len(MEM_METRICS), 1, hspace=0.38)
        left_axes = {}
        for mi, metric in enumerate(MEM_METRICS):
            inner_gs = outer_gs[mi].subgridspec(len(SWITCHES), n_net, hspace=0.15, wspace=0.35)
            for si, switch in enumerate(SWITCHES):
                for ni, net in enumerate(NETWORK_GRID_ORDER):
                    ax = fig.add_subplot(inner_gs[si, ni])
                    wide = load_wide(task, net, switch, metric)
                    ses01, ses02 = draw_box(ax, wide, show_xticklabels=(si == len(SWITCHES) - 1),
                                            show_ylabel=(SWITCH_LABEL[switch] if ni == 0 else None))
                    ymax, ymin = max(ses01.max(), ses02.max()), min(ses01.min(), ses02.min())
                    top = add_sig_bracket(ax, 1, 2, ymax, ymin, sig_stars(q[(task, net, switch, metric)]))
                    ax.set_ylim(ymin - 0.06 * (ymax - ymin), top)
                    if mi == 0 and si == 0:
                        ax.set_title(NETWORK_DISPLAY.get(net, net), fontsize=10, fontweight="bold")
                    if ni == 0:
                        left_axes[(mi, si)] = ax

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        def tight_x0(artist):
            return artist.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).x0

        x_label = min(tight_x0(left_axes[k]) for k in left_axes) - 0.006
        for mi, metric in enumerate(MEM_METRICS):
            p_top = left_axes[(mi, 0)].get_position()
            p_bot = left_axes[(mi, len(SWITCHES) - 1)].get_position()
            place_vcentered_text(fig, x_label, (p_top.y1 + p_bot.y0) / 2, MEM_METRIC_LABELS[metric].title(),
                                 ha="right", fontsize=METRIC_NAME_FONTSIZE, fontweight="bold")
            fig.text(x_label, p_top.y1 + 0.006, panel_letters[metric], ha="right", va="bottom",
                     fontsize=PANEL_LETTER_FONTSIZE, fontweight="bold")

        fig.suptitle(f"{task.capitalize()}: Baseline vs Psilocybin, by node-selection and network "
                     "(pooled top+bottom+metrics FDR)", fontsize=15, fontweight="bold", y=0.998)
        out_path = os.path.join(OUT_DIR, f"fig_topbottom_switching_{task}.png")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {out_path}")


def make_combined_figure_between():
    with plt.rc_context(PUB_RC):
        fig, axes = plt.subplots(1, len(MEM_METRICS), figsize=(4.2 * len(MEM_METRICS), 4.5))
        for ax, metric in zip(axes, MEM_METRICS):
            all_vals = []
            for ti, task in enumerate(TASKS):
                wide = load_wide_between(task, metric)
                ses01, ses02 = wide["ses-01"].values, wide["ses-02"].values
                x1, x2 = ti * 3 + 1, ti * 3 + 2
                bp = ax.boxplot([ses01, ses02], positions=[x1, x2], patch_artist=True,
                                medianprops=dict(color="black"), widths=0.7)
                for patch, cond in zip(bp["boxes"], ["ses-01", "ses-02"]):
                    patch.set_facecolor(COND_COLORS[cond])
                all_vals.extend([ses01, ses02])
                ymax, ymin = max(ses01.max(), ses02.max()), min(ses01.min(), ses02.min())
                add_sig_bracket(ax, x1, x2, ymax, ymin, sig_stars(load_between_qvalue(task, metric)))
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            ax.set_xticks([ti * 3 + 1.5 for ti in range(len(TASKS))])
            ax.set_xticklabels([t.capitalize() for t in TASKS], fontsize=8, rotation=30, ha="right")
            flat = np.concatenate(all_vals)
            yr = flat.max() - flat.min()
            ax.set_ylim(flat.min() - 0.06 * yr, flat.max() + 0.28 * yr)
            ax.set_ylabel(MEM_METRIC_LABELS[metric], fontsize=10)
            ax.set_title(MEM_METRIC_LABELS[metric].title(), fontsize=12, fontweight="bold")
        fig.suptitle("All tasks: Between-network model, Baseline vs Psilocybin (per-model FDR)",
                     fontsize=15, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.canvas.draw()
        bbox = axes[0].get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        fig.text(bbox.x0 - 0.01, bbox.y1 + 0.01, BETWEEN_NETWORK_PANEL_LETTER, ha="right", va="bottom",
                 fontsize=PANEL_LETTER_FONTSIZE, fontweight="bold")
        out_path = os.path.join(OUT_DIR, "fig_between_network_boxplots_all_tasks.png")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    qdf = pooled6_qvalues()
    qdf.to_csv(os.path.join(OUT_DIR, "topbottom_pooled6_fdr_qvalues.csv"), index=False)
    q = {(r.task, r.network, r.selection, r.metric): r.q_pooled6 for r in qdf.itertuples()}
    for task in TASKS:
        letters = PANEL_LETTER if task == "rest" else PANEL_LETTER_FROM_A
        make_task_figure_topbottom(task, q, letters)
    make_combined_figure_between()


if __name__ == "__main__":
    main()
