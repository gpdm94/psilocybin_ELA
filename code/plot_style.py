"""Plot style constants and drawing helpers shared by the figure-producing scripts in
this folder.
"""
from config import PROJECT_ROOT  # machine-specific paths (see config.py)

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


# --- from plot_ruffini_style_temperature_figures.py
NETWORK_CSV_TMPL = (
    PROJECT_ROOT + "/results_phase_connectome/tedana_surface/"
    "energy_landscape/elapy_output/{task}_schaefer300_wholenetwork/{net}/"
    "personalized_ising_temperature_ruffini_code.csv"
)
PUB_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
}
COND_LABELS = {"ses-01": "Baseline", "ses-02": "Psilocybin"}
COND_COLORS = {"ses-01": "#9bcd9b", "ses-02": "#c9a0dc"}
NETWORK_DISPLAY = {
    "Vis": "VIS",
    "SomMot": "SMN",
    "DorsAttn": "DAN",
    "SalVentAttn": "VAN",
    "Limbic": "LIM",
    "Cont": "FPN",
    "Default": "DMN",
}
NETWORK_GRID_ORDER = ["Vis", "Default", "DorsAttn", "Cont", "SalVentAttn", "SomMot", "Limbic"]

def sig_stars(p):
    if p < 0.0001:
        return "****"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


# --- from plot_permutation_forest_grid.py
NOCI_METRIC_DISPLAY = {
    "transition_rate": "Transition rate",
    "n_distinct_states": "Distinct states",
    "energy_trace_sum": "Energy sum",
    "energy_trace_mean": "Energy mean",
}

# --- from plot_permutation_histogram_grid.py
METRIC_DISPLAY = {**NOCI_METRIC_DISPLAY, "n_transitions": "Transitions",
                   "energy_trace_mean": "Energy mean"}

# --- from plot_permutation_forest_grid.py
PCT_CMAP = plt.cm.YlOrRd
PCT_NORM = Normalize(vmin=0, vmax=100)

# --- from plot_topbottom_switching_boxplots.py
TASK_COLORS = {"rest": "#4c72b0", "meditation": "#dd8452", "music": "#55a868", "movie": "#c44e52"}
SWITCHES = ["top", "bottom"]
SWITCH_LABEL = {"top": "Top switching", "bottom": "Bottom switching"}
PANEL_LETTER_FONTSIZE = 24
METRIC_NAME_FONTSIZE = 15

def draw_box(ax, wide, box_width=0.6, positions=(1, 2), show_ylabel=None,
             show_xticklabels=True, xtick_fontsize=8):
    ses01, ses02 = wide["ses-01"].values, wide["ses-02"].values
    bp = ax.boxplot([ses01, ses02], positions=positions, patch_artist=True,
                     medianprops=dict(color="black"), widths=box_width)
    for patch, cond in zip(bp["boxes"], ["ses-01", "ses-02"]):
        patch.set_facecolor(COND_COLORS[cond])
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.set_xticks(positions)
    if show_xticklabels:
        labels = ax.set_xticklabels([COND_LABELS["ses-01"], COND_LABELS["ses-02"]], fontsize=xtick_fontsize)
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
    """fig.text() with rotation=90 + va='center' + rotation_mode='anchor' does
    NOT actually center rotated text on the given point -- verified empirically
    (a reproducible matplotlib quirk: the rendered text lands offset from the
    anchor by a fixed physical amount, independent of dpi/figure size, and
    independent of any dpi mismatch between draw-time and save-time renderers).
    Workaround: place the text, measure where it ACTUALLY rendered via
    get_window_extent, then shift it by the measured discrepancy. This
    self-corrects regardless of the underlying cause."""
    txt = fig.text(x, y_center, s, va="center", rotation=90, rotation_mode="anchor", **kwargs)
    fig.canvas.draw()
    tb = txt.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    actual_center = (tb.y0 + tb.y1) / 2
    txt.set_position((x, y_center + (y_center - actual_center)))
    return txt
