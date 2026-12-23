"""Modifications to elapy (github.com/okumakito/elapy) after Theis et al.
(Neuropsychopharmacology 2026). elapy itself is not edited: these functions
are used in its place.

1. fit_theis(): two-stage fit. elapy's fit_approx (pseudolikelihood) as a warm start, then
   L-BFGS-B refinement to the exact maximum-likelihood solution. The refinement enumerates
   all 2^n states per evaluation, scaling by sqrt(prob) before multiplying (as in
   mfunc_ModelMeanCorrelation.m of the MATLAB ELAT toolbox), so it costs O(n^2 * m) rather
   than the O(n * m^2) of elapy's fit_exact.
2. The warm start uses a small random initialization with the diagonal of J held at zero at
   every iteration (elapy's default zero initialization keeps it at zero implicitly).
3. relabel_basins_by_state(): basins are labelled by the state index of their local minimum
   (ascending) instead of by size, so basin labels are comparable across models.
4. calc_discon_graph_correct(): fixes the barrier-height (bottleneck) computation of elapy's
   calc_discon_graph_sub. Its `if C[i] <= H[j]: C[j] = H[j]` can increase a tentative value
   already lowered through another path; the fix is `C[j] = min(C[j], H[j])`. This affects
   the disconnectivity graph and landscape plots.
"""

from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import os

import numpy as np
import pandas as pd
import scipy.optimize

import elapy.core as ela_core

CABNP_LABELKEY_PATH = (
    PROJECT_ROOT + "/waveanalysis/atlas/"
    "CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR_LabelKey.txt"
)
GLASSER_TSV_PATH = (
    PROJECT_ROOT + "/hp008/sourcedata/atlases/tpl-fsLR/"
    "tpl-fsLR_atlas-Glasser_den-91k_dseg.tsv"
)


def load_cabnp_networks(atlas="Glasser"):
    """roi_name -> CAB-NP network name (Visual1/Visual2 kept distinct, not merged),
    for every one of the 360 Glasser cortical ROIs. Reuses the sibling waveanalysis
    project's already-downloaded CAB-NP label key (read-only, not duplicated)."""
    assert atlas == "Glasser", "CAB-NP mapping is only defined for the Glasser atlas"
    cabnp = pd.read_csv(CABNP_LABELKEY_PATH, sep="\t")
    cortex = cabnp[cabnp["GLASSERLABELNAME"].str.endswith("_ROI", na=False)]
    cifti_to_net = dict(zip(cortex["GLASSERLABELNAME"], cortex["NETWORK"]))

    glasser_tsv = pd.read_csv(GLASSER_TSV_PATH, sep="\t")
    name_to_cifti = dict(zip(glasser_tsv["name"], glasser_tsv["cifti_label"]))

    net_of_roi = {name: cifti_to_net[cifti] for name, cifti in name_to_cifti.items()}
    missing = [n for n in name_to_cifti if n not in net_of_roi]
    assert not missing, f"unmapped Glasser ROI(s): {missing[:5]}"
    return net_of_roi


def _fit_approx_custom(X_in, max_iter=1000, alpha=0.5, seed=0):
    """elapy's fit_approx (pseudolikelihood), with small random init + explicit
    zero-diagonal enforcement each iteration (Theis mod #2) instead of elapy's
    exact-zero init."""
    X = 2 * X_in - 1
    n, k = X.shape
    idx = X_in.index
    rng = np.random.default_rng(seed)

    h = pd.Series(rng.normal(0, 0.01, size=n), index=idx)
    W0 = rng.normal(0, 0.01, size=(n, n))
    W0 = (W0 + W0.T) / 2
    np.fill_diagonal(W0, 0)
    W = pd.DataFrame(W0, index=idx, columns=idx)

    X_mean = X.mean(axis=1)
    X_corr = X.dot(X.T) / k
    np.fill_diagonal(X_corr.values, 0)

    for _ in range(max_iter):
        Y = np.tanh(W.dot(X).T + h)
        h = h + alpha * (X_mean - Y.mean(axis=0))
        Z = X.dot(Y) / k
        Z.columns = Z.index
        Z = (Z + Z.T) / 2
        np.fill_diagonal(Z.values, 0)
        W = W + alpha * (X_corr - Z)
        np.fill_diagonal(W.values, 0)
        if np.allclose(X_mean, Y.mean(axis=0)) and np.allclose(X_corr, Z):
            break
    return h, W


def _fit_lbfgs(X_in, h0, W0, maxiter=5000, ftol=1e-6):
    """Exact-ML refinement via L-BFGS-B, warm-started from (h0, W0). Pure numpy in
    the hot loop (no pandas overhead per objective call) -- enumerates all 2^n
    states per evaluation using the scale-by-sqrt(prob) trick, O(n^2 * m) not
    O(n * m^2)."""
    idx = X_in.index
    n = len(idx)
    X_all_df = ela_core.gen_all_state(X_in)
    X2_all = (2 * X_all_df.values - 1).astype(np.float64)  # (n, m)

    X = (2 * X_in.values - 1).astype(np.float64)  # (n, T)
    k = X.shape[1]
    data_mean = X.mean(axis=1)
    data_corr = (X @ X.T) / k
    np.fill_diagonal(data_corr, 0)

    triu = np.triu_indices(n, k=1)

    def unpack(theta):
        h = theta[:n]
        W = np.zeros((n, n))
        W[triu] = theta[n:]
        W = W + W.T
        return h, W

    def objective(theta):
        h, W = unpack(theta)
        Wx = W @ X2_all
        quad = np.sum(X2_all * Wx, axis=0)
        lin = h @ X2_all
        energy = -0.5 * quad - lin
        energy = energy - energy.min()
        prob = np.exp(-energy)
        prob = prob / prob.sum()

        model_mean = X2_all @ prob
        sqrtp = np.sqrt(prob)
        scaled = X2_all * sqrtp[None, :]
        model_corr = scaled @ scaled.T
        np.fill_diagonal(model_corr, 0)

        resid_mean = data_mean - model_mean
        resid_corr = data_corr[triu] - model_corr[triu]
        return float(np.sum(resid_mean ** 2) + np.sum(resid_corr ** 2))

    theta0 = np.concatenate([h0, W0[triu]])
    res = scipy.optimize.minimize(objective, theta0, method="L-BFGS-B",
                                   options=dict(maxiter=maxiter, ftol=ftol))
    h_final, W_final = unpack(res.x)
    return pd.Series(h_final, index=idx), pd.DataFrame(W_final, index=idx, columns=idx)


def fit_theis(X_in, seed=0, approx_max_iter=1000, approx_alpha=0.5,
              lbfgs_maxiter=5000, lbfgs_ftol=1e-6):
    """Theis et al.'s two-stage fit (mods #1, #2): pseudolikelihood warm start
    (random init, enforced zero diagonal) -> L-BFGS-B exact-ML refinement.
    Defaults match the settings reported by Theis et al. (alpha=0.5, 1000
    max pseudolikelihood iterations; 5000 max L-BFGS-B iterations, ftol=1e-6).
    Returns (h, W, acc1, acc2), matching elapy.calc_accuracy's own return shape."""
    h0, W0 = _fit_approx_custom(X_in, max_iter=approx_max_iter, alpha=approx_alpha, seed=seed)
    h, W = _fit_lbfgs(X_in, h0.values, W0.values, maxiter=lbfgs_maxiter, ftol=lbfgs_ftol)
    acc1, acc2 = ela_core.calc_accuracy(h, W, X_in)
    return h, W, acc1, acc2


def relabel_basins_by_state(graph):
    """Theis mod #3: relabel state_no by the physical state label of each basin's
    own local minimum (ascending), not by basin size (elapy's default)."""
    graph = graph.copy()
    local_min = graph[graph.source == graph.target]
    old_order = local_min.sort_values("source")["state_no"].values
    remap = {old: new + 1 for new, old in enumerate(old_order)}
    graph["state_no"] = graph["state_no"].map(remap)
    return graph


def _calc_discon_graph_sub_correct(i_input, H, A):
    """elapy's calc_discon_graph_sub with the one-line Dijkstra-invariant fix
    (Theis mod #4): `C[j] = min(C[j], H[j])`, not `C[j] = H[j]`."""
    m = len(H)
    C = np.full(m, np.inf)
    C[i_input] = H[i_input]
    I = set(range(m))
    while I:
        I_arr = np.fromiter(I, dtype=int)
        i = I_arr[np.argmin(C[I_arr])]
        I.remove(i)
        for j in A[i]:
            if j in I:
                if C[i] <= H[j]:
                    C[j] = min(C[j], H[j])  # FIX (was: C[j] = H[j])
                else:
                    C[j] = min(C[i], C[j])
    return C


def calc_discon_graph_correct(h, W, X, graph):
    """Drop-in replacement for elapy.calc_discon_graph (same signature/return
    shape) -- consumed unchanged by elapy's plot_discon_graph/plot_landscape/
    plot_landscape3d, which only need the returned D matrix."""
    X_all = ela_core.gen_all_state(X)
    A = ela_core.calc_adjacent(X).values[:, 1:]
    H = ela_core.calc_energy(h, W, X_all).values
    df = graph[graph.source == graph.target]
    local_idx = df.index
    out_list = []
    for i_input in local_idx:
        C = _calc_discon_graph_sub_correct(i_input, H, A)
        out_list.append(C[local_idx])
    D = pd.DataFrame(np.array(out_list), index=df.state_no, columns=df.state_no)
    D = D.sort_index().sort_index(axis=1)
    return D
