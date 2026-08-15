import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from utils.pac_bounds import binomial, bernstein
import pandas as pd
from utils.polytope_utils import get_polytope_vertices
import os

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

# Visualize learned GP 
def visualize_gp(gp, X_design, y_design, prior_mean: float = 1.0,
                 dims=(2, 8), fixed_state=None):
    """
    Visualize a 2D slice of a 12D GP.

    dims: tuple of two indices to visualize (e.g., (2,8) for h and h_v)
    fixed_state: (12,) array for the other dimensions
    """

    dim = X_design.shape[1] 
    print(dims)

    if fixed_state is None:
        fixed_state = np.zeros(dim)

    # Grid for the two selected dimensions
    x1 = np.linspace(-0.34, 0.34, 150)
    x2 = np.linspace(-0.34, 0.34, 150)
    X1, X2 = np.meshgrid(x1, x2)

    # Build full 12D inputs
    X_full = np.tile(fixed_state, (X1.size, 1))

    X_full[:, dims[0]] = X1.ravel()
    X_full[:, dims[1]] = X2.ravel()

    # Predict

    mean_centered, pred_std = gp.predict(X_full, return_std=True)
    pred_mean = (mean_centered + prior_mean).reshape(X1.shape)
    pred_std = pred_std.reshape(X1.shape)

    fig, ax = plt.subplots(1, 2, figsize=(16, 6))

    X_plot = X_design
    y_plot = y_design

    safe = (y_plot == 1.0)
    fail = (y_plot == 0.0)

    # --- Mean ---
    pcm_mean = ax[0].pcolormesh(X1, X2, pred_mean,
                               cmap='RdBu', vmin=-0.5, vmax=1.5, shading='gouraud')

    ax[0].contour(X1, X2, pred_mean, levels=[0.5],
                  colors='red', linestyles='--', linewidths=2)

    if len(X_plot) > 0:
        ax[0].scatter(X_plot[safe, dims[0]], X_plot[safe, dims[1]],
                      c='black', s=15, label='Safe Sample')
        ax[0].scatter(X_plot[fail, dims[0]], X_plot[fail, dims[1]],
                      c='k', marker='x', s=40, label='Fail Sample')

    ax[0].set_title("GP Classification Surface (2D slice)")
    ax[0].set_xlabel(f"Dimension {dims[0]}")
    ax[0].set_ylabel(f"Dimension {dims[1]}")
    ax[0].legend(loc='lower right')
    plt.colorbar(pcm_mean, ax=ax[0], label='Safety Probability')

    # --- Uncertainty ---
    pcm_std = ax[1].pcolormesh(X1, X2, pred_std,
                              cmap='inferno', shading='gouraud')
    
    ax[1].contour(X1, X2, pred_mean, levels=[0.5],
                  colors='red', linestyles='--', linewidths=2)

    if len(X_plot) > 0:
        ax[1].scatter(X_plot[safe, dims[0]], X_plot[safe, dims[1]],
                      c='white', s=15)
        ax[1].scatter(X_plot[fail, dims[0]], X_plot[fail, dims[1]],
                      c='white', marker='x', s=20)

    ax[1].set_title("GP Uncertainty (Std Dev)")
    ax[1].set_xlabel(f"Dimension {dims[0]}")
   
    return ax

# Visualize epsilon plots for IS estimator and Binomial bound for varying numbers of samples
def epsilon_visualization(P_fail_true, A, b, q_surr_rvs, sample_nominal, get_nominal_pdf, q_surr_pdf, failure_indicator_batch, failure_indicator):
    np.random.seed(1234567)
    beta = 0.000001
    M_values = np.logspace(3, 6, 20).astype(int)

    # List of Alphas to test 
    alpha_list = [0.15, 0.35]

    bounds_is_dict = {a: [] for a in alpha_list}
    bounds_mc_cp = []        # binomial tail inversion


    print(f"Running Certification for M={M_values}...")

    for M in M_values:
        # Standard MC (Baselines)
        nominal_test_set = sample_nominal(M)
        eps = binomial(nominal_test_set, failure_indicator, M, beta)
        bounds_mc_cp.append(eps)

        # Importance Sampling 
        for alpha in alpha_list:
            bounds_is_dict[alpha].append(bernstein(M, alpha, beta, get_nominal_pdf, sample_nominal,
                                                    q_surr_pdf, q_surr_rvs, failure_indicator_batch))

        print(f"M={M}: MC_CP={bounds_mc_cp[-1]:.2e} | IS_Bern(a=0.15)={bounds_is_dict[0.15][-1]:.2e}")


    # VISUALIZATION 
    fig, ax = plt.subplots(1, 2, figsize=(18, 5))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(alpha_list)))

    # Estimator Convergence
    ax[0].axhline(P_fail_true, color='k', linestyle='--', label='True Probability')
    ax[0].loglog(M_values, bounds_mc_cp, 'r--o', alpha=1., label='Binominal')

    for i, alpha in enumerate(alpha_list):
        ax[0].loglog(M_values, bounds_is_dict[alpha], marker='o', color=colors[i], label=f'IS ($\\alpha={alpha}$)')

    ax[0].set_title("Estimator Convergence")
    ax[0].set_xlabel("Samples M")
    ax[0].set_ylabel("Estimated P(Fail)")
    ax[0].legend()
    ax[0].grid(True, which="both", alpha=0.3)

    # Excess Risk
    ref_x = np.array([M_values[0], M_values[-1]])
    excess_mc_cp = np.maximum(np.abs(np.array(bounds_mc_cp) - P_fail_true), 1e-12)

    ax[1].loglog(M_values, excess_mc_cp, 'r--o', alpha=0.9, label='Binomial Error')

    for i, alpha in enumerate(alpha_list):
        excess_is = np.maximum(np.abs(np.array(bounds_is_dict[alpha]) - P_fail_true), 1e-12)
        ax[1].loglog(M_values, excess_is, marker='o', color=colors[i], label=f'IS Error ($\\alpha={alpha}$)')

    # Slope references (optional heuristics)
    ax[1].plot(ref_x, excess_mc_cp[0] * (ref_x / ref_x[0])**(-0.5), 'r:', label='Slope -0.5')
    ax[1].plot(ref_x, excess_is[0] * (ref_x / ref_x[0])**(-1.0), 'k:', label='Slope -1.0')

    ax[1].set_title("Convergence Rate")
    ax[1].set_xlabel("Samples M")
    ax[1].set_ylabel("|Bound - Truth|")
    ax[1].legend()
    ax[1].grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.show()

# Visualize proposal distribution
def visualize_proposal(A, b, mu_dist, q_surr_pdf, failure_indicator, alpha, dims=(2, 8)):

    d0, d1 = dims
    dim = 12

    def simulate_batch(A, b, s_q):
        compute_losses = []
        for s in s_q:
            if failure_indicator(s) <= 0:
                compute_losses.append(1)
            else:
                compute_losses.append(0)
        return np.array(compute_losses).astype(float)

    # Grid over the two dimensions of interest
    bound_nominal = np.array([0.34, 0.34, 0.34, 0.05, 0.05, 0.05, 0.34, 0.34, 0.34, 0.05, 0.05, 0.05])
    h_vis = np.linspace(-bound_nominal[d0], bound_nominal[d0], 150)
    v_vis = np.linspace(-bound_nominal[d1], bound_nominal[d1], 150)
    H, V = np.meshgrid(h_vis, v_vis)
    POS_FLAT = np.dstack((H, V)).reshape(-1, 2)

    # Embed 2D slice into 12D — all other dims fixed at 0
    POS_12D = np.zeros((POS_FLAT.shape[0], dim))
    POS_12D[:, d0] = POS_FLAT[:, 0]
    POS_12D[:, d1] = POS_FLAT[:, 1]

    pdf_surr_grid = q_surr_pdf(POS_12D).reshape(H.shape)
    pdf_mu_grid = mu_dist(POS_12D).reshape(H.shape)
    h_grid_continuous = simulate_batch(A, b, POS_12D).reshape(H.shape)

    pdf_q_grid = alpha * pdf_surr_grid + (1 - alpha) * pdf_mu_grid

    # Visualize distributions:
    fig, axes = plt.subplots(2, 3, figsize=(22, 12))
    pdfs = [pdf_mu_grid, pdf_surr_grid, pdf_q_grid]
    titles = ["Nominal", "Surrogate", "Mixture"]

    # Linear Scale
    for i, (pdf, title) in enumerate(zip(pdfs, titles)):
        ax = axes[0, i]
        im = ax.pcolormesh(H, V, pdf, cmap='viridis', shading='gouraud')
        ax.contour(H, V, h_grid_continuous, levels=[0], colors='red', linewidths=2)
        ax.set_title(f"{title} (Linear Scale)")
        
        # FIX: Use 'ax', not 'ax[i]'
        plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.show()

# Export surrogate model and learnt polytope for Tikz plotting
def export_for_tikz(gp, X_design, y_design, prior_mean=1.0, resolution=50,
                    dims=(2, 8), fixed_state=None):
    """Lower resolution (50) keeps the CSV manageable for TikZ."""

    dim = X_design.shape[1]  # should be 12

    if fixed_state is None:
        fixed_state = np.zeros(dim)

    h_vis = np.linspace(-0.4, 0.4, resolution)
    v_vis = np.linspace(-0.4, 0.4, resolution)
    H, V = np.meshgrid(h_vis, v_vis)

    # Build full 12D inputs
    X_full = np.tile(fixed_state, (H.size, 1))
    X_full[:, dims[0]] = H.ravel()
    X_full[:, dims[1]] = V.ravel()

    mean_centered, pred_std = gp.predict(X_full, return_std=True)
    pred_mean = mean_centered + prior_mean

    # Grid data
    df_grid = pd.DataFrame({
        'h': H.ravel(), 'v': V.ravel(),
        'mean': pred_mean, 'std': pred_std
    })
    df_grid.to_csv('quadrotor_gp_grid.csv', index=False)

    # Contour line (mean = 0.5)
    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(H, V, pred_mean.reshape(H.shape), levels=[0.5])
    contour_pts = np.vstack([path.vertices for path in cs.get_paths()])
    plt.close(fig_tmp)
    pd.DataFrame(contour_pts, columns=['h', 'v']).to_csv('quadrotor_gp_contour.csv', index=False)

    # Scatter points — use dims indices to match the 2D slice
    pd.DataFrame({
        'h': X_design[:, dims[0]], 'v': X_design[:, dims[1]],
        'label': y_design.astype(int)
    }).to_csv('quadrotor_gp_samples.csv', index=False)

def export_polytope_for_tikz(A, b, file, out_dir="."):
    verts = get_polytope_vertices(A, b)
    pd.DataFrame(verts, columns=['h', 'v']).to_csv(
        os.path.join(out_dir, file), index=False)