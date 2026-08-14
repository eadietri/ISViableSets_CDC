from matplotlib.colors import LogNorm
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd

from utils.pac_bounds import binomial, bernstein

def export_acc_for_tikz(M_values, bounds_mc_cp, bounds_is_dict, 
                         P_fail_true, alpha_list, out_dir="."):
    os.makedirs(out_dir, exist_ok=True)

    # Grid of M values + MC bound
    df = pd.DataFrame({'M': M_values, 'mc_cp': bounds_mc_cp})

    # Add IS estimates and bounds for each alpha
    for alpha in alpha_list:
        key = str(alpha).replace('.', 'p')  # e.g. 0.15 -> 0p15 (no dots in col names)
        df[f'bound_is_{key}']  = bounds_is_dict[alpha]
        df[f'excess_is_{key}'] = np.maximum(np.abs(np.array(bounds_is_dict[alpha]) - P_fail_true), 1e-12)

    df['excess_mc_cp'] = np.maximum(np.abs(np.array(bounds_mc_cp) - P_fail_true), 1e-12)
    df['true_prob']    = P_fail_true

    # Slope references
    ref_x = M_values.astype(float)
    excess_mc_cp = np.maximum(np.abs(np.array(bounds_mc_cp) - P_fail_true), 1e-12)
    excess_is_first = np.maximum(np.abs(np.array(bounds_is_dict[alpha_list[0]]) - P_fail_true), 1e-12)
    df['slope_05'] = excess_mc_cp[0]  * (ref_x / ref_x[0])**(-0.5)
    df['slope_10'] = excess_is_first[0] * (ref_x / ref_x[0])**(-1.0)

    df.to_csv(os.path.join(out_dir, 'acc_convergence.csv'), index=False)
    print(f"Saved to {out_dir}/acc_convergence.csv")

def visualize_gp(
    gp,
    X_design,
    y_design,
    prior_mean: float = 1.0,
):
    """
    Visualize a 2D Gaussian process regression surface and its uncertainty.

    Assumes:
    - gp is a fitted GaussianProcessRegressor
    - X_design has shape (n_samples, 2)
    - y_design ∈ {0.0, 1.0}
    - GP outputs are mean-centered regression values
    """

    h_vis = np.linspace(0.0, 10.0, 150)
    v_vis = np.linspace(0.0, 10.0, 150)
    H, V = np.meshgrid(h_vis, v_vis)
    POS_FLAT = np.column_stack([H.ravel(), V.ravel()])

    mean_centered, pred_std = gp.predict(POS_FLAT, return_std=True)
    pred_mean = (mean_centered + prior_mean).reshape(H.shape)
    pred_std = pred_std.reshape(H.shape)

    fig, ax = plt.subplots(1, 2, figsize=(16, 6))

    safe = y_design == 1.0
    fail = y_design == 0.0

    # Mean surface
    pcm_mean = ax[0].pcolormesh(
        H, V, pred_mean,
        cmap='RdBu',
        shading='auto'
    )
    ax[0].contour(H, V, pred_mean, levels=[0.5], colors='red', linestyles='--')
    ax[0].scatter(X_design[safe, 0], X_design[safe, 1], c='black', s=15, label='Safe Sample')
    ax[0].scatter(X_design[fail, 0], X_design[fail, 1], c='black', marker='x', s=40, label='Fail Sample')
    ax[0].plot([], [], color='red', linestyle='--', linewidth=2, label='GP Boundary')
    ax[0].set_title("GP Decision Surface")
    ax[0].set_xlabel("Initial Gap (m)")
    ax[0].set_ylabel("Leader Velocity (m/s)")
    ax[0].legend(loc='lower right')
    plt.colorbar(pcm_mean, ax=ax[0], label='Latent Score')

    # Uncertainty
    pcm_std = ax[1].pcolormesh(
        H, V, pred_std,
        cmap='inferno',
        shading='auto'
    )
    ax[1].contour(H, V, pred_mean, levels=[0.5], colors='red', linestyles='--')
    ax[1].scatter(X_design[safe, 0], X_design[safe, 1], c='white', s=15)
    ax[1].scatter(X_design[fail, 0], X_design[fail, 1], c='white', marker='x', s=20)
    ax[1].set_title("GP Uncertainty (Std Dev)")
    ax[1].set_xlabel("Initial Gap (m)")
    ax[1].set_ylabel("Leader Velocity (m/s)")
    plt.colorbar(pcm_std, ax=ax[1])

    return ax

def epsilon_visualization(P_fail_true, q_surr_rvs, sample_nominal, get_nominal_pdf, q_surr_pdf, failure_indicator_batch, failure_indicator):

    np.random.seed(1234567)
    beta= 0.000001
    M_values = np.logspace(3, 6, 20).astype(int)
    # np.array([   1000,    1438,    2069,    2976,    4281,    6158,    8858,
    #       12742,   18329,   26366,   37926,   54555,   78475,  112883]) #

    # List of Alphas to test 
    alpha_list = [0.15, 0.35]

    bounds_is_dict = {a: [] for a in alpha_list} # weighted empirical bernstein 
    bounds_mc_cp = []        # binomial tail inversion


    print(f"Running Certification for M={M_values}...")

    for M in M_values:
        # Baseline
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

    # Risk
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
    export_acc_for_tikz(M_values, bounds_mc_cp, bounds_is_dict,
                    P_fail_true, alpha_list, out_dir=".")

def visualize_proposal_2d(A, b, mu_dist, q_surr_pdf, failure_indicator, alpha, xlim=(0, 10), ylim=(0, 10)):

    dim = 2

    def simulate_batch(A, b, s_q):
        compute_losses = []
        for s in s_q:
            if failure_indicator(s) <= 0:
                compute_losses.append(1)
            else:
                compute_losses.append(0)
        return np.array(compute_losses).astype(float)

    h_vis = np.linspace(xlim[0], xlim[1], 150)
    v_vis = np.linspace(ylim[0], ylim[1], 150)
    H, V = np.meshgrid(h_vis, v_vis)
    POS_FLAT = np.dstack((H, V)).reshape(-1, dim)

    pdf_surr_grid = q_surr_pdf(POS_FLAT).reshape(H.shape)
    pdf_mu_grid = mu_dist(POS_FLAT).reshape(H.shape)
    h_grid_continuous = simulate_batch(A, b, POS_FLAT).reshape(H.shape)

    pdf_q_grid = alpha * pdf_surr_grid + (1 - alpha) * pdf_mu_grid

    fig, axes = plt.subplots(2, 3, figsize=(22, 12))
    pdfs = [pdf_mu_grid, pdf_surr_grid, pdf_q_grid]
    titles = ["Nominal", "Surrogate", "Mixture"]

    for i, (pdf, title) in enumerate(zip(pdfs, titles)):
        ax = axes[0, i]
        im = ax.pcolormesh(H, V, pdf, cmap='viridis', shading='gouraud')
        ax.contour(H, V, h_grid_continuous, levels=[0], colors='red', linewidths=2)
        ax.set_title(f"{title} (Linear Scale)")
        ax.set_ylabel("Leader Velocity (m/s)")
        ax.set_xlabel("Initial Gap (m)")
        plt.colorbar(im, ax=ax)

    for i, (pdf, title) in enumerate(zip(pdfs, titles)):
        ax = axes[1, i]
        im = ax.pcolormesh(H, V, pdf, norm=LogNorm(vmin=1e-5, vmax=pdf.max()), cmap='viridis', shading='gouraud')
        ax.contour(H, V, h_grid_continuous, levels=[0], colors='red', linewidths=2)
        ax.set_title(f"{title} (Log Scale)")
        ax.set_ylabel("Leader Velocity (m/s)")
        ax.set_xlabel("Initial Gap (m)")
        plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.show()