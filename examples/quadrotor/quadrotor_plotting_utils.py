import numpy as np
import matplotlib.pyplot as plt

from utils.pac_bounds import binomial, bernstein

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
    x1 = np.linspace(-0.4, 0.4, 150)
    x2 = np.linspace(-0.4, 0.4, 150)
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

def epsilon_visualization(P_fail_true, A, b, q_surr_rvs, sample_nominal, get_nominal_pdf, q_surr_pdf):
    np.random.seed(1234567)
    beta = 0.000001
    M_values = np.logspace(3, 6, 20).astype(int)

    # List of Alphas to test 
    alpha_list = [0.01, 0.05]

    bounds_is_dict = {a: [] for a in alpha_list}
    bounds_mc_cp = []        # binomial tail inversion


    print(f"Running Certification for M={M_values}...")

    for M in M_values:
        # Standard MC (Baselines)
        nominal_test_set = sample_nominal(M)
        eps = binomial(nominal_test_set, A, b, M, beta)
        bounds_mc_cp.append(eps)

        # Importance Sampling 
        for alpha in alpha_list:
            bounds_is_dict[alpha].append(bernstein(A, b, M, alpha, beta, get_nominal_pdf, sample_nominal,
                                                    q_surr_pdf, q_surr_rvs))

        print(f"M={M}: MC_CP={bounds_mc_cp[-1]:.2e} | IS_Bern(a=0.01)={bounds_is_dict[0.01][-1]:.2e}")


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