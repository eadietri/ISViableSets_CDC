import numpy as np
import matplotlib.pyplot as plt

from utils.pac_bounds import binomial, bernstein

def visualize_gp(gp,  X_design, y_design, prior_mean: float = 1.0):
    h_vis = np.linspace(0.0, 10.0, 150)
    v_vis = np.linspace(0.0, 10.0, 150)
    H, V = np.meshgrid(h_vis, v_vis)
    POS_FLAT = np.dstack((H, V)).reshape(-1, 2)

    # Predict on the full grid
    mean_centered, pred_std = gp.predict(POS_FLAT, return_std=True)
    pred_mean = (mean_centered + prior_mean).reshape(H.shape)
    pred_std = pred_std.reshape(H.shape)

    fig, ax = plt.subplots(1, 2, figsize=(16, 6))

    # Plot A: Classification Surface
    pcm_mean = ax[0].pcolormesh(H, V, pred_mean, cmap='RdBu', vmin=-0.5, vmax=1.5, shading='gouraud')
    #ax[0].contour(H, V, h_grid_continuous, levels=[0], colors='black', linewidths=3)
    ax[0].contour(H, V, pred_mean, levels=[0.5], colors='red', linestyles='--', linewidths=2)
    safe, fail = (y_design == 1.0), (y_design == 0.0)
    ax[0].scatter(X_design[safe,0], X_design[safe,1], c='black', s=15, alpha=1.0, label='Safe Sample')
    ax[0].scatter(X_design[fail,0], X_design[fail,1], c='k', marker='x', s=40, label='Fail Sample')
    ax[0].plot([], [], color='black', linewidth=3, label='Ground Truth')
    ax[0].plot([], [], color='red', linestyle='--', linewidth=2, label='GP Boundary')
    ax[0].set_title(f"GP Classification Surface")
    ax[0].set_ylabel("Leader Velocity (m/s)")
    ax[0].set_xlabel("Initial Gap (m)")
    ax[0].legend(loc='lower right') 
    plt.colorbar(pcm_mean, ax=ax[0], label='Safety Probability')


    # Plot B: Uncertainty
    pcm_std = ax[1].pcolormesh(H, V, pred_std, cmap='inferno', shading='gouraud')
    #ax[1].contour(H, V, h_grid_continuous, levels=[0], colors='black', linewidths=3)
    ax[1].contour(H, V, pred_mean, levels=[0.5], colors='red', linestyles='--', linewidths=2)
    ax[1].scatter(X_design[safe,0], X_design[safe,1], c='white', s=15, alpha=1.0, label='Safe Sample')
    ax[1].scatter(X_design[fail,0], X_design[fail,1], c='white', marker='x', s=20, alpha=1.0, label='Fail Sample')
    ax[1].plot([], [], color='black', linewidth=3, label='Ground Truth')
    ax[1].plot([], [], color='red', linestyle='--', linewidth=2, label='GP Boundary')
    ax[1].set_title("GP Uncertainty (Std Dev)")
    ax[1].set_ylabel("Leader Velocity (m/s)")
    ax[1].set_xlabel("Initial Gap (m)")
    ax[1].legend(loc='lower right') 
    plt.colorbar(pcm_std, ax=ax[1])

    # plt.show()
    return ax

def epsilon_visualization(P_fail_true, A, b, q_surr_rvs, sample_nominal, get_nominal_pdf, q_surr_pdf):

    def containment(xs, A, b, M: int, beta: float) -> float:
        k = 0
        for x in xs:
            if np.all(A @ x <= b):
                k += 1
        return k
    
    np.random.seed(1234567)
    beta= 0.000001
    M_values = np.logspace(3, 6, 20).astype(int)

    # List of Alphas to test 
    alpha_list = [0.15, 0.35]

    bounds_is_dict = {a: [] for a in alpha_list} # weighted empirical bernstein 
    bounds_mc_cp = []        # binomial tail inversion


    print(f"Running Certification for M={M_values}...")

    for M in M_values:
        # Baselines
        nominal_test_set = sample_nominal(M)
        k = containment(nominal_test_set, A, b, M, beta)
        eps = binomial(nominal_test_set, A, b, M, beta)
        bounds_mc_cp.append(eps)
        
        log_factor = np.log(2.0 / beta)

        # Importance Sampling 
        for alpha in alpha_list:
            w_max = 1.0 / (1.0 - alpha)

            # Determine Sample Composition
            n_surr = np.random.binomial(M, alpha)
            n_nom = M - n_surr

            samples_q = []
            if n_surr > 0: samples_q.append(q_surr_rvs(n_surr))
            if n_nom > 0: samples_q.append(sample_nominal(n_nom))

            # Handle edge case where M is too small to get samples
            if not samples_q:
                # est_is_dict[alpha].append(0.0)
                bounds_is_dict[alpha].append(1.0) 
                continue

            s_q = np.vstack(samples_q)

            # Weights
            pdf_mu = get_nominal_pdf(s_q)
            pdf_q = alpha * q_surr_pdf(s_q) + (1.0 - alpha) * pdf_mu
            W = np.divide(pdf_mu, pdf_q, out=np.zeros_like(pdf_mu), where=pdf_q != 0)

            # Loss (Ground Truth using simulator)
            compute_losses = []
            for s in s_q:
                if np.all(A @ s <= b):
                    compute_losses.append(1)
                else:
                    compute_losses.append(0)
            L = np.array(compute_losses).astype(float)

            # Estimator
            Z = W * L
            mu_hat = np.mean(Z)

            # Sample variance (unbiased) for Z
            var_hat = np.var(Z, ddof=1) if Z.shape[0] > 1 else 0.0
            var_hat = max(var_hat, 0.0)

            # est_is_dict[alpha].append(mu_hat)

            # Empirical Bernstein Bound 
            term_var = np.sqrt(2.0 * var_hat * log_factor / M)
            term_range = (7.0 * w_max * log_factor) / (3.0 * (M - 1))
            # bounds_is_dict[alpha].append(min(1.0, max(0.0, mu_hat + term_var + term_range)))
            bounds_is_dict[alpha].append(bernstein(A, b, M, alpha, beta, get_nominal_pdf, sample_nominal,
                                                    q_surr_pdf, q_surr_rvs))

        print(f"M={M}: MC_CP={bounds_mc_cp[-1]:.2e} | IS_Bern(a=0.15)={bounds_is_dict[0.15][-1]:.2e}")


    # VISUALIZATION 
    fig, ax = plt.subplots(1, 2, figsize=(18, 5))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(alpha_list)))

    # Plot 1: Estimator Convergence
    ax[0].axhline(P_fail_true, color='k', linestyle='--', label='True Probability')
    ax[0].loglog(M_values, bounds_mc_cp, 'r--o', alpha=1., label='Binominal')

    for i, alpha in enumerate(alpha_list):
        ax[0].loglog(M_values, bounds_is_dict[alpha], marker='o', color=colors[i], label=f'IS ($\\alpha={alpha}$)')

    ax[0].set_title("Estimator Convergence")
    ax[0].set_xlabel("Samples M")
    ax[0].set_ylabel("Estimated P(Fail)")
    ax[0].legend()
    ax[0].grid(True, which="both", alpha=0.3)

    # Plot 3: Excess Risk
    ref_x = np.array([M_values[0], M_values[-1]])
    excess_mc_cp = np.maximum(np.abs(np.array(bounds_mc_cp) - P_fail_true), 1e-12)
    # excess_mc_bern = np.maximum(np.abs(np.array(bounds_mc_bern) - P_fail_true), 1e-12)

    ax[1].loglog(M_values, excess_mc_cp, 'r--o', alpha=0.9, label='Binomial Error')
    # ax[2].loglog(M_values, excess_mc_bern, 'b--o', alpha=0.9, label='MC Error (Bernstein)')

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
