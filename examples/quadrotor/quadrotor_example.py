import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from scipy.stats import truncnorm

from quadrotor_utils import failure_indicator, failure_indicator_batch, extract_viable_set, estimate_true_failure_probability
from utils.gp_utils import GPConfig, make_gp, fit_gp
from utils.polytope_utils import Chebyshev_center, plot_polytope_2d, hit_and_run_halfspace
from utils.pac_bounds import bernstein, binomial
from quadrotor_plotting_utils import visualize_gp, epsilon_visualization, visualize_proposal, export_for_tikz, export_polytope_for_tikz

# Failure Set Characterization using GP
def gp_learning(n_init: int = 20, n_active: int = 200, reoptimize_every: int = 5, prior_mean: float = 1.0):
    """
    Fit a GP surrogate model of the robustness function.
    """
    # GP Configuration and Initial Design
    bound_nominal = np.array([0.34, 0.34, 0.34, 0.05, 0.05, 0.05, 0.34, 0.34, 0.34, 0.05, 0.05, 0.05])
    X_design = np.random.uniform(-bound_nominal, bound_nominal, (n_init, 12))
    y_design = failure_indicator_batch(X_design) 

    gp_cfg = GPConfig(
        length_scale=[0.08] * 12,        # ~10% of domain width (0.8)
        length_scale_bounds=(1e-2, 1.0), # tighter upper bound
        nu=2.5,
        n_restarts_optimizer=10,         # more restarts to escape flat likelihood
        alpha=0.1
    )
    gp = make_gp(gp_cfg)

    gp = fit_gp(gp, X_design, y_design - prior_mean, optimizer="fmin_l_bfgs_b") # note that fit_gp freezes the optimizer after fitting

    # Adaptive loop
    for i in range(n_active):

        cands = np.random.uniform(-bound_nominal, bound_nominal, (5000, 12))

        # Predict: Get Mean and Std Deviation
        mean, std = gp.predict(cands, return_std=True)
        mean_corrected_by_prior = mean + prior_mean
        
        # Acquisition Function: Straddle (Boundary Seeking)
        kappa = 1.96  
        # Calculate Straddle Score 
        straddle_score = np.abs(mean_corrected_by_prior -0.5) - kappa * std 

        # Epsilon-Greedy Selection
        if np.random.rand() < 0.35:
            x_new = cands[np.random.randint(0, len(cands))].reshape(1,-1)
        else:
            x_new = cands[np.argmin(straddle_score)].reshape(1,-1)

        # plot failures 
        new_y = failure_indicator_batch(x_new)
        X_design = np.vstack([X_design, x_new])
        y_design = np.append(y_design, new_y)

        if (i + 1) % reoptimize_every == 0:
            # PERIODIC RE-OPTIMIZATION 
            # Every "reoptimize_every" steps, we enable the optimizer to learn new hyperparameters for the larger dataset, then freeze it again
            gp = fit_gp(gp, X_design, y_design - prior_mean, optimizer="fmin_l_bfgs_b")
        else:
            gp = fit_gp(gp, X_design, y_design - prior_mean, optimizer=None)

    #final fit to ensure consistency
    gp = fit_gp(gp, X_design, y_design - prior_mean, optimizer="fmin_l_bfgs_b")

    return gp, X_design, y_design

# Get a 2D polytope from 12D
def extract_set_2d(gp, prior_mean=1.0, bounds=(-0.34, 0.34), n_samples=10000, dims=(2, 8)):
    dim = 12
    d0, d1 = dims

    X_candidates = np.full((n_samples, dim), 0.0)
    X_candidates[:, d0] = np.random.uniform(bounds[0], bounds[1], n_samples)
    X_candidates[:, d1] = np.random.uniform(bounds[0], bounds[1], n_samples)

    mean_centered, std = gp.predict(X_candidates, return_std=True)
    mean_real = mean_centered + prior_mean

    upper_bound = mean_real + 1 * std
    inside_mask = upper_bound <= 0.5

    points_2d = X_candidates[inside_mask][:, [d0, d1]]

    if len(points_2d) < 3:
        raise ValueError(
            f"Too few safe points ({len(points_2d)}) to form a 2D hull. "
            "Try increasing n_samples or checking your threshold."
        )

    hull = ConvexHull(points_2d)
    eq = hull.equations
    A_2d = eq[:, :-1]   # (n_facets, 2)
    b_2d = -eq[:, -1]   # (n_facets,)

    # --- Lift 2D polytope to 12D ---
    # Embed A_2d into the correct columns (d0, d1) of a 12D matrix
    n_facets = A_2d.shape[0]
    A_poly = np.zeros((n_facets, dim))
    A_poly[:, d0] = A_2d[:, 0]
    A_poly[:, d1] = A_2d[:, 1]

    # Box constraints for the remaining 10 dimensions
    other_dims = [d for d in range(dim) if d not in (d0, d1)]
    n_other = len(other_dims)  # 10

    # Each dim gets two rows: +x <= ub and -x <= -lb
    A_box = np.zeros((2 * n_other, dim))
    b_box = np.zeros(2 * n_other)
    bounding_box = np.array([0.34, 0.34, 0.34, 0.05, 0.05, 0.05, 0.34, 0.34, 0.34, 0.05, 0.05, 0.05])
    for i, d in enumerate(other_dims):
        print(d)
        A_box[2*i,     d] =  1.0;  b_box[2*i]     =  bounding_box[d]   # x_d <=  ub
        A_box[2*i + 1, d] = -1.0;  b_box[2*i + 1] =  bounding_box[d]   # x_d >= lb

    A_full = np.vstack([A_poly, A_box])   # (n_facets + 20, 12)
    b_full = np.concatenate([b_2d, b_box])

    # 2D hull area for dims d0, d1
    area_estimate = hull.volume  # in scipy, hull.volume is area for 2D

    # Monte Carlo volume estimate
    n_mc = 100000
    
    # Sample uniformly from the bounding box
    X_mc = np.zeros((n_mc, dim))
    for d in range(dim):
        X_mc[:, d] = np.random.uniform(-bounding_box[d], bounding_box[d], n_mc)

    # # Product of full extents for the remaining 10 dimensions
    other_volume = 1.0
    for d in other_dims:
        extent = 2 * bounding_box[d]  # total width in that dimension
        other_volume *= extent

    volume = area_estimate * other_volume

    return A_full, b_full, A_2d, b_2d, volume

# Estimate failure probability using IS estimator, standard Binomial bound, and Monte Carlo estimate
def find_failure_set():
    np.random.seed(456)

    # Define the candidate set C
    A, b, volume_nominal = extract_viable_set()
    center_nominal  =  np.zeros(12)

    # GP learning
    gp, X_design, y_design = gp_learning()
    ax = visualize_gp(gp,  X_design, y_design)
    export_for_tikz(gp, X_design, y_design)

    failure_A, failure_b, A_2d, b_2d, volume_failure = extract_set_2d(gp)
    center_failure  =  Chebyshev_center(failure_A, failure_b)
    print("extracted polytope: ", "A: ", failure_A, "b: ", failure_b)
    plot_polytope_2d(A_2d, b_2d, ax=ax[0], xlim=(-0.4, 0.4), ylim=(-0.4, 0.4),
                     color='deeppink', label='Failure set')

    export_polytope_for_tikz(A_2d, b_2d, 'quadrotor_failure_polytope.csv')

    print("volume nominal:", volume_nominal)
    print("volume failure:", volume_failure)
    # Display GP and failure set
    plt.show()

    def surrogate_pdf(x): 
        inside = np.all(x @ failure_A.T <= failure_b, axis=1)
        return np.where(inside, 1.0 / volume_failure, 0.0)
    def surrogate_rsv(M): return hit_and_run_halfspace(failure_A, failure_b, center_failure, M)

    # Compute PAC bounds
    bound_nominal = np.array([0.34, 0.34, 0.34, 0.05, 0.05, 0.05, 0.34, 0.34, 0.34, 0.05, 0.05, 0.05])
    nominal_mu = np.zeros(12)
    nominal_mu[2] = 0 # Python index 2 (3rd dimension)
    nominal_mu[8] = 0 # Python index 8 (9th dimension)
    # Set up standard deviation (sigma)
    nominal_sigma = bound_nominal / 1

    # Standardize the bounds (Z-scores)
    a_std = (-bound_nominal - nominal_mu) / nominal_sigma
    b_std = (bound_nominal - nominal_mu) / nominal_sigma
    def nominal_pdf(x): return truncnorm(a_std, b_std, loc=nominal_mu,scale=nominal_sigma).pdf(x).prod(axis=1)
    def nominal_rsv(M): return truncnorm(a_std, b_std, loc=nominal_mu,scale=nominal_sigma).rvs((M,12))


    # Parameters
    M = int(1e6)
    beta = 0.000001
    alpha = 0.15

    # Weighted Empirical Bernstein
    bern_is = bernstein(M, alpha, beta, nominal_pdf, nominal_rsv,
                           surrogate_pdf, surrogate_rsv, failure_indicator_batch)
    print("bernstein epsilon: ", bern_is)
    
    # Binomial tail inversion testing on nominal
    nominal_test_set = nominal_rsv(M)
    cp = binomial(nominal_test_set, failure_indicator, M, beta)
    print("binomial tail epsilon: ", cp)

    return failure_A, failure_b, surrogate_rsv, nominal_rsv, nominal_pdf, surrogate_pdf


if __name__ == "__main__":
    # find and plot failure set
    failure_A, failure_b, surrogate_rsv, nominal_rsv, nominal_pdf, surrogate_pdf =find_failure_set()

    # Visualize proposal distribution
    # visualize_proposal(failure_A, failure_b, nominal_pdf, surrogate_pdf, failure_indicator, alpha = 0.15)
    
    # Estimate true failure probability with large MC sampling -- set to value calculated with 10^8 samples for testing
    P_fail_true = 0.0137 
    # uncomment to re-calculate
    #estimate_true_failure_probability(nominal_rsv, failure_indicator)

    # Generate epsilon convergence plots
    # epsilon_visualization(P_fail_true, failure_A, failure_b, surrogate_rsv, nominal_rsv, nominal_pdf, surrogate_pdf, failure_indicator_batch, failure_indicator)
