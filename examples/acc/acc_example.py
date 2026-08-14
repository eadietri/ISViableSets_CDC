import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from scipy.spatial import ConvexHull

from vehicle_utils import failure_indicator, failure_indicator_batch, extract_viable_set, estimate_true_failure_probability
from utils.gp_utils import GPConfig, make_gp, fit_gp
from utils.polytope_utils import Chebyshev_center, sample_from_polytope, intersect_with_polytope, plot_polytope_2d, hit_and_run_halfspace, export_polytope_for_tikz
from acc_plotting_utils import visualize_gp, epsilon_visualization, visualize_proposal_2d
from utils.pac_bounds import binomial, bernstein
import pandas as pd

# Failure Set Characterization using GP
def gp_learning(n_init: int = 20, n_active: int = 200, reoptimize_every: int = 5, prior_mean: float = 1.0):
    """
    Fit a GP surrogate model of the robustness function.
    """
    # GP Configuration and Initial Design
    X_design = np.random.uniform(0.0, 10.0, (n_init, 2))
    y_design = failure_indicator_batch(X_design) 

    gp_cfg = GPConfig(length_scale=[2.0, 2.0], length_scale_bounds=(0.1, 10.0), nu=2.5, n_restarts_optimizer=10, alpha=0.01)
    gp = make_gp(gp_cfg)

    gp = fit_gp(gp, X_design, y_design - prior_mean, optimizer="fmin_l_bfgs_b") # note that fit_gp freezes the optimizer after fitting

    # Adaptive loop
    for i in range(n_active):        
        # Sample the candidate set
        A, b, volume = extract_viable_set()
        center  =  Chebyshev_center(A,b)
        cands = sample_from_polytope(A, b, 5000, bounds=[(0,10), (0,10)])

        # Predict: Get Mean and Std Deviation
        mean, std = gp.predict(cands, return_std=True)
        mean_corrected_by_prior = mean + prior_mean
        
        # Acquisition Function: Straddle (Boundary Seeking)
        kappa = 1.96  
        # Calculate Straddle Score 
        straddle_score = np.abs(mean_corrected_by_prior -0.5) - kappa * std 

        # Epsilon-Greedy Selection
        if np.random.rand() < 0.2:
            x_new = cands[np.random.randint(0, len(cands))].reshape(1,-1)
        else:
            x_new = cands[np.argmin(straddle_score)].reshape(1,-1)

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

# Get initial VIS
def extract_set(gp, prior_mean =1 ):

   h_lin = np.linspace(0.0, 10.0, 300)
   v_lin = np.linspace(0.0, 10.0, 300)
   H, V = np.meshgrid(h_lin, v_lin)             # shape (Ny, Nx)
   X_grid = np.column_stack([H.ravel(), V.ravel()])

   mean_centered, std = gp.predict(X_grid, return_std=True)
   mean_real = mean_centered + prior_mean   # shape (N_points,)
   Z = mean_real.reshape(H.shape)

   inside_mask = (mean_real.reshape(H.shape) <= 0.5)
   points_inside = np.column_stack([H[inside_mask], V[inside_mask]])

   set_estimate = ConvexHull(points_inside)
   eq = set_estimate.equations  # shape (m, d+1)

   A = eq[:, :-1]  # shape (m, d)
   b = -eq[:, -1]
   return A, b, set_estimate.volume

# Export gp samples and grid for paper plotting in Tikz
def export_for_tikz(gp, X_design, y_design, prior_mean=1.0, resolution=50):
    """Lower resolution (50) keeps the CSV manageable for TikZ."""
    h_vis = np.linspace(0.0, 10.0, resolution)
    v_vis = np.linspace(0.0, 10.0, resolution)
    H, V = np.meshgrid(h_vis, v_vis)
    POS_FLAT = np.dstack((H, V)).reshape(-1, 2)

    mean_centered, pred_std = gp.predict(POS_FLAT, return_std=True)
    pred_mean = (mean_centered + prior_mean)

    # Grid data
    df_grid = pd.DataFrame({
        'h': H.ravel(), 'v': V.ravel(),
        'mean': pred_mean, 'std': pred_std
    })
    df_grid.to_csv('gp_grid.csv', index=False)

    # Contour line (mean = 0.5)
    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(H, V, pred_mean.reshape(H.shape), levels=[0.5])
    contour_pts = np.vstack([path.vertices for path in cs.get_paths()])
    plt.close(fig_tmp)
    pd.DataFrame(contour_pts, columns=['h','v']).to_csv('gp_contour.csv', index=False)

    # Scatter points
    pd.DataFrame({
        'h': X_design[:,0], 'v': X_design[:,1], 'label': y_design.astype(int)
    }).to_csv('gp_samples.csv', index=False)

# Estimate failure probability using IS estimator, standard Binomial bound, and Monte Carlo estimate
def find_failure_set():
    np.random.seed(456)

    # Define the candidate set C
    A, b, volume_nominal = extract_viable_set()
    center_nominal  =  Chebyshev_center(A,b)    

    # GP learning
    gp, X_design, y_design = gp_learning()
    ax = visualize_gp(gp,  X_design, y_design)
    export_for_tikz(gp, X_design, y_design)

    # Fit surrogate distribution
    # Extract polytope and volume and define uniform distribution
    A_gp, b_gp, volume_gp = extract_set(gp)
    failure_A, failure_b, volume_failure =  intersect_with_polytope(A_gp, b_gp, A, b) 
    center_failure  =  Chebyshev_center(failure_A, failure_b)
    ax[0].scatter(center_failure[0], center_failure[1])

    plot_polytope_2d(A, b, ax=ax[0], xlim=(0, 10), ylim=(0, 10),
                 color='blue', alpha=0.1)
    export_polytope_for_tikz(A, b, 'acc_viable_polytope.csv')
    
    # Check that failure polytope is reasonable: 
    print("extracted polytope: ", "A: ", failure_A, "b: ", failure_b)
    plot_polytope_2d(failure_A, failure_b, ax=ax[0], xlim=(0, 10), ylim=(0, 10),
                 color='red', alpha=0.7, label='Failure set')
    export_polytope_for_tikz(failure_A, failure_b, 'gp_polytope.csv')

    # Display GP and failure set
    plt.show()

    print("volume failure", volume_failure)
    def surrogate_pdf(x): 
        inside = np.all(x @ failure_A.T <= failure_b, axis=1)
        return np.where(inside, 1.0 / volume_failure, 0.0)
    def surrogate_rsv(M): return hit_and_run_halfspace(failure_A, failure_b, center_failure, M)


    # Compute PAC bounds
    print("volume nominal", volume_nominal)
    def nominal_pdf(x): 
        return 1.0 / volume_nominal
    def nominal_rsv(M): return hit_and_run_halfspace(A, b, center_nominal, M)
    
    # Parameters
    M = 10000
    beta = 0.000001
    alpha = 0.01

    # Weighted Empirical Bernstein
    bern_is = bernstein(M, alpha, beta, nominal_pdf, nominal_rsv, surrogate_pdf, 
                        surrogate_rsv, failure_indicator_batch)
    print("bernstein epsilon: ", bern_is)

    # Binomial tail inversion testing on nominal
    nominal_test_set = nominal_rsv(M)
    cp = binomial(nominal_test_set, failure_indicator, M, beta)
    print("binomial tail epsilon: ", cp)

    return failure_A, failure_b, surrogate_rsv, nominal_rsv, nominal_pdf, surrogate_pdf

if __name__ == "__main__":
    # find and plot failure set
    failure_A, failure_b, surrogate_rsv, nominal_rsv, nominal_pdf, surrogate_pdf =find_failure_set()

    # visualize proposal distribution
    # visualize_proposal_2d(failure_A, failure_b, nominal_pdf, surrogate_pdf, failure_indicator, alpha = 0.1)

    # estimate true failure probability with large MC sampling -- set to value calculated with 10^8 samples for testing
    P_fail_true = 8.4502e-03 
    # uncomment to re-calculate
    # estimate_true_failure_probability(nominal_rsv, failure_indicator)

    # generate epsilon convergence plots
    epsilon_visualization(P_fail_true, surrogate_rsv, nominal_rsv, nominal_pdf, surrogate_pdf, failure_indicator_batch, failure_indicator)
