import numpy as np
import scipy.stats
from scipy.spatial import ConvexHull


# Simulation Parameters
VF_INIT = 5.0
ACCEL   = 3
IDEAL_ACCEL   = 8
DRAG_B  = 1.0
DT      = 0.05
T_MAX   = 10.0
N_STEPS = int(T_MAX / DT)

# Distribution Parameters
MU_V_MEAN, MU_V_STD = 5.0, 2.0  
D_STOP_MEDIAN = 2.0             
TAU_MEDIAN    = 1.5
SIGMA_GAP     = 0.8

# Initialize Distribution
DIST_V = scipy.stats.truncnorm((0.0 - MU_V_MEAN)/MU_V_STD, np.inf, loc=MU_V_MEAN, scale=MU_V_STD)

def failure_indicator_batch(x_batch: np.ndarray) -> np.ndarray:
    results = []
    for x in x_batch:
        results.append(failure_indicator(x))
    return np.array(results)


def failure_indicator(x: np.ndarray) -> np.ndarray:
    """Binary failure indicator
    Physics Simulator: Returns min_gap (scalar).
    Input: x = [h0, vL0]
    """

    h  = x[0] 
    vL = x[1] 
    vF = VF_INIT
    min_h = h


    for _ in range(N_STEPS):
        # Update Position
        dh = vL - vF
        h += dh * DT 
        
        # Track Min Gap
        if h < min_h: min_h = h

        # --- Perturbed dynamics ---
        accel_eff  = ACCEL  #+ np.random.uniform(-0.5, 0)
        drag_eff   = DRAG_B #+ np.random.uniform(-0.25, 0.25)

        # Update Velocities (with Drag/Braking)
        if vL > 0: vL += (-accel_eff - drag_eff * vL**2) * DT #+ np.random.uniform(0, 0.2)
        if vF > 0: vF += (-accel_eff - drag_eff * vF**2) * DT #+ np.random.uniform(0, 0.2)

        # Clip Velocities
        vL = max(vL, 0.0)
        vF = max(vF, 0.0)

    
    if min_h <= 0.0:
        return 0.0
    else:
        return 1.0
    
# Extract the true safe set
def extract_viable_set():

    h_lin = np.linspace(0.0, 10.0, 300)
    v_lin = np.linspace(0.0, 10.0, 300)
    H, V = np.meshgrid(h_lin, v_lin)
    vF = VF_INIT

    # Compute the inequality
    Z = (
        H
        + (1 / (2 * DRAG_B)) * np.log(1 + (DRAG_B / IDEAL_ACCEL) * V**2)
        - (1 / (2 * DRAG_B)) * np.log(1 + (DRAG_B / IDEAL_ACCEL) * vF**2)
    )

    inside_mask = (Z >= 0)

    points_inside = np.column_stack([H[inside_mask], V[inside_mask]])
    set_estimate = ConvexHull(points_inside)

    eq = set_estimate.equations  # shape (m, d+1)
    A = eq[:, :-1]
    b_vec = -eq[:, -1]

    return A, b_vec, set_estimate.volume

def estimate_true_failure_probability(mu_dist, failure_indicator):
    # Change to 1_000_000 to expedite testing
    N_truth = 100_000_000
    chunk_size = 100_000

    failures = 0
    samples_seen = 0
    for _ in range(N_truth // chunk_size):
        s = mu_dist(chunk_size)
        for si in s:
            samples_seen += 1
            if failure_indicator(si) <= 0:
                failures += 1
            if samples_seen % 10_000 == 0:
                print(f"Samples seen: {samples_seen}")
    P_fail_true = failures / N_truth
    print(f"True P_fail (approx): {P_fail_true:.4e}")
    return P_fail_true
