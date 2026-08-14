import numpy as np
from scipy.integrate import odeint
from examples.quadrotor.STL.quadrotor_utils import HeightLater, HeightAlways
from examples.quadrotor.STL.STL_utils import SignalTemporalLogic

GRAVITY = 9.81
M = 1
M_ROTOR = 4 * 0.1
L = 0.5
R = 0.1
MASS = M + M_ROTOR  #
INERTIA_X = 0.4 * M * (R ** 2) + 2 * M_ROTOR * (L ** 2)
INERTIA_Y = 0.4 * M * (R ** 2) + 2 * M_ROTOR * (L ** 2)
INERTIA_Z = 0.4 * M * (R ** 2) + 4 * M_ROTOR * (L ** 2)
H_REF = 1
T_FINAL = 5
DT = 0.25  
MIN_X0 = -0.4
MAX_X0 = 0.4

PRED_HORIZON = 19

def quadrotor(y, t, noise):
    pn, pe, h, phi, theta, psi, pn_v, pe_v, h_v, phi_v, theta_v, psi_v = y
    # Calculate the unrestricted control input first
    F_calc = MASS * GRAVITY - 10 * (h - H_REF) - 3 * h_v

    # Standard max/min clamping:
    F = max(0.5 * MASS * GRAVITY, min(F_calc, 1.5 * MASS * GRAVITY))
    tau_phi = - phi - phi_v
    tau_theta = - theta - theta_v
    tau_psi = 0
    dydt = [pn_v, pe_v, h_v, phi_v, theta_v, psi_v,
            F / MASS * (-np.cos(phi) * np.sin(theta) * np.cos(psi) - np.sin(phi) * np.sin(psi)),
            F / MASS * (-np.cos(phi) * np.sin(theta) * np.sin(psi) + np.sin(phi) * np.cos(psi)),
            F / MASS * (np.cos(phi) * np.cos(theta)) - GRAVITY,
            tau_phi / INERTIA_X ,#+ noise[0],
            tau_theta / INERTIA_Y, #+ noise[1],
            tau_psi / INERTIA_Z] #+ noise[2]]
    return dydt

def failure_indicator_batch(x_batch: np.ndarray) -> np.ndarray:
    results = []
    for x in x_batch:
        results.append(failure_indicator(x))
    return np.array(results)

def failure_indicator(x: np.ndarray) -> np.ndarray:
    """Binary failure indicator
    """
    t = np.linspace(DT, T_FINAL, int(T_FINAL/DT))
    noise = np.random.uniform(-0.01, 0.01, 3) 
    sample = odeint(quadrotor, x, t, args=(noise,))

    HL = HeightLater(threshold=0.92) 
    HA = HeightAlways()

    # 1. get atomic predicates
    atomic_interval_dict = {}
    atomic_interval_dict['HeightLater'] ={}
    atomic_interval_dict['HeightAlways'] = {}

    i = 1
    while i <= PRED_HORIZON:

        atomic_interval_dict['HeightLater'][i] = HL.evaluate_for_states(sample[i], i)
        atomic_interval_dict['HeightAlways'][i] = HA.evaluate_for_states(sample[i], i)

        i += 1

    # specification evaluation
    full_time_horizon = list(range(1, PRED_HORIZON+1))
    sub_spec_1 = SignalTemporalLogic.eventually_globally(atomic_interval_dict['HeightLater'], [1,2,3, 4], None)
    sub_spec_2 = SignalTemporalLogic.globally(atomic_interval_dict['HeightAlways'], full_time_horizon)

    spec_1 = SignalTemporalLogic.conjunction({0: sub_spec_1, 1: sub_spec_2})

    return spec_1.phi > 0.0

def extract_viable_set():
    dim = 12
    bound1 = 0.34
    bound2 = 0.05

    # A will have 2*dim rows
    A = np.zeros((2 * dim, dim))
    b = np.array([0.34,0.34,0.34,0.05,0.05,0.05,0.34,0.34,0.34,0.05,0.05,0.05,
                 0.34,0.34,0.34,0.05,0.05,0.05,0.34,0.34,0.34,0.05,0.05,0.05])

    for i in range(dim):
        # x_i <= bound
        A[2 * i, i] = 1.0
        
        # -x_i <= bound  (i.e., x_i >= -bound)
        A[2 * i + 1, i] = -1.0

    # Volume of hypercube: (side length)^dim
    volume = ((2 * bound1) ** (dim/2)) *((2 * bound2) ** (dim/2))

    return A, b, volume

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