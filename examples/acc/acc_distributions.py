import scipy
import numpy as np

from acc_distributions import D_STOP_MEDIAN, TAU_MEDIAN, SIGMA_GAP, DIST_V

def get_nominal_pdf(x):
    """Computes Joint PDF P(h, v) for visualization."""
    h = x[:, 0]
    v = x[:, 1]

    # P(v) * P(h|v)
    pdf_v = DIST_V.pdf(v)
    median_gap = D_STOP_MEDIAN + v * TAU_MEDIAN
    pdf_h_given_v = scipy.stats.lognorm.pdf(h, s=SIGMA_GAP, scale=median_gap)

    return pdf_v * pdf_h_given_v

def sample_nominal(N):
    """Generates N valid samples."""
    v = DIST_V.rvs(N)
    median_gap = D_STOP_MEDIAN + v * TAU_MEDIAN
    h = scipy.stats.lognorm.rvs(s=SIGMA_GAP, scale=median_gap, size=N)
    return np.vstack([h, v]).T