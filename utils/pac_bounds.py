import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Given new data xs, polytope Ax <= b, M samples, and confidence level beta, 
# return the PAC bound on the probability of failure
def binomial(xs, A, b, failure_indicator, M: int, beta: float) -> float:
    k = 0
    for x in xs:
    #    if np.all(A @ x <= b):
    #        k += 1
        if failure_indicator(x) <= 0:
            k += 1
    return float(stats.beta.ppf(1.0 - beta, k + 1, M - k))


# Empirical Bernstein upper bound for the mean of bounded random variables.
def bernstein(A, b, M: int, alpha: float, beta: float, 
                 mu_dist_pdf, mu_dist_rvs, q_surr_pdf, q_surr_rvs, failure_indicator_batch) -> float:

    # Sample Mixture
    W_max = 1 / (1 - alpha)
    n_surr = np.random.binomial(M, alpha)
    
    # Generate samples from appropriate distributions
    samples_q = []
    if n_surr > 0:
        samples_q.extend(q_surr_rvs(n_surr))
    if M - n_surr > 0:
        samples_q.extend(mu_dist_rvs(M - n_surr))
    
    s_q = np.vstack(samples_q)


    # Compute Weights
    pdf_mu = mu_dist_pdf(s_q)
    if type(q_surr_pdf) == float:
        pdf_q = alpha * q_surr_pdf + (1 - alpha) * pdf_mu
    else:
        pdf_q = alpha * q_surr_pdf(s_q) + (1 - alpha) * pdf_mu

    W = pdf_mu / pdf_q
    
    # Compute Loss & Estimator
    L = (failure_indicator_batch(s_q) <= 0).astype(float)
    Z = W * L
    
    mu_hat = np.mean(Z)
    var_hat = np.var(Z, ddof=1)
    
    # Empirical Bernstein
    term_var = np.sqrt(2 * var_hat * np.log(2/beta) / M)
    term_range = (7 * W_max * np.log(2/beta)) / (3 * (M-1))
    eps_bern = term_var + term_range
    b_bern = mu_hat + eps_bern
    print(term_var/eps_bern, term_range/eps_bern)

    return b_bern
