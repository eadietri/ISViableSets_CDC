from dataclasses import dataclass
from typing import Iterable, Optional, Tuple, Union

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern

ArrayLike = Union[np.ndarray, Iterable[float]]


@dataclass
class GPConfig:
    """Configuration for a Gaussian Process regressor used in the toy examples."""

    length_scale: Union[float, ArrayLike] = 1.0
    nu: float = 1.5
    constant_value: float = 1.0
    length_scale_bounds: Tuple[float, float] = (0.1, 10.0)
    alpha: float = 1e-5
    n_restarts_optimizer: int = 10


def make_kernel(config: GPConfig):
    """Create a Matern kernel with a constant amplitude, matching the notebook style."""
    return C(config.constant_value) * Matern(
        length_scale=config.length_scale,
        length_scale_bounds=config.length_scale_bounds,
        nu=config.nu,
    )


def make_gp(config: Optional[GPConfig] = None) -> GaussianProcessRegressor:
    """Instantiate an unfitted GaussianProcessRegressor from a GPConfig."""
    if config is None:
        config = GPConfig()

    kernel = make_kernel(config)
    return GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=config.n_restarts_optimizer,
        alpha=config.alpha,
    )


def fit_gp(
    gp: GaussianProcessRegressor,
    X_train: ArrayLike,
    y_train: ArrayLike,
    optimizer: Optional[str] = "fmin_l_bfgs_b",
) -> GaussianProcessRegressor:
    """
    Fit a Gaussian Process to (X_train, y_train).

    Parameters
    ----------
    X_train, y_train
        Training inputs and targets.
    config
        GPConfig describing kernel and hyperparameters. If None, defaults are used.
    optimizer
        Optimizer passed to scikit-learn's GaussianProcessRegressor. If None,
        hyperparameters are not re-optimized during subsequent fits.
    """
    X_arr = np.asarray(X_train, dtype=float)
    y_arr = np.asarray(y_train, dtype=float)

    gp.optimizer = optimizer
    gp.fit(X_arr, y_arr)
    gp.optimizer = None
    return gp


def predict_gp(
    gp: GaussianProcessRegressor,
    X: ArrayLike,
    return_std: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Wrapper around `GaussianProcessRegressor.predict` that always returns NumPy arrays.
    """
    X_arr = np.asarray(X, dtype=float)
    if return_std:
        mean, std = gp.predict(X_arr, return_std=True)
        return np.asarray(mean), np.asarray(std)
    mean = gp.predict(X_arr, return_std=False)
    return np.asarray(mean), None