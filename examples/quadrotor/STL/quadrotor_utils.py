import numpy as np
from scipy.integrate import odeint
from numpy.random import default_rng

from STL.atomic_robustness_bounds import Robustness, Predicate

# atomic propositions

class LinearComparison(Predicate):

    def __init__(
        self,
        threshold: float = 0.0,
        A: np.array = None,
    ):
        self.threshold = threshold
        self.A = A

    def _evaluate(
        self,
        state: np.ndarray,
    ) -> float:

        h = self.A @ state - self.threshold

        return h

class QuadraticComparison(Predicate):

    def __init__(
        self,
        threshold: float = 0.0,
        Q: np.array = None,
        Q_factor: float = 0.0
    ):
        self.threshold = threshold
        self.Q = Q
        self.Q_factor = Q_factor

    def _evaluate(
        self,
        state: np.ndarray,
    ) -> float:

        h = self.Q_factor * (np.sum( self.Q * (state**2)) - self.threshold)

        return h

class HeightLater(Robustness):
    def __init__(
        self,
        h_low: float = 0.0,
        h_high: float = 0.0,
        threshold: float = 0.9,
        A: np.array = np.array([0, 0, 1, 0,0,0, 0,0,0, 0,0,0]),
    ):
        predicate = LinearComparison(threshold=threshold, A=A)
        super().__init__(pred=predicate)


class HeightAlways(Robustness):
    def __init__(
        self,
        h_low: float = 0.0,
        h_high: float = 0.0,
        threshold: float = - 1.5,
        A: np.array = np.array([0, 0, - 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    ):
        predicate = LinearComparison(threshold=threshold, A=A)
        super().__init__(pred=predicate)


# TODO: double check these implementations for quadratic atomic propositions to make sure the underlying functions can find global min/max
class VelocityBound(Robustness):
    def __init__(
        self,
        h_low: float = 0.0,
        h_high: float = 0.0,
        threshold: float = 1.0,
        Q: np.array = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0]),
        Q_factor: float = - 1.0,
    ):
        predicate= QuadraticComparison(threshold=threshold, Q=Q, Q_factor=Q_factor)
        super().__init__(pred=predicate)


class AngularVelocityBound(Robustness):
    def __init__(
        self,
        h_low: float = 0.0,
        h_high: float = 0.0,
        threshold: float = 1.0,
        Q: np.array = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1]),
        Q_factor: float = - 1.0,
    ):
        predicate = QuadraticComparison(threshold=threshold, Q=Q, Q_factor=Q_factor)
        super().__init__(pred=predicate)
