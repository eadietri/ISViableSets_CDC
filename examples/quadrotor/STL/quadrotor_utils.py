import numpy as np
from scipy.integrate import odeint
from numpy.random import default_rng

from examples.quadrotor.STL.STL_utils import PACSignalTemporalLogic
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

    def compute_robustness(self, ellipsoid_A, ellipsoid_b, center, time_step):
        min_h = self.min_linear_predicates(self.pred.A, self.pred.threshold, ellipsoid_A, ellipsoid_b,center)
        max_h = self.max_linear_predicates(self.pred.A, self.pred.threshold, ellipsoid_A, ellipsoid_b,center)

        return PACSignalTemporalLogic(min(min_h, max_h), max(min_h, max_h), time_step, time_step)

    def __call__(self, ellipsoid_A, ellipsoid_b,center, time_step):
        return self.compute_robustness(ellipsoid_A, ellipsoid_b,center, time_step)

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

    def compute_robustness(self, ellipsoid_A, ellipsoid_b, center, time_step):
        min_h = self.min_linear_predicates(self.pred.A, self.pred.threshold, ellipsoid_A, ellipsoid_b,center)
        max_h = self.max_linear_predicates(self.pred.A, self.pred.threshold, ellipsoid_A, ellipsoid_b,center)

        return PACSignalTemporalLogic(min(min_h, max_h), max(min_h, max_h), time_step, time_step)

    def __call__(self, ellipsoid_A, ellipsoid_b,center, time_step):
        return self.compute_robustness(ellipsoid_A, ellipsoid_b,center, time_step)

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

    def compute_robustness(self, ellipsoid_A, ellipsoid_b, center, time_step):
        temp_1 = - self.min_quadratic_predicates(self.pred.Q, self.pred.threshold, ellipsoid_A, ellipsoid_b, center=center)
        temp_2 = - self.max_quadratic_predicates_langrage(ellipsoid_A, center, [6,7,8], 1.0, self.pred.threshold)

        return PACSignalTemporalLogic(min(temp_1, temp_2), max(temp_1, temp_2), time_step, time_step)

    def __call__(self, ellipsoid_A, ellipsoid_b,center, time_step):
        return self.compute_robustness(ellipsoid_A, ellipsoid_b,center, time_step)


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

    def compute_robustness(self, ellipsoid_A, ellipsoid_b, center, time_step):
        temp_1 = - self.min_quadratic_predicates(self.pred.Q, self.pred.threshold, ellipsoid_A, ellipsoid_b, center=center)
        temp_2 = - self.max_quadratic_predicates_langrage(ellipsoid_A, center, [9,10,11], 1.0, self.pred.threshold)

        return PACSignalTemporalLogic(min(temp_1, temp_2), max(temp_1, temp_2), time_step, time_step)

    def __call__(self, ellipsoid_A, ellipsoid_b,center, time_step):
        return self.compute_robustness(ellipsoid_A, ellipsoid_b,center, time_step)