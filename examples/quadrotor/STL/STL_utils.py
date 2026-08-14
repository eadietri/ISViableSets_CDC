import copy

import numpy as np


class SignalTemporalLogic:
    """
    This class implements Signal Temporal Logic (STL)

    Attributes:
        phi : robustness of STL formula
    """

    def __init__(
            self,
            phi: float = 0.0,
            t_phi: int = 0,
    ):
        self.phi = phi
        self.t_phi = t_phi

    def negation(self):
        """
        Negation of STL formula.
        """
        self.phi = copy.deepcopy(-self.phi)
        return self

    @staticmethod
    def conjunction(formulas):
        """
        Conjunction of STL formulas at a specific time.

        Parameters:
            list_formulas : dict of {time: STL formula}
        """
        formula_rho = min(formulas.values(), key=lambda f: f.phi)
        formula = SignalTemporalLogic(formula_rho.phi, formula_rho.t_phi)
        return formula

    @staticmethod
    def disjunction(formulas):
        """
        Disjunction of STL formulas at a specific time.

        Parameters:
            list_formulas : dict of {time: STL formula}
        """
        formula_rho = max(formulas.values(), key=lambda f: f.phi)
        formula = SignalTemporalLogic(formula_rho.phi, formula_rho.t_phi)
        return formula

    @staticmethod
    def globally(formulas, time_horizon):
        """
        Globally operator for STL.

        Parameters:
            formulas : dict of {time: STL formula}
            time_horizon : iterable of time steps to consider
        """
        new_formulas = {t: formulas[t] for t in time_horizon if t in formulas}
        global_formula = SignalTemporalLogic.conjunction(new_formulas)
        return global_formula


    @staticmethod
    def eventually(formulas, time_horizon):
        """
        eventually operator for STL.

        Parameters:
            formulas : dict of {time: STL formula}
            time_horizon : iterable of time steps to consider
        """
        new_formulas = {t: formulas[t] for t in time_horizon if t in formulas}
        global_formula = SignalTemporalLogic.disjunction(new_formulas)
        return global_formula

    @staticmethod
    def eventually_globally(formulas, eventually_horizon=None, globally_horizon=None):
        """
        Eventually-Globally (FG) operator for STL.

        Logic:
        1. For each t in the trace, calculate the 'Globally'
           satisfaction over the globally_horizon starting at t.
        2. Take the maximum (Eventually/Disjunction) of those results.
        """
        g_results_at_t = {}

        # Ensure we process times in chronological order
        all_times = sorted(formulas.keys())

        # 1. Compute G[globally_horizon] for every valid starting time t
        for t in all_times:
            if globally_horizon is None:
                # Unbounded: Evaluate from t to the end of the trace
                target_g_times = [st for st in all_times if st >= t]
            else:
                # Bounded: Shift the provided horizon by t
                target_g_times = [t + offset for offset in globally_horizon]

            # Keep only the time steps that actually exist in the trace
            # This safely handles the end-of-trace boundary condition
            valid_g_times = [st for st in target_g_times if st in formulas]

            if valid_g_times:
                g_results_at_t[t] = SignalTemporalLogic.globally(
                    formulas, valid_g_times
                )

        # 2. Compute F[eventually_horizon] over the intermediate "Globally" results
        if eventually_horizon is None:
            # Unbounded: Evaluate over all computed intermediate results
            target_f_times = all_times
        else:
            target_f_times = eventually_horizon

        # Ensure we only ask the 'eventually' function to evaluate times we successfully computed
        valid_f_times = [st for st in target_f_times if st in g_results_at_t]

        final_formula = SignalTemporalLogic.eventually(
            g_results_at_t, valid_f_times
        )

        return final_formula
       