from math import floor, log2, sqrt
import numpy as np
from .agent import Agent


class R_ed_UCB(Agent):
    """R-ed-UCB algorithm"""

    def __init__(self, window_factor=2, initial=8, sigma=0.001):
        self.sigma = sigma
        self.initial = initial
        self.window_factor = window_factor
        self.delta_function = lambda t: t**-4 if t > 0 else 0.01
        self.window_function = lambda n: floor(n / window_factor)

    def set_arms_number(self, K: int):
        super().set_arms_number(K)
        # efficient update parameters
        self.h = np.zeros(self.K)
        self.a = np.zeros(self.K)
        self.b = np.zeros(self.K)
        self.c = np.zeros(self.K)
        self.d = np.zeros(self.K)

        self.mu_hat = np.ones(self.K)
        self.upper_bound = np.zeros(self.K)

        self.explore_time = self.initial * self.K

    def select_arm(self) -> int:
        # first pulls
        if self.time < self.explore_time:
            return self.time % self.K

        ub = self.upper_bound
        max_arm_ids = np.where(ub == np.max(ub))[0]
        return np.random.choice(max_arm_ids)

    def new_observation(self, arm: int, value: float) -> None:
        super().new_observation(arm, value)
        self.__update_ubs(arm)

    def __update_ubs(self, arm_pulled):
        for k in range(self.K):
            n = int(self.number_of_pulls[k])
            h = self.window_function(n)  # window size h = f(n)
            if h <= 0:
                self.upper_bound[k] = 1.0
                continue
            delta = self.delta_function(self.time)
            t = self.time + 1

            ## update with efficient update rules
            if k == arm_pulled:  # I have to update a,b,c,d only if the arm was pulled
                if h == self.h[k]:  # h_n == h_{n-1}
                    self.a[k] += (
                        self.observations[k][n - 1] - self.observations[k][n - 1 - h]
                    )
                    self.b[k] += (
                        self.observations[k][n - 1 - h]
                        - self.observations[k][n - 1 - 2 * h]
                    )
                    self.c[k] += (n - 1) * self.observations[k][n - 1] - (
                        n - 1 - h
                    ) * self.observations[k][n - 1 - h]
                    self.d[k] += (n - 1 - h) * self.observations[k][n - 1 - h] - (
                        n - 1 - 2 * h
                    ) * self.observations[k][n - 1 - 2 * h]
                else:
                    self.a[k] += self.observations[k][n - 1]
                    self.b[k] += self.observations[k][n - 2 * h]
                    self.c[k] += (n - 1) * self.observations[k][n - 1]
                    self.d[k] += (n - h) * self.observations[k][n - 2 * h] + self.b[k]

                self.mu_hat[k] = (self.a[k] / h) + (
                    t * (self.a[k] - self.b[k]) - (self.c[k] - self.d[k])
                ) / (h * h)
                self.h[k] = h

            # Confidence changes with time even for an unselected arm.
            beta = self.sigma * (t - n + h - 1) * sqrt(10 * log2(1 / delta) / h**3)
            self.upper_bound[k] = self.mu_hat[k] + beta

    def __str__(self) -> str:
        return "R-ed-UCB"
