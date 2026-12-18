from math import floor, log, sqrt

import numpy as np
from .agent import Agent


class TI_UCB(Agent):
    """TI-UCB algorithm"""

    def __init__(self, gamma=0.3, w=500, c=16, IMDB=False, IE=True, CD=True):
        super().__init__()
        self.delta_function = lambda t: t**-1 if t > 0 else 0.01
        self.w = w
        self.gamma = gamma
        self.c = c
        self.is_imdb = IMDB
        self.IE = IE
        self.CD = CD

    def set_horizon(self, T: int):
        super().set_horizon(T)

    def set_arms_number(self, K: int):
        super().set_arms_number(K)
        self.tau = np.ones(self.K)
        self.upper_bound = np.zeros(self.K)
        self.mu_hat = np.zeros(self.K)
        self.a = np.zeros(self.K)
        self.b = np.zeros(self.K)
        self.lr = [LR() for _ in range(self.K)]

    def select_arm(self) -> int:
        # first pulls
        if self.time < 2 * self.K:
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
            delta = self.delta_function(self.time)
            t = self.time + 1

            if k == arm_pulled:
                start = self.tau[k]
                end = n
                if (end - start + 1) >= (2 * self.w):
                    x1 = np.arange(int(end - 2 * self.w), int(end - self.w))
                    y1 = self.observations[k][int(end - 2 * self.w) : int(end - self.w)]
                    x2 = np.arange(int(end - self.w), int(end))
                    y2 = self.observations[k][int(end - self.w) : int(end)]
                    is_change = self.__change_detection(x1, y1, x2, y2, t)
                    if is_change:
                        self.tau[k] = n - int(self.w)
                        self.lr[k].reset()
                        start = self.tau[k]
                        self.lr[k].update(
                            np.arange(int(start), int(end + 1)),
                            self.observations[k][int(start - 1) : int(end)],
                        )
                    else:
                        self.lr[k].update(
                            np.array([n]),
                            np.array([self.observations[k][n - 1]]),
                        )
                else:
                    self.lr[k].update(
                        np.array([n]),
                        np.array([self.observations[k][n - 1]]),
                    )
                self.a[k], self.b[k] = self.lr[k].slope, self.lr[k].intercept

            if self.IE and self.CD:
                self.mu_hat[k] = (
                    self.a[k] * t + self.b[k]
                    if self.a[k] >= 0
                    else np.mean(self.observations[k][int(self.tau[k] - 1) : int(n)])
                )
            elif self.IE and not self.CD:
                self.mu_hat[k] = self.a[k] * t + self.b[k]
            elif not self.IE and self.CD:
                self.mu_hat[k] = np.mean(
                    self.observations[k][int(self.tau[k] - 1) : int(n)]
                )
            else:
                self.mu_hat[k] = np.mean(self.observations[k][: int(n)])
            if self.number_of_pulls[k] > 0:
                beta = self.c * sqrt(2 * log(1 / delta) / n)
                if self.is_imdb:
                    beta = min(1, beta)
                self.upper_bound[k] = self.mu_hat[k] + beta
            else:
                self.upper_bound[k] = 1

    def __change_detection(self, x1, y1, x2, y2, t):
        if not self.CD:
            return False
        A1 = np.vstack([x1, np.ones(len(x1))]).T
        A2 = np.vstack([x2, np.ones(len(x2))]).T
        a1, b1 = np.linalg.lstsq(A1, y1, rcond=None)[0]
        a2, b2 = np.linalg.lstsq(A2, y2, rcond=None)[0]
        u1 = a1 * t + b1 if self.IE and a1 >= 0 else np.mean(y1)
        u2 = a2 * t + b2 if self.IE and a2 >= 0 else np.mean(y2)
        if u1 - u2 > self.gamma:
            return True
        else:
            return False

    def __str__(self) -> str:
        return "TI-UCB_w{}".format(self.w)


class LR:
    def __init__(self):
        self.dots = np.zeros(5, dtype=float)
        self.intercept = 0
        self.slope = 0

    def update(self, x: np.ndarray, y: np.ndarray):
        self.dots += np.array(
            [
                x.shape[0],
                x.sum(),
                y.sum(),
                np.dot(x, x),
                np.dot(x, y),
            ],
            dtype=float,
        )
        size, sum_x, sum_y, sum_xx, sum_xy = self.dots
        det = size * sum_xx - sum_x**2
        if det > 1e-10:  # determinant may be zero initially
            self.intercept = (sum_xx * sum_y - sum_xy * sum_x) / det
            self.slope = (sum_xy * size - sum_x * sum_y) / det

    def reset(self):
        self.dots = np.zeros(5)
        self.intercept = 0
        self.slope = 0
