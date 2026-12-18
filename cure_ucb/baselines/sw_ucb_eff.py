from math import log2, sqrt, floor
import numpy as np
from .agent import Agent


class SW_UCB_eff(Agent):
    """SW-UCB algorithm (Corrected efficient version)"""

    def __init__(self) -> None:
        super().__init__()
        self.B = 1

    def set_horizon(self, T: int):
        super().set_horizon(T)

        self.tau = floor(2 * sqrt(T * log2(T)))
        self.xi = 1.5

        self.outcomes = np.zeros(self.T)
        self.arm_history = np.zeros(self.T, dtype=int)

    def set_arms_number(self, K: int):
        super().set_arms_number(K)

        self.reward_in_window = np.zeros(self.K)
        self.count_in_window = np.zeros(self.K)
        self.upper_bound = np.zeros(self.K)

    def select_arm(self) -> int:
        if self.time < self.K:
            return self.time

        max_val = np.max(self.upper_bound)
        max_arm_ids = np.where(self.upper_bound == max_val)[0]
        return np.random.choice(max_arm_ids)

    def new_observation(self, arm: int, value: float) -> None:
        self.outcomes[self.time] = value
        self.arm_history[self.time] = arm

        self.reward_in_window[arm] += value
        self.count_in_window[arm] += 1

        if self.time >= self.tau:
            old_time_index = self.time - self.tau

            old_arm = self.arm_history[old_time_index]
            old_reward = self.outcomes[old_time_index]

            self.reward_in_window[old_arm] -= old_reward
            self.count_in_window[old_arm] -= 1

        self.__update_ubs()

        super().new_observation(arm, value)

    def __update_ubs(self):
        current_window_len = min(self.time + 1, self.tau)
        log_val = log2(current_window_len)

        for k in range(self.K):
            if self.count_in_window[k] > 0:
                avg_reward = self.reward_in_window[k] / self.count_in_window[k]
                padding = sqrt(self.xi * log_val / self.count_in_window[k])
                self.upper_bound[k] = avg_reward + self.B * padding
            else:
                self.upper_bound[k] = float("inf")

    def __str__(self) -> str:
        return "SW-UCB"
