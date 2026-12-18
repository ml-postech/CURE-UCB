from math import ceil
import numpy as np
from .agent import Agent


class SW_TS_eff(Agent):
    """SW-TS algorithm (efficient version, lower time complexity)"""

    def __init__(self) -> None:
        super().__init__()
        self.beta = 0.5

    def set_horizon(self, T: int):
        super().set_horizon(T)
        self.tau = ceil(self.T ** (1 - self.beta))
        self.bernoulli_rewards = np.zeros(self.T, dtype=np.int8)
        self.pulled_arm_ids = np.zeros(self.T, dtype=np.int32)

    def set_arms_number(self, K: int):
        super().set_arms_number(K)
        self.theta = np.zeros(self.K, dtype=float)
        self.pulls_in_window = np.zeros(self.K, dtype=np.int32)
        self.cumul_reward_in_window = np.zeros(self.K, dtype=np.int32)

    def select_arm(self) -> int:
        for k in range(self.K):
            wins = self.cumul_reward_in_window[k]
            total = self.pulls_in_window[k]
            losses = total - wins
            # Beta(wins+1, losses+1)
            self.theta[k] = np.random.beta(wins + 1, losses + 1)
        return int(np.argmax(self.theta))

    def new_observation(self, arm: int, value: float) -> None:
        # if value is probability, sample Bernoulli
        p = max(0.0, min(1.0, float(value)))
        r = np.random.binomial(1, p)

        self.bernoulli_rewards[self.time] = r
        self.pulled_arm_ids[self.time] = arm

        self.pulls_in_window[arm] += 1
        self.cumul_reward_in_window[arm] += int(r)

        if self.time >= self.tau:
            old_t = self.time - self.tau
            old_arm = int(self.pulled_arm_ids[old_t])
            old_r = int(self.bernoulli_rewards[old_t])
            self.pulls_in_window[old_arm] -= 1
            self.cumul_reward_in_window[old_arm] -= old_r

        super().new_observation(arm, value)

    def __str__(self) -> str:
        return "SW-TS"
