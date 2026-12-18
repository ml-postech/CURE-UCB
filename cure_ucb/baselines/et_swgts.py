from math import sqrt
import numpy as np
from collections import deque
from .agent import Agent


class Gamma_ET_SWGTS(Agent):
    """
    gamma-ET-SWGTS (Explore Then-Sliding Window Gaussian Thompson Sampling)
    Based on Algorithm 2 in arXiv:2505.12092v2
    """

    def __init__(
        self,
        gamma: float = 1.0,
        tau: int = 1000,
        explore_gamma: int = 1000,
        name: str = None,
    ):
        """
        Args:
            gamma (float): Parameter gamma for variance scaling (typically 1/4 or tuned).
            tau (int): Sliding window length.
            explore_gamma (int): Forced exploration parameter (Gamma).
                                 Each arm is pulled this many times initially.
            name (str): Optional custom name for the algorithm instance.
        """
        super().__init__()
        self.gamma_param = gamma
        self.tau = tau
        self.explore_gamma = explore_gamma

        self._custom_name = name

        # Sliding Window State
        self.window_history = deque()

        # Statistics within the window
        self.window_n = None
        self.window_s = None

    def set_arms_number(self, K: int):
        super().set_arms_number(K)
        self.window_n = np.zeros(K, dtype=int)
        self.window_s = np.zeros(K, dtype=float)
        self.window_history.clear()

    def select_arm(self) -> int:
        # 1. Forced Exploration Phase (t < K * Gamma)
        # Pull each arm 'explore_gamma' times in a round-robin fashion
        forced_steps = self.K * self.explore_gamma

        if self.time < forced_steps:
            # Round-Robin: 0, 1, ..., K-1, 0, 1, ...
            return self.time % self.K

        # 2. Thompson Sampling Phase
        # Check if any arm has 0 pulls in the current window
        unsampled_arms = np.where(self.window_n == 0)[0]
        if len(unsampled_arms) > 0:
            return int(np.random.choice(unsampled_arms))

        # Sample from Posterior: N(mean, 1 / (gamma * n))
        # Avoid division by zero just in case (though unsampled check handles strictly 0)
        safe_n = np.maximum(self.window_n, 1e-6)

        means = self.window_s / safe_n
        # variance = 1 / (gamma * N) -> std = 1 / sqrt(gamma * N)
        std_devs = 1.0 / np.sqrt(self.gamma_param * safe_n)

        theta_samples = np.random.normal(loc=means, scale=std_devs)

        # Select arm with maximum sample
        max_val = np.max(theta_samples)
        best_arms = np.where(theta_samples == max_val)[0]
        return int(np.random.choice(best_arms))

    def new_observation(self, arm: int, value: float) -> None:
        super().new_observation(arm, value)

        # Add new observation to window stats
        self.window_history.append((arm, value))
        self.window_n[arm] += 1
        self.window_s[arm] += value

        # Maintain Sliding Window Size (tau)
        if len(self.window_history) > self.tau:
            old_arm, old_reward = self.window_history.popleft()
            self.window_n[old_arm] -= 1
            self.window_s[old_arm] -= old_reward

    def __str__(self) -> str:
        if self._custom_name:
            return self._custom_name

        return f"ET-SWGTS"
