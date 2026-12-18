from math import log, sqrt
import numpy as np
from collections import deque
from .agent import Agent


class R_ed_AE(Agent):
    """
    Corrected R-ed-AE (Rested Arm Elimination)
    Based on Algorithm 2 in arXiv:2501.04403
    """

    def __init__(self, delta=0.01):
        super().__init__()
        self.delta = delta

        # State Management
        self.active_arms = []  # List of currently active arm indices
        self.history = (
            {}
        )  # Stores all reward history for each arm: {arm_idx: [rewards...]}
        self.pull_queue = deque()  # Queue for the '4 samples per round' logic
        self.is_initialized = False

    def set_arms_number(self, K: int):
        super().set_arms_number(K)
        self.active_arms = list(range(K))
        self.history = {i: [] for i in range(K)}
        self.pull_queue = deque()
        self.is_initialized = True

        # Initial Round: Schedule 4 pulls for all arms immediately
        self._schedule_next_round()

    def _schedule_next_round(self):
        """
        Ref: 'For each j in K', for l in [4] do sample arm j'
        """
        # If only 1 arm left, technically we can just pull it forever,
        # but the algo structure keeps adding it to queue.
        # Optimization: If 1 arm left, we just fill queue with it.
        if not self.active_arms:
            return

        for arm in self.active_arms:
            for _ in range(4):
                self.pull_queue.append(arm)

    def select_arm(self) -> int:
        # If queue is empty, it means a round finished.
        # We need to perform elimination and then schedule next round.
        if not self.pull_queue:
            self._eliminate_arms()
            self._schedule_next_round()

            # If queue is still empty (should not happen unless T reached or K=0), safe fallback
            if not self.pull_queue:
                return self.active_arms[0] if self.active_arms else 0

        return self.pull_queue.popleft()

    def new_observation(self, arm: int, value: float) -> None:
        super().new_observation(arm, value)
        self.history[arm].append(value)

    def _eliminate_arms(self):
        """
        Implements the estimation and elimination logic from Algorithm 2
        """
        # If only 1 arm remains, no need to eliminate
        if len(self.active_arms) <= 1:
            return

        estimates = {}
        thresholds = {}

        # 1. Estimation Step
        for arm in self.active_arms:
            rewards = self.history[arm]
            N_j = len(rewards)

            # Need at least 2 samples to split, but algorithm enforces 4 samples per round,
            # so N_j >= 4 is guaranteed after first round.
            if N_j < 2:
                continue

            half_idx = N_j // 2

            # Split history into two halves
            # First half: indices 0 to N_j/2 - 1
            # Second half: indices N_j/2 to N_j - 1
            first_half = rewards[:half_idx]
            second_half = rewards[half_idx:]

            mu_1 = sum(first_half) / len(first_half)  # Est for t = N_j/4
            mu_2 = sum(second_half) / len(second_half)  # Est for t = 3N_j/4

            # Estimate Slope L_j
            # Denominator is time difference: (3Nj/4) - (Nj/4) = Nj/2
            L_hat = (mu_2 - mu_1) / (N_j / 2.0)

            # Estimate Future Sum s_j(1, T)
            # Center of current data: N_j/2
            # Center of horizon T: (T+1)/2
            # Average reward estimation = (mu_1 + mu_2)/2
            avg_current_mu = (mu_1 + mu_2) / 2.0
            time_shift = (self.T + 1) / 2.0 - (N_j / 2.0)

            s_hat = self.T * (avg_current_mu + time_shift * L_hat)
            estimates[arm] = s_hat

            # Calculate Confidence Bound Gamma
            # Based on Lemma 21: Gamma <= T^2 * sqrt(ln(2/delta)) / (sqrt(2) * M^1.5)
            # where M = N_j / 2
            # 2 * Gamma is the threshold.
            # 2 * Gamma <= 2 * T^2 * sqrt(ln(2/delta)) / (sqrt(2) * (N_j/2)^1.5)
            # Simplified: 2 * Gamma approx 4 * T^2 * sqrt(ln(2/delta)) / N_j^1.5

            # Using the exact bound from Lemma 21 proof structure for 2*Gamma:
            # Threshold = 2 * (T^2 * sqrt(log(2/delta)) / (sqrt(2) * (Nj/2)**1.5))
            M = N_j / 2.0
            gamma_val = (self.T**2 * sqrt(log(2 / self.delta))) / (
                sqrt(2) * (M**1.5)
            )
            thresholds[arm] = 2 * gamma_val

        # 2. Elimination Step
        # "If s_i - s_j > 2 * Gamma, then eliminate j"

        arms_to_remove = set()

        for i in self.active_arms:
            for j in self.active_arms:
                if i == j:
                    continue
                if i not in estimates or j not in estimates:
                    continue

                # Check condition
                diff = estimates[i] - estimates[j]

                # Note: The threshold uses N_i (the sample count of the arm being compared against)
                if diff > thresholds[i]:
                    arms_to_remove.add(j)

        if arms_to_remove:
            self.active_arms = [a for a in self.active_arms if a not in arms_to_remove]

    def __str__(self) -> str:
        return f"R-ed-AE"
