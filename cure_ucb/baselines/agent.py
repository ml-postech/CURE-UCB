"""Common state for the baseline policies, adapted from Stochastic Rising Bandits."""
import numpy as np


class Agent:
    def set_horizon(self, T):
        self.time = 0
        self.T = T
        self.pulled_arm_ids = np.full(T, -1, dtype=int)

    def set_arms_number(self, K):
        self.K = K
        self.observations = np.full((K, self.T), np.nan)
        self.number_of_pulls = np.zeros(K, dtype=int)

    def new_observation(self, arm, value):
        self.observations[arm, self.number_of_pulls[arm]] = value
        self.pulled_arm_ids[self.time] = arm
        self.number_of_pulls[arm] += 1
        self.time += 1

    def reset(self):
        self.time = 0
        self.K = self.observations = self.pulled_arm_ids = self.number_of_pulls = None
