"""The three learner functions from Lab 07."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]."""
    # p_next: (actions, states, next_states); p_next @ v sums over the next state
    expected_next_value = (p_next @ v).T
    q = reward + gamma * expected_next_value
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q, state, epsilon, mask, rng):
    """Random legal order with probability epsilon, else the best legal one."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])  # ties -> smaller order


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """One Q-learning step on q[state, action], in place."""
    best_next = np.max(q[next_state, mask[next_state]])
    target = reward + gamma * best_next  # truncation, not termination
    q[state, action] += alpha * (target - q[state, action])