"""Resumable Q-learning: the loop of lab08_core.run_q_learning, split into sessions."""

import hashlib

import numpy as np

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95


def new_state(fee, seed, alpha, half_life, epsilon):
    """The state before day 1, set up exactly as run_q_learning does."""
    params = core.ShopParams(order_fixed_cost=fee)
    env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = core.InventoryEnv(params)
    mask = core.legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    state, _ = env.reset(seed=env_seed)
    return {"fee": fee, "seed": seed, "alpha": alpha, "half_life": half_life,
            "epsilon": epsilon, "days_trained": 0, "q": q,
            "visits": np.zeros(mask.shape), "state": state,
            "env": env.get_state(), "agent_rng": agent_rng.bit_generator.state}


def train(st, days):
    """Continue training for `days` more days; returns the new state."""
    params = core.ShopParams(order_fixed_cost=st["fee"])
    mask = core.legal_mask(params)
    env = core.InventoryEnv(params)
    env.set_state(st["env"])
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = st["agent_rng"]
    q = np.array(st["q"], dtype=float)
    visits = np.array(st["visits"], dtype=float)
    state = st["state"]
    alpha, half_life, epsilon = st["alpha"], st["half_life"], st["epsilon"]
    for _ in range(days):
        action = int(epsilon_greedy(q, state, epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = alpha / (1.0 + visits[state, action] / half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()
    return {**st, "days_trained": st["days_trained"] + days, "q": q, "visits": visits,
            "state": state, "env": env.get_state(),
            "agent_rng": agent_rng.bit_generator.state}


def to_json(st):
    return {**st, "q": np.asarray(st["q"]).tolist(), "visits": np.asarray(st["visits"]).tolist()}


def q_sha256(q):
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate(st):
    params = core.ShopParams(order_fixed_cost=st["fee"])
    mask = core.legal_mask(params)
    q = np.array(st["q"], dtype=float)
    policy = core.greedy_policy(q, mask)
    score = core.score_policy(params, policy, GAMMA)
    optimum = core.run_value_iteration(params, GAMMA, bellman_backup).score
    return {"days_trained": st["days_trained"], "fee": st["fee"], "seed": st["seed"],
            "score": score, "optimum": optimum, "regret": optimum - score,
            "policy": [int(a) for a in policy.probs.argmax(axis=1)],
            "q_sha256": q_sha256(q)}


def compare(fee, days, n_seeds):
    params = core.ShopParams(order_fixed_cost=fee)
    cmp = core.compare_strategies(params, GAMMA, backup=bellman_backup,
                                  choose_action=epsilon_greedy, update=q_update,
                                  q_steps=days, seeds=tuple(range(n_seeds)))
    return {"fee": fee, "days": days, "n_seeds": n_seeds, "optimum": cmp.optimum,
            "routes": [{"route": r["route"], "runs": r["runs"],
                        "regret_mean": r["regret_mean"], "score_sd": r["score_sd"]}
                       for r in cmp.rows()]}