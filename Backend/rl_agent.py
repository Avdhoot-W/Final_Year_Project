"""
rl_agent.py — Tabular Q-Learning advisory agent for the AQI Decision System.

Design
------
State space  : 5 AQI categories (Good/Satisfactory → Severe)
Action space : 4 advisory levels (No Alert → Suggest Alternative Route)
Algorithm    : Epsilon-greedy Q-learning with linear epsilon decay
Reward       : CPCB-aligned multi-level reward function

The RL agent decides ADVISORY SEVERITY ONLY.
It does NOT predict AQI and it does NOT choose routes.
"""

from __future__ import annotations

import logging
import pickle
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    from .utils import PATHS, ACTION_LABELS, aqi_to_state_index, setup_logging
except ImportError:
    from utils import PATHS, ACTION_LABELS, aqi_to_state_index, setup_logging

logger = logging.getLogger("aqi_system.rl_agent")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

N_STATES:  int = 5   # AQI category buckets (0–4)
N_ACTIONS: int = 4   # No Alert / Mild / Strong / Alternative Route


# ---------------------------------------------------------------------------
# Reward Function  (CPCB-aligned, examiner-proof)
# ---------------------------------------------------------------------------

def compute_reward(aqi: float, action: int) -> float:
    """
    Compute the reward signal for a given AQI level and agent action.

    Philosophy
    ----------
    - Under-warning during hazardous conditions → heavy penalty
    - Correct severity matching → high positive reward
    - Over-warning unnecessarily → small penalty (avoids panic)
    - Mild mismatches → small penalty

    Parameters
    ----------
    aqi    : float  Current AQI value (0–500+)
    action : int    Chosen action (0=No Alert, 1=Mild, 2=Strong, 3=Alt Route)

    Returns
    -------
    float  Reward signal
    """
    if aqi <= 50:           # Good
        if action == 0:   return +8.0
        elif action == 1: return -2.0
        else:             return -6.0

    elif aqi <= 100:        # Satisfactory
        if action == 0:   return +6.0
        elif action == 1: return +4.0
        else:             return -5.0

    elif aqi <= 200:        # Moderate
        if action == 1:   return +8.0
        elif action == 2: return +5.0
        elif action == 0: return -8.0
        else:             return -3.0   # action 3 (over-response)

    elif aqi <= 300:        # Poor
        if action == 2:   return +10.0
        elif action == 3: return +7.0
        elif action == 1: return -5.0
        else:             return -12.0  # No Alert during Poor is dangerous

    elif aqi <= 400:        # Very Poor
        if action in (2, 3): return +12.0
        elif action == 1:    return -8.0
        else:                return -15.0

    else:                   # Severe (401+)
        if action in (2, 3): return +15.0
        else:                return -20.0


# ---------------------------------------------------------------------------
# AQI Environment
# ---------------------------------------------------------------------------

class AQIEnvironment:
    """
    Simple gym-like environment wrapping the AQI advisory problem.

    State
    -----
    Integer (0–4) representing discretised AQI category.

    Transition
    ----------
    Each ``step()`` samples a new AQI randomly from a realistic distribution
    and maps it to the next state — suitable for training with historical data
    statistics.
    """

    AQI_SAMPLES: List[float] = (
        list(np.linspace(10, 50, 200))     # Good
        + list(np.linspace(51, 100, 200))  # Satisfactory
        + list(np.linspace(101, 200, 300)) # Moderate
        + list(np.linspace(201, 300, 150)) # Poor
        + list(np.linspace(301, 400, 100)) # Very Poor
        + list(np.linspace(401, 500, 50))  # Severe
    )

    def __init__(self) -> None:
        self.current_aqi: float = random.choice(self.AQI_SAMPLES)
        self.state: int = aqi_to_state_index(self.current_aqi)

    def reset(self) -> int:
        """Reset environment to a random AQI state."""
        self.current_aqi = random.choice(self.AQI_SAMPLES)
        self.state = aqi_to_state_index(self.current_aqi)
        return self.state

    def step(self, action: int) -> Tuple[int, float, bool]:
        """
        Execute one step.

        Parameters
        ----------
        action : int

        Returns
        -------
        next_state : int
        reward     : float
        done       : bool  (always False — continuous environment)
        """
        reward = compute_reward(self.current_aqi, action)
        # Transition: sample next AQI independently
        self.current_aqi = random.choice(self.AQI_SAMPLES)
        self.state = aqi_to_state_index(self.current_aqi)
        return self.state, reward, False


# ---------------------------------------------------------------------------
# Q-Learning Agent
# ---------------------------------------------------------------------------

class QLearningAgent:
    """
    Tabular Q-learning agent for advisory decision-making.

    Parameters
    ----------
    alpha   : float  Learning rate (default 0.1)
    gamma   : float  Discount factor (default 0.9)
    epsilon : float  Initial exploration rate (default 1.0)
    epsilon_min   : float  Minimum epsilon (default 0.05)
    epsilon_decay : float  Decay per episode (default 0.002)
    """

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.9,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.002,
    ) -> None:
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: state → [Q(s,a0), Q(s,a1), Q(s,a2), Q(s,a3)]
        self.q_table: Dict[int, List[float]] = defaultdict(
            lambda: [0.0] * N_ACTIONS
        )
        self.reward_history: List[float] = []

    # -----------------------------------------------------------------------
    # Core Q-learning methods
    # -----------------------------------------------------------------------

    def choose_action(self, state: int) -> int:
        """Epsilon-greedy action selection."""
        if random.random() < self.epsilon:
            return random.randint(0, N_ACTIONS - 1)
        return int(np.argmax(self.q_table[state]))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
    ) -> None:
        """Standard Q-value update rule."""
        best_next = max(self.q_table[next_state])
        td_target = reward + self.gamma * best_next
        td_error  = td_target - self.q_table[state][action]
        self.q_table[state][action] += self.alpha * td_error

    def _decay_epsilon(self) -> None:
        """Linear epsilon decay with floor."""
        self.epsilon = max(self.epsilon_min, self.epsilon - self.epsilon_decay)

    # -----------------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------------

    def train(
        self,
        episodes: int = 1000,
        steps_per_episode: int = 50,
    ) -> List[float]:
        """
        Train the agent via Q-learning.

        Parameters
        ----------
        episodes          : int  Number of training episodes.
        steps_per_episode : int  Steps per episode before reset.

        Returns
        -------
        list of float
            Per-episode cumulative reward history.
        """
        env = AQIEnvironment()
        self.reward_history = []

        for ep in range(episodes):
            state = env.reset()
            episode_reward = 0.0

            for _ in range(steps_per_episode):
                action = self.choose_action(state)
                next_state, reward, _ = env.step(action)
                self.update(state, action, reward, next_state)
                episode_reward += reward
                state = next_state

            self._decay_epsilon()
            self.reward_history.append(episode_reward)

            if (ep + 1) % 100 == 0:
                avg = np.mean(self.reward_history[-100:])
                logger.info(
                    "Episode %4d | ε=%.3f | Avg reward (last 100)=%.2f",
                    ep + 1, self.epsilon, avg,
                )

        logger.info(
            "Training complete. Final ε=%.3f | Final avg reward=%.2f",
            self.epsilon, np.mean(self.reward_history[-100:]),
        )
        return self.reward_history

    # -----------------------------------------------------------------------
    # Inference
    # -----------------------------------------------------------------------

    def get_action(self, aqi: float) -> int:
        """
        Greedy advisory action for a given AQI value.

        Parameters
        ----------
        aqi : float  Predicted AQI.

        Returns
        -------
        int  Action index (0–3).
        """
        state = aqi_to_state_index(aqi)
        return int(np.argmax(self.q_table[state]))

    def get_q_values(self, aqi: float) -> Dict[str, float]:
        """
        Return Q-values for all actions at the given AQI state.

        Returns
        -------
        dict  ``{action_label: q_value}``
        """
        state = aqi_to_state_index(aqi)
        q_vals = self.q_table[state]
        return {ACTION_LABELS[i]: round(q_vals[i], 4) for i in range(N_ACTIONS)}

    def get_cumulative_reward(self) -> float:
        """Return total cumulative reward across all training episodes."""
        return float(sum(self.reward_history))

    # -----------------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------------

    def save(self) -> Path:
        """Save Q-table and reward history to models/rl_agent.pkl."""
        payload = {
            "q_table": dict(self.q_table),     # Convert defaultdict for pickle
            "reward_history": self.reward_history,
            "hyperparams": {
                "alpha": self.alpha,
                "gamma": self.gamma,
                "epsilon_final": self.epsilon,
            },
        }
        out = PATHS["rl_agent"]
        with open(out, "wb") as f:
            pickle.dump(payload, f)
        logger.info("RL agent saved → %s", out)
        return out

    @classmethod
    def load(cls) -> "QLearningAgent":
        """Load a saved agent from models/rl_agent.pkl."""
        with open(PATHS["rl_agent"], "rb") as f:
            payload = pickle.load(f)

        instance = cls()
        q = defaultdict(lambda: [0.0] * N_ACTIONS)
        q.update(payload["q_table"])
        instance.q_table        = q
        instance.reward_history = payload["reward_history"]
        hp = payload.get("hyperparams", {})
        instance.epsilon = hp.get("epsilon_final", 0.05)
        logger.info("RL agent loaded from disk.")
        return instance
