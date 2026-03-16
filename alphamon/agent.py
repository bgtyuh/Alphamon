"""Deep Q-Network (DQN) agent implementation for AlphaMon."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque

import numpy as np
import torch
from torch import nn, optim

from alphamon.config import TrainingConfig


@dataclass(slots=True)
class Transition:
    """Single transition stored in replay memory."""

    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    """Fixed-size experience replay buffer."""

    def __init__(self, capacity: int) -> None:
        self._buffer: Deque[Transition] = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        transition = Transition(
            state=np.asarray(state, dtype=np.float32),
            action=int(action),
            reward=float(reward),
            next_state=np.asarray(next_state, dtype=np.float32),
            done=bool(done),
        )
        self._buffer.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        return random.sample(self._buffer, batch_size)

    def __len__(self) -> int:
        return len(self._buffer)


class QNetwork(nn.Module):
    """Simple multilayer perceptron used by DQN."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class DQNAgent:
    """DQN agent with epsilon-greedy exploration and target network."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: TrainingConfig,
        device: str | None = None,
    ) -> None:
        self.config = config
        self.action_dim = action_dim
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.policy_net = QNetwork(state_dim, action_dim, config.hidden_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, config.hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=config.learning_rate)
        self.replay_buffer = ReplayBuffer(capacity=config.replay_buffer_size)

        self.epsilon = config.epsilon
        self._optimize_steps = 0

    def select_action(
        self,
        state: np.ndarray,
        greedy: bool = False,
        valid_actions: list[int] | None = None,
    ) -> int:
        """Pick action with epsilon-greedy exploration."""
        candidate_actions = valid_actions or list(range(self.action_dim))
        if not candidate_actions:
            candidate_actions = list(range(self.action_dim))

        if not greedy and random.random() < self.epsilon:
            return int(random.choice(candidate_actions))

        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor).squeeze(0)

        if len(candidate_actions) == self.action_dim:
            return int(torch.argmax(q_values).item())

        candidate_tensor = torch.as_tensor(candidate_actions, dtype=torch.long, device=self.device)
        masked_q_values = q_values[candidate_tensor]
        best_idx = int(torch.argmax(masked_q_values).item())
        return int(candidate_actions[best_idx])

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Append transition to replay memory."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self) -> float | None:
        """Optimize policy network with one sampled mini-batch."""
        if len(self.replay_buffer) < self.config.batch_size:
            return None

        batch = self.replay_buffer.sample(self.config.batch_size)

        states = torch.as_tensor(
            np.stack([transition.state for transition in batch]),
            dtype=torch.float32,
            device=self.device,
        )
        actions = torch.as_tensor(
            [transition.action for transition in batch],
            dtype=torch.long,
            device=self.device,
        ).unsqueeze(1)
        rewards = torch.as_tensor(
            [transition.reward for transition in batch],
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(1)
        next_states = torch.as_tensor(
            np.stack([transition.next_state for transition in batch]),
            dtype=torch.float32,
            device=self.device,
        )
        dones = torch.as_tensor(
            [transition.done for transition in batch],
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(1)

        current_q_values = self.policy_net(states).gather(1, actions)

        with torch.no_grad():
            max_next_q_values = self.target_net(next_states).max(dim=1, keepdim=True).values
            target_q_values = rewards + (1.0 - dones) * self.config.gamma * max_next_q_values

        loss = nn.functional.smooth_l1_loss(current_q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self._optimize_steps += 1
        if self._optimize_steps % self.config.target_update_interval == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())

    def decay_epsilon(self) -> None:
        """Decay exploration rate after each episode."""
        self.epsilon = max(self.config.epsilon_min, self.epsilon * self.config.epsilon_decay)

    def save(self, path: str) -> None:
        """Save policy network weights."""
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path: str) -> None:
        """Load policy network weights into policy and target networks."""
        state_dict = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(state_dict)


